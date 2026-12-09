from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset


@dataclass(frozen=True)
class Sample:
    annotation: Path
    temperature: Path
    split: str
    session: str


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=(
        "unet_small", "unet_scse", "unet_attention", "unet_edge", "unet_bgf",
        "unet_aspp", "unet_cbam", "unet_ds", "unet_aspp_cbam",
        "lite_base", "lite_cbam", "lite_attention", "lite_edge",
        "lite_edge_attention", "lite_strip", "lite_bgf",
        "lite_strip_bgf", "lite_ds",
        "legacy_full", "legacy_no_aspp", "legacy_no_aspp_no_resample",
    ), default="lite_base")
    p.add_argument("--annotations", type=Path, default=Path(r"D:\PythonProject\data_dir2\annotations"))
    p.add_argument("--model-source", type=Path, default=Path(r"D:\PythonProject\final.py"))
    p.add_argument("--temperature-session1", type=Path, default=Path(r"E:\RES60\温度数据1"))
    p.add_argument("--temperature-session2", type=Path, default=Path(r"E:\RES60\温度数据2"))
    p.add_argument("--queue-manifest", type=Path)
    p.add_argument(
        "--include-current-data", action=argparse.BooleanOptionalAction, default=True,
        help="Include the legacy annotation directory in addition to --queue-manifest.",
    )
    p.add_argument(
        "--evaluate-test", action=argparse.BooleanOptionalAction, default=False,
        help="Evaluate the independent test split after training. Keep disabled during model screening.",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--representation", choices=("robust3", "contrast3", "contrast_local3", "clahe3"), default="robust3")
    p.add_argument("--base-channels", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--edge-weight", type=float, default=0.1)
    p.add_argument("--aux-weight", type=float, default=0.2)
    p.add_argument(
        "--deep-supervision", action=argparse.BooleanOptionalAction, default=False,
        help="Enable the d2/d3 auxiliary segmentation heads independently of --variant.",
    )
    p.add_argument(
        "--mixstyle", action=argparse.BooleanOptionalAction, default=False,
        help="Mix per-channel feature statistics after encoder stages e1 and e2 during training.",
    )
    p.add_argument("--mixstyle-probability", type=float, default=0.5)
    p.add_argument("--mixstyle-alpha", type=float, default=0.1)
    p.add_argument(
        "--saliency-decoder", action=argparse.BooleanOptionalAction, default=False,
        help="Enable the residual multi-level puddle-saliency decoder refinement.",
    )
    p.add_argument("--experiment-label", default=None,
                   help="Optional preregistered configuration label recorded in protocol.json.")
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--preload", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--temperature-cache-dir", type=Path,
        help="Optional persistent cache for parsed 480x640 temperature CSV matrices.",
    )
    p.add_argument("--augment", choices=("basic", "strong", "lowcontrast"), default="basic",
                   help="basic = photometric + horizontal flip; strong adds random rotation and scale; "
                        "lowcontrast adds span-relative noise and contrast compression to mimic a low-contrast session.")
    p.add_argument("--scheduler", choices=("none", "cosine"), default="none")
    p.add_argument("--loss", choices=("bce_dice", "focal_tversky", "lovasz_dice"), default="bce_dice")
    p.add_argument("--tta", action="store_true", help="Average the prediction with its horizontal flip during evaluation.")
    p.add_argument("--tta-scales", default="1.0",
                   help="Comma separated inference scales used with --tta, e.g. '0.75,1.0,1.25'.")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def read_temperature(path: Path, cache_dir: Path | None = None) -> np.ndarray:
    cache_path = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        stat = path.stat()
        identity = f"{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}".encode("utf-8")
        key = hashlib.sha256(identity).hexdigest()[:20]
        cache_path = cache_dir / f"{key}_{path.stem}.npy"
        if cache_path.is_file():
            values = np.load(cache_path, allow_pickle=False)
            if values.shape == (480, 640) and values.dtype == np.float32 and np.isfinite(values).all():
                return values
    values = np.genfromtxt(
        path, delimiter=",", skip_header=3, max_rows=480,
        usecols=range(1, 641), dtype=np.float32, encoding="utf-8-sig",
    )
    if values.shape != (480, 640) or not np.isfinite(values).all():
        raise ValueError(f"Invalid temperature matrix {path}: {values.shape}")
    if cache_path is not None:
        np.save(cache_path, values, allow_pickle=False)
    return values


def robust_channels(values: np.ndarray, representation: str = "robust3") -> np.ndarray:
    lo, hi = np.percentile(values, (2.0, 98.0))
    contrast = np.clip((values - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0).astype(np.float32)
    local_mean = cv2.GaussianBlur(contrast, (0, 0), sigmaX=9.0)
    local = np.clip((contrast - local_mean) * 2.0 + 0.5, 0.0, 1.0)
    gx = cv2.Sobel(contrast, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(contrast, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(gx, gy)
    gradient /= max(float(np.percentile(gradient, 98.0)), 1e-6)
    gradient = np.clip(gradient, 0.0, 1.0)
    if representation == "contrast3":
        channels = (contrast, contrast, contrast)
    elif representation == "contrast_local3":
        channels = (contrast, local, contrast)
    elif representation == "clahe3":
        # Adaptive histogram equalisation boosts local contrast, which percentile normalisation
        # cannot recover once a session's thermal span has been compressed.
        equalized = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(
            (contrast * 255.0).astype(np.uint8)
        ).astype(np.float32) / 255.0
        equalized_mean = cv2.GaussianBlur(equalized, (0, 0), sigmaX=9.0)
        equalized_local = np.clip((equalized - equalized_mean) * 2.0 + 0.5, 0.0, 1.0)
        ex = cv2.Sobel(equalized, cv2.CV_32F, 1, 0, ksize=3)
        ey = cv2.Sobel(equalized, cv2.CV_32F, 0, 1, ksize=3)
        equalized_gradient = cv2.magnitude(ex, ey)
        equalized_gradient /= max(float(np.percentile(equalized_gradient, 98.0)), 1e-6)
        channels = (equalized, equalized_local, np.clip(equalized_gradient, 0.0, 1.0))
    elif representation == "robust3":
        channels = (contrast, local, gradient)
    else:
        raise ValueError(f"Unknown representation: {representation}")
    return np.stack(channels).astype(np.float32)


def mask_from_labelme(path: Path) -> np.ndarray:
    data = json.loads(path.read_text(encoding="utf-8"))
    width, height = int(data["imageWidth"]), int(data["imageHeight"])
    canvas = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    for shape in data.get("shapes", []):
        if str(shape.get("label", "")).strip().lower() in {"water puddle", "puddle"}:
            points = [tuple(map(float, point)) for point in shape.get("points", [])]
            if len(points) >= 3:
                draw.polygon(points, fill=1)
    return np.asarray(canvas, dtype=np.uint8).copy()


def discover_current(args: argparse.Namespace) -> list[Sample]:
    samples = []
    for annotation in sorted(args.annotations.glob("*.json")):
        match = re.search(r"(\d+)$", annotation.stem)
        if not match:
            continue
        name = f"Data_{match.group(1)}.csv"
        candidates = [("session1", args.temperature_session1 / name), ("session2", args.temperature_session2 / name)]
        found = [(session, path) for session, path in candidates if path.is_file()]
        if len(found) != 1:
            raise RuntimeError(f"Expected one CSV for {annotation}, found {found}")
        session, temperature = found[0]
        split = "train" if session == "session1" else "validation"
        samples.append(Sample(annotation, temperature, split, session))
    return samples


def discover_queue(manifest: Path) -> list[Sample]:
    samples = []
    with manifest.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            annotation = Path(row["expected_json"])
            if not annotation.is_file():
                continue
            split_name = row["split"]
            split = "train" if split_name == "train_s1" else "validation" if split_name == "validation_s2" else "test"
            samples.append(Sample(annotation, Path(row["source_temperature"]), split, row["session"]))
    return samples


class ThermalDataset(Dataset):
    def __init__(self, samples: list[Sample], train: bool, size: int, preload: bool,
                 representation: str = "robust3", temperature_cache_dir: Path | None = None,
                 augment: str = "basic"):
        self.samples, self.train, self.size = samples, train, size
        self.representation = representation
        self.augment = augment
        self.temperature_cache_dir = temperature_cache_dir
        self.cache = None
        if preload:
            self.cache = [
                (read_temperature(s.temperature, self.temperature_cache_dir), mask_from_labelme(s.annotation))
                for s in samples
            ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        if self.cache is None:
            temperature = read_temperature(self.samples[index].temperature, self.temperature_cache_dir)
            mask = mask_from_labelme(self.samples[index].annotation)
        else:
            temperature, mask = self.cache[index]
        if self.train:
            temperature = temperature * np.random.uniform(0.92, 1.08) + np.random.uniform(-2.0, 2.0)
            noise_sigma = np.random.uniform(0.0, 0.25)
            if self.augment == "lowcontrast":
                # Session 3 (rain) has a thermal span of ~3.9 C against ~9.7 C in session 1, and its
                # absolute temperature is ~15 C lower. Percentile normalisation removes the offset but
                # not the compressed signal-to-noise ratio, so the augmentation simulates both a
                # span-relative noise floor and a compressed dynamic range.
                span = float(np.percentile(temperature, 98.0) - np.percentile(temperature, 2.0))
                noise_sigma = max(noise_sigma, span * float(np.random.uniform(0.0, 0.15)))
                centre = float(np.median(temperature))
                temperature = centre + (temperature - centre) * float(np.random.uniform(0.45, 1.0))
                temperature = temperature + np.random.uniform(-12.0, 12.0)
            temperature += np.random.normal(0.0, noise_sigma, temperature.shape).astype(np.float32)
            if random.random() < 0.5:
                temperature = np.ascontiguousarray(temperature[:, ::-1])
                mask = np.ascontiguousarray(mask[:, ::-1])
            if self.augment == "strong":
                height, width = temperature.shape
                matrix = cv2.getRotationMatrix2D(
                    (width / 2.0, height / 2.0), random.uniform(-15.0, 15.0), random.uniform(0.85, 1.25),
                )
                temperature = cv2.warpAffine(
                    temperature, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101,
                )
                mask = cv2.warpAffine(
                    mask.astype(np.uint8), matrix, (width, height), flags=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0,
                )
        image = torch.from_numpy(robust_channels(temperature, self.representation))[None]
        target = torch.from_numpy(mask.astype(np.float32))[None, None]
        image = F.interpolate(image, (self.size, self.size), mode="bilinear", align_corners=False)[0]
        target = F.interpolate(target, (self.size, self.size), mode="nearest")[0]
        return image, target


def norm(channels: int) -> nn.Module:
    return nn.GroupNorm(min(8, channels), channels)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False), norm(out_channels), nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False), norm(out_channels), nn.SiLU(inplace=True),
        )
        self.shortcut = nn.Conv2d(in_channels, out_channels, 1, bias=False) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.block(x) + self.shortcut(x), inplace=True)


class SPDDown(nn.Module):
    """Parameter-efficient space-to-depth downsampling."""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.PixelUnshuffle(2),
            nn.Conv2d(in_channels * 4, out_channels, 1, bias=False),
            norm(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class AttentionGate(nn.Module):
    def __init__(self, skip_channels: int, gate_channels: int, hidden: int):
        super().__init__()
        self.skip = nn.Conv2d(skip_channels, hidden, 1, bias=False)
        self.gate = nn.Conv2d(gate_channels, hidden, 1, bias=False)
        self.psi = nn.Sequential(nn.SiLU(inplace=True), nn.Conv2d(hidden, 1, 1), nn.Sigmoid())

    def forward(self, skip: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        if gate.shape[-2:] != skip.shape[-2:]:
            gate = F.interpolate(gate, skip.shape[-2:], mode="bilinear", align_corners=False)
        return skip * self.psi(self.skip(skip) + self.gate(gate))


class StripContext(nn.Module):
    """Lightweight anisotropic context for elongated road-surface regions."""
    def __init__(self, channels: int, kernel_size: int = 9):
        super().__init__()
        padding = kernel_size // 2
        self.horizontal = nn.Conv2d(
            channels, channels, (1, kernel_size), padding=(0, padding),
            groups=channels, bias=False,
        )
        self.vertical = nn.Conv2d(
            channels, channels, (kernel_size, 1), padding=(padding, 0),
            groups=channels, bias=False,
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, bias=False),
            norm(channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        context = self.fuse(torch.cat((self.horizontal(x), self.vertical(x)), 1))
        return x + context


class BoundaryGuidedFusion(nn.Module):
    """Use shallow boundary evidence to refine the final segmentation feature."""
    def __init__(self, channels: int):
        super().__init__()
        self.boundary_feature = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1, bias=False),
            norm(channels),
            nn.SiLU(inplace=True),
        )
        self.boundary_logit = nn.Conv2d(channels, 1, 1)
        self.refine = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1, bias=False),
            norm(channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, shallow: torch.Tensor, decoded: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        boundary = self.boundary_feature(torch.cat((shallow, decoded), 1))
        edge_logit = self.boundary_logit(boundary)
        guided = boundary * torch.sigmoid(edge_logit)
        return self.refine(torch.cat((decoded, guided), 1)) + decoded, edge_logit


class ChannelSpatialSE(nn.Module):
    """Concurrent channel and spatial squeeze-excitation for decoder features."""
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.channel = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )
        self.spatial = nn.Sequential(nn.Conv2d(channels, 1, 1), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.channel(x) + x * self.spatial(x)


class ASPPContext(nn.Module):
    """Atrous spatial pyramid pooling: multi-scale context for puddles of very different sizes."""
    def __init__(self, channels: int, rates: tuple[int, ...] = (6, 12, 18)):
        super().__init__()
        hidden = max(channels // 2, 8)
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels, hidden, 3, padding=rate, dilation=rate, bias=False),
                norm(hidden), nn.SiLU(inplace=True),
            )
            for rate in rates
        ])
        self.image_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1, bias=False),
            norm(hidden), nn.SiLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(hidden * (len(rates) + 1), channels, 1, bias=False),
            norm(channels), nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        features = [branch(x) for branch in self.branches]
        features.append(F.interpolate(self.image_pool(x), size, mode="bilinear", align_corners=False))
        return self.fuse(torch.cat(features, 1)) + x


class CBAM(nn.Module):
    """Convolutional block attention module: sequential channel then spatial attention."""
    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        channel = torch.sigmoid(
            self.mlp(F.adaptive_avg_pool2d(x, 1)) + self.mlp(F.adaptive_max_pool2d(x, 1))
        )
        x = x * channel
        stats = torch.cat((x.mean(1, keepdim=True), x.amax(1, keepdim=True)), 1)
        return x * self.spatial(stats)


class MixStyle(nn.Module):
    """Parameter-free feature-statistic mixing for small physical batches.

    The factorial protocol uses a physical batch size of two. A normal random permutation can
    silently map samples to themselves, so a non-zero cyclic shift guarantees cross-sample mixing.
    The module is an exact identity outside training mode.
    """

    def __init__(self, probability: float = 0.5, alpha: float = 0.1, eps: float = 1e-6):
        super().__init__()
        if not 0.0 <= probability <= 1.0:
            raise ValueError("MixStyle probability must be in [0, 1]")
        if alpha <= 0.0:
            raise ValueError("MixStyle alpha must be positive")
        self.probability = probability
        self.alpha = alpha
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or x.shape[0] < 2 or torch.rand((), device=x.device) >= self.probability:
            return x
        # Feature statistics and the heavy-tailed Beta(alpha=0.1) draw are intentionally kept in
        # float32 under AMP; half-precision variance can underflow and yield non-finite gradients.
        source = x.float()
        mean = source.mean(dim=(2, 3), keepdim=True).detach()
        variance = source.var(dim=(2, 3), keepdim=True, unbiased=False).detach()
        std = (variance + self.eps).sqrt()
        normalized = (source - mean) / std
        concentration = torch.full((), self.alpha, device=x.device, dtype=torch.float32)
        lam = torch.distributions.Beta(concentration, concentration).sample((x.shape[0], 1, 1, 1))
        shift = int(torch.randint(1, x.shape[0], (), device=x.device).item())
        mixed_mean = lam * mean + (1.0 - lam) * torch.roll(mean, shifts=shift, dims=0)
        mixed_std = lam * std + (1.0 - lam) * torch.roll(std, shifts=shift, dims=0)
        return (normalized * mixed_std + mixed_mean).to(dtype=x.dtype)


class MultiLevelSaliencyDecoder(nn.Module):
    """Residual saliency refinement using d1, shallow e1 and upsampled d2 features."""

    def __init__(self, decoded_channels: int, shallow_channels: int,
                 coarse_channels: int, aligned_channels: int = 32):
        super().__init__()

        def project(in_channels: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(in_channels, aligned_channels, 1, bias=False),
                norm(aligned_channels),
                nn.SiLU(inplace=True),
            )

        self.decoded_projection = project(decoded_channels)
        self.shallow_projection = project(shallow_channels)
        self.coarse_projection = project(coarse_channels)
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3, bias=True),
            nn.Sigmoid(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(aligned_channels * 2, decoded_channels, 3, padding=1, bias=False),
            norm(decoded_channels),
            nn.SiLU(inplace=True),
        )
        nn.init.zeros_(self.refine[0].weight)

    def saliency_map(self, decoded: torch.Tensor, shallow: torch.Tensor,
                     coarse: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        target_size = decoded.shape[-2:]
        if shallow.shape[-2:] != target_size:
            shallow = F.interpolate(shallow, target_size, mode="bilinear", align_corners=False)
        if coarse.shape[-2:] != target_size:
            coarse = F.interpolate(coarse, target_size, mode="bilinear", align_corners=False)
        decoded_aligned = self.decoded_projection(decoded)
        shallow_aligned = self.shallow_projection(shallow)
        coarse_aligned = self.coarse_projection(coarse)
        merged = torch.cat((decoded_aligned, shallow_aligned, coarse_aligned), dim=1)
        statistics = torch.cat((merged.mean(1, keepdim=True), merged.amax(1, keepdim=True)), dim=1)
        return self.spatial_gate(statistics), decoded_aligned, shallow_aligned, coarse_aligned

    def forward(self, decoded: torch.Tensor, shallow: torch.Tensor, coarse: torch.Tensor) -> torch.Tensor:
        gate, decoded_aligned, shallow_aligned, coarse_aligned = self.saliency_map(
            decoded, shallow, coarse
        )
        guided = gate * (shallow_aligned + coarse_aligned)
        return decoded + self.refine(torch.cat((decoded_aligned, guided), dim=1))


class LiteThermalUNet(nn.Module):
    def __init__(self, base: int = 32, attention: bool = False, edge: bool = False,
                 strip: bool = False, boundary_guided: bool = False,
                 deep_supervision: bool = False, cbam: bool = False):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16]
        self.edge_enabled = edge
        self.boundary_guided = boundary_guided
        self.deep_supervision = deep_supervision
        self.enc1 = ConvBlock(3, c[0])
        self.down1, self.enc2 = SPDDown(c[0], c[1]), ConvBlock(c[1], c[1])
        self.down2, self.enc3 = SPDDown(c[1], c[2]), ConvBlock(c[2], c[2])
        self.down3, self.enc4 = SPDDown(c[2], c[3]), ConvBlock(c[3], c[3])
        self.down4, self.center = SPDDown(c[3], c[4]), ConvBlock(c[4], c[4])
        self.context = StripContext(c[4]) if strip else nn.Identity()
        self.attention = attention
        if attention:
            self.g4 = AttentionGate(c[3], c[4], c[3] // 2)
            self.g3 = AttentionGate(c[2], c[3], c[2] // 2)
            self.g2 = AttentionGate(c[1], c[2], c[1] // 2)
            self.g1 = AttentionGate(c[0], c[1], c[0] // 2)
        self.dec4 = ConvBlock(c[4] + c[3], c[3])
        self.dec3 = ConvBlock(c[3] + c[2], c[2])
        self.dec2 = ConvBlock(c[2] + c[1], c[1])
        self.dec1 = ConvBlock(c[1] + c[0], c[0])
        self.decoder_attention = (
            nn.ModuleList([CBAM(ch) for ch in (c[3], c[2], c[1], c[0])])
            if cbam else None
        )
        self.out = nn.Conv2d(c[0], 1, 1)
        if deep_supervision:
            self.aux2 = nn.Conv2d(c[1], 1, 1)
            self.aux3 = nn.Conv2d(c[2], 1, 1)
        if boundary_guided:
            self.boundary_fusion = BoundaryGuidedFusion(c[0])
        elif edge:
            self.edge_head = nn.Sequential(
                nn.Conv2d(c[0] * 2, c[0], 3, padding=1, bias=False), norm(c[0]), nn.SiLU(inplace=True),
                nn.Conv2d(c[0], 1, 1),
            )

    def gated(self, level: int, skip: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return getattr(self, f"g{level}")(skip, gate) if self.attention else skip

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        e1 = self.enc1(x)
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        e4 = self.enc4(self.down3(e3))
        center = self.context(self.center(self.down4(e4)))
        u4 = F.interpolate(center, e4.shape[-2:], mode="bilinear", align_corners=False)
        d4 = self.dec4(torch.cat((u4, self.gated(4, e4, center)), 1))
        if self.decoder_attention is not None:
            d4 = self.decoder_attention[0](d4)
        u3 = F.interpolate(d4, e3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat((u3, self.gated(3, e3, d4)), 1))
        if self.decoder_attention is not None:
            d3 = self.decoder_attention[1](d3)
        u2 = F.interpolate(d3, e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat((u2, self.gated(2, e2, d3)), 1))
        if self.decoder_attention is not None:
            d2 = self.decoder_attention[2](d2)
        u1 = F.interpolate(d2, e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat((u1, self.gated(1, e1, d2)), 1))
        if self.decoder_attention is not None:
            d1 = self.decoder_attention[3](d1)
        if self.boundary_guided:
            d1, edge_logit = self.boundary_fusion(e1, d1)
            outputs = {"segmentation": self.out(d1), "edge": edge_logit}
        else:
            outputs = {"segmentation": self.out(d1)}
        if self.deep_supervision and self.training:
            outputs["aux2"] = self.aux2(d2)
            outputs["aux3"] = self.aux3(d3)
        if self.edge_enabled and not self.boundary_guided:
            outputs["edge"] = self.edge_head(torch.cat((e1, d1), 1))
        return outputs


class SmallUNet(nn.Module):
    def __init__(self, base: int = 32, scse: bool = False, attention: bool = False,
                 edge: bool = False, boundary_guided: bool = False, aspp: bool = False,
                 cbam: bool = False, deep_supervision: bool = False,
                 mixstyle: bool = False, mixstyle_probability: float = 0.5,
                 mixstyle_alpha: float = 0.1, saliency_decoder: bool = False):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16]
        self.enc1, self.enc2, self.enc3, self.enc4 = ConvBlock(3, c[0]), ConvBlock(c[0], c[1]), ConvBlock(c[1], c[2]), ConvBlock(c[2], c[3])
        self.center = ConvBlock(c[3], c[4])
        self.context = ASPPContext(c[4]) if aspp else nn.Identity()
        self.pool = nn.MaxPool2d(2)
        self.attention = attention
        self.edge_enabled = edge
        self.boundary_guided = boundary_guided
        self.deep_supervision = deep_supervision
        self.mixstyle_enabled = mixstyle
        self.saliency_decoder_enabled = saliency_decoder
        self.mixstyle1 = MixStyle(mixstyle_probability, mixstyle_alpha) if mixstyle else nn.Identity()
        self.mixstyle2 = MixStyle(mixstyle_probability, mixstyle_alpha) if mixstyle else nn.Identity()
        if attention:
            self.g4 = AttentionGate(c[3], c[4], c[3] // 2)
            self.g3 = AttentionGate(c[2], c[3], c[2] // 2)
            self.g2 = AttentionGate(c[1], c[2], c[1] // 2)
            self.g1 = AttentionGate(c[0], c[1], c[0] // 2)
        self.dec4 = ConvBlock(c[4] + c[3], c[3])
        self.dec3 = ConvBlock(c[3] + c[2], c[2])
        self.dec2 = ConvBlock(c[2] + c[1], c[1])
        self.dec1 = ConvBlock(c[1] + c[0], c[0])
        if scse:
            self.decoder_attention = nn.ModuleList([ChannelSpatialSE(ch) for ch in (c[3], c[2], c[1], c[0])])
        elif cbam:
            self.decoder_attention = nn.ModuleList([CBAM(ch) for ch in (c[3], c[2], c[1], c[0])])
        else:
            self.decoder_attention = None
        self.out = nn.Conv2d(c[0], 1, 1)
        if deep_supervision:
            self.aux2 = nn.Conv2d(c[1], 1, 1)
            self.aux3 = nn.Conv2d(c[2], 1, 1)
        if saliency_decoder:
            self.saliency_refine = MultiLevelSaliencyDecoder(c[0], c[0], c[1], aligned_channels=32)
        if boundary_guided:
            self.boundary_fusion = BoundaryGuidedFusion(c[0])
        elif edge:
            self.edge_head = nn.Sequential(
                nn.Conv2d(c[0] * 2, c[0], 3, padding=1, bias=False),
                norm(c[0]), nn.SiLU(inplace=True), nn.Conv2d(c[0], 1, 1),
            )

    def gated(self, level: int, skip: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return getattr(self, f"g{level}")(skip, gate) if self.attention else skip

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        # Mix the complete stage output, including its skip path.  A clean skip copy would let
        # the decoder bypass the intended early feature-statistic perturbation.
        e1 = self.mixstyle1(self.enc1(x))
        e2 = self.mixstyle2(self.enc2(self.pool(e1)))
        e3 = self.enc3(self.pool(e2)); e4 = self.enc4(self.pool(e3))
        center = self.context(self.center(self.pool(e4)))
        d4 = self.dec4(torch.cat((F.interpolate(center, e4.shape[-2:], mode="bilinear", align_corners=False), self.gated(4, e4, center)), 1))
        if self.decoder_attention is not None:
            d4 = self.decoder_attention[0](d4)
        d3 = self.dec3(torch.cat((F.interpolate(d4, e3.shape[-2:], mode="bilinear", align_corners=False), self.gated(3, e3, d4)), 1))
        if self.decoder_attention is not None:
            d3 = self.decoder_attention[1](d3)
        d2 = self.dec2(torch.cat((F.interpolate(d3, e2.shape[-2:], mode="bilinear", align_corners=False), self.gated(2, e2, d3)), 1))
        if self.decoder_attention is not None:
            d2 = self.decoder_attention[2](d2)
        d1 = self.dec1(torch.cat((F.interpolate(d2, e1.shape[-2:], mode="bilinear", align_corners=False), self.gated(1, e1, d2)), 1))
        if self.decoder_attention is not None:
            d1 = self.decoder_attention[3](d1)
        if self.saliency_decoder_enabled:
            d1 = self.saliency_refine(d1, e1, d2)
        if self.boundary_guided:
            d1, edge_logit = self.boundary_fusion(e1, d1)
            outputs = {"segmentation": self.out(d1), "edge": edge_logit}
        else:
            outputs = {"segmentation": self.out(d1)}
            if self.edge_enabled:
                outputs["edge"] = self.edge_head(torch.cat((e1, d1), 1))
        if self.deep_supervision and self.training:
            outputs["aux2"] = self.aux2(d2)
            outputs["aux3"] = self.aux3(d3)
        return outputs


class LegacyAdapter(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"segmentation": self.model(x)}


def build_model(args: argparse.Namespace) -> nn.Module:
    deep_supervision = bool(getattr(args, "deep_supervision", False))
    mixstyle = bool(getattr(args, "mixstyle", False))
    saliency_decoder = bool(getattr(args, "saliency_decoder", False))
    if args.variant in {
        "unet_small", "unet_scse", "unet_attention", "unet_edge", "unet_bgf",
        "unet_aspp", "unet_cbam", "unet_ds", "unet_aspp_cbam",
    }:
        return SmallUNet(
            args.base_channels,
            scse=args.variant == "unet_scse",
            attention=args.variant == "unet_attention",
            edge=args.variant == "unet_edge",
            boundary_guided=args.variant == "unet_bgf",
            aspp="aspp" in args.variant,
            cbam=args.variant == "unet_cbam" or args.variant == "unet_aspp_cbam",
            deep_supervision=args.variant == "unet_ds" or deep_supervision,
            mixstyle=mixstyle,
            mixstyle_probability=float(getattr(args, "mixstyle_probability", 0.5)),
            mixstyle_alpha=float(getattr(args, "mixstyle_alpha", 0.1)),
            saliency_decoder=saliency_decoder,
        )
    if args.variant.startswith("legacy_"):
        spec = importlib.util.spec_from_file_location("thermalrobust_original_rebuild", args.model_source)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot import {args.model_source}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        model = module.ThermalRobustUNet(in_channels=3, out_channels=1)
        if args.variant == "legacy_full":
            return LegacyAdapter(model)
        model.aspp = nn.Sequential(
            nn.Conv2d(1024, 512, 1, bias=False),
            nn.InstanceNorm2d(512, affine=True),
            nn.ReLU(inplace=True),
        )
        nn.init.kaiming_normal_(model.aspp[0].weight, mode="fan_out", nonlinearity="relu")
        nn.init.ones_(model.aspp[1].weight)
        nn.init.zeros_(model.aspp[1].bias)
        if args.variant == "legacy_no_aspp_no_resample":
            model.upsample_final = nn.Identity()
        return LegacyAdapter(model)
    return LiteThermalUNet(
        args.base_channels,
        attention="attention" in args.variant,
        edge="edge" in args.variant,
        strip="strip" in args.variant,
        boundary_guided="bgf" in args.variant,
        deep_supervision=args.variant == "lite_ds",
        cbam=args.variant == "lite_cbam",
    )


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    prob = torch.sigmoid(logits)
    intersection = (prob * target).sum((1, 2, 3))
    denominator = prob.sum((1, 2, 3)) + target.sum((1, 2, 3))
    return (1.0 - (2.0 * intersection + 1.0) / (denominator + 1.0)).mean()


def edge_target(mask: torch.Tensor) -> torch.Tensor:
    dilated = F.max_pool2d(mask, 3, stride=1, padding=1)
    eroded = -F.max_pool2d(-mask, 3, stride=1, padding=1)
    return (dilated - eroded > 0).float()


def binary_segmentation_loss(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return 0.5 * F.binary_cross_entropy_with_logits(logits, mask) + 0.5 * soft_dice_loss(logits, mask)


def focal_tversky_loss(logits: torch.Tensor, target: torch.Tensor,
                       alpha: float = 0.3, beta: float = 0.7, gamma: float = 0.75) -> torch.Tensor:
    """Focal Tversky loss: beta>alpha trades precision for recall on thin puddle regions."""
    prob = torch.sigmoid(logits)
    dims = (1, 2, 3)
    tp = (prob * target).sum(dims)
    fp = (prob * (1.0 - target)).sum(dims)
    fn = ((1.0 - prob) * target).sum(dims)
    tversky = (tp + 1.0) / (tp + alpha * fp + beta * fn + 1.0)
    return ((1.0 - tversky) ** gamma).mean()


def _lovasz_grad(sorted_target: torch.Tensor) -> torch.Tensor:
    size = len(sorted_target)
    positives = sorted_target.sum()
    intersection = positives - sorted_target.float().cumsum(0)
    union = positives + (1.0 - sorted_target).float().cumsum(0)
    jaccard = 1.0 - intersection / union
    if size > 1:
        jaccard = torch.cat((jaccard[:1], jaccard[1:] - jaccard[:-1]))
    return jaccard


def lovasz_hinge_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Binary Lovasz hinge: a convex surrogate that directly optimises the IoU (Jaccard) index."""
    per_image = []
    for logit, label in zip(logits, target):
        flat_logit = logit.reshape(-1)
        flat_label = label.reshape(-1)
        signs = 2.0 * flat_label.float() - 1.0
        errors = 1.0 - flat_logit * signs
        errors_sorted, permutation = torch.sort(errors, descending=True)
        per_image.append(torch.dot(F.relu(errors_sorted), _lovasz_grad(flat_label[permutation])))
    return torch.stack(per_image).mean()


def segmentation_loss(logits: torch.Tensor, mask: torch.Tensor, name: str = "bce_dice") -> torch.Tensor:
    if name == "bce_dice":
        return binary_segmentation_loss(logits, mask)
    if name == "focal_tversky":
        return 0.5 * binary_segmentation_loss(logits, mask) + 0.5 * focal_tversky_loss(logits, mask)
    if name == "lovasz_dice":
        return 0.5 * soft_dice_loss(logits, mask) + 0.5 * lovasz_hinge_loss(logits, mask)
    raise ValueError(f"Unknown segmentation loss: {name}")


def loss_fn(outputs: dict[str, torch.Tensor], mask: torch.Tensor,
            edge_weight: float, aux_weight: float, loss_name: str = "bce_dice") -> tuple[torch.Tensor, dict[str, float]]:
    seg = segmentation_loss(outputs["segmentation"], mask, loss_name)
    total = seg
    parts = {"seg_loss": float(seg.detach())}
    if "edge" in outputs:
        target = edge_target(mask)
        positive = target.sum()
        negative = target.numel() - positive
        pos_weight = torch.clamp(negative / torch.clamp(positive, min=1.0), max=20.0)
        edge = F.binary_cross_entropy_with_logits(outputs["edge"], target, pos_weight=pos_weight) + soft_dice_loss(outputs["edge"], target)
        total = total + edge_weight * edge
        parts["edge_loss"] = float(edge.detach())
    auxiliary = [value for key, value in outputs.items() if key.startswith("aux")]
    if auxiliary:
        aux = torch.stack([
            segmentation_loss(logit, F.interpolate(mask, logit.shape[-2:], mode="nearest"), loss_name)
            for logit in auxiliary
        ]).mean()
        total = total + aux_weight * aux
        parts["aux_loss"] = float(aux.detach())
    return total, parts


def boundary_counts(pred: torch.Tensor, truth: torch.Tensor, tolerance: int = 2) -> tuple[int, int, int, int]:
    pred_edge, truth_edge = edge_target(pred.float()).bool(), edge_target(truth.float()).bool()
    kernel = tolerance * 2 + 1
    pred_d = F.max_pool2d(pred_edge.float(), kernel, 1, tolerance).bool()
    truth_d = F.max_pool2d(truth_edge.float(), kernel, 1, tolerance).bool()
    matched_pred = int((pred_edge & truth_d).sum())
    matched_truth = int((truth_edge & pred_d).sum())
    return matched_pred, int(pred_edge.sum()), matched_truth, int(truth_edge.sum())


def parse_scales(text: str) -> tuple[float, ...]:
    values = tuple(float(part) for part in str(text).split(",") if part.strip())
    if not values:
        raise ValueError("--tta-scales must contain at least one value")
    return values


def tta_logits(model: nn.Module, images: torch.Tensor, scales: tuple[float, ...]) -> torch.Tensor:
    """Average predictions over the requested scales and their horizontal flips."""
    target_size = images.shape[-2:]
    accumulated = None
    for scale in scales:
        if scale == 1.0:
            resized = images
        else:
            resized = F.interpolate(images, scale_factor=scale, mode="bilinear", align_corners=False)
        logits = model(resized)["segmentation"]
        if logits.shape[-2:] != target_size:
            logits = F.interpolate(logits, target_size, mode="bilinear", align_corners=False)
        flipped = torch.flip(model(torch.flip(resized, dims=[3]))["segmentation"], dims=[3])
        if flipped.shape[-2:] != target_size:
            flipped = F.interpolate(flipped, target_size, mode="bilinear", align_corners=False)
        pair = logits + flipped
        accumulated = pair if accumulated is None else accumulated + pair
    return accumulated / (2 * len(scales))


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, tta: bool = False,
             tta_scales: tuple[float, ...] = (1.0,)) -> dict:
    model.eval()
    tp = fp = fn = tn = 0
    matched_pred = pred_boundary = matched_truth = truth_boundary = 0
    image_fp = negative_images = 0
    for images, masks in loader:
        images = images.to(device)
        logits = tta_logits(model, images, tta_scales) if tta else model(images)["segmentation"]
        pred = torch.sigmoid(logits) >= 0.5
        truth = masks.to(device) >= 0.5
        tp += int((pred & truth).sum()); fp += int((pred & ~truth).sum())
        fn += int((~pred & truth).sum()); tn += int((~pred & ~truth).sum())
        a, b, c, d = boundary_counts(pred, truth)
        matched_pred += a; pred_boundary += b; matched_truth += c; truth_boundary += d
        is_negative = ~truth.flatten(1).any(1)
        negative_images += int(is_negative.sum())
        image_fp += int((pred.flatten(1).any(1) & is_negative).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    boundary_precision = matched_pred / max(pred_boundary, 1)
    boundary_recall = matched_truth / max(truth_boundary, 1)
    return {
        "iou": tp / max(tp + fp + fn, 1),
        "dice": 2 * tp / max(2 * tp + fp + fn, 1),
        "precision": precision,
        "recall": recall,
        "specificity": tn / max(tn + fp, 1),
        "boundary_f1_tolerance2": 2 * boundary_precision * boundary_recall / max(boundary_precision + boundary_recall, 1e-12),
        "predicted_positive_fraction": (tp + fp) / max(tp + fp + fn + tn, 1),
        "true_positive_fraction": (tp + fn) / max(tp + fp + fn + tn, 1),
        "negative_image_fpr": image_fp / max(negative_images, 1) if negative_images else None,
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "negative_images": negative_images,
    }


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    samples = discover_current(args) if args.include_current_data else []
    if args.queue_manifest:
        samples.extend(discover_queue(args.queue_manifest))
    split = {name: [s for s in samples if s.split == name] for name in ("train", "validation", "test")}
    if args.smoke:
        split["train"], split["validation"], args.epochs, args.patience = split["train"][:2], split["validation"][:2], 1, 1
    if not split["train"] or not split["validation"]:
        raise RuntimeError("Training and validation sets must both be non-empty")
    split_payload = {k: [str(s.annotation) for s in v] for k, v in split.items()}
    split_text = json.dumps(split_payload, ensure_ascii=False, indent=2)
    (args.output / "split.json").write_text(split_text, encoding="utf-8")
    loader_splits = {
        name: items for name, items in split.items()
        if items and (name != "test" or args.evaluate_test)
    }
    loaders = {
        name: DataLoader(ThermalDataset(
            items, name == "train", args.size, args.preload, args.representation,
            args.temperature_cache_dir, args.augment,
        ), batch_size=args.batch_size,
                         shuffle=name == "train", num_workers=args.workers, pin_memory=torch.cuda.is_available())
        for name, items in loader_splits.items()
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args).to(device)
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)
        if args.scheduler == "cosine" else None
    )
    use_amp = args.amp and device.type == "cuda"
    amp_initial_scale = 4096.0
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp, init_scale=amp_initial_scale)
    deep_supervision_enabled = args.variant in {"unet_ds", "lite_ds"} or args.deep_supervision
    protocol = {
        "variant": args.variant, "parameters": parameters, "base_channels": args.base_channels,
        "experiment_label": args.experiment_label,
        "factors": {
            "deep_supervision": deep_supervision_enabled,
            "mixstyle": bool(args.mixstyle),
            "saliency_decoder": bool(args.saliency_decoder),
        },
        "mixstyle": {
            "enabled": bool(args.mixstyle), "probability": args.mixstyle_probability,
            "alpha": args.mixstyle_alpha, "stages": ["e1", "e2"] if args.mixstyle else [],
            "pairing": "nonzero_cyclic_shift" if args.mixstyle else None,
        },
        "saliency_decoder": {
            "enabled": bool(args.saliency_decoder),
            "inputs": ["d1", "e1", "upsampled_d2"] if args.saliency_decoder else [],
            "aligned_channels": 32 if args.saliency_decoder else None,
            "spatial_gate_kernel": 7 if args.saliency_decoder else None,
            "residual_zero_initialized": bool(args.saliency_decoder),
        },
        "seed": args.seed, "input_size": args.size, "input_representation": args.representation,
        "train_images": len(split["train"]),
        "validation_images": len(split["validation"]), "test_images": len(split["test"]),
        "include_current_data": args.include_current_data,
        "independent_test_evaluated": args.evaluate_test,
        "epochs_max": args.epochs, "patience": args.patience, "batch_size": args.batch_size,
        "optimizer": "AdamW", "learning_rate": args.lr, "weight_decay": args.weight_decay,
        "segmentation_loss": {
            "bce_dice": "0.5*BCEWithLogits + 0.5*SoftDice",
            "focal_tversky": "0.25*BCEWithLogits + 0.25*SoftDice + 0.5*FocalTversky(a=0.3,b=0.7,g=0.75)",
            "lovasz_dice": "0.5*SoftDice + 0.5*LovaszHinge",
        }[args.loss],
        "tta": bool(args.tta),
        "tta_scales": list(parse_scales(args.tta_scales)) if args.tta else [],
        "augmentation": args.augment,
        "lr_schedule": args.scheduler,
        "edge_weight": args.edge_weight if ("edge" in args.variant or "bgf" in args.variant) else 0.0,
        "aux_weight": args.aux_weight if deep_supervision_enabled else 0.0,
        "checkpoint_selection": "maximum validation IoU", "threshold": 0.5,
        "device": str(device), "amp": use_amp,
        "amp_initial_scale": amp_initial_scale if use_amp else None,
        "temperature_cache_dir": str(args.temperature_cache_dir) if args.temperature_cache_dir else None,
        "data_integrity": {
            "queue_manifest": str(args.queue_manifest) if args.queue_manifest else None,
            "queue_manifest_sha256": (
                hashlib.sha256(args.queue_manifest.read_bytes()).hexdigest()
                if args.queue_manifest else None
            ),
            "split_sha256": hashlib.sha256(split_text.encode("utf-8")).hexdigest(),
        },
    }
    (args.output / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    history, best_iou, stale = [], -1.0, 0
    for epoch in range(1, args.epochs + 1):
        model.train(); running = 0.0; optimizer_stepped = False
        optimizer_steps_epoch = amp_skipped_steps_epoch = 0
        for images, masks in loaders["train"]:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(images)
                loss, _ = loss_fn(outputs, masks, args.edge_weight, args.aux_weight, args.loss)
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scale_before = scaler.get_scale()
            scaler.step(optimizer); scaler.update()
            step_succeeded = scaler.get_scale() >= scale_before
            optimizer_stepped = optimizer_stepped or step_succeeded
            optimizer_steps_epoch += int(step_succeeded)
            amp_skipped_steps_epoch += int(not step_succeeded)
            running += float(loss.detach())
        metrics = evaluate(model, loaders["validation"], device, args.tta, parse_scales(args.tta_scales))
        if optimizer_steps_epoch == 0:
            raise RuntimeError(f"no optimizer update succeeded in epoch {epoch}; AMP gradients overflowed")
        row = {
            "epoch": epoch, "train_loss": running / max(len(loaders["train"]), 1),
            "optimizer_steps": optimizer_steps_epoch, "amp_skipped_steps": amp_skipped_steps_epoch,
            **metrics,
        }
        history.append(row); print(json.dumps(row), flush=True)
        if metrics["iou"] > best_iou:
            best_iou, stale = metrics["iou"], 0
            torch.save(model.state_dict(), args.output / "best.pt")
        else:
            stale += 1
        (args.output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if scheduler is not None and optimizer_stepped:
            scheduler.step()
        if stale >= args.patience:
            break
    best = max(history, key=lambda row: row["iou"])
    model.load_state_dict(torch.load(args.output / "best.pt", map_location=device, weights_only=True))
    result = {"protocol": protocol, "epochs_completed": len(history), "best_validation": best}
    if "test" in loaders:
        result["independent_test"] = evaluate(model, loaders["test"], device, args.tta, parse_scales(args.tta_scales))
    (args.output / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
