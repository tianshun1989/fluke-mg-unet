"""Evaluate a frozen checkpoint on its validation or independent test split.

This script never trains. It rebuilds the model described by a run's ``protocol.json``,
loads ``best.pt`` and reports the same metric set as the training entry point, optionally
with horizontal-flip test-time augmentation and a threshold sweep.

The independent test split is only touched when ``--split test`` is passed explicitly.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

SRC = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("train_rebuild", SRC / "train_rebuild.py")
tr = importlib.util.module_from_spec(spec)
sys.modules["train_rebuild"] = tr
spec.loader.exec_module(tr)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--queue-manifest", type=Path, required=True)
    p.add_argument("--include-current-data", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--annotations", type=Path, default=Path(r"D:\PythonProject\data_dir2\annotations"))
    p.add_argument("--temperature-session1", type=Path, default=Path(r"E:\RES60\温度数据1"))
    p.add_argument("--temperature-session2", type=Path, default=Path(r"E:\RES60\温度数据2"))
    p.add_argument("--temperature-cache-dir", type=Path, default=None)
    p.add_argument("--split", choices=("validation", "test", "train"), default="validation")
    p.add_argument(
        "--use-manifest-split",
        action="store_true",
        help=("Evaluate every sample assigned to --split by the supplied manifest instead of "
              "reusing the historical run's split.json. Useful for a newly annotated external set."),
    )
    p.add_argument("--tta", action="store_true")
    p.add_argument("--tta-scales", default="1.0",
                   help="Comma separated inference scales used with --tta, e.g. '0.75,1.0,1.25'.")
    p.add_argument("--threshold-sweep", action="store_true",
                   help="Also report IoU/Dice across candidate fixed thresholds on this split.")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--checkpoint", default="best.pt")
    p.add_argument("--extra-run-dir", action="append", default=[],
                   help="Additional run directories whose checkpoint is averaged with the main one (multi-seed ensemble).")
    p.add_argument("--output", type=Path, default=None)
    return p.parse_args()


@torch.inference_mode()
def collect_probabilities(model, loader, device, tta: bool, scales: tuple[float, ...] = (1.0,)):
    """Return per-pixel probabilities and targets in the loader order."""
    model.eval()
    probs, targets = [], []
    for images, masks in loader:
        images = images.to(device)
        logits = tr.tta_logits(model, images, scales) if tta else model(images)["segmentation"]
        probs.append(torch.sigmoid(logits).float().cpu())
        targets.append((masks >= 0.5))
    return torch.cat(probs, 0), torch.cat(targets, 0)


def metrics_at(prob: torch.Tensor, target: torch.Tensor, threshold: float) -> dict:
    pred = prob >= threshold
    tp = int((pred & target).sum())
    fp = int((pred & ~target).sum())
    fn = int((~pred & target).sum())
    tn = int((~pred & ~target).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    matched_pred = pred_boundary = matched_truth = truth_boundary = 0
    tol = 2
    kernel = tol * 2 + 1
    p_edge, t_edge = tr.edge_target(pred.float()).bool(), tr.edge_target(target.float()).bool()
    p_d = F.max_pool2d(p_edge.float(), kernel, 1, tol).bool()
    t_d = F.max_pool2d(t_edge.float(), kernel, 1, tol).bool()
    matched_pred = int((p_edge & t_d).sum())
    matched_truth = int((t_edge & p_d).sum())
    pred_boundary = int(p_edge.sum())
    truth_boundary = int(t_edge.sum())
    boundary_precision = matched_pred / max(pred_boundary, 1)
    boundary_recall = matched_truth / max(truth_boundary, 1)
    return {
        "threshold": threshold,
        "iou": tp / max(tp + fp + fn, 1),
        "dice": 2 * tp / max(2 * tp + fp + fn, 1),
        "precision": precision,
        "recall": recall,
        "specificity": tn / max(tn + fp, 1),
        "boundary_f1_tolerance2": 2 * boundary_precision * boundary_recall / max(boundary_precision + boundary_recall, 1e-12),
        "predicted_positive_fraction": (tp + fp) / max(tp + fp + fn + tn, 1),
        "true_positive_fraction": (tp + fn) / max(tp + fp + fn + tn, 1),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def main() -> None:
    args = parse_args()
    # Match the training loop exactly: `train_rebuild.seed_everything` pins cuDNN to deterministic
    # algorithms. Without this the evaluator can select a different dilated-convolution algorithm and
    # flip a handful of pixels at the 0.5 threshold (measured: ~4e-7 relative, 5 pixels, 3.7e-6 IoU).
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    protocol = json.loads((args.run_dir / "protocol.json").read_text(encoding="utf-8"))
    split_paths = json.loads((args.run_dir / "split.json").read_text(encoding="utf-8"))

    samples = tr.discover_current(args) if args.include_current_data else []
    samples.extend(tr.discover_queue(args.queue_manifest))
    if args.use_manifest_split:
        items = [s for s in samples if s.split == args.split]
        if not items:
            raise RuntimeError(f"The manifest contains no {args.split} samples")
    else:
        wanted = {Path(p).resolve() for p in split_paths[args.split]}
        items = [s for s in samples if s.annotation.resolve() in wanted]
        if len(items) != len(wanted):
            raise RuntimeError(f"Only matched {len(items)} of {len(wanted)} {args.split} samples from the manifest")
    print(f"evaluating {args.split}: {len(items)} images | variant={protocol['variant']} | tta={args.tta}", flush=True)

    dataset = tr.ThermalDataset(
        items, False, protocol["input_size"], True,
        protocol["input_representation"], args.temperature_cache_dir,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=0, pin_memory=torch.cuda.is_available())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_args = argparse.Namespace(model_source=Path(r"D:\PythonProject\final.py"))
    run_dirs = [args.run_dir] + [Path(p) for p in args.extra_run_dir]
    probabilities = []
    for run_dir in run_dirs:
        run_protocol = json.loads((run_dir / "protocol.json").read_text(encoding="utf-8"))
        model_args.variant = run_protocol["variant"]
        model_args.base_channels = run_protocol["base_channels"]
        factors = run_protocol.get("factors", {})
        mixstyle = run_protocol.get("mixstyle", {})
        model_args.deep_supervision = bool(factors.get("deep_supervision", False))
        model_args.mixstyle = bool(factors.get("mixstyle", False))
        model_args.mixstyle_probability = float(mixstyle.get("probability", 0.5))
        model_args.mixstyle_alpha = float(mixstyle.get("alpha", 0.1))
        model_args.saliency_decoder = bool(factors.get("saliency_decoder", False))
        model = tr.build_model(model_args).to(device)
        model.load_state_dict(torch.load(run_dir / args.checkpoint, map_location=device, weights_only=True))
        prob, target = collect_probabilities(model, loader, device, args.tta, tr.parse_scales(args.tta_scales))
        probabilities.append(prob)
        del model
        torch.cuda.empty_cache()
        print(f"  collected probabilities from {run_dir}", flush=True)

    prob = torch.stack(probabilities, 0).mean(0)
    record = {
        "run_dir": str(args.run_dir),
        "ensemble_run_dirs": [str(p) for p in run_dirs],
        "ensemble_size": len(run_dirs),
        "checkpoint": args.checkpoint,
        "split": args.split,
        "split_source": "manifest" if args.use_manifest_split else "historical_run_split",
        "images": len(items),
        "protocol_variant": protocol["variant"],
        "protocol_seed": protocol.get("seed"),
        "manifest": str(args.queue_manifest),
        "manifest_sha256": hashlib.sha256(args.queue_manifest.read_bytes()).hexdigest(),
        "tta": args.tta,
        "tta_scales": list(tr.parse_scales(args.tta_scales)) if args.tta else [],
        "at_0.5": metrics_at(prob, target, 0.5),
    }
    if args.threshold_sweep:
        sweep = [metrics_at(prob, target, t) for t in [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]]
        record["threshold_sweep"] = sweep
        best = max(sweep, key=lambda row: row["iou"])
        record["best_threshold_on_this_split"] = {"threshold": best["threshold"], "iou": best["iou"], "dice": best["dice"]}

    print(json.dumps(record["at_0.5"], indent=2))
    if "best_threshold_on_this_split" in record:
        print("best threshold on this split:", json.dumps(record["best_threshold_on_this_split"]))

    tag = ""
    if args.tta:
        scales = tr.parse_scales(args.tta_scales)
        tag = "_tta" if scales == (1.0,) else "_tta" + "-".join(f"{s:g}" for s in scales)
    if len(run_dirs) > 1:
        tag += f"_ens{len(run_dirs)}"
    out = args.output or (args.run_dir / f"eval_{args.split}{tag}.json")
    out.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
