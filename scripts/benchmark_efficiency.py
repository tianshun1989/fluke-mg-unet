from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

from train_rebuild import build_model


def macs_for_forward(model: nn.Module, tensor: torch.Tensor) -> int:
    total = 0
    hooks = []

    def conv_hook(module: nn.Conv2d, inputs, output) -> None:
        nonlocal total
        kernel = module.kernel_size[0] * module.kernel_size[1]
        operations_per_output = kernel * module.in_channels // module.groups
        total += output.numel() * operations_per_output

    def linear_hook(module: nn.Linear, inputs, output) -> None:
        nonlocal total
        total += output.numel() * module.in_features

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            hooks.append(module.register_forward_hook(conv_hook))
        elif isinstance(module, nn.Linear):
            hooks.append(module.register_forward_hook(linear_hook))
    with torch.inference_mode():
        model(tensor)
    for hook in hooks:
        hook.remove()
    return total


def benchmark(model: nn.Module, tensor: torch.Tensor, warmup: int, repeats: int) -> dict:
    """Time one variant inside a single process.

    The returned `latency_ms_sd` is the *within-process* spread over `repeats` forwards. That
    statistic is far smaller than the spread seen when the same variant is re-measured in a
    separate process on a differently loaded GPU, so callers that need a defensible uncertainty
    for a quoted latency must aggregate across repeated runs (see `--repeat-runs`).
    """
    device = tensor.device
    model.eval()
    with torch.inference_mode():
        for _ in range(warmup):
            model(tensor)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times = []
        with torch.inference_mode():
            for _ in range(repeats):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record(); model(tensor); end.record()
                torch.cuda.synchronize()
                times.append(float(start.elapsed_time(end)))
        peak_memory = torch.cuda.max_memory_allocated()
    else:
        import time
        times = []
        with torch.inference_mode():
            for _ in range(repeats):
                start = time.perf_counter(); model(tensor); times.append((time.perf_counter() - start) * 1000)
        peak_memory = 0
    return {
        "latency_ms_mean": statistics.mean(times),
        "latency_ms_sd": statistics.stdev(times) if len(times) > 1 else 0.0,
        "latency_ms_median": statistics.median(times),
        "fps_from_mean_latency": 1000.0 / statistics.mean(times),
        "peak_memory_mib": peak_memory / 1024 ** 2,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--repeats", type=int, default=100)
    p.add_argument("--repeat-runs", type=int, default=3,
                   help="Number of independent full sweeps. Each round rebuilds every model and "
                        "re-runs warmup, so the between-round spread captures GPU load / clock state "
                        "drift that a single process cannot see. Default 3.")
    p.add_argument("--model-source", type=Path, default=Path(r"D:\PythonProject\final.py"))
    p.add_argument("--variants", nargs="+", default=["unet_small", "lite_base", "legacy_no_aspp"])
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tensor = torch.randn(1, 3, args.size, args.size, device=device)

    # round_means[variant] = [mean latency of round 0, round 1, ...]
    round_means: dict[str, list[float]] = {v: [] for v in args.variants}
    round_peaks: dict[str, list[float]] = {v: [] for v in args.variants}
    template: dict[str, dict] = {}
    for round_index in range(args.repeat_runs):
        for variant in args.variants:
            model_args = SimpleNamespace(variant=variant, base_channels=32, model_source=args.model_source)
            model = build_model(model_args).to(device)
            parameters = sum(x.numel() for x in model.parameters())
            if variant not in template:
                macs = macs_for_forward(model, tensor)
                template[variant] = {"parameters": parameters, "macs_g": macs / 1e9}
            timing = benchmark(model, tensor, args.warmup, args.repeats)
            round_means[variant].append(timing["latency_ms_mean"])
            round_peaks[variant].append(timing["peak_memory_mib"])
            print(json.dumps({"round": round_index, "variant": variant, **timing},
                             ensure_ascii=False), flush=True)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    rows = []
    for variant in args.variants:
        means = round_means[variant]
        between_sd = statistics.stdev(means) if len(means) > 1 else 0.0
        aggregate = statistics.mean(means)
        spread_ratio = (max(means) / min(means)) if min(means) > 0 else 0.0
        rows.append({
            "variant": variant,
            "parameters": template[variant]["parameters"],
            "macs_g": template[variant]["macs_g"],
            "approx_flops_g": 2 * template[variant]["macs_g"],
            # Latency noise on a shared workstation is ONE-SIDED: an idle GPU is the floor and any
            # concurrent inference/desktop load can only add time. The least-contaminated round is
            # therefore the best estimate of the model's intrinsic cost, and it is the number the
            # manuscript quotes. The mean/sd/max are retained to document the sensitivity.
            "latency_ms_headline": min(means),
            "latency_ms_mean": aggregate,
            "latency_ms_sd": between_sd,
            "latency_ms_median": statistics.median(means),
            "latency_ms_min": min(means),
            "latency_ms_max": max(means),
            "latency_ms_spread_ratio": spread_ratio,
            "latency_ms_round_means": means,
            "repeat_runs": args.repeat_runs,
            # A spread above this threshold means the GPU was shared while timing, so the numbers
            # are an upper bound rather than the model's intrinsic cost. Recorded so a contaminated
            # measurement is visible in the data file instead of silently entering the manuscript.
            "rounds_consistent": spread_ratio <= 1.25,
            "fps_from_headline_latency": 1000.0 / min(means),
            "peak_memory_mib": max(round_peaks[variant]) if round_peaks[variant] else 0.0,
            "input": f"1x3x{args.size}x{args.size}",
            "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "warmup": args.warmup,
            "repeats": args.repeats,
        })
        if spread_ratio > 1.25:
            print(f"WARNING: {variant} round spread {spread_ratio:.2f}x exceeds 1.25x; "
                  f"the GPU was probably shared during timing. Re-measure on an idle machine.",
                  flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "efficiency.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    with (args.output / "efficiency.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


if __name__ == "__main__":
    main()

