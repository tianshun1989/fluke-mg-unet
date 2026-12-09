"""Benchmark the eight preregistered D/M/G factorial configurations."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from types import SimpleNamespace

import torch

from benchmark_efficiency import benchmark, macs_for_forward
from train_rebuild import build_model


FACTOR_CONFIGS = {
    f"F{d}{m}{g}": {"deep_supervision": bool(d), "mixstyle": bool(m), "saliency_decoder": bool(g)}
    for d in (0, 1) for m in (0, 1) for g in (0, 1)
}


def model_for(label: str, base_channels: int = 32):
    factors = FACTOR_CONFIGS[label]
    return build_model(SimpleNamespace(
        variant="unet_small", base_channels=base_channels, model_source=Path("unused.py"),
        mixstyle_probability=0.5, mixstyle_alpha=0.1, **factors,
    ))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--repeat-runs", type=int, default=5)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tensor = torch.randn(1, 3, args.size, args.size, device=device)
    round_means = {label: [] for label in FACTOR_CONFIGS}
    round_peaks = {label: [] for label in FACTOR_CONFIGS}
    templates: dict[str, dict] = {}

    for round_index in range(args.repeat_runs):
        for label in FACTOR_CONFIGS:
            model = model_for(label).to(device).eval()
            if label not in templates:
                all_parameters = sum(parameter.numel() for parameter in model.parameters())
                deployed_parameters = sum(
                    parameter.numel() for name, parameter in model.named_parameters()
                    if not name.startswith(("aux2.", "aux3."))
                )
                templates[label] = {
                    "parameters_training": all_parameters,
                    "parameters_deployed": deployed_parameters,
                    "macs_g": macs_for_forward(model, tensor) / 1e9,
                }
            timing = benchmark(model, tensor, args.warmup, args.repeats)
            round_means[label].append(timing["latency_ms_mean"])
            round_peaks[label].append(timing["peak_memory_mib"])
            print(json.dumps({"round": round_index, "label": label, **timing}), flush=True)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    rows = []
    for label, factors in FACTOR_CONFIGS.items():
        means = round_means[label]
        headline = min(means)
        spread = max(means) / min(means) if min(means) > 0 else 0.0
        row = {
            "label": label, **factors, **templates[label],
            "approx_flops_g": 2 * templates[label]["macs_g"],
            "latency_ms_headline": headline,
            "latency_ms_mean": statistics.mean(means),
            "latency_ms_sd": statistics.stdev(means) if len(means) > 1 else 0.0,
            "latency_ms_min": min(means), "latency_ms_max": max(means),
            "latency_ms_spread_ratio": spread, "latency_ms_round_means": means,
            "rounds_consistent": spread <= 1.25,
            "fps_from_headline_latency": 1000.0 / headline,
            "peak_memory_mib": max(round_peaks[label]),
            "input": f"1x3x{args.size}x{args.size}", "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "warmup": args.warmup, "repeats": args.repeats, "repeat_runs": args.repeat_runs,
        }
        rows.append(row)
        if not row["rounds_consistent"]:
            print(f"WARNING: {label} latency spread {spread:.2f}x exceeds 1.25x", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "efficiency.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (args.output / "efficiency.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


if __name__ == "__main__":
    main()
