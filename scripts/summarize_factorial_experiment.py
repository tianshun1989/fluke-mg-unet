"""Summarize and freeze the preregistered D/M/G full-factorial experiment."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = ROOT / "runs" / "factorial_dmg"
OUT = ROOT / "reports" / "factorial_dmg"
SEEDS = (42, 43, 44)
LABELS = tuple(f"F{d}{m}{g}" for d in (0, 1) for m in (0, 1) for g in (0, 1))
METRICS = ("iou", "dice", "precision", "recall", "specificity", "boundary_f1_tolerance2",
           "predicted_positive_fraction", "true_positive_fraction")
EFFECTS = {
    "D": (0,), "M": (1,), "G": (2,),
    "D*M": (0, 1), "D*G": (0, 2), "M*G": (1, 2), "D*M*G": (0, 1, 2),
}


def read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def mean_sd(values: list[float]) -> dict:
    return {"mean": statistics.mean(values), "sd": statistics.stdev(values) if len(values) > 1 else 0.0}


def bits(label: str) -> tuple[int, int, int]:
    return tuple(int(value) for value in label[1:])


def validate_protocol(label: str, seed: int, protocol: dict) -> None:
    expected = bits(label)
    factors = protocol.get("factors", {})
    actual = (
        int(bool(factors.get("deep_supervision"))), int(bool(factors.get("mixstyle"))),
        int(bool(factors.get("saliency_decoder"))),
    )
    invariants = {
        "experiment_label": protocol.get("experiment_label") == label,
        "seed": protocol.get("seed") == seed,
        "variant": protocol.get("variant") == "unet_small",
        "factors": actual == expected,
        "train_images": protocol.get("train_images") == 704,
        "validation_images": protocol.get("validation_images") == 198,
        "batch_size": protocol.get("batch_size") == 2,
        "input_size": protocol.get("input_size") == 256,
        "input_representation": protocol.get("input_representation") == "robust3",
        "augmentation": protocol.get("augmentation") == "basic",
        "lr_schedule": protocol.get("lr_schedule") == "cosine",
        "threshold": protocol.get("threshold") == 0.5,
        "aux_weight": protocol.get("aux_weight") == (0.2 if expected[0] else 0.0),
    }
    failed = [key for key, valid in invariants.items() if not valid]
    if failed:
        raise RuntimeError(f"protocol mismatch for {label} seed {seed}: {failed}")


def load_rows(require_s3: bool) -> list[dict]:
    rows = []
    for label in LABELS:
        for seed in SEEDS:
            directory = RUN_ROOT / f"{label}_seed{seed}"
            training = read_json(directory / "results.json")
            s2 = read_json(directory / "eval_validation_thresholds.json")
            s4 = read_json(directory / "eval_test_s4.json")
            s3_path = directory / "eval_test_s3.json"
            s3 = read_json(s3_path) if require_s3 else None
            if require_s3 and s3 is None:
                raise FileNotFoundError(s3_path)
            protocol = training["protocol"]
            validate_protocol(label, seed, protocol)
            row = {
                "label": label, "seed": seed, "D": bits(label)[0], "M": bits(label)[1],
                "G": bits(label)[2], "run_dir": str(directory),
                "parameters_training": protocol["parameters"],
                "epochs_completed": training["epochs_completed"],
            }
            if s2.get("images") != 198 or s4.get("images") != 300:
                raise RuntimeError(f"evaluation count mismatch for {label} seed {seed}")
            if s3 is not None and s3.get("images") != 105:
                raise RuntimeError(f"S3 count mismatch for {label} seed {seed}")
            for domain, result in (("s2", s2["at_0.5"]), ("s4", s4["at_0.5"])):
                for metric in METRICS:
                    row[f"{domain}_{metric}"] = result.get(metric)
            if s3 is not None:
                for metric in METRICS:
                    row[f"s3_{metric}"] = s3["at_0.5"].get(metric)
            rows.append(row)

    baseline = {row["seed"]: row for row in rows if row["label"] == "F000"}
    for row in rows:
        for domain in ("s2", "s4") + (("s3",) if "s3_iou" in row else ()):
            for metric in METRICS:
                value, base = row.get(f"{domain}_{metric}"), baseline[row["seed"]].get(f"{domain}_{metric}")
                row[f"delta_{domain}_{metric}_vs_F000"] = (
                    value - base if value is not None and base is not None else None
                )
    return rows


def summarize(rows: list[dict], efficiency: dict[str, dict]) -> list[dict]:
    summary = []
    has_s3 = "s3_iou" in rows[0]
    for label in LABELS:
        items = [row for row in rows if row["label"] == label]
        record = {"label": label, "D": bits(label)[0], "M": bits(label)[1], "G": bits(label)[2], "n": 3}
        for domain in ("s2", "s4") + (("s3",) if has_s3 else ()):
            for metric in METRICS:
                values = [row[f"{domain}_{metric}"] for row in items if row.get(f"{domain}_{metric}") is not None]
                if values:
                    record[f"{domain}_{metric}"] = mean_sd(values)
                deltas = [row[f"delta_{domain}_{metric}_vs_F000"] for row in items
                          if row.get(f"delta_{domain}_{metric}_vs_F000") is not None]
                if deltas:
                    record[f"delta_{domain}_{metric}_vs_F000"] = mean_sd(deltas)
            record[f"positive_{domain}_iou_vs_F000"] = sum(
                row[f"delta_{domain}_iou_vs_F000"] > 0 for row in items
            )
        record["efficiency"] = efficiency[label]
        record["robust_score"] = min(
            record["delta_s2_iou_vs_F000"]["mean"], record["delta_s4_iou_vs_F000"]["mean"]
        )
        record["mean_s2_s4_delta"] = statistics.mean((
            record["delta_s2_iou_vs_F000"]["mean"], record["delta_s4_iou_vs_F000"]["mean"]
        ))
        base_latency = efficiency["F000"]["latency_ms_headline"]
        record["latency_increase_fraction"] = efficiency[label]["latency_ms_headline"] / base_latency - 1.0
        record["qualified"] = label != "F000" and all((
            record["delta_s2_iou_vs_F000"]["mean"] > 0,
            record["delta_s4_iou_vs_F000"]["mean"] > 0,
            record["positive_s2_iou_vs_F000"] >= 2,
            record["positive_s4_iou_vs_F000"] >= 2,
            record["mean_s2_s4_delta"] >= 0.005,
            record["delta_s2_boundary_f1_tolerance2_vs_F000"]["mean"] >= -0.005,
            record["delta_s4_boundary_f1_tolerance2_vs_F000"]["mean"] >= -0.005,
            record["latency_increase_fraction"] <= 0.15,
        ))
        summary.append(record)
    return summary


def factorial_effects(rows: list[dict]) -> tuple[list[dict], dict]:
    has_s3 = "s3_iou" in rows[0]
    per_seed = []
    lookup = {(row["label"], row["seed"]): row for row in rows}
    for seed in SEEDS:
        record = {"seed": seed}
        for domain in ("s2", "s4") + (("s3",) if has_s3 else ()):
            values = {bits(label): lookup[(label, seed)][f"{domain}_iou"] for label in LABELS}
            for name, dimensions in EFFECTS.items():
                contrasts = []
                remaining = [index for index in range(3) if index not in dimensions]
                for remainder_bits in range(2 ** len(remaining)):
                    subtotal = 0.0
                    for active_bits in range(2 ** len(dimensions)):
                        point = [0, 0, 0]
                        for position, dimension in enumerate(remaining):
                            point[dimension] = (remainder_bits >> position) & 1
                        sign = 1
                        for position, dimension in enumerate(dimensions):
                            value = (active_bits >> position) & 1
                            point[dimension] = value
                            sign *= 1 if value else -1
                        subtotal += sign * values[tuple(point)]
                    contrasts.append(subtotal)
                record[f"{domain}_{name}"] = statistics.mean(contrasts)
        per_seed.append(record)
    aggregate = {key: mean_sd([row[key] for row in per_seed])
                 for key in per_seed[0] if key != "seed"}
    return per_seed, aggregate


def threshold_row(record: dict, threshold: float) -> dict:
    return min(record["threshold_sweep"], key=lambda row: abs(row["threshold"] - threshold))


def calibration(rows: list[dict], require_s3: bool) -> list[dict]:
    output = []
    for row in rows:
        directory = Path(row["run_dir"])
        s2 = read_json(directory / "eval_validation_thresholds.json")
        s4 = read_json(directory / "eval_test_s4.json")
        s3 = read_json(directory / "eval_test_s3.json") if require_s3 else None
        candidates = sorted(
            s2["threshold_sweep"], key=lambda item: (-item["iou"], abs(item["threshold"] - 0.5), -item["threshold"])
        )
        selected = candidates[0]["threshold"]
        record = {
            "label": row["label"], "seed": row["seed"], "selected_on_s2": selected,
            "s2_iou_fixed": threshold_row(s2, 0.5)["iou"],
            "s2_iou_calibrated": threshold_row(s2, selected)["iou"],
            "s4_iou_fixed": threshold_row(s4, 0.5)["iou"],
            "s4_iou_calibrated": threshold_row(s4, selected)["iou"],
        }
        if s3 is not None:
            record.update({
                "s3_iou_fixed": threshold_row(s3, 0.5)["iou"],
                "s3_iou_calibrated": threshold_row(s3, selected)["iou"],
            })
        output.append(record)
    return output


def hash_payload(value: object) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def flatten_summary(records: list[dict]) -> list[dict]:
    rows = []
    for record in records:
        row = {}
        for key, value in record.items():
            if isinstance(value, dict) and set(value) == {"mean", "sd"}:
                row[f"{key}_mean"], row[f"{key}_sd"] = value["mean"], value["sd"]
            elif key == "efficiency":
                for field in ("parameters_training", "parameters_deployed", "macs_g", "approx_flops_g",
                              "latency_ms_headline", "fps_from_headline_latency", "peak_memory_mib"):
                    row[field] = value[field]
            else:
                row[key] = value
        rows.append(row)
    return rows


def write_markdown_report(path: Path, phase: str, summary: list[dict], effects: dict,
                          frozen: dict) -> None:
    def fmt(value: dict) -> str:
        return f"{value['mean']:.4f} +/- {value['sd']:.4f}"

    lines = [
        "# D/M/G full-factorial experiment", "",
        "> S1 is used for training and S2 for checkpoint selection. S4 is a same-source,",
        "> temporally adjacent, non-independent auxiliary validation set. The configuration",
        "> is frozen before S3 is inspected; S3 is exploratory and never used for ranking.", "",
        "## Fixed-threshold (0.5) results", "",
        "| Config | D | M | G | S2 IoU | S4 IoU | dS2 | dS4 | R | positive seeds S2/S4 | latency | qualified |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for record in summary:
        lines.append(
            f"| {record['label']} | {record['D']} | {record['M']} | {record['G']} | "
            f"{fmt(record['s2_iou'])} | {fmt(record['s4_iou'])} | "
            f"{record['delta_s2_iou_vs_F000']['mean']:+.4f} | "
            f"{record['delta_s4_iou_vs_F000']['mean']:+.4f} | {record['robust_score']:+.4f} | "
            f"{record['positive_s2_iou_vs_F000']}/3, {record['positive_s4_iou_vs_F000']}/3 | "
            f"{record['latency_increase_fraction']:+.1%} | {'yes' if record['qualified'] else 'no'} |"
        )
    lines += [
        "", "## Frozen selection", "",
        f"- Selected configuration: **{frozen['selected_label']}**.",
        f"- Qualified configurations: {', '.join(frozen['qualified_labels']) if frozen['qualified_labels'] else 'none; retain F000'}.",
        "- With only three seeds, these results are descriptive; no statistical-significance claim is made.",
        "", "## Factorial IoU effects", "", "| Domain/effect | mean +/- sample SD |", "|---|---:|",
    ]
    for key, value in effects.items():
        lines.append(f"| {key} | {fmt(value)} |")
    if phase == "final":
        lines += ["", "## Exploratory S3 results", "",
                  "| Config | S3 IoU | dS3 vs F000 | positive seeds |", "|---|---:|---:|---:|"]
        for record in summary:
            lines.append(
                f"| {record['label']} | {fmt(record['s3_iou'])} | "
                f"{record['delta_s3_iou_vs_F000']['mean']:+.4f} | {record['positive_s3_iou_vs_F000']}/3 |"
            )
    lines += ["", "## Efficiency", "",
              "| Config | deployed params | MACs (G) | latency (ms) | FPS | peak memory (MiB) |",
              "|---|---:|---:|---:|---:|---:|"]
    for record in summary:
        eff = record["efficiency"]
        lines.append(
            f"| {record['label']} | {eff['parameters_deployed']:,} | {eff['macs_g']:.2f} | "
            f"{eff['latency_ms_headline']:.2f} | {eff['fps_from_headline_latency']:.1f} | "
            f"{eff['peak_memory_mib']:.1f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("selection", "final"), required=True)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    efficiency_rows = read_json(OUT / "efficiency" / "efficiency.json")
    efficiency = {row["label"]: row for row in efficiency_rows}
    if set(efficiency) != set(LABELS):
        raise RuntimeError("efficiency benchmark does not contain all eight factorial configurations")

    require_s3 = args.phase == "final"
    rows = load_rows(require_s3)
    summary = summarize(rows, efficiency)
    effects_per_seed, effects_summary = factorial_effects(rows)
    calibrated = calibration(rows, require_s3)
    eligible = [record for record in summary if record["qualified"]]
    selected = max(
        eligible,
        key=lambda record: (record["robust_score"], record["mean_s2_s4_delta"],
                            -record["efficiency"]["latency_ms_headline"]),
        default=next(record for record in summary if record["label"] == "F000"),
    )

    selection_path = OUT / "selection_frozen.json"
    selection_rows = [
        {key: value for key, value in row.items()
         if not key.startswith("s3_") and not key.startswith("delta_s3_")}
        for row in rows
    ]
    evidence_hash = hash_payload({"rows": selection_rows, "efficiency": efficiency_rows})
    if args.phase == "selection":
        frozen = {
            "status": "frozen_before_s3_evaluation", "frozen_at": datetime.now().isoformat(timespec="seconds"),
            "selected_label": selected["label"], "qualified_labels": [r["label"] for r in eligible],
            "fallback_to_baseline": not eligible, "evidence_sha256": evidence_hash,
            "selection_rule": {
                "primary": "max min(mean_delta_S2_IoU, mean_delta_S4_IoU)",
                "minimum_mean_S2_S4_delta": 0.005, "positive_seeds_each_domain": 2,
                "minimum_boundary_f1_delta_each_domain": -0.005,
                "maximum_latency_increase_fraction": 0.15,
            },
            "s4_role": "same-source non-independent auxiliary validation; used for configuration selection",
            "s3_used_for_selection": False,
        }
        if selection_path.is_file():
            existing = read_json(selection_path)
            if (existing.get("evidence_sha256") != evidence_hash or
                    existing.get("selected_label") != selected["label"]):
                raise RuntimeError("existing frozen selection conflicts with current S2/S4 evidence")
            frozen = existing
        else:
            selection_path.write_text(json.dumps(frozen, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        frozen = read_json(selection_path)
        if (frozen["selected_label"] != selected["label"] or
                frozen.get("evidence_sha256") != evidence_hash):
            raise RuntimeError("S2/S4 evidence differs from the frozen pre-S3 selection")

    payload = {
        "phase": args.phase,
        "protocol": {
            "design": "2x2x2 full factorial", "seeds": list(SEEDS), "training_runs": 24,
            "train_s1": 704, "validation_s2": 198, "supplementary_s3": 105,
            "same_source_validation_s4": 300, "checkpoint_selection": "maximum S2 IoU",
            "fixed_threshold": 0.5, "s4_independence": False, "s3_used_for_selection": False,
        },
        "selection": frozen, "per_seed": rows, "summary": summary,
        "factorial_effects_per_seed": effects_per_seed,
        "factorial_effects_summary": effects_summary, "calibration": calibrated,
    }
    (OUT / f"factorial_{args.phase}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_csv(OUT / f"factorial_{args.phase}_per_seed.csv", rows)
    write_csv(OUT / f"factorial_{args.phase}_calibration.csv", calibrated)
    write_csv(OUT / f"factorial_{args.phase}_summary.csv", flatten_summary(summary))
    write_csv(OUT / f"factorial_{args.phase}_effects_per_seed.csv", effects_per_seed)
    write_csv(
        OUT / f"factorial_{args.phase}_effects_summary.csv",
        [{"effect": key, **value} for key, value in effects_summary.items()],
    )
    write_markdown_report(
        OUT / f"factorial_{args.phase}_report.md", args.phase, summary, effects_summary, frozen
    )
    print(json.dumps({"phase": args.phase, "selected": frozen["selected_label"],
                      "qualified": frozen["qualified_labels"]}, ensure_ascii=False), flush=True)

    def fmt(value: dict) -> str:
        return f"{value['mean']:.4f} ± {value['sd']:.4f}"

    lines = [
        "# D/M/G full factorial experiment", "",
        "> S1 is used for training and S2 for checkpoint selection. S4 is a same-source auxiliary validation set collected close in time.",
        "> The final configuration was frozen before examining S3 results for the new configurations. S3 was used for exploratory evaluation.", "",
        "## Results across three seeds at the fixed threshold of 0.5", "",
        "| Configuration | D | M | G | S2 IoU | S4 IoU | ΔS2 | ΔS4 | Robust score R | Seeds with gains on S2/S4 | Boundary F1 criterion | Latency increase | Qualified |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|:---:|",
    ]
    for record in summary:
        bf_ok = (record["delta_s2_boundary_f1_tolerance2_vs_F000"]["mean"] >= -0.005 and
                 record["delta_s4_boundary_f1_tolerance2_vs_F000"]["mean"] >= -0.005)
        lines.append(
            f"| {record['label']} | {record['D']} | {record['M']} | {record['G']} | "
            f"{fmt(record['s2_iou'])} | {fmt(record['s4_iou'])} | "
            f"{record['delta_s2_iou_vs_F000']['mean']:+.4f} | "
            f"{record['delta_s4_iou_vs_F000']['mean']:+.4f} | {record['robust_score']:+.4f} | "
            f"{record['positive_s2_iou_vs_F000']}/3, {record['positive_s4_iou_vs_F000']}/3 | "
            f"{'Pass' if bf_ok else 'Fail'} | {record['latency_increase_fraction']:+.1%} | "
            f"{'Yes' if record['qualified'] else 'No'} |"
        )
    lines += ["", "## Frozen selection", "",
              f"- Frozen configuration: **{frozen['selected_label']}**.",
              f"- Qualified configurations: {', '.join(frozen['qualified_labels']) if frozen['qualified_labels'] else 'None. The selection rule retains the F000 baseline.'}.",
              "- S4 serves as same-source auxiliary validation for model selection.", "",
              "## Factor main effects and interactions", "",
              "| Split or effect | Mean ± SD |", "|---|---:|"]
    for key, value in effects_summary.items():
        lines.append(f"| {key} | {fmt(value)} |")
    if require_s3:
        lines += ["", "## Exploratory S3 results", "",
                  "| Configuration | S3 IoU | ΔS3 vs F000 | Seeds with gains |", "|---|---:|---:|---:|"]
        for record in summary:
            lines.append(
                f"| {record['label']} | {fmt(record['s3_iou'])} | "
                f"{record['delta_s3_iou_vs_F000']['mean']:+.4f} | {record['positive_s3_iou_vs_F000']}/3 |"
            )
    lines += ["", "## Efficiency", "",
              "| Configuration | Deployment parameters | MACs(G) | Latency (ms) | FPS | Peak GPU memory (MiB) |",
              "|---|---:|---:|---:|---:|---:|"]
    for record in summary:
        eff = record["efficiency"]
        lines.append(
            f"| {record['label']} | {eff['parameters_deployed']:,} | {eff['macs_g']:.2f} | "
            f"{eff['latency_ms_headline']:.2f} | {eff['fps_from_headline_latency']:.1f} | {eff['peak_memory_mib']:.1f} |"
        )
    (OUT / f"factorial_{args.phase}_report_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"phase": args.phase, "selected": frozen["selected_label"],
                      "qualified": frozen["qualified_labels"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
