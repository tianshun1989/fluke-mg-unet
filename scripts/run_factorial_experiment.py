"""Run the preregistered 2x2x2 D/M/G experiment sequentially and restartably."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
TRAIN = ROOT / "src" / "train_rebuild.py"
EVALUATE = ROOT / "src" / "evaluate_checkpoint.py"
BENCHMARK = ROOT / "src" / "benchmark_factorial_efficiency.py"
SUMMARIZE = ROOT / "src" / "summarize_factorial_experiment.py"
MANIFEST = Path(r"F:\论文外部数据集\ThermalRobust_新增1000标注队列\annotation_queue_final_1007.csv")
# Reassign with the canonical Unicode path because this dataset lives outside the repository.
MANIFEST = Path(r"F:\论文外部数据集\ThermalRobust_新增1000标注队列\annotation_queue_final_1007.csv")
S4_MANIFEST = ROOT / "configs" / "s4_only_queue_300.csv"
# ASCII source spelling avoids locale-dependent corruption of this external Unicode path.
MANIFEST = Path("F:\\u8bba\u6587\u5916\u90e8\u6570\u636e\u96c6\\ThermalRobust_\u65b0\u589e1000\u6807\u6ce8\u961f\u5217\\annotation_queue_final_1007.csv")
CACHE = ROOT / "cache" / "temperature_npy"
# Canonical path used by the runner (forward slashes are accepted by pathlib on Windows).
MANIFEST = Path("F:/\u8bba\u6587\u5916\u90e8\u6570\u636e\u96c6/ThermalRobust_\u65b0\u589e1000\u6807\u6ce8\u961f\u5217/annotation_queue_final_1007.csv")
RUN_ROOT = ROOT / "runs" / "factorial_dmg"
LOG_ROOT = RUN_ROOT / "_logs"
REPORT_ROOT = ROOT / "reports" / "factorial_dmg"
QUEUE_RECORD = ROOT / "configs" / "factorial_dmg_queue.txt"
PREREGISTRATION = ROOT / "configs" / "factorial_dmg_preregistration.json"
SEEDS = (42, 43, 44)


@dataclass(frozen=True)
class RunSpec:
    label: str
    seed: int
    deep_supervision: bool
    mixstyle: bool
    saliency_decoder: bool

    @property
    def output(self) -> Path:
        return RUN_ROOT / f"{self.label}_seed{self.seed}"


def specs() -> list[RunSpec]:
    return [
        RunSpec(f"F{d}{m}{g}", seed, bool(d), bool(m), bool(g))
        for d in (0, 1) for m in (0, 1) for g in (0, 1) for seed in SEEDS
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-benchmark", action="store_true")
    parser.add_argument("--stop-after-selection", action="store_true",
                        help="Freeze the S2/S4 winner but do not evaluate S3 yet.")
    return parser.parse_args()


def run_logged(command: list[str], tag: str) -> None:
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    attempt = 1
    while (LOG_ROOT / f"{tag}.attempt{attempt}.stdout.log").exists():
        attempt += 1
    stdout_path = LOG_ROOT / f"{tag}.attempt{attempt}.stdout.log"
    stderr_path = LOG_ROOT / f"{tag}.attempt{attempt}.stderr.log"
    print(f"[{datetime.now().isoformat(timespec='seconds')}] start {tag} attempt={attempt}", flush=True)
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
        result = subprocess.run(command, cwd=PROJECT, stdout=stdout, stderr=stderr)
    if result.returncode:
        raise RuntimeError(f"{tag} failed ({result.returncode}); see {stdout_path} and {stderr_path}")
    print(f"[{datetime.now().isoformat(timespec='seconds')}] done  {tag}", flush=True)


def flags(spec: RunSpec) -> list[str]:
    result = []
    if spec.deep_supervision:
        result.append("--deep-supervision")
    if spec.mixstyle:
        result += ["--mixstyle", "--mixstyle-probability", "0.5", "--mixstyle-alpha", "0.1"]
    if spec.saliency_decoder:
        result.append("--saliency-decoder")
    return result


def expected_factors(spec: RunSpec) -> dict:
    return {
        "deep_supervision": spec.deep_supervision, "mixstyle": spec.mixstyle,
        "saliency_decoder": spec.saliency_decoder,
    }


def validate_completed_training(spec: RunSpec) -> bool:
    required = [spec.output / name for name in ("best.pt", "results.json", "protocol.json", "split.json")]
    if not all(path.is_file() for path in required):
        return False
    protocol = json.loads((spec.output / "protocol.json").read_text(encoding="utf-8"))
    integrity = protocol.get("data_integrity", {})
    mixstyle = protocol.get("mixstyle", {})
    saliency = protocol.get("saliency_decoder", {})
    checks = {
        "label": protocol.get("experiment_label") == spec.label,
        "seed": protocol.get("seed") == spec.seed,
        "factors": protocol.get("factors") == expected_factors(spec),
        "variant": protocol.get("variant") == "unet_small",
        "split": (protocol.get("train_images"), protocol.get("validation_images")) == (704, 198),
        "scheduler": protocol.get("lr_schedule") == "cosine",
        "augmentation": protocol.get("augmentation") == "basic",
        "loss": protocol.get("segmentation_loss") == "0.5*BCEWithLogits + 0.5*SoftDice",
        "aux": protocol.get("aux_weight") == (0.2 if spec.deep_supervision else 0.0),
        "optimizer": protocol.get("optimizer") == "AdamW",
        "learning_rate": protocol.get("learning_rate") == 3e-4,
        "weight_decay": protocol.get("weight_decay") == 1e-4,
        "threshold": protocol.get("threshold") == 0.5,
        "input": (protocol.get("input_size"), protocol.get("input_representation")) == (256, "robust3"),
        "batch_size": protocol.get("batch_size") == 2,
        "amp": protocol.get("amp") is True and protocol.get("amp_initial_scale") == 4096.0,
        "mixstyle_parameters": (
            (not spec.mixstyle) or
            (mixstyle.get("probability") == 0.5 and mixstyle.get("alpha") == 0.1 and
             mixstyle.get("pairing") == "nonzero_cyclic_shift")
        ),
        "saliency_specification": (
            (not spec.saliency_decoder) or
            (saliency.get("aligned_channels") == 32 and saliency.get("spatial_gate_kernel") == 7 and
             saliency.get("residual_zero_initialized") is True)
        ),
        "manifest_hash": integrity.get("queue_manifest_sha256") == hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        "split_hash": integrity.get("split_sha256") == hashlib.sha256((spec.output / "split.json").read_bytes()).hexdigest(),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"existing run {spec.output} conflicts with preregistration: {failed}")
    return True


def ensure_training(spec: RunSpec, dry_run: bool) -> None:
    if validate_completed_training(spec):
        print(f"[skip training] {spec.label} seed={spec.seed}", flush=True)
        return
    command = [
        sys.executable, str(TRAIN), "--variant", "unet_small", "--experiment-label", spec.label,
        "--loss", "bce_dice", "--queue-manifest", str(MANIFEST), "--no-include-current-data",
        "--no-evaluate-test", "--output", str(spec.output), "--epochs", "50", "--patience", "10",
        "--batch-size", "2", "--size", "256", "--representation", "robust3", "--augment", "basic",
        "--lr", "3e-4", "--weight-decay", "1e-4", "--scheduler", "cosine", "--seed", str(spec.seed),
        "--aux-weight", "0.2", "--amp", "--preload", "--temperature-cache-dir", str(CACHE),
        *flags(spec),
    ]
    if dry_run:
        print("[would train]", spec.label, spec.seed, " ".join(command), flush=True)
    else:
        run_logged(command, f"train_{spec.label}_seed{spec.seed}")


def ensure_evaluation(spec: RunSpec, manifest: Path, split: str, output_name: str,
                      use_manifest_split: bool, expected_images: int, dry_run: bool) -> None:
    output = spec.output / output_name
    if output.is_file():
        record = json.loads(output.read_text(encoding="utf-8"))
        valid = all((
            "at_0.5" in record, "threshold_sweep" in record,
            record.get("images") == expected_images,
            record.get("protocol_seed") == spec.seed,
            record.get("split") == split,
            record.get("manifest_sha256") == hashlib.sha256(manifest.read_bytes()).hexdigest(),
        ))
        if not valid:
            raise RuntimeError(f"incomplete existing evaluation {output}")
        print(f"[skip evaluation] {spec.label} seed={spec.seed}: {output_name}", flush=True)
        return
    command = [
        sys.executable, str(EVALUATE), "--run-dir", str(spec.output), "--queue-manifest", str(manifest),
        "--no-include-current-data", "--split", split, "--batch-size", "2",
        "--temperature-cache-dir", str(CACHE), "--threshold-sweep", "--output", str(output),
    ]
    if use_manifest_split:
        command.append("--use-manifest-split")
    if dry_run:
        print(f"[would evaluate] {spec.label} seed={spec.seed} {output_name}", flush=True)
    else:
        run_logged(command, f"eval_{output.stem}_{spec.label}_seed{spec.seed}")


def write_queue_record(all_specs: list[RunSpec]) -> None:
    lines = [
        "# label | seed | D | M | G | output",
        *[f"{s.label} | {s.seed} | {int(s.deep_supervision)} | {int(s.mixstyle)} | "
          f"{int(s.saliency_decoder)} | {s.output.relative_to(PROJECT).as_posix()}" for s in all_specs],
    ]
    QUEUE_RECORD.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")


def main() -> None:
    args = parse_args()
    for required in (MANIFEST, S4_MANIFEST, PREREGISTRATION, TRAIN, EVALUATE, BENCHMARK, SUMMARIZE):
        if not required.exists():
            raise FileNotFoundError(required)
    all_specs = specs()
    if not args.dry_run:
        RUN_ROOT.mkdir(parents=True, exist_ok=True)
        REPORT_ROOT.mkdir(parents=True, exist_ok=True)
        write_queue_record(all_specs)

    # Phase 1: all model selection evidence, without touching the S3 labels/results.
    for spec in all_specs:
        ensure_training(spec, args.dry_run)
        ensure_evaluation(spec, MANIFEST, "validation", "eval_validation_thresholds.json", False, 198, args.dry_run)
        ensure_evaluation(spec, S4_MANIFEST, "test", "eval_test_s4.json", True, 300, args.dry_run)
    if args.dry_run:
        return

    efficiency = REPORT_ROOT / "efficiency" / "efficiency.json"
    if not efficiency.is_file():
        if args.skip_benchmark:
            raise RuntimeError("selection requires the efficiency benchmark; remove --skip-benchmark or provide it")
        run_logged([
            sys.executable, str(BENCHMARK), "--output", str(REPORT_ROOT / "efficiency"),
            "--repeat-runs", "5", "--warmup", "30", "--repeats", "100",
        ], "benchmark_factorial")
    else:
        print(f"[skip benchmark] {efficiency}", flush=True)

    frozen = REPORT_ROOT / "selection_frozen.json"
    # The summarizer creates the freeze once, then verifies its evidence hash on every resume.
    run_logged([sys.executable, str(SUMMARIZE), "--phase", "selection"], "summarize_factorial_selection")
    if args.stop_after_selection:
        return

    # Phase 2: S3 is evaluated only after the S2/S4 winner is immutable on disk.
    for spec in all_specs:
        ensure_evaluation(spec, MANIFEST, "test", "eval_test_s3.json", False, 105, False)
    run_logged([sys.executable, str(SUMMARIZE), "--phase", "final"], "summarize_factorial_final")
    state = {
        "status": "complete", "completed_at": datetime.now().isoformat(timespec="seconds"),
        "training_runs": 24, "configurations": 8, "seeds": list(SEEDS),
        "selection": str(frozen), "report": str(REPORT_ROOT / "factorial_final_report_zh.md"),
    }
    (RUN_ROOT / "COMPLETE.json").write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(state, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
