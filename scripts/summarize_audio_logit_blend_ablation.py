from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def latest_run_dirs(root: Path) -> list[Path]:
    runs = []
    for metrics_path in root.rglob("test/test_metrics.json"):
        run_dir = metrics_path.parents[1]
        runs.append(run_dir)
    return sorted(runs)


def count_rows(csv_path: Path) -> int:
    if not csv_path.exists():
        return 0
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        return sum(1 for _ in reader)


def metric_value(metrics: dict[str, Any], *keys: str) -> float | str:
    for key in keys:
        if key in metrics:
            return metrics[key]
    return ""


def as_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def per_sample(seconds: Any, samples: Any) -> float | str:
    seconds_f = as_float(seconds)
    samples_f = as_float(samples)
    if seconds_f is None or samples_f is None or samples_f <= 0:
        return ""
    return seconds_f / samples_f


def infer_meta(run_dir: Path, metrics: dict[str, Any]) -> dict[str, Any]:
    meta = load_json(run_dir / "variant_meta.json")
    if not meta:
        meta = load_json(run_dir.parent / "variant_meta.json")
    model_config = metrics.get("model_config", {}) if isinstance(metrics.get("model_config"), dict) else {}
    if "variant_name" not in meta:
        meta["variant_name"] = run_dir.parent.name
    if "audio_logit_blend" not in meta:
        meta["audio_logit_blend"] = metrics.get("audio_logit_blend", model_config.get("audio_logit_blend", ""))
    if "missing_setting" not in meta:
        meta["missing_setting"] = run_dir.parent.parent.name
    return meta


def summarize_run(run_dir: Path) -> dict[str, Any]:
    metrics = load_json(run_dir / "test" / "test_metrics.json")
    train_metrics = load_json(run_dir / "metrics.json")
    train_time = load_json(run_dir.parent / "train_time.json")
    test_time = load_json(run_dir / "test_time.json")
    meta = infer_meta(run_dir, metrics)
    test_samples = count_rows(run_dir / "test" / "test_predictions.csv")
    train_samples = train_metrics.get("train_samples", "")
    train_seconds = train_time.get("seconds", "")
    test_seconds = test_time.get("seconds", "")
    return {
        "variant_name": meta.get("variant_name", run_dir.parent.name),
        "audio_logit_blend": meta.get("audio_logit_blend", ""),
        "missing_setting": meta.get("missing_setting", run_dir.parent.parent.name),
        "joint_accuracy": metric_value(metrics, "joint_accuracy", "joint_acc"),
        "intent_accuracy": metric_value(metrics, "intent_accuracy", "intent_acc"),
        "scene_accuracy": metric_value(metrics, "scene_accuracy", "scene_acc"),
        "train_samples": train_samples,
        "test_samples": test_samples,
        "training_time_seconds": train_seconds,
        "testing_time_seconds": test_seconds,
        "average_training_time_per_sample": per_sample(train_seconds, train_samples),
        "average_testing_time_per_sample": per_sample(test_seconds, test_samples),
        "run_dir": str(run_dir),
        "test_metrics_path": str(run_dir / "test" / "test_metrics.json"),
        "grouped_summary_path": str(run_dir / "test" / "by_missing_combo.csv") if (run_dir / "test" / "by_missing_combo.csv").exists() else "",
    }


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def collect_combo_rows(overall_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    combo_rows: list[dict[str, Any]] = []
    for row in overall_rows:
        grouped_path = Path(row["grouped_summary_path"]) if row.get("grouped_summary_path") else None
        if not grouped_path or not grouped_path.exists():
            continue
        with grouped_path.open("r", encoding="utf-8", newline="") as f:
            for combo in csv.DictReader(f):
                combo_rows.append(
                    {
                        "variant_name": row["variant_name"],
                        "audio_logit_blend": row["audio_logit_blend"],
                        "missing_setting": row["missing_setting"],
                        "missing_combo": combo.get("missing_combo", ""),
                        "num_samples": combo.get("num_samples", ""),
                        "joint_accuracy": combo.get("joint_acc", ""),
                        "intent_accuracy": combo.get("intent_acc", ""),
                        "scene_accuracy": combo.get("scene_acc", ""),
                        "run_dir": row["run_dir"],
                    }
                )
    return combo_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize audio_logit_blend ablation outputs")
    parser.add_argument("--root", required=True, help="ablation output root")
    parser.add_argument("--output", default=None, help="overall summary CSV path")
    parser.add_argument("--combo-output", default=None, help="grouped missing-combination summary CSV path")
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    output = Path(args.output).expanduser().resolve() if args.output else root / "audio_logit_blend_ablation_summary.csv"
    combo_output = Path(args.combo_output).expanduser().resolve() if args.combo_output else root / "audio_logit_blend_ablation_combo_summary.csv"

    rows = [summarize_run(run_dir) for run_dir in latest_run_dirs(root)]
    rows.sort(key=lambda r: (str(r["missing_setting"]), str(r["audio_logit_blend"]), str(r["variant_name"])))
    fields = [
        "variant_name",
        "audio_logit_blend",
        "missing_setting",
        "joint_accuracy",
        "intent_accuracy",
        "scene_accuracy",
        "average_training_time_per_sample",
        "average_testing_time_per_sample",
        "training_time_seconds",
        "testing_time_seconds",
        "train_samples",
        "test_samples",
        "test_metrics_path",
        "grouped_summary_path",
        "run_dir",
    ]
    write_csv(output, rows, fields)

    combo_rows = collect_combo_rows(rows)
    combo_fields = [
        "variant_name",
        "audio_logit_blend",
        "missing_setting",
        "missing_combo",
        "num_samples",
        "joint_accuracy",
        "intent_accuracy",
        "scene_accuracy",
        "run_dir",
    ]
    write_csv(combo_output, combo_rows, combo_fields)
    print(f"[saved] {output}")
    print(f"[saved] {combo_output}")


if __name__ == "__main__":
    main()
