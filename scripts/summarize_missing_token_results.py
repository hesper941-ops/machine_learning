"""按缺失模态条件整理 V1 missing-token 实验的分类结果。

最终 test_predictions.csv 是把所有测试样本混在一起的，不区分各自缺了哪些模态。
本脚本把 test_predictions.csv（含 sample_id 与 true/pred）和 random_missing_manifest.csv
（含 sample_dir 与该样本缺失的模态）按 sample_id == sample_dir join，再按缺失组合分组，
统计每组的样本数与 Joint / Intent / Scene 三项精度，复现按缺失条件拆分的结果表。

精度口径（与 test.py / 原始统计表一致）：
  joint  : true_joint  == pred_joint
  intent : true_intent == pred_intent_from_joint   （取自 joint 拆分）
  scene  : true_scene  == pred_scene_from_joint     （取自 joint 拆分）
另附 head 头部精度（pred_*_from_head）便于对照。

用法：
  # 自动发现（在 missing_token_v1_train_test 根目录或其父目录下运行）：
  python summarize_missing_token_results.py

  # 或显式指定一个条件目录（含 run_*/ 与 random_missing_manifest.csv）：
  python summarize_missing_token_results.py \
      --condition-dir outputs/.../random_missing_2mods_train_test

  # 或直接给两份文件：
  python summarize_missing_token_results.py \
      --predictions .../run_*/test/test_predictions.csv \
      --manifest    .../random_missing_manifest.csv
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def load_manifest(manifest_path: Path) -> dict:
    """sample_dir -> missing_modalities 字符串（如 'audio+text'）。"""
    mapping = {}
    with manifest_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            mapping[row["sample_dir"]] = row["missing_modalities"]
    return mapping


def load_predictions(predictions_path: Path) -> list:
    with predictions_path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def normalize_combo(combo: str) -> str:
    """把缺失模态组合规范化为有序字符串，使 'text+audio' 与 'audio+text' 归并。"""
    parts = [p for p in combo.split("+") if p]
    return "+".join(sorted(parts))


def summarize(predictions: list, manifest: dict) -> tuple:
    """返回 (per_combo_rows, overall_row, unmatched_count)。"""
    # 每个缺失组合累计三类正确数与样本数。
    stats = defaultdict(lambda: {
        "n": 0,
        "joint_ok": 0, "intent_ok": 0, "scene_ok": 0,
        "intent_head_ok": 0, "scene_head_ok": 0,
    })
    overall = {
        "n": 0,
        "joint_ok": 0, "intent_ok": 0, "scene_ok": 0,
        "intent_head_ok": 0, "scene_head_ok": 0,
    }
    unmatched = 0

    for row in predictions:
        sample_id = row["sample_id"]
        if sample_id not in manifest:
            unmatched += 1
            continue
        combo = normalize_combo(manifest[sample_id])

        joint_ok = row["true_joint"] == row["pred_joint"]
        intent_ok = row["true_intent"] == row["pred_intent_from_joint"]
        scene_ok = row["true_scene"] == row["pred_scene_from_joint"]
        intent_head_ok = row["true_intent"] == row.get("pred_intent_from_head", "")
        scene_head_ok = row["true_scene"] == row.get("pred_scene_from_head", "")

        for bucket in (stats[combo], overall):
            bucket["n"] += 1
            bucket["joint_ok"] += int(joint_ok)
            bucket["intent_ok"] += int(intent_ok)
            bucket["scene_ok"] += int(scene_ok)
            bucket["intent_head_ok"] += int(intent_head_ok)
            bucket["scene_head_ok"] += int(scene_head_ok)

    def to_row(combo: str, bucket: dict) -> dict:
        n = max(bucket["n"], 1)
        return {
            "missing_combo": combo,
            "num_samples": bucket["n"],
            "joint_acc": bucket["joint_ok"] / n,
            "intent_acc": bucket["intent_ok"] / n,
            "scene_acc": bucket["scene_ok"] / n,
            "intent_acc_head": bucket["intent_head_ok"] / n,
            "scene_acc_head": bucket["scene_head_ok"] / n,
        }

    # 按 joint_acc 升序排列，最崩的组合排在最前面，便于定位问题。
    per_combo = [to_row(combo, bucket) for combo, bucket in stats.items()]
    per_combo.sort(key=lambda r: (r["joint_acc"], r["missing_combo"]))
    overall_row = to_row("ALL", overall)
    return per_combo, overall_row, unmatched


def write_csv(out_path: Path, per_combo: list, overall_row: dict) -> None:
    fieldnames = [
        "missing_combo", "num_samples",
        "joint_acc", "intent_acc", "scene_acc",
        "intent_acc_head", "scene_acc_head",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(per_combo)
        writer.writerow(overall_row)


def print_table(title: str, per_combo: list, overall_row: dict, unmatched: int) -> None:
    print(f"\n================ {title} ================")
    header = f"{'missing_combo':<22} {'N':>4} {'Joint':>9} {'Intent':>9} {'Scene':>9}"
    print(header)
    print("-" * len(header))
    for r in per_combo + [overall_row]:
        print(
            f"{r['missing_combo']:<22} {r['num_samples']:>4} "
            f"{r['joint_acc']*100:>8.2f}% {r['intent_acc']*100:>8.2f}% {r['scene_acc']*100:>8.2f}%"
        )
    if unmatched:
        print(f"[warn] {unmatched} prediction rows had no matching sample_id in the manifest (skipped).")


def find_latest_predictions(condition_dir: Path) -> Path | None:
    candidates = sorted(condition_dir.glob("run_*/test/test_predictions.csv"))
    return candidates[-1] if candidates else None


def resolve_condition_dirs(args) -> list:
    """返回 [(title, predictions_path, manifest_path), ...]。"""
    # 1) 显式给定两份文件。
    if args.predictions and args.manifest:
        pred = Path(args.predictions)
        return [(pred.parents[2].name if len(pred.parents) >= 3 else pred.stem, pred, Path(args.manifest))]

    # 2) 显式给定一个条件目录。
    if args.condition_dir:
        cdir = Path(args.condition_dir)
        pred = find_latest_predictions(cdir)
        manifest = cdir / "random_missing_manifest.csv"
        if pred is None:
            raise SystemExit(f"No run_*/test/test_predictions.csv under {cdir}")
        return [(cdir.name, pred, manifest)]

    # 3) 自动发现：在 root 下找所有含 manifest 的条件目录。
    root = Path(args.root)
    found = []
    for manifest in sorted(root.rglob("random_missing_manifest.csv")):
        cdir = manifest.parent
        pred = find_latest_predictions(cdir)
        if pred is not None:
            found.append((cdir.name, pred, manifest))
    if not found:
        raise SystemExit(
            f"No (manifest + run_*/test/test_predictions.csv) pairs found under {root}. "
            "Pass --condition-dir or --predictions/--manifest explicitly."
        )
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize V1 missing-token results by missing-modality condition")
    parser.add_argument("--root", default=".", help="root to auto-discover condition dirs (default: current dir)")
    parser.add_argument("--condition-dir", default=None, help="a single condition dir containing run_*/ and random_missing_manifest.csv")
    parser.add_argument("--predictions", default=None, help="explicit test_predictions.csv path (use with --manifest)")
    parser.add_argument("--manifest", default=None, help="explicit random_missing_manifest.csv path (use with --predictions)")
    args = parser.parse_args()

    for title, pred_path, manifest_path in resolve_condition_dirs(args):
        if not pred_path.exists():
            print(f"[skip] predictions not found: {pred_path}")
            continue
        if not manifest_path.exists():
            print(f"[skip] manifest not found: {manifest_path}")
            continue
        predictions = load_predictions(pred_path)
        manifest = load_manifest(manifest_path)
        per_combo, overall_row, unmatched = summarize(predictions, manifest)
        print_table(title, per_combo, overall_row, unmatched)
        out_path = pred_path.parent / "by_missing_combo.csv"
        write_csv(out_path, per_combo, overall_row)
        print(f"[saved] {out_path}")


if __name__ == "__main__":
    main()
