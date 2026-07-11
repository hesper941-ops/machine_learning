from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any


def load_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def to_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def numeric_blend_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [row for row in rows if to_float(row.get("audio_logit_blend")) is not None]


def save_blend_accuracy_plot(rows: list[dict[str, str]], out_dir: Path, plt) -> None:
    targets = ["random_missing_1mod_train_test", "random_missing_2mods_train_test"]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for setting in targets:
        subset = [r for r in numeric_blend_rows(rows) if r.get("missing_setting") == setting]
        subset.sort(key=lambda r: to_float(r.get("audio_logit_blend")) or 0.0)
        if not subset:
            continue
        xs = [to_float(r["audio_logit_blend"]) for r in subset]
        ys = [to_float(r.get("joint_accuracy")) for r in subset]
        xs2 = [x for x, y in zip(xs, ys) if x is not None and y is not None]
        ys2 = [y for y in ys if y is not None]
        ax.plot(xs2, ys2, marker="o", linewidth=2, label=setting.replace("_train_test", ""))
    ax.set_xlabel("audio_logit_blend")
    ax.set_ylabel("Joint accuracy")
    ax.set_title("audio_logit_blend vs missing-modality joint accuracy")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "audio_logit_blend_vs_missing_joint_accuracy.png", dpi=180)
    plt.close(fig)


def save_text_missing_combo_plot(combo_rows: list[dict[str, str]], out_dir: Path, plt) -> None:
    rows = [
        r for r in numeric_blend_rows(combo_rows)
        if "text" in r.get("missing_combo", "").split("+") and r.get("missing_combo") != "ALL"
    ]
    if not rows:
        return
    combos = sorted({r["missing_combo"] for r in rows})
    blends = sorted({to_float(r["audio_logit_blend"]) for r in rows if to_float(r["audio_logit_blend"]) is not None})
    width = 0.8 / max(len(blends), 1)
    fig, ax = plt.subplots(figsize=(max(8.0, len(combos) * 1.2), 4.8))
    x = list(range(len(combos)))
    for idx, blend in enumerate(blends):
        ys = []
        for combo in combos:
            matches = [
                to_float(r.get("joint_accuracy"))
                for r in rows
                if r.get("missing_combo") == combo and to_float(r.get("audio_logit_blend")) == blend
            ]
            ys.append(next((v for v in matches if v is not None), 0.0))
        offsets = [pos + (idx - (len(blends) - 1) / 2) * width for pos in x]
        ax.bar(offsets, ys, width=width, label=f"{blend:.2f}")
    ax.set_xticks(x)
    ax.set_xticklabels(combos, rotation=25, ha="right")
    ax.set_xlabel("Text-missing related combination")
    ax.set_ylabel("Joint accuracy")
    ax.set_title("Text-missing combination accuracy by audio_logit_blend")
    ax.legend(title="blend", ncols=min(len(blends), 5))
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "text_missing_combinations_grouped_bar.png", dpi=180)
    plt.close(fig)


def save_time_plot(rows: list[dict[str, str]], out_dir: Path, plt) -> None:
    selected = [r for r in rows if r.get("missing_setting") in {"clean", "random_missing_1mod_train_test", "random_missing_2mods_train_test"}]
    if not selected:
        return
    labels = [
        f"{r.get('missing_setting','')}\n{r.get('variant_name','')}"
        for r in selected
    ]
    train = [to_float(r.get("average_training_time_per_sample")) or 0.0 for r in selected]
    test = [to_float(r.get("average_testing_time_per_sample")) or 0.0 for r in selected]
    x = list(range(len(selected)))
    fig, ax = plt.subplots(figsize=(max(9.0, len(selected) * 0.45), 5.0))
    ax.bar([i - 0.18 for i in x], train, width=0.36, label="train")
    ax.bar([i + 0.18 for i in x], test, width=0.36, label="test")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=75, ha="right", fontsize=8)
    ax.set_ylabel("Average seconds per sample")
    ax.set_title("Average training/testing time per sample")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "average_time_per_sample_comparison.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot audio_logit_blend ablation summaries")
    parser.add_argument("--summary", required=True, help="audio_logit_blend_ablation_summary.csv")
    parser.add_argument("--combo-summary", default=None, help="audio_logit_blend_ablation_combo_summary.csv")
    parser.add_argument("--output-dir", required=True, help="directory for generated figures")
    args = parser.parse_args()

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("matplotlib is required to generate plots") from exc

    summary_path = Path(args.summary).expanduser().resolve()
    combo_path = Path(args.combo_summary).expanduser().resolve() if args.combo_summary else summary_path.with_name("audio_logit_blend_ablation_combo_summary.csv")
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(summary_path)
    combo_rows = load_rows(combo_path)
    save_blend_accuracy_plot(rows, out_dir, plt)
    save_text_missing_combo_plot(combo_rows, out_dir, plt)
    save_time_plot(rows, out_dir, plt)
    print(f"[saved] plots under {out_dir}")


if __name__ == "__main__":
    main()
