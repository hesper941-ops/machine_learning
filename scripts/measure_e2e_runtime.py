from __future__ import annotations

"""端到端 wall-clock 测量：raw 数据 → 特征提取 → 分类标签输出（不改动任何模型代码）。

与 measure_runtime.py 的区别：
  - measure_runtime.py 测的是"特征已就绪后"的纯训练/推理循环（毫秒级）。
  - 本脚本测的是"从 raw 视频/音频/IMU 一路到分类标签"的完整 wall-clock，且
    **测试特征必须从头提取、不命中任何缓存**。

如何强制从头提取（4 层缓存全部绕过，均通过路径/环境变量，不碰代码）：
  ① per-sample 特征缓存  cache_dir/<sample_id>/*.npy     → --cache-dir 指向新空目录
  ② video-level 特征      features_dir/{gesture,imu,...}  → --features-dir 指向新空目录
  ③ scene writable cache  cache_dir/real_scene_vit/*.npy  → 同 ①（新空目录）
  ④ scene legacy cache    share 上预提取 ViT 特征         → 环境变量
       SMART_AR_LEGACY_SCENE_CACHE_DIR 指向新空目录（关键！否则 scene 直接命中
       只读 legacy 缓存，不会从 fisheye .avi 跨 ViT 重新提取）
  脚本启动时会校验这三个目录确为空，非空则报错退出（避免计时被缓存命中污染）。

口径：
  - 提取段（共享、单次冷跑）：从 E2EMultimodalDataset(test) 构造 + dataset_to_arrays
    遍历，触发 gesture/imu/audio/text 从 raw 提取 + scene 经 ViT 从 fisheye 提取。
    这是一次性 video-level 提取，单样本时间 = 总耗时 / 测试样本数（分摊）。
    提取会把特征写进缓存，故无法 warmup 重跑——天然只能测一次（正符合"从头提取"）。
  - 预处理段（每模型）：apply_scalers + label_encoder.transform（毫秒级，测一次）。
  - 推理段（每模型）：warmup 丢弃后计时 N 次 evaluate/evaluate_missing（forward+argmax）。
  - 端到端单样本 = 提取分摊 + 预处理分摊 + 推理。

运行（务必在服务器上，需 fisheye 视频 + ViTModel + whisper + librosa + moviepy + GPU）：
  见 scripts/run_e2e_runtime.sh
"""

import argparse
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn as nn

from e2e_config import INTENT_NAMES, SCENE_ID_TO_NAME, build_config
from e2e_dataset import E2EMultimodalDataset, dataset_to_arrays, describe_samples
from e2e_utils import ensure_dir, load_pickle, save_json, set_seed, make_jsonable

from e2e_models import build_model
from train import apply_scalers, evaluate, make_loader
from test import apply_checkpoint_model_config

from e2e_missing_common import compute_presence, make_loader_missing
from e2e_models_missing import build_model_missing
from train_missing import evaluate_missing
from test_missing import apply_checkpoint_model_config_missing


V2FULL_AUDIO_INTENT_AUX_WEIGHT = 0.25


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure end-to-end raw->label wall-clock with test features extracted from scratch (no cache)"
    )
    parser.add_argument("--models", nargs="+", default=["baseline", "v2full"], choices=["baseline", "v2full"])
    parser.add_argument("--baseline-checkpoint", default=None, help="path to baseline best_model.pt (its run_dir holds scalers/label_encoder)")
    parser.add_argument("--v2full-checkpoint", default=None, help="path to V2-full best_model.pt")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--cache-dir", required=True, help="MUST be a fresh empty dir (forces sample+scene cache miss)")
    parser.add_argument("--features-dir", required=True, help="MUST be a fresh empty dir (forces video-level extraction)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--infer-iters", type=int, default=50, help="timed inference passes over full test set")
    parser.add_argument("--warmup", type=int, default=3, help="discarded inference warmup passes")
    parser.add_argument("--device", default=None, choices=[None, "cuda", "cpu"])
    parser.add_argument("--output", default=None)
    parser.add_argument("--allow-nonempty-cache", action="store_true",
                        help="skip the empty-dir guard (DANGEROUS: extraction may hit cache and under-report time)")
    return parser.parse_args()


def resolve_device(forced: str | None) -> torch.device:
    if forced is not None:
        return torch.device(forced)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cuda_sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def dir_has_feature_files(path: Path) -> bool:
    """目录存在且含 .npy/source.json（即可能命中缓存）则视为非空。"""
    if not path.exists():
        return False
    for pattern in ("*.npy", "**/*.npy", "**/source.json"):
        if next(path.glob(pattern), None) is not None:
            return True
    return False


def guard_fresh_dirs(cache_dir: Path, features_dir: Path, allow_nonempty: bool) -> None:
    legacy_env = "SMART_AR_LEGACY_SCENE_CACHE_DIR"
    import os
    legacy_dir = os.getenv(legacy_env)
    print(f"[guard] cache_dir       = {cache_dir}")
    print(f"[guard] features_dir    = {features_dir}")
    print(f"[guard] {legacy_env} = {legacy_dir}")
    if allow_nonempty:
        print("[guard] --allow-nonempty-cache set: SKIPPING empty checks (timing may be polluted by cache hits)")
        return
    problems = []
    if dir_has_feature_files(cache_dir):
        problems.append(f"cache_dir is not empty (would hit per-sample/scene cache): {cache_dir}")
    if dir_has_feature_files(features_dir):
        problems.append(f"features_dir is not empty (would skip video-level extraction): {features_dir}")
    if legacy_dir is None:
        problems.append(f"{legacy_env} is unset: scene would hit the read-only legacy ViT cache instead of "
                        f"extracting from fisheye video. Set it to a fresh empty dir.")
    elif dir_has_feature_files(Path(legacy_dir)):
        problems.append(f"{legacy_env} points to a non-empty dir (scene would hit legacy cache): {legacy_dir}")
    if problems:
        raise SystemExit("[guard] refusing to run — from-scratch extraction not guaranteed:\n  - " + "\n  - ".join(problems))
    print("[guard] OK: all caches are fresh/empty — extraction will run from raw data.")


def time_extraction(config, device: torch.device) -> dict:
    """冷跑一次：从 raw 提取 test split 全部特征。返回 raw 特征数组与提取耗时。"""
    set_seed(config.seed)
    print("\n[extract] building test dataset from RAW (cold cache) ...")
    cuda_sync(device)
    start = perf_counter()
    test_dataset = E2EMultimodalDataset(config, "test")
    features_raw, intent_labels, scene_labels, joint_raw = dataset_to_arrays(test_dataset)
    cuda_sync(device)
    extract_total = perf_counter() - start

    n_samples = int(len(joint_raw))
    n_videos = len({s.video_name for s in test_dataset.samples})
    print(f"[extract] done: {n_samples} samples from {n_videos} videos in {extract_total:.2f} s "
          f"({extract_total / max(n_samples, 1) * 1e3:.2f} ms/sample amortized)")
    print(f"[extract] split -> {describe_samples(test_dataset.samples)}")
    return {
        "features_raw": features_raw,
        "intent_labels": intent_labels,
        "scene_labels": scene_labels,
        "joint_raw": joint_raw,
        "extract_total_s": extract_total,
        "n_samples": n_samples,
        "n_videos": n_videos,
    }


def build_criteria() -> dict:
    return {"joint": nn.CrossEntropyLoss(), "intent": nn.CrossEntropyLoss(), "scene": nn.CrossEntropyLoss()}


def time_loop(step_fn, iters: int, warmup: int, device: torch.device) -> dict:
    for _ in range(max(warmup, 0)):
        step_fn()
    cuda_sync(device)
    per_iter = []
    for _ in range(iters):
        cuda_sync(device)
        t = perf_counter()
        step_fn()
        cuda_sync(device)
        per_iter.append(perf_counter() - t)
    arr = np.asarray(per_iter, dtype=np.float64)
    return {
        "total_s": float(arr.sum()),
        "mean_pass_s": float(arr.mean()),
        "min_pass_s": float(arr.min()),
        "max_pass_s": float(arr.max()),
        "std_pass_s": float(arr.std()),
        "iters": int(iters),
    }


def infer_baseline(config, ckpt_path: Path, ext: dict, args, device: torch.device) -> dict:
    run_dir = ckpt_path.parent
    scalers = load_pickle(run_dir / "scalers.pkl")
    label_encoder = load_pickle(run_dir / "label_encoder.pkl")
    try:
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(ckpt_path, map_location=device)
    cfg = apply_checkpoint_model_config(config, checkpoint)

    intent_names = [INTENT_NAMES[i] for i in sorted(INTENT_NAMES)]
    scene_names = [SCENE_ID_TO_NAME[i] for i in sorted(SCENE_ID_TO_NAME)]

    cuda_sync(device)
    t = perf_counter()
    features = apply_scalers(ext["features_raw"], scalers)
    y_test = label_encoder.transform(ext["joint_raw"])
    preprocess_s = perf_counter() - t

    model = build_model(cfg, len(label_encoder.classes_), num_intent_classes=len(intent_names),
                        num_scene_classes=len(scene_names), joint_class_names=label_encoder.classes_.tolist()).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    loader = make_loader(features, y_test, ext["intent_labels"], ext["scene_labels"], args.batch_size, False)
    criteria = build_criteria()

    def step():
        evaluate(model, loader, criteria, device, cfg)

    # 出一次真实标签数量，确认推理产出标签。
    out = evaluate(model, loader, criteria, device, cfg)
    n_pred = int(len(out["joint_pred"]))
    timing = time_loop(step, args.infer_iters, args.warmup, device)
    return {"preprocess_s": preprocess_s, "timing": timing, "n_pred": n_pred}


def infer_v2full(config, ckpt_path: Path, ext: dict, args, device: torch.device) -> dict:
    run_dir = ckpt_path.parent
    scalers = load_pickle(run_dir / "scalers.pkl")
    label_encoder = load_pickle(run_dir / "label_encoder.pkl")
    try:
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(ckpt_path, map_location=device)
    cfg, audio_in_anchor, mask_missing_anchor, audio_refine, audio_logit_blend, use_missing_token = apply_checkpoint_model_config_missing(config, checkpoint)

    intent_names = [INTENT_NAMES[i] for i in sorted(INTENT_NAMES)]
    scene_names = [SCENE_ID_TO_NAME[i] for i in sorted(SCENE_ID_TO_NAME)]

    cuda_sync(device)
    t = perf_counter()
    presence = compute_presence(ext["features_raw"])
    features = apply_scalers(ext["features_raw"], scalers)
    y_test = label_encoder.transform(ext["joint_raw"])
    preprocess_s = perf_counter() - t

    model = build_model_missing(cfg, len(label_encoder.classes_), num_intent_classes=len(intent_names),
                                num_scene_classes=len(scene_names), joint_class_names=label_encoder.classes_.tolist(),
                                audio_in_anchor=audio_in_anchor, mask_missing_anchor=mask_missing_anchor,
                                audio_refine=audio_refine, audio_logit_blend=audio_logit_blend,
                                use_missing_token=use_missing_token).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    loader = make_loader_missing(features, y_test, ext["intent_labels"], ext["scene_labels"], presence, args.batch_size, False)
    criteria = build_criteria()

    def step():
        evaluate_missing(model, loader, criteria, device, cfg, V2FULL_AUDIO_INTENT_AUX_WEIGHT)

    out = evaluate_missing(model, loader, criteria, device, cfg, V2FULL_AUDIO_INTENT_AUX_WEIGHT)
    n_pred = int(len(out["joint_pred"]))
    timing = time_loop(step, args.infer_iters, args.warmup, device)
    return {"preprocess_s": preprocess_s, "timing": timing, "n_pred": n_pred}


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else (platform.processor() or "cpu")
    cache_dir = Path(args.cache_dir).expanduser().resolve()
    features_dir = Path(args.features_dir).expanduser().resolve()
    ensure_dir(cache_dir)
    ensure_dir(features_dir)

    print(f"[env] device={device} ({gpu_name}) torch={torch.__version__}")
    guard_fresh_dirs(cache_dir, features_dir, args.allow_nonempty_cache)

    config = build_config(
        model="baseline",
        data_root=args.data_root,
        cache_dir=str(cache_dir),
        features_dir=str(features_dir),
        batch_size=args.batch_size,
        seed=args.seed,
    )

    ckpts = {"baseline": args.baseline_checkpoint, "v2full": args.v2full_checkpoint}
    for name in args.models:
        if not ckpts[name]:
            raise SystemExit(f"--{name}-checkpoint is required to run model '{name}' end-to-end")

    # 提取段：冷跑一次，两模型共享。
    ext = time_extraction(config, device)
    extract_per_sample_ms = ext["extract_total_s"] / max(ext["n_samples"], 1) * 1e3

    results = []
    for name in args.models:
        print(f"\n================ inference: {name} ================")
        ckpt_path = Path(ckpts[name]).expanduser().resolve()
        if not ckpt_path.exists():
            raise SystemExit(f"checkpoint not found: {ckpt_path}")
        runner = infer_baseline if name == "baseline" else infer_v2full
        r = runner(config, ckpt_path, ext, args, device)
        preprocess_per_sample_ms = r["preprocess_s"] / max(ext["n_samples"], 1) * 1e3
        infer_per_sample_ms = r["timing"]["total_s"] / (r["timing"]["iters"] * max(ext["n_samples"], 1)) * 1e3
        end_to_end_ms = extract_per_sample_ms + preprocess_per_sample_ms + infer_per_sample_ms
        print(f"[result] {name}: end-to-end {end_to_end_ms:.2f} ms/sample "
              f"= extract {extract_per_sample_ms:.2f} + preprocess {preprocess_per_sample_ms:.3f} + infer {infer_per_sample_ms:.4f}")
        results.append({
            "model": name,
            "checkpoint": str(ckpt_path),
            "n_pred_labels": r["n_pred"],
            "preprocess_per_sample_ms": preprocess_per_sample_ms,
            "infer_per_sample_ms": infer_per_sample_ms,
            "end_to_end_per_sample_ms": end_to_end_ms,
            "infer_timing_raw": r["timing"],
        })

    print("\n==================== end-to-end summary ====================")
    print(f"extraction (shared, cold): {ext['extract_total_s']:.2f} s for {ext['n_samples']} samples "
          f"= {extract_per_sample_ms:.2f} ms/sample (from {ext['n_videos']} videos)")
    header = f"{'model':<10} {'end2end_ms':>12} {'extract_ms':>11} {'preprocess_ms':>14} {'infer_ms':>10}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r['model']:<10} {r['end_to_end_per_sample_ms']:>12.2f} {extract_per_sample_ms:>11.2f} "
              f"{r['preprocess_per_sample_ms']:>14.3f} {r['infer_per_sample_ms']:>10.4f}")

    if args.output:
        payload = {
            "device": str(device),
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "infer_iters": args.infer_iters,
            "warmup": args.warmup,
            "from_scratch_extraction": not args.allow_nonempty_cache,
            "extraction": {
                "total_s": ext["extract_total_s"],
                "n_samples": ext["n_samples"],
                "n_videos": ext["n_videos"],
                "per_sample_ms": extract_per_sample_ms,
            },
            "results": results,
        }
        out_path = Path(args.output).expanduser().resolve()
        ensure_dir(out_path.parent)
        save_json(make_jsonable(payload), out_path)
        print(f"\n[saved] {out_path}")


if __name__ == "__main__":
    main()
