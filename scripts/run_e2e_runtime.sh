#!/usr/bin/env bash
set -euo pipefail

# 端到端 wall-clock：raw 数据 → 特征提取（测试特征从头提取，绝不命中缓存）→ 分类标签。
# 不改动任何模型代码；通过指向全新空目录 + 环境变量强制 4 层缓存全部 miss。
#
# 必填：BASELINE_CKPT / V2FULL_CKPT 指向已训好的 best_model.pt
#       （其所在 run_dir 必须同时含 scalers.pkl 与 label_encoder.pkl）。
#
# 关键：每次运行都用带时间戳的全新空目录做 cache_dir / features_dir，
#       并把 SMART_AR_LEGACY_SCENE_CACHE_DIR 指向空目录——否则 scene 会命中
#       share 上的只读 legacy ViT 缓存，scene 就不是真从 fisheye 视频提取。
#
# 运行需求（服务器）：fisheye .avi 视频、ViTModel、whisper、librosa、moviepy、GPU。

: "${TEACHER_DATA_ROOT:=/share/home/tm1078571822880000/a944494510/课程项目/dataset/AR_Data_Process3.0}"
: "${GROUP7_ROOT:=$(pwd)}"
: "${GROUP7_CODE:=$GROUP7_ROOT/code}"

# ====== 必填：改成你的实际 checkpoint 路径 ======
: "${BASELINE_CKPT:?set BASELINE_CKPT to baseline best_model.pt path}"
: "${V2FULL_CKPT:?set V2FULL_CKPT to V2-full best_model.pt path}"

: "${OUT_DIR:=$GROUP7_ROOT/outputs/runtime_e2e}"
: "${BATCH_SIZE:=8}"
: "${SEED:=42}"
: "${INFER_ITERS:=50}"
: "${WARMUP:=3}"
# 用进程号做唯一后缀，保证每次都是全新空目录（不依赖 date，避免与 CLAUDE.md 本地约束无关的复杂度）。
: "${RUN_TAG:=$$}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

FRESH_ROOT="$OUT_DIR/fresh_$RUN_TAG"
FRESH_CACHE="$FRESH_ROOT/cache"
FRESH_FEATURES="$FRESH_ROOT/features"
FRESH_LEGACY_SCENE="$FRESH_ROOT/legacy_scene_empty"
mkdir -p "$OUT_DIR" "$FRESH_CACHE" "$FRESH_FEATURES" "$FRESH_LEGACY_SCENE"

echo "==== end-to-end raw->label runtime (from-scratch extraction) ===="
echo "TEACHER_DATA_ROOT=$TEACHER_DATA_ROOT"
echo "GROUP7_CODE=$GROUP7_CODE"
echo "BASELINE_CKPT=$BASELINE_CKPT"
echo "V2FULL_CKPT=$V2FULL_CKPT"
echo "FRESH_CACHE=$FRESH_CACHE"
echo "FRESH_FEATURES=$FRESH_FEATURES"
echo "FRESH_LEGACY_SCENE=$FRESH_LEGACY_SCENE  (forces scene to extract from fisheye via ViT)"
echo "BATCH_SIZE=$BATCH_SIZE SEED=$SEED INFER_ITERS=$INFER_ITERS WARMUP=$WARMUP"
echo

# SMART_AR_LEGACY_SCENE_CACHE_DIR 指向空目录是"scene 从头提取"的关键开关。
PYTHONUNBUFFERED=1 \
PYTHONPATH="$GROUP7_CODE" \
SMART_AR_LEGACY_SCENE_CACHE_DIR="$FRESH_LEGACY_SCENE" \
python -u "$SCRIPT_DIR/measure_e2e_runtime.py" \
  --models baseline v2full \
  --baseline-checkpoint "$BASELINE_CKPT" \
  --v2full-checkpoint "$V2FULL_CKPT" \
  --data-root "$TEACHER_DATA_ROOT" \
  --cache-dir "$FRESH_CACHE" \
  --features-dir "$FRESH_FEATURES" \
  --batch-size "$BATCH_SIZE" \
  --seed "$SEED" \
  --infer-iters "$INFER_ITERS" \
  --warmup "$WARMUP" \
  --output "$OUT_DIR/e2e_runtime_profile.json" \
  2>&1 | tee "$OUT_DIR/e2e_runtime_profile.log"

echo
echo "==== finished -> $OUT_DIR/e2e_runtime_profile.json ===="
echo "note: fresh dirs kept at $FRESH_ROOT (delete manually if not needed)"
