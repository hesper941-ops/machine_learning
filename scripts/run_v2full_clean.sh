#!/usr/bin/env bash
set -euo pipefail

# V2-full 在“干净数据集”（不带噪、无模态缺失）上的训练 + 测试脚本。
#
# 与 run_missing_token_all.sh 的唯一区别：不跑 make_random_missing_cache.py，
# 直接在未扰动的 FORMAL_CACHE 上训练/测试。此时每个样本 presence 全为 1，
# missing token / presence 归零通路永不触发，得到的就是 V2-full 架构在干净数据
# 上的分类精度（用于和模态缺失场景对照）。
#
# 复用 train_missing.py / test_missing.py，配置固定为定版 V2-full：
#   SCALER=all AUDIO_IN_ANCHOR=1 AUDIO_REFINE=1 USE_MISSING_TOKEN=1
# 这些是 train_missing.py 的默认/定版取值，干净数据上 missing token 不触发，
# 但保持与缺失实验完全相同的模型结构与权重通路，保证可比性。

: "${TEACHER_DATA_ROOT:=/share/home/tm1078571822880000/a944494510/课程项目/dataset/AR_Data_Process3.0}"
: "${GROUP7_ROOT:=/share/home/tm1078571822880000/a904903640/group7}"
: "${GROUP7_CODE:=$GROUP7_ROOT/code}"
: "${GROUP7_PD:=$GROUP7_ROOT/outputs/e2e/processed_data}"
: "${FORMAL_CACHE:=$GROUP7_ROOT/outputs/e2e/cache}"
: "${RESULTS_ROOT:=$GROUP7_ROOT/outputs/formal_robustness_experiments}"

# 定版 V2-full 配置（与 missing-modality-final-solution 一致）。
: "${SCALER:=all}"
: "${AUDIO_IN_ANCHOR:=1}"
: "${MASK_MISSING_ANCHOR:=0}"
: "${AUDIO_REFINE:=1}"
: "${USE_MISSING_TOKEN:=1}"

# 输出目录按 audio 配置打 tag，便于在干净数据上做 leave-one-out 隔离
# （AUDIO_IN_ANCHOR / AUDIO_REFINE 单独开关），不同配置互不覆盖。
VERSION_TAG="clean"
if [ "$AUDIO_IN_ANCHOR" = "1" ]; then
  VERSION_TAG="${VERSION_TAG}_audioanchor"
fi
if [ "$AUDIO_REFINE" = "1" ]; then
  VERSION_TAG="${VERSION_TAG}_audiorefine"
fi
if [ "$USE_MISSING_TOKEN" = "0" ]; then
  VERSION_TAG="${VERSION_TAG}_nomissingtoken"
fi
: "${CLEAN_ROOT:=$RESULTS_ROOT/v2full_${VERSION_TAG}_scaler_${SCALER}}"
: "${EPOCHS:=30}"
: "${BATCH_SIZE:=8}"
: "${SEED:=42}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$CLEAN_ROOT"

echo "==== V2-full clean-dataset (no noise, no missing) train + test ===="
echo "TEACHER_DATA_ROOT=$TEACHER_DATA_ROOT"
echo "GROUP7_CODE=$GROUP7_CODE"
echo "GROUP7_PD=$GROUP7_PD"
echo "FORMAL_CACHE=$FORMAL_CACHE"
echo "CLEAN_ROOT=$CLEAN_ROOT"
echo "SCALER=$SCALER"
echo "AUDIO_IN_ANCHOR=$AUDIO_IN_ANCHOR"
echo "MASK_MISSING_ANCHOR=$MASK_MISSING_ANCHOR"
echo "AUDIO_REFINE=$AUDIO_REFINE"
echo "USE_MISSING_TOKEN=$USE_MISSING_TOKEN"
echo "EPOCHS=$EPOCHS"
echo "BATCH_SIZE=$BATCH_SIZE"
echo "SEED=$SEED"
echo

echo "formal cache count:"
find "$FORMAL_CACHE" -name source.json | wc -l

# --audio-in-anchor / --mask-missing-anchor / --audio-refine 均为 store_true，
# 仅在对应开关为 1 时追加；USE_MISSING_TOKEN=1 时不追加 --no-missing-token。
AUDIO_FLAG=""
if [ "$AUDIO_IN_ANCHOR" = "1" ]; then
  AUDIO_FLAG="--audio-in-anchor"
fi
MASK_FLAG=""
if [ "$MASK_MISSING_ANCHOR" = "1" ]; then
  MASK_FLAG="--mask-missing-anchor"
fi
AUDIO_REFINE_FLAG=""
if [ "$AUDIO_REFINE" = "1" ]; then
  AUDIO_REFINE_FLAG="--audio-refine"
fi
NO_MISSING_TOKEN_FLAG=""
if [ "$USE_MISSING_TOKEN" = "0" ]; then
  NO_MISSING_TOKEN_FLAG="--no-missing-token"
fi

COND_OUT="$CLEAN_ROOT/clean"
rm -rf "$COND_OUT"
mkdir -p "$COND_OUT"

echo
echo "================ clean (no perturbation) ================"
echo "cache: $FORMAL_CACHE (unmodified)"
echo "seed: $SEED"

# 关键：直接用未扰动的 FORMAL_CACHE 作为训练/测试 cache，不复制、不调用
# make_random_missing_cache.py。训练只读 cache，不会写回，故安全。
PYTHONUNBUFFERED=1 PYTHONPATH="$GROUP7_CODE" python -u "$GROUP7_CODE/train_missing.py" \
  --model baseline \
  --epochs "$EPOCHS" \
  --data-root "$TEACHER_DATA_ROOT" \
  --features-dir "$GROUP7_PD" \
  --cache-dir "$FORMAL_CACHE" \
  --output-dir "$COND_OUT" \
  --batch-size "$BATCH_SIZE" \
  --seed "$SEED" \
  --scaler "$SCALER" \
  $AUDIO_FLAG \
  $MASK_FLAG \
  $AUDIO_REFINE_FLAG \
  $NO_MISSING_TOKEN_FLAG \
  2>&1 | tee "$COND_OUT/train_outer.log"

RUN_DIR=$(ls -td "$COND_OUT"/run_* | head -n 1)
CKPT="$RUN_DIR/best_model.pt"

PYTHONUNBUFFERED=1 PYTHONPATH="$GROUP7_CODE" python -u "$GROUP7_CODE/test_missing.py" \
  --model baseline \
  --checkpoint "$CKPT" \
  --data-root "$TEACHER_DATA_ROOT" \
  --features-dir "$GROUP7_PD" \
  --cache-dir "$FORMAL_CACHE" \
  --batch-size "$BATCH_SIZE" \
  --seed "$SEED" \
  2>&1 | tee "$RUN_DIR/test.log"

echo
echo "==== V2-full clean-dataset experiment finished ===="
echo "metrics: $RUN_DIR/test/test_metrics.json"
echo "  joint_accuracy / intent_accuracy / scene_accuracy"
