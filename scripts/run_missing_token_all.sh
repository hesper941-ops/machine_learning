#!/usr/bin/env bash
set -euo pipefail

# V1 显式缺失表示（missing token + present-only scaler）实验脚本。
# 镜像 run_random_missing_all.sh：复用同一套缺失 cache 扰动逻辑
# （make_random_missing_cache.py 不变），但训练/测试改用 train_missing.py / test_missing.py。
# 训练集与测试集均带静态随机缺失（每样本随机缺 1 或 2 个模态），符合任务协议。

: "${TEACHER_DATA_ROOT:=/share/home/tm1078571822880000/a944494510/课程项目/dataset/AR_Data_Process3.0}"
: "${GROUP7_ROOT:=/share/home/tm1078571822880000/a904903640/group7}"
: "${GROUP7_CODE:=$GROUP7_ROOT/code}"
: "${GROUP7_PD:=$GROUP7_ROOT/outputs/e2e/processed_data}"
: "${FORMAL_CACHE:=$GROUP7_ROOT/outputs/e2e/cache}"
: "${RESULTS_ROOT:=$GROUP7_ROOT/outputs/formal_robustness_experiments}"
# SCALER: present_only（V1 默认）或 all（V0 原版 scaler，单变量对照）。
: "${SCALER:=all}"
# AUDIO_IN_ANCHOR: 1=V2，把 audio 从 support 移入 anchor（与 text 平权进 Perceiver）；0=V1。
: "${AUDIO_IN_ANCHOR:=0}"
# MASK_MISSING_ANCHOR: 1=A1，缺失的 anchor 模态用 key_padding_mask 屏蔽（不进注意力，避免稀释）；0=用 missing token。
: "${MASK_MISSING_ANCHOR:=0}"
# AUDIO_REFINE: 1=V2-full，给 audio 一条类比 gesture 的专属强化通路（readout+intent头+aux loss）；0=不加。
: "${AUDIO_REFINE:=0}"
# USE_MISSING_TOKEN: 1=启用显式缺失表示（默认）；0=消融关闭（缺失退回零填充、无 presence 归零）。
: "${USE_MISSING_TOKEN:=1}"
# 输出根目录按 scaler / 版本区分，避免不同配置的结果互相覆盖。
if [ "$AUDIO_IN_ANCHOR" = "1" ]; then
  VERSION_TAG="v2_audioanchor"
else
  VERSION_TAG="v1"
fi
if [ "$MASK_MISSING_ANCHOR" = "1" ]; then
  VERSION_TAG="${VERSION_TAG}_maskanchor"
fi
if [ "$AUDIO_REFINE" = "1" ]; then
  VERSION_TAG="${VERSION_TAG}_audiorefine"
fi
if [ "$USE_MISSING_TOKEN" = "0" ]; then
  VERSION_TAG="${VERSION_TAG}_nomissingtoken"
fi
: "${MISSING_TOKEN_ROOT:=$RESULTS_ROOT/missing_token_${VERSION_TAG}_scaler_${SCALER}}"
: "${KEEP_MISSING_TOKEN_CACHE:=0}"
: "${EPOCHS:=30}"
: "${BATCH_SIZE:=8}"
: "${SEED:=42}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$MISSING_TOKEN_ROOT"

echo "==== V1 missing-token explicit-representation experiments ===="
echo "TEACHER_DATA_ROOT=$TEACHER_DATA_ROOT"
echo "GROUP7_CODE=$GROUP7_CODE"
echo "GROUP7_PD=$GROUP7_PD"
echo "FORMAL_CACHE=$FORMAL_CACHE"
echo "MISSING_TOKEN_ROOT=$MISSING_TOKEN_ROOT"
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

CONDITIONS=(
  "random_missing_1mod_train_test:1"
  "random_missing_2mods_train_test:2"
)

# --audio-in-anchor / --mask-missing-anchor 都是 store_true，仅在对应开关为 1 时追加。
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

for ITEM in "${CONDITIONS[@]}"; do
  COND="${ITEM%%:*}"
  K="${ITEM#*:}"

  COND_CACHE="$MISSING_TOKEN_ROOT/cache_${COND}"
  COND_OUT="$MISSING_TOKEN_ROOT/${COND}"
  MANIFEST="$COND_OUT/random_missing_manifest.csv"

  echo
  echo "================ $COND ================"
  echo "missing rule: each sample randomly misses $K modality/modalities"
  echo "balanced by user: A, B, C"
  echo "seed: $SEED"

  rm -rf "$COND_CACHE" "$COND_OUT"
  cp -a "$FORMAL_CACHE" "$COND_CACHE"
  mkdir -p "$COND_OUT"

  echo "before perturb cache count:"
  find "$COND_CACHE" -name source.json | wc -l

  PYTHONPATH="$GROUP7_CODE" python "$SCRIPT_DIR/make_random_missing_cache.py" \
    --cache-dir "$COND_CACHE" \
    --missing-k "$K" \
    --seed "$SEED" \
    --manifest "$MANIFEST" \
    2>&1 | tee "$COND_OUT/perturb.log"

  echo "after perturb cache count:"
  find "$COND_CACHE" -name source.json | wc -l

  PYTHONUNBUFFERED=1 PYTHONPATH="$GROUP7_CODE" python -u "$GROUP7_CODE/train_missing.py" \
    --model baseline \
    --epochs "$EPOCHS" \
    --data-root "$TEACHER_DATA_ROOT" \
    --features-dir "$GROUP7_PD" \
    --cache-dir "$COND_CACHE" \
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
    --cache-dir "$COND_CACHE" \
    --batch-size "$BATCH_SIZE" \
    --seed "$SEED" \
    2>&1 | tee "$RUN_DIR/test.log"

  echo "after test cache count:"
  find "$COND_CACHE" -name source.json | wc -l

  echo "summarize by missing combo:"
  PYTHONPATH="$GROUP7_CODE" python "$SCRIPT_DIR/summarize_missing_token_results.py" \
    --predictions "$RUN_DIR/test/test_predictions.csv" \
    --manifest "$MANIFEST" \
    2>&1 | tee "$RUN_DIR/test/by_missing_combo.log"

  if [ "$KEEP_MISSING_TOKEN_CACHE" = "0" ]; then
    echo "remove missing-token cache: $COND_CACHE"
    rm -rf "$COND_CACHE"
  fi
done

echo
echo "==== all V1 missing-token experiments finished ===="
