#!/usr/bin/env bash
set -euo pipefail

# 当前模型（V2-full 定版三件套）在加噪数据下的鲁棒性实验脚本。
# 镜像 run_noise_all.sh：复用同一套加噪扰动逻辑（make_noise_cache.py 不变），
# 但训练/测试改用 train_missing.py / test_missing.py，并固定 V2-full 定版开关：
#   SCALER=all  AUDIO_IN_ANCHOR=1  AUDIO_REFINE=1  USE_MISSING_TOKEN=1
# 训练集与测试集均带同一模态的高斯噪声（sigma = noise_ratio * std），符合鲁棒性协议。
# 注意：纯加噪场景下所有模态在场（presence=1），missing token / audio_refine 等
# 缺失专属通路基本不触发，本实验测的是定版模型对噪声污染的鲁棒性。

: "${TEACHER_DATA_ROOT:=/share/home/tm1078571822880000/a944494510/课程项目/dataset/AR_Data_Process3.0}"
: "${GROUP7_ROOT:=$(pwd)}"
: "${GROUP7_CODE:=$GROUP7_ROOT/code}"
: "${GROUP7_PD:=$GROUP7_ROOT/outputs/e2e/processed_data}"
: "${FORMAL_CACHE:=$GROUP7_ROOT/outputs/e2e/cache}"
: "${RESULTS_ROOT:=$GROUP7_ROOT/outputs/formal_robustness_experiments}"
: "${NOISE_ROOT:=$RESULTS_ROOT/noise_v2full_train_test}"
: "${KEEP_NOISY_CACHE:=0}"
: "${EPOCHS:=30}"
: "${BATCH_SIZE:=8}"
: "${SEED:=42}"

# V2-full 定版三件套（固定，不暴露为可调开关，避免误配）。
SCALER="all"
AUDIO_FLAG="--audio-in-anchor"
AUDIO_REFINE_FLAG="--audio-refine"
# USE_MISSING_TOKEN 默认开启，故不追加 --no-missing-token。

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$NOISE_ROOT"

echo "==== V2-full noise robustness experiments ===="
echo "TEACHER_DATA_ROOT=$TEACHER_DATA_ROOT"
echo "GROUP7_CODE=$GROUP7_CODE"
echo "GROUP7_PD=$GROUP7_PD"
echo "FORMAL_CACHE=$FORMAL_CACHE"
echo "NOISE_ROOT=$NOISE_ROOT"
echo "config: SCALER=all AUDIO_IN_ANCHOR=1 AUDIO_REFINE=1 USE_MISSING_TOKEN=1"
echo "EPOCHS=$EPOCHS"
echo "BATCH_SIZE=$BATCH_SIZE"
echo "SEED=$SEED"
echo

echo "formal cache count:"
find "$FORMAL_CACHE" -name source.json | wc -l

MODALITIES=("imu" "gesture" "audio" "text" "scene")
RATIOS=("0.20" "0.40" "0.60")

for MOD in "${MODALITIES[@]}"; do
  for RATIO in "${RATIOS[@]}"; do
    PCT=$(python - <<PY
ratio=float("$RATIO")
print(int(round(ratio*100)))
PY
)
    COND="noise${PCT}_${MOD}"
    COND_CACHE="$NOISE_ROOT/cache_${COND}"
    COND_OUT="$NOISE_ROOT/${COND}"

    echo
    echo "================ $COND ================"
    rm -rf "$COND_CACHE" "$COND_OUT"
    cp -a "$FORMAL_CACHE" "$COND_CACHE"
    mkdir -p "$COND_OUT"

    echo "before perturb cache count:"
    find "$COND_CACHE" -name source.json | wc -l

    PYTHONPATH="$GROUP7_CODE" python "$SCRIPT_DIR/make_noise_cache.py" \
      --cache-dir "$COND_CACHE" \
      --modality "$MOD" \
      --noise-ratio "$RATIO" \
      --seed "$SEED" \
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
      $AUDIO_REFINE_FLAG \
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

    if [ "$KEEP_NOISY_CACHE" = "0" ]; then
      echo "remove noisy cache: $COND_CACHE"
      rm -rf "$COND_CACHE"
    fi
  done
done

echo
echo "==== all V2-full noise robustness experiments finished ===="
