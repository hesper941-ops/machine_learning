#!/usr/bin/env bash
set -euo pipefail

: "${TEACHER_DATA_ROOT:=/share/home/tm1078571822880000/a944494510/课程项目/dataset/AR_Data_Process3.0}"
: "${GROUP7_ROOT:=/share/home/tm1078571822880000/a904903640/group7}"
: "${GROUP7_CODE:=$GROUP7_ROOT/code}"
: "${GROUP7_PD:=$GROUP7_ROOT/outputs/e2e/processed_data}"
: "${FORMAL_CACHE:=$GROUP7_ROOT/outputs/e2e/cache}"
: "${RESULTS_ROOT:=$GROUP7_ROOT/outputs/formal_robustness_experiments}"
: "${RANDOM_MISSING_ROOT:=$RESULTS_ROOT/random_missing_formal_train_test}"
: "${KEEP_RANDOM_MISSING_CACHE:=0}"
: "${EPOCHS:=30}"
: "${BATCH_SIZE:=8}"
: "${SEED:=42}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$RANDOM_MISSING_ROOT"

echo "==== formal random missing-modality experiments ===="
echo "TEACHER_DATA_ROOT=$TEACHER_DATA_ROOT"
echo "GROUP7_CODE=$GROUP7_CODE"
echo "GROUP7_PD=$GROUP7_PD"
echo "FORMAL_CACHE=$FORMAL_CACHE"
echo "RANDOM_MISSING_ROOT=$RANDOM_MISSING_ROOT"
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

for ITEM in "${CONDITIONS[@]}"; do
  COND="${ITEM%%:*}"
  K="${ITEM#*:}"

  COND_CACHE="$RANDOM_MISSING_ROOT/cache_${COND}"
  COND_OUT="$RANDOM_MISSING_ROOT/${COND}"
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

  PYTHONUNBUFFERED=1 PYTHONPATH="$GROUP7_CODE" python -u "$GROUP7_CODE/train.py" \
    --model baseline \
    --epochs "$EPOCHS" \
    --data-root "$TEACHER_DATA_ROOT" \
    --features-dir "$GROUP7_PD" \
    --cache-dir "$COND_CACHE" \
    --output-dir "$COND_OUT" \
    --batch-size "$BATCH_SIZE" \
    --seed "$SEED" \
    2>&1 | tee "$COND_OUT/train_outer.log"

  RUN_DIR=$(ls -td "$COND_OUT"/run_* | head -n 1)
  CKPT="$RUN_DIR/best_model.pt"

  PYTHONUNBUFFERED=1 PYTHONPATH="$GROUP7_CODE" python -u "$GROUP7_CODE/test.py" \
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

  if [ "$KEEP_RANDOM_MISSING_CACHE" = "0" ]; then
    echo "remove random missing cache: $COND_CACHE"
    rm -rf "$COND_CACHE"
  fi
done

echo
echo "==== all formal random missing-modality experiments finished ===="
