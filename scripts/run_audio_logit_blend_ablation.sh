#!/usr/bin/env bash
set -euo pipefail

# Personal ablation for the structural audio auxiliary logit contribution in the
# final missing-aware model. Outputs are written under ABLATION_ROOT; keep that
# directory outside git or under an ignored outputs/ tree.

: "${TEACHER_DATA_ROOT:=/share/home/tm1078571822880000/a944494510/课程项目/dataset/AR_Data_Process3.0}"
: "${GROUP7_ROOT:=/share/home/tm1078571822880000/a904903640/group7}"
: "${GROUP7_CODE:=$GROUP7_ROOT/code}"
: "${GROUP7_PD:=$GROUP7_ROOT/outputs/e2e/processed_data}"
: "${FORMAL_CACHE:=$GROUP7_ROOT/outputs/e2e/cache}"
: "${RESULTS_ROOT:=$GROUP7_ROOT/outputs/formal_robustness_experiments}"
: "${ABLATION_ROOT:=$RESULTS_ROOT/audio_logit_blend_ablation}"
: "${SCALER:=all}"
: "${EPOCHS:=30}"
: "${BATCH_SIZE:=8}"
: "${SEED:=42}"
: "${KEEP_ABLATION_CACHE:=0}"
: "${RUN_BASELINE:=1}"
: "${RUN_NOISE:=0}"
: "${NOISE_LEVEL:=0.20}"
: "${NOISE_MODALITIES:=imu gesture audio text scene}"
: "${AUDIO_BLEND_VALUES:=0.00 0.15 0.30 0.45 0.60}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$ABLATION_ROOT"

echo "==== audio_logit_blend ablation ===="
echo "GROUP7_CODE=$GROUP7_CODE"
echo "GROUP7_PD=$GROUP7_PD"
echo "FORMAL_CACHE=$FORMAL_CACHE"
echo "ABLATION_ROOT=$ABLATION_ROOT"
echo "SCALER=$SCALER EPOCHS=$EPOCHS BATCH_SIZE=$BATCH_SIZE SEED=$SEED"
echo "AUDIO_BLEND_VALUES=$AUDIO_BLEND_VALUES"
echo "RUN_BASELINE=$RUN_BASELINE RUN_NOISE=$RUN_NOISE"
echo

run_and_time() {
  local label="$1"
  local out_json="$2"
  shift 2
  local start end elapsed status
  start=$(date +%s)
  set +e
  "$@"
  status=$?
  set -e
  end=$(date +%s)
  elapsed=$((end - start))
  printf '{"label":"%s","seconds":%s,"status":%s}\n' "$label" "$elapsed" "$status" > "$out_json"
  return "$status"
}

write_variant_meta() {
  local out_dir="$1"
  local variant="$2"
  local blend="$3"
  local missing_setting="$4"
  mkdir -p "$out_dir"
  printf '{"variant_name":"%s","audio_logit_blend":"%s","missing_setting":"%s","seed":%s}\n' \
    "$variant" "$blend" "$missing_setting" "$SEED" > "$out_dir/variant_meta.json"
}

prepare_cache() {
  local cond="$1"
  local k="$2"
  local cache_dir="$3"
  local manifest="$4"
  rm -rf "$cache_dir"
  cp -a "$FORMAL_CACHE" "$cache_dir"
  if [[ "$cond" == random_missing_* ]]; then
    PYTHONPATH="$GROUP7_CODE" python "$SCRIPT_DIR/make_random_missing_cache.py" \
      --cache-dir "$cache_dir" \
      --missing-k "$k" \
      --seed "$SEED" \
      --manifest "$manifest"
  elif [[ "$cond" == noise_* ]]; then
    for modality in $NOISE_MODALITIES; do
      PYTHONPATH="$GROUP7_CODE" python "$SCRIPT_DIR/make_noise_cache.py" \
        --cache-dir "$cache_dir" \
        --modality "$modality" \
        --noise-ratio "$NOISE_LEVEL" \
        --seed "$SEED"
    done
  fi
}

run_baseline_variant() {
  local cond="$1"
  local k="$2"
  local cache_dir="$3"
  local out_dir="$4"
  local manifest="$5"
  write_variant_meta "$out_dir" "baseline" "NA" "$cond"
  if [ "$cond" != "clean" ]; then
    prepare_cache "$cond" "$k" "$cache_dir" "$manifest" 2>&1 | tee "$out_dir/perturb.log"
  fi
  local use_cache="$FORMAL_CACHE"
  if [ "$cond" != "clean" ]; then
    use_cache="$cache_dir"
  fi
  run_and_time "train" "$out_dir/train_time.json" \
    env PYTHONUNBUFFERED=1 PYTHONPATH="$GROUP7_CODE" python -u "$GROUP7_CODE/train.py" \
      --model baseline \
      --epochs "$EPOCHS" \
      --data-root "$TEACHER_DATA_ROOT" \
      --features-dir "$GROUP7_PD" \
      --cache-dir "$use_cache" \
      --output-dir "$out_dir" \
      --batch-size "$BATCH_SIZE" \
      --seed "$SEED" 2>&1 | tee "$out_dir/train_outer.log"
  local run_dir
  run_dir=$(ls -td "$out_dir"/run_* | head -n 1)
  run_and_time "test" "$run_dir/test_time.json" \
    env PYTHONUNBUFFERED=1 PYTHONPATH="$GROUP7_CODE" python -u "$GROUP7_CODE/test.py" \
      --model baseline \
      --checkpoint "$run_dir/best_model.pt" \
      --data-root "$TEACHER_DATA_ROOT" \
      --features-dir "$GROUP7_PD" \
      --cache-dir "$use_cache" \
      --batch-size "$BATCH_SIZE" \
      --seed "$SEED" 2>&1 | tee "$run_dir/test.log"
  cp "$out_dir/variant_meta.json" "$run_dir/variant_meta.json"
  if [[ "$cond" == random_missing_* ]]; then
    PYTHONPATH="$GROUP7_CODE" python "$SCRIPT_DIR/summarize_missing_token_results.py" \
      --predictions "$run_dir/test/test_predictions.csv" \
      --manifest "$manifest" 2>&1 | tee "$run_dir/test/by_missing_combo.log"
  fi
}

run_final_variant() {
  local cond="$1"
  local k="$2"
  local blend="$3"
  local cache_dir="$4"
  local out_dir="$5"
  local manifest="$6"
  local tag
  tag=$(printf "audio_logit_blend_%s" "$blend" | tr '.' 'p')
  if [ "$blend" = "0.30" ]; then
    tag="group_final_audio_logit_blend_0p30"
  fi
  write_variant_meta "$out_dir" "$tag" "$blend" "$cond"
  if [ "$cond" != "clean" ]; then
    prepare_cache "$cond" "$k" "$cache_dir" "$manifest" 2>&1 | tee "$out_dir/perturb.log"
  fi
  local use_cache="$FORMAL_CACHE"
  if [ "$cond" != "clean" ]; then
    use_cache="$cache_dir"
  fi
  run_and_time "train" "$out_dir/train_time.json" \
    env PYTHONUNBUFFERED=1 PYTHONPATH="$GROUP7_CODE" python -u "$GROUP7_CODE/train_missing.py" \
      --model baseline \
      --epochs "$EPOCHS" \
      --data-root "$TEACHER_DATA_ROOT" \
      --features-dir "$GROUP7_PD" \
      --cache-dir "$use_cache" \
      --output-dir "$out_dir" \
      --batch-size "$BATCH_SIZE" \
      --seed "$SEED" \
      --scaler "$SCALER" \
      --audio-in-anchor \
      --audio-refine \
      --audio-logit-blend "$blend" 2>&1 | tee "$out_dir/train_outer.log"
  local run_dir
  run_dir=$(ls -td "$out_dir"/run_* | head -n 1)
  run_and_time "test" "$run_dir/test_time.json" \
    env PYTHONUNBUFFERED=1 PYTHONPATH="$GROUP7_CODE" python -u "$GROUP7_CODE/test_missing.py" \
      --model baseline \
      --checkpoint "$run_dir/best_model.pt" \
      --data-root "$TEACHER_DATA_ROOT" \
      --features-dir "$GROUP7_PD" \
      --cache-dir "$use_cache" \
      --batch-size "$BATCH_SIZE" \
      --seed "$SEED" \
      --audio-logit-blend "$blend" 2>&1 | tee "$run_dir/test.log"
  cp "$out_dir/variant_meta.json" "$run_dir/variant_meta.json"
  if [[ "$cond" == random_missing_* ]]; then
    PYTHONPATH="$GROUP7_CODE" python "$SCRIPT_DIR/summarize_missing_token_results.py" \
      --predictions "$run_dir/test/test_predictions.csv" \
      --manifest "$manifest" 2>&1 | tee "$run_dir/test/by_missing_combo.log"
  fi
}

CONDITIONS=("clean:0" "random_missing_1mod_train_test:1" "random_missing_2mods_train_test:2")
if [ "$RUN_NOISE" = "1" ]; then
  CONDITIONS+=("noise_${NOISE_LEVEL}:0")
fi

for item in "${CONDITIONS[@]}"; do
  cond="${item%%:*}"
  k="${item#*:}"
  echo
  echo "================ $cond ================"

  if [ "$RUN_BASELINE" = "1" ]; then
    base_out="$ABLATION_ROOT/$cond/baseline"
    base_cache="$ABLATION_ROOT/$cond/cache_baseline"
    base_manifest="$ABLATION_ROOT/$cond/random_missing_manifest_baseline.csv"
    rm -rf "$base_out"
    mkdir -p "$base_out"
    run_baseline_variant "$cond" "$k" "$base_cache" "$base_out" "$base_manifest"
    if [ "$KEEP_ABLATION_CACHE" = "0" ] && [ "$cond" != "clean" ]; then
      rm -rf "$base_cache"
    fi
  fi

  for blend in $AUDIO_BLEND_VALUES; do
    tag=$(printf "audio_logit_blend_%s" "$blend" | tr '.' 'p')
    if [ "$blend" = "0.30" ]; then
      tag="group_final_audio_logit_blend_0p30"
    fi
    out_dir="$ABLATION_ROOT/$cond/$tag"
    cache_dir="$ABLATION_ROOT/$cond/cache_$tag"
    manifest="$ABLATION_ROOT/$cond/random_missing_manifest_$tag.csv"
    rm -rf "$out_dir"
    mkdir -p "$out_dir"
    run_final_variant "$cond" "$k" "$blend" "$cache_dir" "$out_dir" "$manifest"
    if [ "$KEEP_ABLATION_CACHE" = "0" ] && [ "$cond" != "clean" ]; then
      rm -rf "$cache_dir"
    fi
  done
done

PYTHONPATH="$GROUP7_CODE" python "$SCRIPT_DIR/summarize_audio_logit_blend_ablation.py" \
  --root "$ABLATION_ROOT" \
  --output "$ABLATION_ROOT/audio_logit_blend_ablation_summary.csv"

PYTHONPATH="$GROUP7_CODE" python "$SCRIPT_DIR/plot_audio_logit_blend_ablation.py" \
  --summary "$ABLATION_ROOT/audio_logit_blend_ablation_summary.csv" \
  --output-dir "$ABLATION_ROOT/plots"

echo
echo "==== audio_logit_blend ablation finished ===="
echo "summary: $ABLATION_ROOT/audio_logit_blend_ablation_summary.csv"
