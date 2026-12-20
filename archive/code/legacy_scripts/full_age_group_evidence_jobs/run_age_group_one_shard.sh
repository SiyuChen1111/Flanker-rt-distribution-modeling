#!/usr/bin/env bash
set -euo pipefail

AGE_GROUP="${1:?Usage: $0 AGE_GROUP START_INDEX [DEVICE] [CHUNK_SIZE] [BATCH_SIZE] [PROBE_MAX_TRAIN]}"
START_INDEX="${2:?Usage: $0 AGE_GROUP START_INDEX [DEVICE] [CHUNK_SIZE] [BATCH_SIZE] [PROBE_MAX_TRAIN]}"
DEVICE="${3:-cpu}"
CHUNK_SIZE="${4:-50000}"
BATCH_SIZE="${5:-128}"
PROBE_MAX_TRAIN="${6:-3000}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT_DIR="$ROOT_DIR/artifacts/results/model/diagnostics/natural_layer_to_time_var_ww/full_age_group_vgg_evidence_cache/full_runs_by_age/$AGE_GROUP"
LOG_DIR="$OUT_DIR/logs"
mkdir -p "$LOG_DIR"

cd "$ROOT_DIR"

echo "Running one shard for age group: $AGE_GROUP"
echo "Start index: $START_INDEX"
echo "Output: $OUT_DIR"
echo "Device: $DEVICE, chunk size: $CHUNK_SIZE, batch size: $BATCH_SIZE"

python code/scripts/build_full_age_group_vgg_evidence_cache.py \
  --age-groups "$AGE_GROUP" \
  --unique-start-index "$START_INDEX" \
  --max-shards 1 \
  --chunk-size "$CHUNK_SIZE" \
  --batch-size "$BATCH_SIZE" \
  --resume \
  --device "$DEVICE" \
  --probe-max-train "$PROBE_MAX_TRAIN" \
  --output-dir "$OUT_DIR" \
  2>&1 | tee "$LOG_DIR/shard_${AGE_GROUP}_${START_INDEX}.log"

echo "Finished shard for age group: $AGE_GROUP start index: $START_INDEX"
