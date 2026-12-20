#!/usr/bin/env bash
set -euo pipefail

AGE_GROUP="${1:?Usage: $0 AGE_GROUP [DEVICE] [CHUNK_SIZE] [BATCH_SIZE] [PROBE_MAX_TRAIN]}"
DEVICE="${2:-cpu}"
CHUNK_SIZE="${3:-50000}"
BATCH_SIZE="${4:-128}"
PROBE_MAX_TRAIN="${5:-3000}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT_DIR="$ROOT_DIR/artifacts/results/model/diagnostics/natural_layer_to_time_var_ww/full_age_group_vgg_evidence_cache/full_runs_by_age/$AGE_GROUP"
LOG_DIR="$OUT_DIR/logs"
mkdir -p "$LOG_DIR"

cd "$ROOT_DIR"

echo "Starting full extraction for age group: $AGE_GROUP"
echo "Output: $OUT_DIR"
echo "Device: $DEVICE, chunk size: $CHUNK_SIZE, batch size: $BATCH_SIZE"

python code/scripts/build_full_age_group_vgg_evidence_cache.py \
  --age-groups "$AGE_GROUP" \
  --chunk-size "$CHUNK_SIZE" \
  --batch-size "$BATCH_SIZE" \
  --resume \
  --device "$DEVICE" \
  --probe-max-train "$PROBE_MAX_TRAIN" \
  --output-dir "$OUT_DIR" \
  2>&1 | tee "$LOG_DIR/full_extraction_${AGE_GROUP}.log"

echo "Finished full extraction for age group: $AGE_GROUP"
