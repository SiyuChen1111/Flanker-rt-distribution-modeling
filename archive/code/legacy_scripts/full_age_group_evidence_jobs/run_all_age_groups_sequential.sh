#!/usr/bin/env bash
set -euo pipefail

DEVICE="${1:-cpu}"
CHUNK_SIZE="${2:-50000}"
BATCH_SIZE="${3:-128}"
PROBE_MAX_TRAIN="${4:-3000}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
JOB_DIR="$ROOT_DIR/code/scripts/full_age_group_evidence_jobs"

AGE_GROUPS=("20-29" "30-39" "40-49" "50-59" "60-69" "70-79" "80-89")

for AGE_GROUP in "${AGE_GROUPS[@]}"; do
  "$JOB_DIR/run_age_group_full_extraction.sh" "$AGE_GROUP" "$DEVICE" "$CHUNK_SIZE" "$BATCH_SIZE" "$PROBE_MAX_TRAIN"
done

echo "Finished all age groups."
