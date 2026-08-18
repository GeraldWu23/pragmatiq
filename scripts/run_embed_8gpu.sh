#!/usr/bin/env bash
# Launch 8 single-GPU embed shards in parallel, then merge.
set -euo pipefail
cd "$(dirname "$0")/.."
WORLD="${WORLD:-8}"
OUT_DIR="${OUT_DIR:-/tmp/pragmatiq_emb_parts}"
FINAL_OUT="${FINAL_OUT:-embeddings_500k.parquet}"
TOKEN_BUDGET="${TOKEN_BUDGET:-32768}"
mkdir -p "$OUT_DIR"
pids=()
for rank in $(seq 0 $((WORLD - 1))); do
  CUDA_VISIBLE_DEVICES="$rank" python scripts/embed_shard.py \
    --rank "$rank" --world "$WORLD" \
    --out-dir "$OUT_DIR" --token-budget "$TOKEN_BUDGET" &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done
if [[ "$status" -ne 0 ]]; then
  echo "one or more shard jobs failed" >&2
  exit "$status"
fi
python scripts/merge_emb_parts.py --parts-dir "$OUT_DIR" --out "$FINAL_OUT"
echo "done -> $FINAL_OUT"
