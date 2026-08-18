#!/usr/bin/env bash
# 8-GPU cutoff-aware embed for default_12m, merge, then probe vs raw-count baseline.
set -euo pipefail
cd "$(dirname "$0")/.."
WORLD="${WORLD:-8}"
OUT_DIR="${OUT_DIR:-/tmp/pragmatiq_probe_emb_parts}"
MERGED="${MERGED:-/tmp/embeddings_default12m_cutoff.parquet}"
LABEL="${LABEL:-data/synth_500k/labels/default_12m.parquet}"
TOKEN_BUDGET="${TOKEN_BUDGET:-32768}"
mkdir -p "$OUT_DIR"
rm -f "$OUT_DIR"/probe_emb_*.parquet
pids=()
for rank in $(seq 0 $((WORLD - 1))); do
  CUDA_VISIBLE_DEVICES="$rank" python scripts/embed_label_shard.py --rank "$rank" --world "$WORLD" --label "$LABEL" --out-dir "$OUT_DIR" --token-budget "$TOKEN_BUDGET" --stagger-sec 3 &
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
  ls -la "$OUT_DIR" || true
  exit "$status"
fi
nparts=$(ls -1 "$OUT_DIR"/probe_emb_*.parquet 2>/dev/null | wc -l | tr -d ' ')
if [[ "$nparts" -ne "$WORLD" ]]; then
  echo "expected $WORLD parts, found $nparts in $OUT_DIR" >&2
  ls -la "$OUT_DIR" || true
  exit 1
fi
python scripts/merge_emb_parts.py --parts-dir "$OUT_DIR" --pattern "probe_emb_*.parquet" --out "$MERGED"
python scripts/probe_from_parquet.py --embeddings "$MERGED" --label "$LABEL"
