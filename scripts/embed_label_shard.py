#!/usr/bin/env python3
"""Embed a rank-strided shard of *labeled* users with eval_ts cutoffs (no hindcasting).

Usage:
  CUDA_VISIBLE_DEVICES=<gpu> python scripts/embed_label_shard.py --rank R --world 8
"""
from __future__ import annotations

import argparse
import time
import traceback
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def _load_model(run: Path, device: str, rank: int, retries: int = 8):
    """Load checkpoint with retries — concurrent 8-way reads can trip tokenizers ModelWrapper."""
    from pragmatiq.models.pragmatiq import PragmaModel

    last: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            return PragmaModel.from_pretrained(run, device=device)
        except Exception as exc:  # noqa: BLE001 — retry transient tokenizer/IO races
            last = exc
            msg = f"{type(exc).__name__}: {exc}"
            print(f"[rank {rank}] from_pretrained attempt {attempt}/{retries} failed: {msg}", flush=True)
            if attempt < retries:
                time.sleep(1.5 * attempt + rank * 0.25)
    assert last is not None
    raise last


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard-dir", type=Path, default=Path("data/tokenized_500k"))
    p.add_argument("--run", type=Path, default=Path("runs/8gpu_medium_10h"))
    p.add_argument(
        "--label",
        type=Path,
        default=Path("data/synth_500k/labels/default_12m.parquet"),
    )
    p.add_argument("--out-dir", type=Path, default=Path("/tmp/pragmatiq_probe_emb_parts"))
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--world", type=int, required=True)
    p.add_argument("--token-budget", type=int, default=32768)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--stagger-sec", type=float, default=2.0, help="Sleep rank*stagger before load")
    args = p.parse_args()

    if not (0 <= args.rank < args.world):
        raise SystemExit(f"rank must be in [0, world); got rank={args.rank} world={args.world}")

    if args.stagger_sec > 0 and args.rank > 0:
        delay = args.rank * args.stagger_sec
        print(f"[rank {args.rank}] stagger sleep {delay:.1f}s", flush=True)
        time.sleep(delay)

    from pragmatiq.data.dataset import ShardDataset
    from pragmatiq.training.probe import _load_label_table, cutoffs_from_labels, embed_users

    uids, _, eval_us = _load_label_table(args.label)
    uids = list(uids)[args.rank :: args.world]
    if eval_us is not None:
        eval_us = eval_us[args.rank :: args.world]
    cutoffs = cutoffs_from_labels(uids, eval_us)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"probe_emb_{args.rank:02d}_of_{args.world:02d}.parquet"
    print(
        f"[rank {args.rank}/{args.world}] labeled users={len(uids)} "
        f"cutoffs={cutoffs is not None} -> {out}",
        flush=True,
    )

    model = _load_model(args.run, args.device, args.rank)
    ds = ShardDataset(args.shard_dir)
    try:
        emb = embed_users(
            model,
            ds,
            token_budget=args.token_budget,
            device=args.device,
            user_ids=uids,
            cutoffs=cutoffs,
        )
    finally:
        ds.close()

    uids_out = list(emb)
    if not uids_out:
        raise SystemExit(f"[rank {args.rank}] no embeddings produced")
    mat = np.stack([emb[u] for u in uids_out]).astype(np.float32)
    pq.write_table(
        pa.table({"user_id": uids_out, "embedding": [row.tolist() for row in mat]}),
        out,
    )
    print(f"[rank {args.rank}] wrote {len(uids_out)} rows dim={mat.shape[1]} -> {out}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
