#!/usr/bin/env python3
"""Embed a rank-strided shard of users onto one GPU; for multi-GPU data parallel.

Usage:
  CUDA_VISIBLE_DEVICES=<gpu> python scripts/embed_shard.py --rank R --world 8
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pragmatiq.data.dataset import ShardDataset
from pragmatiq.models.pragmatiq import PragmaModel
from pragmatiq.training.probe import embed_users


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard-dir", type=Path, default=Path("data/tokenized_500k"))
    p.add_argument("--run", type=Path, default=Path("runs/8gpu_medium_10h"))
    p.add_argument("--out-dir", type=Path, default=Path("/tmp/pragmatiq_emb_parts"))
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--world", type=int, required=True)
    p.add_argument("--token-budget", type=int, default=32768)
    p.add_argument("--device", type=str, default="cuda")
    args = p.parse_args()

    if not (0 <= args.rank < args.world):
        raise SystemExit(f"rank must be in [0, world); got rank={args.rank} world={args.world}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"emb_part_{args.rank:02d}_of_{args.world:02d}.parquet"

    ds = ShardDataset(args.shard_dir)
    uids = list(ds.index.order)[args.rank :: args.world]
    print(f"[rank {args.rank}/{args.world}] users={len(uids)} -> {out}", flush=True)

    model = PragmaModel.from_pretrained(args.run, device=args.device)
    emb = embed_users(
        model, ds, token_budget=args.token_budget, device=args.device, user_ids=uids
    )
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
    main()
