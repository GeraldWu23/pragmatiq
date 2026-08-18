#!/usr/bin/env python3
"""Fit GBDT probe + raw-count baseline from a precomputed (cutoff-aware) embedding parquet."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from pragmatiq.data.dataset import ShardDataset
from pragmatiq.training.probe import EmbeddingProbe, RawCountBaseline


def load_emb(path: Path) -> dict[str, np.ndarray]:
    table = pq.read_table(path, columns=["user_id", "embedding"])
    uids = table.column("user_id").to_pylist()
    vecs = table.column("embedding").to_pylist()
    return {u: np.asarray(v, dtype=np.float32) for u, v in zip(uids, vecs)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--embeddings", type=Path, required=True)
    p.add_argument("--shard-dir", type=Path, default=Path("data/tokenized_500k"))
    p.add_argument(
        "--label",
        type=Path,
        default=Path("data/synth_500k/labels/default_12m.parquet"),
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--probe-model", type=str, default="gbdt")
    args = p.parse_args()

    emb = load_emb(args.embeddings)
    print(f"loaded embeddings n={len(emb)} from {args.embeddings}", flush=True)

    probe = EmbeddingProbe(model=args.probe_model, seed=args.seed).run(emb, args.label)
    ds = ShardDataset(args.shard_dir)
    base = RawCountBaseline(seed=args.seed, model=args.probe_model).run(ds, args.label)
    ds.close()

    out = {
        "probe_model": args.probe_model,
        "n_embeddings": len(emb),
        "probe_auc": probe.auc,
        "probe_pr_auc": probe.pr_auc,
        "baseline_auc": base.auc,
        "baseline_pr_auc": base.pr_auc,
        "prevalence": probe.prevalence,
        "n_test": probe.n_test,
        "delta_auc": probe.auc - base.auc,
        "delta_pr_auc": probe.pr_auc - base.pr_auc,
        "label": str(args.label),
        "embeddings": str(args.embeddings),
    }
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
