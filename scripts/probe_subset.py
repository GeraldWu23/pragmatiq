#!/usr/bin/env python3
"""Early-validation probe on a random subset of labeled users (single GPU).

Embeds only the subset (with eval_ts cutoffs), fits GBDT probe vs raw-count baseline.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from pragmatiq.data.dataset import ShardDataset
from pragmatiq.models.pragmatiq import PragmaModel
from pragmatiq.training.probe import (
    EmbeddingProbe,
    RawCountBaseline,
    _load_label_table,
    cutoffs_from_labels,
    embed_users,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard-dir", type=Path, default=Path("data/tokenized_500k"))
    p.add_argument("--run", type=Path, default=Path("runs/8gpu_medium_10h"))
    p.add_argument(
        "--label",
        type=Path,
        default=Path("data/synth_500k/labels/default_12m.parquet"),
    )
    p.add_argument("--n-users", type=int, default=50_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--token-budget", type=int, default=32768)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--probe-model", type=str, default="gbdt")
    p.add_argument("--tmp-label", type=Path, default=Path("/tmp/default_12m_subset.parquet"))
    args = p.parse_args()

    uids, labels, eval_us = _load_label_table(args.label)
    n = min(args.n_users, len(uids))
    rng = np.random.default_rng(args.seed)
    idx = np.sort(rng.choice(len(uids), size=n, replace=False))
    uids_s = [uids[i] for i in idx]
    pq.write_table(pq.read_table(args.label).take(idx), args.tmp_label)

    cutoffs = cutoffs_from_labels(
        uids_s, None if eval_us is None else eval_us[idx]
    )
    print(f"subset n={n} device={args.device} budget={args.token_budget}", flush=True)

    model = PragmaModel.from_pretrained(args.run, device=args.device)
    ds = ShardDataset(args.shard_dir)
    emb = embed_users(
        model,
        ds,
        token_budget=args.token_budget,
        device=args.device,
        user_ids=uids_s,
        cutoffs=cutoffs,
    )
    probe = EmbeddingProbe(model=args.probe_model, seed=args.seed).run(emb, args.tmp_label)
    base = RawCountBaseline(seed=args.seed, model=args.probe_model).run(ds, args.tmp_label)
    ds.close()

    out = {
        "n_users": n,
        "probe_model": args.probe_model,
        "probe_auc": probe.auc,
        "probe_pr_auc": probe.pr_auc,
        "baseline_auc": base.auc,
        "baseline_pr_auc": base.pr_auc,
        "prevalence": probe.prevalence,
        "n_test": probe.n_test,
    }
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
