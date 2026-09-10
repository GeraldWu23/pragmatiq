"""Find the batches that blow up GPU memory, without touching a GPU.

``DynamicBatchSampler`` caps a batch at ``token_budget`` only when it packs
*several* users: a user whose own history exceeds the budget becomes a batch of
one, of unbounded size (``dataset.py`` ``_plan``, the ``t >= budget`` branch).
Those singleton batches are what OOMs a rank, and because the plan is a pure
function of ``(seed, epoch)`` they are perfectly reproducible — so we can locate
every one of them by replaying the plan on CPU in minutes, instead of waiting
for training to walk into them.

Usage::

    python scripts/byo_batch_token_probe.py SHARD_DIR --token-budget 12800 \
        --world-size 8 [--epochs 2] [--top 40] [--step 63601]

Reports the per-user token distribution, how many batches exceed the budget and
by how much, and which ``(rank, step)`` each oversized batch lands on — pass
``--step`` to ask about one step directly.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from pragmatiq.data.dataset import DynamicBatchSampler
from pragmatiq.data.sharding import UserIndex


def _plan_tokens(sampler: DynamicBatchSampler, epoch: int) -> np.ndarray:
    """Token count of every batch in ``epoch``'s plan, before rank slicing."""
    # Replay _plan with num_replicas=1 so the returned list is the global batch
    # stream; rank r's local step s is global index r + s * world_size.
    saved = sampler.num_replicas, sampler.rank
    sampler.num_replicas, sampler.rank = 1, 0
    try:
        batches = sampler._plan(epoch)
    finally:
        sampler.num_replicas, sampler.rank = saved
    tok = sampler.n_tokens
    return np.array([int(tok[b].sum()) + len(b) for b in batches], dtype=np.int64)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("shard_dir", type=Path)
    ap.add_argument("--token-budget", type=int, default=12_800)
    ap.add_argument("--world-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--top", type=int, default=40, help="how many worst batches to list")
    ap.add_argument("--step", type=int, action="append", default=None,
                    help="report the batch behind this 1-based training step (repeatable)")
    args = ap.parse_args()

    index = UserIndex(args.shard_dir)
    sampler = DynamicBatchSampler(index, token_budget=args.token_budget, seed=args.seed)
    per_user = sampler.n_tokens + 1  # +1 for the [USR] slot, as _plan counts it
    budget = args.token_budget

    print(f"users: {per_user.size:,}   token_budget: {budget:,}")
    qs = [50, 90, 99, 99.9, 99.99, 100]
    pct = np.percentile(per_user, qs)
    print("per-user tokens: " + "  ".join(f"p{q}={int(v):,}" for q, v in zip(qs, pct)))
    over = int((per_user >= budget).sum())
    print(f"users at/over budget: {over:,} ({100 * over / per_user.size:.4f}%) "
          f"-> each becomes a singleton batch of unbounded size")

    for epoch in range(args.epochs):
        tok = _plan_tokens(sampler, epoch)
        n = tok.size
        print(f"\n--- epoch {epoch}: {n:,} batches "
              f"({n // args.world_size:,} steps at world_size={args.world_size}) ---")
        print("batch tokens: " + "  ".join(
            f"p{q}={int(v):,}" for q, v in zip(qs, np.percentile(tok, qs))))
        big = np.nonzero(tok > budget)[0]
        print(f"batches over budget: {big.size:,} ({100 * big.size / n:.4f}%);  "
              f"over 2x: {int((tok > 2 * budget).sum()):,};  "
              f"over 4x: {int((tok > 4 * budget).sum()):,}")
        worst = big[np.argsort(-tok[big])][: args.top]
        if worst.size:
            print(f"worst {worst.size} batches (global idx -> rank/step, 1-based step):")
            for gi in worst:
                r, s = int(gi) % args.world_size, int(gi) // args.world_size + 1
                print(f"    idx {gi:>9,}  {tok[gi]:>8,} tok  {tok[gi] / budget:5.1f}x  "
                      f"rank {r} step {s:,}")
        for step in args.step or []:
            print(f"  step {step:,}:")
            for r in range(args.world_size):
                gi = r + (step - 1) * args.world_size
                if gi < n:
                    flag = "  <-- OVER BUDGET" if tok[gi] > budget else ""
                    print(f"    rank {r}: idx {gi:,}  {tok[gi]:,} tok"
                          f"  {tok[gi] / budget:.2f}x{flag}")
    index.close()


if __name__ == "__main__":
    main()
