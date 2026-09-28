#!/usr/bin/env python3
"""Count packed apply_ids vs labeled Oct–Dec applies.

Loads **ids only** from ``emb/**/*.npz`` (drops each shard after reading),
then ``gc.collect()``, then loads the 2025-10/11/12 labeled table. Does not
touch the frozen model or re-embed.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import byo_applied_oot_probe as oot  # noqa: E402


def coverage_counts(have: set[str], labeled: set[str]) -> dict[str, int]:
    """Set arithmetic for packed ids vs labeled Oct–Dec apply_ids."""
    both = have & labeled
    return {
        "n_embed": len(have),
        "n_labeled": len(labeled),
        "n_labeled_with_embed": len(both),
        "n_labeled_missing": len(labeled - have),
        "n_embed_not_in_label": len(have - labeled),
    }


def main(argv: list[str] | None = None) -> None:
    """Scan ``emb/``, collect, compare to Oct–Dec labels, write JSON."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("logs/applied_oot_probe"))
    ap.add_argument("--labels", type=Path, default=oot.DATA_DIR / "byo_applied_probe" / "labels" / "byapplyid.parquet")
    ap.add_argument("--kept", type=Path, default=oot.DATA_DIR / "byo_applied_tmp" / "kept_applies.parquet")
    ap.add_argument("--label-col", dest="label_col", default=oot.LABEL_COL)
    args = ap.parse_args(argv)

    emb_root = args.out / "emb"
    files = oot.iter_existing_embed_npz(emb_root)
    oot._log(f"[coverage] npz files={len(files)} under {emb_root}")
    have = oot.collect_embedded_ids(emb_root)
    n_have = len(have)
    oot._log(f"[coverage] unique apply_id with embedding: {n_have:,}")
    gc.collect()
    oot._log("[coverage] gc.collect() after embedding ids")

    labeled_df = oot.load_oot_labeled(args.labels, args.kept, label_col=args.label_col)
    labeled = set(labeled_df["user_id"].astype(str))
    counts = coverage_counts(have, labeled)
    months = (
        labeled_df.groupby(labeled_df["month"].astype(str))["user_id"]
        .agg(n="size", n_with=lambda s: int(s.astype(str).isin(have).sum()))
        .reset_index()
    )
    by_month = []
    for rec in months.itertuples(index=False):
        n = int(rec.n)
        n_with = int(rec.n_with)
        by_month.append({
            "month": str(rec.month), "n_labeled": n,
            "n_with_embed": n_with, "n_missing": n - n_with,
        })

    payload = {**counts, "by_month": by_month, "emb_root": str(emb_root), "n_npz": len(files)}
    path = args.out / "embed_coverage.json"
    path.write_text(json.dumps(payload, indent=2) + "\n")
    oot._log(json.dumps(payload, indent=2))
    oot._log(
        f"[coverage] labeled missing embed: {counts['n_labeled_missing']:,} / "
        f"{counts['n_labeled']:,}"
    )
    oot._log(f"→ {path}")


if __name__ == "__main__":
    main()
