#!/usr/bin/env python3
"""Merge /tmp emb_part_*.parquet shards into one embeddings parquet."""
from __future__ import annotations

import argparse
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parts-dir", type=Path, default=Path("/tmp/pragmatiq_emb_parts"))
    p.add_argument("--out", type=Path, default=Path("embeddings_500k.parquet"))
    p.add_argument("--pattern", type=str, default="emb_part_*.parquet")
    args = p.parse_args()

    parts = sorted(args.parts_dir.glob(args.pattern))
    if not parts:
        raise SystemExit(f"no parts matching {args.parts_dir}/{args.pattern}")
    tables = [pq.read_table(path) for path in parts]
    merged = pa.concat_tables(tables)
    # de-dup just in case
    df = merged.to_pandas()
    before = len(df)
    df = df.drop_duplicates(subset=["user_id"], keep="first")
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, args.out)
    print(
        f"merged {len(parts)} parts: {before} -> {len(df)} unique users -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
