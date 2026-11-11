#!/usr/bin/env python3
"""Merge byapplyid label tables that share ``if_P6M2`` but not the full column set.

The 2025 table carries ``if_P2..if_P12`` and the 2026 table only ``if_P2..if_P6``,
so a plain concat produces nulls for the missing columns. Keeping the column
intersection (id columns + every column present in *both* files) avoids writing
empty ``if_*`` columns that downstream code would mistake for real labels.

Example (one physical line when pasting)::

    python scripts/byo_merge_labels.py --inputs a.parquet b.parquet --out merged.parquet
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ID_COLS = ("apply_id", "apply_date", "group", "xy_user_id")


def common_columns(paths: Sequence[Path]) -> list[str]:
    """Columns present in every input, id columns first, then ``if_*`` sorted."""
    per_file = [set(pq.ParquetFile(p).schema_arrow.names) for p in paths]
    shared = set.intersection(*per_file)
    ids = [c for c in ID_COLS if c in shared]
    if "apply_id" not in ids:
        raise SystemExit(f"every input needs apply_id; got {sorted(shared)}")
    return ids + sorted(c for c in shared if c.startswith("if_"))


def merge_labels(paths: Sequence[Path], out: Path) -> dict[str, object]:
    """Concatenate ``paths`` over their shared columns; duplicate ``apply_id`` keeps the first."""
    cols = common_columns(paths)
    tables = [pq.read_table(p, columns=cols) for p in paths]
    for p, t in zip(paths, tables):
        print(f"{p}: {t.num_rows:,} rows, {len(t.schema.names)} shared cols")
    merged = pa.concat_tables([t.cast(tables[0].schema) for t in tables])
    df = merged.to_pandas()
    n_raw = len(df)
    df["apply_id"] = df["apply_id"].astype(str)
    df = df.drop_duplicates("apply_id", keep="first").reset_index(drop=True)
    kept = {c: df[c].notna().sum() for c in cols if c.startswith("if_")}
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), out, compression="zstd")
    stats = {"rows_in": n_raw, "rows_out": len(df), "columns": cols,
             "non_null": {k: int(v) for k, v in kept.items()}, "out": str(out)}
    print(f"wrote {out} rows {len(df):,} (dropped {n_raw - len(df):,} duplicate apply_id)")
    print("non-null per label column:", {k: int(v) for k, v in kept.items()})
    return stats


def main(argv: Sequence[str] | None = None) -> None:
    """Merge the given label parquet files into one."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    merge_labels(args.inputs, args.out)


if __name__ == "__main__":
    main()
