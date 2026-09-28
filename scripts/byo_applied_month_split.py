#!/usr/bin/env python3
"""Split a prepared Experiment-7 train dir by profile ``as_of``.

Fit corpus is ``as_of < 2025-09-01`` (includes earlier years, not only Jan–Aug
2025). September 2025 is the fake OOT and must be tokenized later with
``--tokenizer-dir``, never refit. Rows at or after 2025-10-01 are counted and
left out of both outputs.

Example (one physical line when pasting)::

    python scripts/byo_applied_month_split.py --train-dir /ldata/share_data/pragmatiq/applied_v3/byo_applied_train --out-root /ldata/share_data/pragmatiq/applied_v3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

CUT_AUG = pa.scalar(1_756_684_800_000_000, type=pa.timestamp("us"))  # 2025-09-01 UTC
CUT_OCT = pa.scalar(1_759_276_800_000_000, type=pa.timestamp("us"))  # 2025-10-01 UTC
SPLITS = ("to_aug", "sep2025")


def classify_as_of(as_of: pa.Array) -> pa.Array:
    """Return ``to_aug`` / ``sep2025`` / ``other`` for each timestamp."""
    ts = as_of.cast(pa.timestamp("us"))
    to_aug = pc.less(ts, CUT_AUG)
    sep = pc.and_(pc.greater_equal(ts, CUT_AUG), pc.less(ts, CUT_OCT))
    return pc.if_else(to_aug, "to_aug", pc.if_else(sep, "sep2025", "other"))


def _id_set(table: pa.Table, id_col: str, split: str, labels: pa.Array) -> pa.Array:
    mask = pc.equal(labels, split)
    return pc.unique(table.filter(mask).column(id_col).cast(pa.string()))


def _write_filtered(src: Path, dest: Path, id_col: str, keep: pa.Array) -> int:
    pf = pq.ParquetFile(src)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        dest.unlink()
    writer: pq.ParquetWriter | None = None
    n = 0
    try:
        for i in range(pf.metadata.num_row_groups):
            t = pf.read_row_group(i)
            ids = t.column(id_col).cast(pa.string())
            part = t.filter(pc.is_in(ids, value_set=keep))
            if part.num_rows == 0:
                continue
            if writer is None:
                writer = pq.ParquetWriter(dest, part.schema, compression="zstd")
            writer.write_table(part)
            n += part.num_rows
    finally:
        if writer is not None:
            writer.close()
    if n == 0:
        empty = pf.read_row_group(0).slice(0, 0)
        pq.write_table(empty, dest, compression="zstd")
    return n


def split_train(train_dir: Path, out_root: Path) -> dict[str, int]:
    """Write ``byo_applied_train_{to_aug,sep2025}`` under ``out_root``."""
    profiles_path = train_dir / "profiles.parquet"
    events_path = train_dir / "events.parquet"
    if not profiles_path.exists() or not events_path.exists():
        raise FileNotFoundError(f"need profiles.parquet and events.parquet in {train_dir}")
    profiles = pq.read_table(profiles_path, columns=["user_id", "as_of"])
    labels = classify_as_of(profiles.column("as_of"))
    counts = {name: int(pc.sum(pc.cast(pc.equal(labels, name), pa.int64())).as_py() or 0) for name in ("to_aug", "sep2025", "other")}
    stats: dict[str, int] = dict(counts)
    for split in SPLITS:
        keep = _id_set(profiles, "user_id", split, labels)
        dest = out_root / f"byo_applied_train_{split}"
        stats[f"{split}_profiles"] = _write_filtered(profiles_path, dest / "profiles.parquet", "user_id", keep)
        stats[f"{split}_events"] = _write_filtered(events_path, dest / "events.parquet", "user_id", keep)
        labels_path = train_dir / "labels" / "byapplyid.parquet"
        if labels_path.exists():
            (dest / "labels").mkdir(parents=True, exist_ok=True)
            stats[f"{split}_labels"] = _write_filtered(
                labels_path, dest / "labels" / "byapplyid.parquet", "user_id", keep,
            )
    (out_root / "month_split.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-dir", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    args = p.parse_args(argv)
    stats = split_train(args.train_dir, args.out_root)
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
