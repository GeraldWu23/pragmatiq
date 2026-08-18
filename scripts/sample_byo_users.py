#!/usr/bin/env python3
"""Sample N users from profiles_0811 and stream-filter matching events into shards.

Designed for large parquet on disk (~10–20GB+). Never full-loads either file.
Progress is tqdm-only (no per-batch print spam).

Example (on 3.3, one line)::

    python scripts/sample_byo_users.py --n-users 500000 --out /ldata/share_data/pragmatiq/byo_500k_raw
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tqdm.auto import tqdm


def _log(msg: str) -> None:
    """Single-line status that plays nice with tqdm (no interleaving spam)."""
    tqdm.write(msg)


def _open_parquet(path: Path) -> pq.ParquetFile:
    if not path.exists():
        raise FileNotFoundError(path)
    return pq.ParquetFile(path)


def _profile_uid_column(schema: pa.Schema) -> str:
    names = set(schema.names)
    if "user_id" in names:
        return "user_id"
    if "xy_user_id" in names:
        return "xy_user_id"
    raise KeyError(f"profiles need user_id or xy_user_id; got {schema.names}")


def sample_profiles(
    path: Path,
    n_users: int,
    *,
    seed: int,
    batch_size: int,
    shard_rows: int,
    out_dir: Path,
) -> tuple[pa.Array, int]:
    """Proportional per-batch sample → write profile shards; return uid array + N."""
    pf = _open_parquet(path)
    N = pf.metadata.num_rows
    uid_col = _profile_uid_column(pf.schema_arrow)
    if n_users > N:
        raise ValueError(f"n_users={n_users} > profiles rows={N}")

    rng = np.random.default_rng(seed)
    parts: list[pa.Table] = []
    n_batches = max(1, (N + batch_size - 1) // batch_size)
    _log(f"[profiles] path={path} rows={N:,} uid_col={uid_col} sample={n_users:,}")

    for batch in tqdm(
        pf.iter_batches(batch_size=batch_size),
        total=n_batches,
        desc="sample profiles",
        mininterval=1.0,
        dynamic_ncols=True,
    ):
        t = pa.Table.from_batches([batch])
        n = t.num_rows
        take = min(n, max(0, int(round(n_users * n / N))))
        if take == 0:
            continue
        idx = np.sort(rng.choice(n, size=take, replace=False))
        parts.append(t.take(pa.array(idx)))

    table = pa.concat_tables(parts)
    if table.num_rows > n_users:
        keep = np.sort(rng.choice(table.num_rows, size=n_users, replace=False))
        table = table.take(pa.array(keep))

    # Normalize id column name for downstream contract.
    if uid_col != "user_id":
        names = ["user_id" if c == uid_col else c for c in table.column_names]
        table = table.rename_columns(names)

    uids = table.column("user_id").combine_chunks()
    if uids.null_count:
        raise ValueError("sampled profiles contain null user_id")
    # Drop duplicate users if any (keep first occurrence).
    if len(pc.unique(uids)) < len(uids):
        seen: set[str] = set()
        keep_idx: list[int] = []
        for i, u in enumerate(uids.to_pylist()):
            if u in seen:
                continue
            seen.add(u)
            keep_idx.append(i)
        table = table.take(pa.array(keep_idx))
        uids = table.column("user_id").combine_chunks()
        _log(f"[profiles] dropped duplicate users → {len(uids):,}")

    prof_dir = out_dir / "profiles"
    prof_dir.mkdir(parents=True, exist_ok=True)
    _write_table_shards(table, prof_dir, prefix="part", shard_rows=shard_rows, desc="write profiles")
    _log(f"[profiles] wrote {table.num_rows:,} rows → {prof_dir}")
    return uids, N


def _write_table_shards(
    table: pa.Table,
    out_dir: Path,
    *,
    prefix: str,
    shard_rows: int,
    desc: str,
) -> int:
    """Split an in-memory table into parquet shards; return shard count."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n = table.num_rows
    n_shards = max(1, (n + shard_rows - 1) // shard_rows)
    for i in tqdm(
        range(n_shards),
        total=n_shards,
        desc=desc,
        mininterval=0.5,
        dynamic_ncols=True,
    ):
        start = i * shard_rows
        chunk = table.slice(start, min(shard_rows, n - start))
        path = out_dir / f"{prefix}-{i:05d}.parquet"
        pq.write_table(chunk, path, compression="zstd")
    return n_shards


class ShardWriter:
    """Buffer filtered batches and flush to numbered parquet shards."""

    def __init__(self, out_dir: Path, *, prefix: str, shard_rows: int):
        self.out_dir = out_dir
        self.prefix = prefix
        self.shard_rows = shard_rows
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._buf: list[pa.Table] = []
        self._buf_rows = 0
        self._shard_idx = 0
        self.total_rows = 0
        self.total_shards = 0

    def write_table(self, table: pa.Table) -> None:
        if table.num_rows == 0:
            return
        self._buf.append(table)
        self._buf_rows += table.num_rows
        self.total_rows += table.num_rows
        while self._buf_rows >= self.shard_rows:
            self._flush_one_shard()

    def _flush_one_shard(self) -> None:
        if not self._buf:
            return
        merged = pa.concat_tables(self._buf)
        take = min(self.shard_rows, merged.num_rows)
        head = merged.slice(0, take)
        tail = merged.slice(take)
        path = self.out_dir / f"{self.prefix}-{self._shard_idx:05d}.parquet"
        pq.write_table(head, path, compression="zstd")
        self._shard_idx += 1
        self.total_shards += 1
        if tail.num_rows:
            self._buf = [tail]
            self._buf_rows = tail.num_rows
        else:
            self._buf = []
            self._buf_rows = 0

    def close(self) -> None:
        if self._buf_rows and self._buf:
            merged = pa.concat_tables(self._buf)
            path = self.out_dir / f"{self.prefix}-{self._shard_idx:05d}.parquet"
            pq.write_table(merged, path, compression="zstd")
            self._shard_idx += 1
            self.total_shards += 1
            self._buf = []
            self._buf_rows = 0


def filter_events(
    path: Path,
    user_ids: pa.Array,
    *,
    batch_size: int,
    shard_rows: int,
    out_dir: Path,
) -> tuple[int, int, int]:
    """One streaming pass over events; write matching rows as shards."""
    pf = _open_parquet(path)
    N = pf.metadata.num_rows
    if "user_id" not in pf.schema_arrow.names:
        raise KeyError(f"events missing user_id; got {pf.schema_arrow.names}")

    # Dictionary / large string set for pc.is_in
    uid_set = user_ids.combine_chunks() if hasattr(user_ids, "combine_chunks") else user_ids
    n_batches = max(1, (N + batch_size - 1) // batch_size)
    writer = ShardWriter(out_dir / "events", prefix="part", shard_rows=shard_rows)
    kept = 0

    _log(f"[events] path={path} rows={N:,} filter_users={len(uid_set):,}")

    for batch in tqdm(
        pf.iter_batches(batch_size=batch_size),
        total=n_batches,
        desc="filter events",
        mininterval=1.0,
        dynamic_ncols=True,
    ):
        mask = pc.is_in(batch.column("user_id"), value_set=uid_set)
        filtered = batch.filter(mask)
        if filtered.num_rows == 0:
            continue
        kept += filtered.num_rows
        writer.write_table(pa.Table.from_batches([filtered]))

    writer.close()
    _log(f"[events] kept {kept:,} / {N:,} → {writer.total_shards} shards under {out_dir / 'events'}")
    return kept, N, writer.total_shards


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--events",
        type=Path,
        default=Path("/ldata/share_data/pragmatiq/events_0811.parquet"),
    )
    p.add_argument(
        "--profiles",
        type=Path,
        default=Path("/ldata/share_data/pragmatiq/profiles_0811.parquet"),
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path("/ldata/share_data/pragmatiq/byo_500k_raw"),
        help="Output folder (profiles/ + events/ shards + manifest.json)",
    )
    p.add_argument("--n-users", type=int, default=500_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=65_536)
    p.add_argument(
        "--shard-rows",
        type=int,
        default=2_000_000,
        help="Max rows per output parquet shard",
    )
    args = p.parse_args()

    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)

    user_ids, n_prof_full = sample_profiles(
        args.profiles,
        args.n_users,
        seed=args.seed,
        batch_size=args.batch_size,
        shard_rows=args.shard_rows,
        out_dir=args.out,
    )

    # Persist user id list for reproducibility / joins.
    uid_path = args.out / "user_ids.parquet"
    pq.write_table(pa.table({"user_id": user_ids}), uid_path, compression="zstd")
    _log(f"[users] wrote {len(user_ids):,} ids → {uid_path}")

    n_events_kept, n_events_full, n_event_shards = filter_events(
        args.events,
        user_ids,
        batch_size=args.batch_size,
        shard_rows=args.shard_rows,
        out_dir=args.out,
    )

    manifest = {
        "seed": args.seed,
        "n_users_requested": args.n_users,
        "n_users": len(user_ids),
        "profiles_source": str(args.profiles),
        "events_source": str(args.events),
        "profiles_full_rows": n_prof_full,
        "events_full_rows": n_events_full,
        "events_kept_rows": n_events_kept,
        "events_shards": n_event_shards,
        "batch_size": args.batch_size,
        "shard_rows": args.shard_rows,
        "elapsed_sec": round(time.time() - t0, 1),
        "note": "Raw sample only (no source remap / field drops). Sort + preprocess in a later step.",
    }
    man_path = args.out / "manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2) + "\n")
    _log(f"[done] {json.dumps(manifest)} → {man_path}")


if __name__ == "__main__":
    main()
