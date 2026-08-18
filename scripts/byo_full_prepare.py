#!/usr/bin/env python3
"""Full-scale BYO preparation: user-level train/eval split + streaming preprocess.

Turns the raw ``*_0811`` exports (40M users / 2.28B events) into two dataset
directories that satisfy the pragmatiq contract::

    <out-root>/byo_full_train/{events.parquet,profiles.parquet}
    <out-root>/byo_full_eval/{events.parquet,profiles.parquet}

Why buckets instead of one big sort: ``validate``/``tokenize`` only require each
user's rows to be *adjacent* (and ts-ascending within the user), not a globally
sorted ``user_id``. Hashing every user into one bucket therefore lets each bucket
be sorted independently in RAM and simply concatenated — no 2.28B-row global sort.

Phases (``--phases`` re-runs a subset; each is idempotent):

``split``      read profile user_ids, assign train/eval + bucket, persist id lists.
``scatter``    one streaming pass over events → ``tmp/<split>/bucket<b>/part-*.parquet``.
``transform``  per bucket (process pool): apply :class:`ByoPreprocessor`, sort by
               ``(user_id, ts)``, write ``tmp/<split>/sorted/bucket<b>.parquet``.
``concat``     append sorted buckets into one ``events.parquet`` per split.
``profiles``   streaming profile transform + split into ``profiles.parquet``.

Example::

    python scripts/byo_full_prepare.py \
        --events /ldata/share_data/pragmatiq/events_0811.parquet \
        --profiles /ldata/share_data/pragmatiq/profiles_0811.parquet \
        --out-root /ldata/share_data/pragmatiq --n-eval 1000000 --n-procs 32
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from byo_preprocess import (  # noqa: E402
    EVENTS_SCHEMA,
    PROFILES_SCHEMA,
    ByoPreprocessor,
    events_df_to_arrow,
    profiles_df_to_arrow,
)

ALL_PHASES = ("split", "scatter", "transform", "concat", "profiles")
SPLITS = ("train", "eval")


def _log(msg: str) -> None:
    tqdm.write(msg)


# ---------------------------------------------------------------------------
# phase: split
# ---------------------------------------------------------------------------


def assign_split(
    profiles_path: Path,
    out_root: Path,
    *,
    n_eval: int,
    n_buckets: int,
    seed: int,
    batch_size: int,
) -> dict[str, Any]:
    """Assign every profiled user to a split and a bucket; persist the id lists.

    The eval users are an exact-size random sample (seeded permutation of the
    sorted unique ids), so the split is reproducible from ``seed`` alone and
    independent of file order.
    """
    _log(f"[split] reading user_id from {profiles_path}")
    pf = pq.ParquetFile(profiles_path)
    col = "xy_user_id" if "xy_user_id" in pf.schema_arrow.names else "user_id"
    parts: list[np.ndarray] = []
    for batch in tqdm(
        pf.iter_batches(batch_size=batch_size, columns=[col]),
        total=(pf.metadata.num_rows + batch_size - 1) // batch_size,
        desc="scan profile ids",
        mininterval=1.0,
        dynamic_ncols=True,
    ):
        parts.append(batch.column(0).to_numpy(zero_copy_only=False).astype(str))
    uids = np.unique(np.concatenate(parts))  # unique + sorted => order-independent
    del parts
    n_users = int(uids.size)
    if n_eval >= n_users:
        raise ValueError(f"--n-eval {n_eval} must be < {n_users} profiled users")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_users)
    is_eval = np.zeros(n_users, dtype=bool)
    is_eval[perm[:n_eval]] = True
    bucket = rng.integers(0, n_buckets, size=n_users, dtype=np.uint16)

    out_root.mkdir(parents=True, exist_ok=True)
    for split, mask in (("train", ~is_eval), ("eval", is_eval)):
        path = out_root / f"user_ids_{split}.parquet"
        pq.write_table(
            pa.table({"user_id": pa.array(uids[mask], type=pa.string()),
                      "bucket": pa.array(bucket[mask], type=pa.uint16())}),
            path, compression="zstd",
        )
        _log(f"[split] {split}: {int(mask.sum()):,} users → {path}")
    stats = {"n_users": n_users, "n_eval": n_eval, "n_train": n_users - n_eval,
             "n_buckets": n_buckets, "seed": seed, "id_column": col}
    (out_root / "split_manifest.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def load_assignment(out_root: Path) -> tuple[pd.Index, np.ndarray, np.ndarray]:
    """Load the persisted split as ``(user_index, is_eval, bucket)`` aligned arrays."""
    frames = []
    for split in SPLITS:
        t = pq.read_table(out_root / f"user_ids_{split}.parquet").to_pandas()
        t["is_eval"] = split == "eval"
        frames.append(t)
    df = pd.concat(frames, ignore_index=True).sort_values("user_id", kind="mergesort")
    index = pd.Index(df["user_id"].to_numpy(), name="user_id")
    return index, df["is_eval"].to_numpy(), df["bucket"].to_numpy()


# ---------------------------------------------------------------------------
# phase: scatter
# ---------------------------------------------------------------------------


class BucketScatter:
    """Buffers rows per (split, bucket) and flushes numbered part files.

    Part files instead of long-lived ``ParquetWriter`` handles: 2 splits ×
    hundreds of buckets would sit at the open-file limit, and each flush here is
    one self-contained parquet file that the transform phase reads as a dataset.

    Buckets fill at the same rate under a uniform hash, so per-bucket flushing
    alone would keep ``n_buckets × flush_rows`` rows resident; ``max_buffer_rows``
    caps the total and evicts the largest buffer first.
    """

    def __init__(self, tmp_root: Path, n_buckets: int, flush_rows: int,
                 max_buffer_rows: int) -> None:
        self.tmp_root = tmp_root
        self.n_buckets = n_buckets
        self.flush_rows = flush_rows
        self.max_buffer_rows = max_buffer_rows
        self._buf: dict[tuple[str, int], list[pa.Table]] = {}
        self._rows: dict[tuple[str, int], int] = {}
        self._seq: dict[tuple[str, int], int] = {}
        self._buffered = 0
        self.written = 0

    def _dir(self, split: str, bucket: int) -> Path:
        return self.tmp_root / split / f"bucket{bucket:04d}"

    def add(self, split: str, bucket: int, table: pa.Table) -> None:
        key = (split, bucket)
        self._buf.setdefault(key, []).append(table)
        self._rows[key] = self._rows.get(key, 0) + table.num_rows
        self._buffered += table.num_rows
        if self._rows[key] >= self.flush_rows:
            self._flush(key)
        while self._buffered > self.max_buffer_rows and self._rows:
            self._flush(max(self._rows, key=lambda k: self._rows[k]))

    def _flush(self, key: tuple[str, int]) -> None:
        tables = self._buf.pop(key, None)
        if not tables:
            return
        rows = self._rows.pop(key, 0)
        self._buffered -= rows
        seq = self._seq.get(key, 0)
        self._seq[key] = seq + 1
        d = self._dir(*key)
        d.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.concat_tables(tables), d / f"part-{seq:05d}.parquet",
                       compression="zstd")
        self.written += rows

    def close(self) -> int:
        for key in list(self._buf):
            self._flush(key)
        return self.written


def scatter_events(
    events_path: Path,
    out_root: Path,
    *,
    n_buckets: int,
    batch_size: int,
    flush_rows: int,
    max_buffer_rows: int,
) -> dict[str, Any]:
    """Stream all events into per-(split, bucket) part files; drop unprofiled users."""
    index, is_eval, bucket = load_assignment(out_root)
    _log(f"[scatter] assignment loaded: {len(index):,} users, {n_buckets} buckets")

    tmp_root = out_root / "byo_full_tmp"
    for split in SPLITS:
        if (tmp_root / split).exists():
            shutil.rmtree(tmp_root / split)
    scatter = BucketScatter(tmp_root, n_buckets, flush_rows, max_buffer_rows)

    pf = pq.ParquetFile(events_path)
    total_rows = pf.metadata.num_rows
    n_seen = n_dropped = 0
    t0 = time.time()
    for batch in tqdm(
        pf.iter_batches(batch_size=batch_size),
        total=(total_rows + batch_size - 1) // batch_size,
        desc="scatter events",
        mininterval=2.0,
        dynamic_ncols=True,
    ):
        n_seen += batch.num_rows
        uids = batch.column("user_id").to_numpy(zero_copy_only=False).astype(str)
        pos = index.get_indexer(uids)
        known = pos >= 0
        n_dropped += int((~known).sum())
        table = pa.Table.from_batches([batch])
        # code = bucket, offset by n_buckets for eval users => one groupby key
        code = np.where(known, bucket[pos] + is_eval[pos] * n_buckets, -1)
        order = np.argsort(code, kind="stable")
        code_sorted = code[order]
        edges = np.flatnonzero(np.diff(code_sorted)) + 1
        for lo, hi in zip(np.r_[0, edges], np.r_[edges, code_sorted.size]):
            c = int(code_sorted[lo])
            if c < 0:
                continue
            split = "eval" if c >= n_buckets else "train"
            scatter.add(split, c % n_buckets, table.take(pa.array(order[lo:hi])))
    written = scatter.close()
    stats = {"events_rows": n_seen, "events_kept": written, "events_dropped": n_dropped,
             "elapsed_sec": round(time.time() - t0, 1), "tmp_root": str(tmp_root)}
    _log(f"[scatter] kept {written:,} / {n_seen:,} rows "
         f"({n_dropped:,} dropped: user not in profiles)")
    return stats


# ---------------------------------------------------------------------------
# phase: transform
# ---------------------------------------------------------------------------


def _transform_bucket(args: tuple[str, str, int]) -> dict[str, Any]:
    """Worker: read one raw bucket, apply the BYO rules, sort, write it sorted."""
    in_dir, out_path, row_group_size = Path(args[0]), Path(args[1]), args[2]
    pp = ByoPreprocessor()
    df = ds.dataset(in_dir, format="parquet").to_table().to_pandas()
    df = pp.transform_events(df, sort=False, progress=False)
    df = pp.sort_events(df)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".partial")
    pq.write_table(events_df_to_arrow(df, progress=False), tmp,
                   compression="zstd", row_group_size=row_group_size)
    tmp.replace(out_path)  # rename last => a present file is always complete
    return {"bucket": in_dir.name, "rows": int(len(df)),
            "users": int(df["user_id"].nunique())}


def transform_buckets(
    out_root: Path, *, n_procs: int, row_group_size: int, force: bool
) -> dict[str, Any]:
    """Transform + sort every scattered bucket in a process pool."""
    tmp_root = out_root / "byo_full_tmp"
    tasks: list[tuple[str, str, int]] = []
    for split in SPLITS:
        for d in sorted((tmp_root / split).glob("bucket*")):
            out_path = tmp_root / split / "sorted" / f"{d.name}.parquet"
            if out_path.exists() and not force:
                continue
            tasks.append((str(d), str(out_path), row_group_size))
    if not tasks:
        _log("[transform] nothing to do (all buckets already sorted)")
        return {"buckets": 0}

    _log(f"[transform] {len(tasks)} bucket(s) on {n_procs} process(es)")
    rows = users = 0
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=n_procs) as ex:
        for res in tqdm(ex.map(_transform_bucket, tasks), total=len(tasks),
                        desc="transform buckets", mininterval=1.0, dynamic_ncols=True):
            rows += res["rows"]
            users += res["users"]
    return {"buckets": len(tasks), "rows": rows, "users": users,
            "elapsed_sec": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------------
# phase: concat
# ---------------------------------------------------------------------------


def concat_events(out_root: Path, *, row_group_size: int) -> dict[str, Any]:
    """Concatenate sorted buckets into one ``events.parquet`` per split.

    Users never straddle buckets, so bucket order is irrelevant to the contract:
    the result is user-major with ts-ascending runs, which is what tokenize needs.
    """
    tmp_root = out_root / "byo_full_tmp"
    stats: dict[str, Any] = {}
    for split in SPLITS:
        buckets = sorted((tmp_root / split / "sorted").glob("bucket*.parquet"))
        if not buckets:
            raise FileNotFoundError(f"no sorted buckets for {split}; run --phases transform")
        out_dir = out_root / f"byo_full_{split}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "events.parquet"
        rows = 0
        t0 = time.time()
        writer = pq.ParquetWriter(out_path, EVENTS_SCHEMA, compression="zstd")
        try:
            for b in tqdm(buckets, desc=f"concat {split} events", mininterval=1.0,
                          dynamic_ncols=True):
                pf = pq.ParquetFile(b)
                for i in range(pf.num_row_groups):
                    t = pf.read_row_group(i)
                    writer.write_table(t, row_group_size=row_group_size)
                    rows += t.num_rows
        finally:
            writer.close()
        stats[split] = {"rows": rows, "path": str(out_path), "n_buckets": len(buckets),
                        "elapsed_sec": round(time.time() - t0, 1)}
        _log(f"[concat] {split}: {rows:,} events → {out_path}")
    return stats


# ---------------------------------------------------------------------------
# phase: profiles
# ---------------------------------------------------------------------------


def _flush_profiles(writer: pq.ParquetWriter, frames: list[pd.DataFrame],
                    row_group_size: int) -> int:
    if not frames:
        return 0
    df = pd.concat(frames, ignore_index=True)
    writer.write_table(profiles_df_to_arrow(df, progress=False),
                       row_group_size=row_group_size)
    return len(df)


def transform_profiles(
    profiles_path: Path,
    out_root: Path,
    *,
    batch_size: int,
    flush_rows: int,
    row_group_size: int,
) -> dict[str, Any]:
    """Stream profiles → per-split ``profiles.parquet``, de-duplicated by user_id."""
    index, is_eval, _bucket = load_assignment(out_root)
    seen = np.zeros(len(index), dtype=bool)
    pp = ByoPreprocessor()

    writers: dict[str, pq.ParquetWriter] = {}
    buf: dict[str, list[pd.DataFrame]] = {s: [] for s in SPLITS}
    buffered: dict[str, int] = {s: 0 for s in SPLITS}
    counts: dict[str, int] = {s: 0 for s in SPLITS}
    for split in SPLITS:
        d = out_root / f"byo_full_{split}"
        d.mkdir(parents=True, exist_ok=True)
        writers[split] = pq.ParquetWriter(d / "profiles.parquet", PROFILES_SCHEMA,
                                          compression="zstd")

    pf = pq.ParquetFile(profiles_path)
    total_rows = pf.metadata.num_rows
    n_dup = n_unknown = 0
    t0 = time.time()
    try:
        for batch in tqdm(
            pf.iter_batches(batch_size=batch_size),
            total=(total_rows + batch_size - 1) // batch_size,
            desc="transform profiles",
            mininterval=2.0,
            dynamic_ncols=True,
        ):
            df = pa.Table.from_batches([batch]).to_pandas()
            df = pp.transform_profiles(df, progress=False)
            pos = index.get_indexer(df["user_id"].astype(str).to_numpy())
            keep = (pos >= 0) & ~seen[np.where(pos >= 0, pos, 0)]
            n_unknown += int((pos < 0).sum())
            n_dup += int(((pos >= 0) & ~keep).sum())
            seen[pos[keep]] = True
            df, pos = df[keep], pos[keep]
            for split, mask in (("train", ~is_eval[pos]), ("eval", is_eval[pos])):
                if not mask.any():
                    continue
                part = df[mask]
                buf[split].append(part)
                buffered[split] += len(part)
                if buffered[split] >= flush_rows:
                    counts[split] += _flush_profiles(writers[split], buf[split],
                                                     row_group_size)
                    buf[split], buffered[split] = [], 0
        for split in SPLITS:
            counts[split] += _flush_profiles(writers[split], buf[split], row_group_size)
    finally:
        for w in writers.values():
            w.close()
    _log(f"[profiles] train {counts['train']:,} / eval {counts['eval']:,} rows "
         f"({n_dup:,} duplicate, {n_unknown:,} unassigned)")
    return {"rows": counts, "duplicates": n_dup, "unassigned": n_unknown,
            "elapsed_sec": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_phases(raw: str) -> tuple[str, ...]:
    phases = tuple(p.strip() for p in raw.split(",") if p.strip())
    unknown = [p for p in phases if p not in ALL_PHASES]
    if unknown:
        raise SystemExit(f"unknown phase(s) {unknown}; known: {list(ALL_PHASES)}")
    return phases


def main(argv: Iterable[str] | None = None) -> None:
    """Parse args and run the requested phases, appending to ``prepare_manifest.json``."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", type=Path,
                    default=Path("/ldata/share_data/pragmatiq/events_0811.parquet"))
    ap.add_argument("--profiles", type=Path,
                    default=Path("/ldata/share_data/pragmatiq/profiles_0811.parquet"))
    ap.add_argument("--out-root", type=Path, default=Path("/ldata/share_data/pragmatiq"))
    ap.add_argument("--n-eval", type=int, default=1_000_000, help="Held-out users.")
    ap.add_argument("--n-buckets", type=int, default=128,
                    help="Hash buckets per split. A train bucket is loaded whole by one "
                         "transform worker, so bucket_rows = events / n_buckets bounds "
                         "worker RAM (~1 KB/row in pandas).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-procs", type=int, default=16,
                    help="Transform-phase processes; RAM-bound, not CPU-bound.")
    ap.add_argument("--batch-size", type=int, default=131_072, help="Arrow read batch rows.")
    ap.add_argument("--flush-rows", type=int, default=200_000,
                    help="Rows buffered per bucket before writing a part file.")
    ap.add_argument("--max-buffer-rows", type=int, default=24_000_000,
                    help="Global scatter buffer cap (evicts the largest bucket first).")
    ap.add_argument("--row-group-size", type=int, default=1_000_000,
                    help="Row group rows in the outputs (keeps parallel tokenize happy).")
    ap.add_argument("--phases", type=str, default=",".join(ALL_PHASES))
    ap.add_argument("--force", action="store_true", help="Redo already-sorted buckets.")
    ap.add_argument("--drop-temp", action="store_true",
                    help="Delete byo_full_tmp/ after a successful concat (kept by default "
                         "so concat can be re-run without re-scattering).")
    args = ap.parse_args(list(argv) if argv is not None else None)

    phases = _parse_phases(args.phases)
    out_root: Path = args.out_root
    manifest_path = out_root / "prepare_manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
    manifest["args"] = {k: str(v) for k, v in vars(args).items()}

    if "split" in phases:
        manifest["split"] = assign_split(
            args.profiles, out_root, n_eval=args.n_eval, n_buckets=args.n_buckets,
            seed=args.seed, batch_size=args.batch_size,
        )
    if "scatter" in phases:
        manifest["scatter"] = scatter_events(
            args.events, out_root, n_buckets=args.n_buckets,
            batch_size=args.batch_size, flush_rows=args.flush_rows,
            max_buffer_rows=args.max_buffer_rows,
        )
    if "transform" in phases:
        manifest["transform"] = transform_buckets(
            out_root, n_procs=args.n_procs, row_group_size=args.row_group_size,
            force=args.force,
        )
    if "concat" in phases:
        manifest["concat"] = concat_events(out_root, row_group_size=args.row_group_size)
        if args.drop_temp:
            shutil.rmtree(out_root / "byo_full_tmp", ignore_errors=True)
            _log("[concat] removed byo_full_tmp/")
    if "profiles" in phases:
        manifest["profiles"] = transform_profiles(
            args.profiles, out_root, batch_size=args.batch_size,
            flush_rows=args.flush_rows, row_group_size=args.row_group_size,
        )

    manifest_path.write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    _log(f"[done] {json.dumps({k: v for k, v in manifest.items() if k != 'args'})}")
    _log(f"→ {manifest_path}")


if __name__ == "__main__":
    main()
