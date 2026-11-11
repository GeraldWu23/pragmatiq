#!/usr/bin/env python3
"""Experiment-7 full prepare: apply_id sequences, person-holdout probe.

Same rules as notebook 7 ``# Sample preprocess``. Writes::

    <out-root>/byo_applied_train/{events,profiles}.parquet
    <out-root>/byo_applied_probe/{events,profiles}.parquet
    <out-root>/byo_applied_{train,probe}/labels/byapplyid.parquet

Events are hashed by person id into buckets, scattered by many processes
(one slice of row groups each), then each bucket is remapped / joined /
time-cut / sorted independently. Users never straddle buckets, so concat
keeps ``(user_id, ts)`` adjacent.

Example::

    python scripts/byo_applied_prepare.py --n-procs 96 --n-buckets 512
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from byo_preprocess import (  # noqa: E402
    EVENTS_SCHEMA,
    PROFILES_SCHEMA,
    events_df_to_arrow,
    profiles_df_to_arrow,
)

DATA_DIR = Path("/ldata/share_data/pragmatiq")
EVENTS_PATH = DATA_DIR / "events_v2_20260831.parquet"
PROFILES_PATH = DATA_DIR / "profiles_byapplyid_20260831.parquet"
LABELS_PATH = DATA_DIR / "labels_byapplyid_20260831.parquet"
UID_0811 = ("events_0811.parquet", "profiles_0811.parquet")

ALLOWED_SOURCES = ("transaction", "app", "trading", "communication")
SOURCE_MAP: dict[str, str] = {
    "action": "app",
    "apply": "communication",
    "repay": "transaction",
    "adj_limit": "communication",
    "app_install": "app",
    "kefu": "communication",
    "vip": "trading",
}
FIELD_KEY_MAP: dict[str, dict[str, str]] = {
    "kefu": {
        "title1": "archive_title1",
        "title2": "archive_title2",
        "title3": "archive_title3",
    },
    "apply": {},
}
DROP_EVENT_KEYS = frozenset({"apply_id", "xy_user_id", "plan_date", "user_id", "xy_business_type"})
PROBE_AFTER = pd.Timestamp("2025-09-30")
ALL_PHASES = ("keep", "profiles", "labels", "scatter", "transform", "concat")
SPLITS = ("train", "probe")
_MAP_STR = pa.map_(pa.string(), pa.string())


def _log(msg: str) -> None:
    tqdm.write(msg)


def as_pairs(fields: Any) -> list[tuple[str, str]]:
    if fields is None or (isinstance(fields, float) and np.isnan(fields)):
        return []
    if isinstance(fields, Mapping):
        return [(str(k), "" if v is None else str(v)) for k, v in fields.items()]
    return [(str(k), "" if v is None else str(v)) for k, v in fields]


def raw_source(src: Any, fields: Any) -> str:
    for k, v in as_pairs(fields):
        if str(k) == "xy_business_type" and v not in (None, ""):
            return str(v)
    return str(src)


def remap_event(src: Any, fields: Any) -> tuple[str, list[tuple[str, str]]]:
    """SOURCE_MAP + FIELD_KEY_MAP + drop identity keys; keep original in xy_business_type."""
    orig = raw_source(src, fields)
    key_map = FIELD_KEY_MAP.get(orig) or {}
    out: list[tuple[str, str]] = []
    for k, v in as_pairs(fields):
        k = str(k)
        if k in DROP_EVENT_KEYS:
            continue
        nk = key_map.get(k, k)
        out.append((nk, "" if v is None else str(v)))
    out.append(("xy_business_type", orig))
    mapped = SOURCE_MAP.get(orig, orig)
    return mapped, out


def bucket_codes(uids: pd.Series, n_buckets: int) -> np.ndarray:
    """Stable person-id hash → ``[0, n_buckets)``."""
    h = pd.util.hash_pandas_object(uids.astype(str), index=False).to_numpy()
    return (h % np.uint64(n_buckets)).astype(np.int32)


def pick_kept(
    profiles: pd.DataFrame,
    labeled_ids: set[str],
    *,
    apply_after: pd.Timestamp | None = None,
    apply_before: pd.Timestamp | None = None,
    labeled_only: bool = False,
) -> pd.DataFrame:
    """Probe = all applies after cutoff; train = one apply per remaining person.

    ``apply_after`` / ``apply_before`` are exclusive bounds on the normalized
    apply day, applied before the probe cutoff. Defaults leave the full
    profile table in place. ``labeled_only`` drops applies with no label, so a
    re-embedding of a labeled cohort does not pay for tokenizing unlabeled
    users; it is applied last, after the split, so the person partitioning is
    unchanged.
    """
    pr = profiles.dropna(subset=["apply_id", "xy_user_id", "apply_date"]).copy()
    pr["apply_id"] = pr["apply_id"].astype(str)
    pr["xy_user_id"] = pr["xy_user_id"].astype(str)
    pr["apply_date"] = pd.to_datetime(pr["apply_date"], errors="coerce")
    pr = pr.dropna(subset=["apply_date"])
    pr["apply_day"] = pr["apply_date"].dt.normalize()
    if apply_after is not None:
        pr = pr.loc[pr["apply_day"] > pd.Timestamp(apply_after)].copy()
    if apply_before is not None:
        pr = pr.loc[pr["apply_day"] < pd.Timestamp(apply_before)].copy()
    pr["has_label"] = pr["apply_id"].isin(labeled_ids)

    probe = pr.loc[pr["apply_day"] > PROBE_AFTER].copy()
    probe_uids = set(probe["xy_user_id"])
    train_pool = pr.loc[~pr["xy_user_id"].isin(probe_uids)].copy()
    train_pool = train_pool.sort_values(
        ["xy_user_id", "has_label", "apply_day", "apply_id"], kind="mergesort",
    )
    train = train_pool.groupby("xy_user_id", sort=False).tail(1)
    kept = pd.concat(
        [probe.assign(split="probe"), train.assign(split="train")],
        ignore_index=True,
    )
    if set(probe["xy_user_id"]) & set(train["xy_user_id"]):
        raise RuntimeError("train/probe xy_user_id overlap")
    if labeled_only:
        kept = kept.loc[kept["has_label"]].reset_index(drop=True)
    return kept


def attach_events(events: pd.DataFrame, kept: pd.DataFrame) -> pd.DataFrame:
    """Join person events onto kept applies; keep ``ts < apply_date``."""
    ev = events.copy()
    if "xy_user_id" not in ev.columns:
        ev = ev.rename(columns={"user_id": "xy_user_id"})
    ev["xy_user_id"] = ev["xy_user_id"].astype(str)
    ev["ts"] = pd.to_datetime(ev["ts"], errors="coerce")
    ev = ev.dropna(subset=["ts", "xy_user_id"])
    srcs = ev["source"].tolist()
    fields = ev["fields"].tolist()
    new_src: list[str] = []
    new_fields: list[list[tuple[str, str]]] = []
    for s, f in zip(srcs, fields):
        ms, mf = remap_event(s, f)
        new_src.append(ms)
        new_fields.append(mf)
    ev = ev.assign(source=new_src, fields=new_fields)
    bad = set(ev["source"].astype(str).unique()) - set(ALLOWED_SOURCES)
    if bad:
        raise KeyError(f"unmapped source after SOURCE_MAP: {sorted(bad)}")
    kept_s = kept[["xy_user_id", "apply_id", "apply_date", "split"]].copy()
    kept_s["xy_user_id"] = kept_s["xy_user_id"].astype(str)
    ev = ev.merge(kept_s, on="xy_user_id", how="inner")
    ev = ev.loc[ev["ts"] < ev["apply_date"]].copy()
    ev["user_id"] = ev["apply_id"].astype(str)
    return ev.sort_values(["user_id", "ts"], kind="mergesort").reset_index(drop=True)


def load_labeled_ids(labels_path: Path) -> set[str]:
    table = pq.read_table(labels_path, columns=["apply_id"])
    ids = set(table.column("apply_id").cast(pa.string()).to_pylist())
    ids.discard(None)
    ids.discard("")
    return ids


def phase_keep(
    profiles_path: Path,
    labels_path: Path,
    out_root: Path,
    *,
    n_buckets: int,
    batch_size: int,
    apply_after: pd.Timestamp | None = None,
    apply_before: pd.Timestamp | None = None,
    labeled_only: bool = False,
) -> dict[str, Any]:
    _log(f"[keep] labels {labels_path}")
    labeled = load_labeled_ids(labels_path)
    _log(f"[keep] labeled apply_id {len(labeled):,}")

    pf = pq.ParquetFile(profiles_path)
    cols = [c for c in ("apply_id", "xy_user_id", "apply_date", "as_of") if c in pf.schema_arrow.names]
    parts: list[pd.DataFrame] = []
    for batch in tqdm(
        pf.iter_batches(columns=cols, batch_size=batch_size),
        total=max(1, (pf.metadata.num_rows + batch_size - 1) // batch_size),
        desc="scan profile ids", mininterval=1.0,
    ):
        parts.append(pa.Table.from_batches([batch]).to_pandas())
    pr = pd.concat(parts, ignore_index=True)
    del parts
    kept = pick_kept(
        pr, labeled, apply_after=apply_after, apply_before=apply_before, labeled_only=labeled_only,
    )
    kept["bucket"] = bucket_codes(kept["xy_user_id"], n_buckets)

    out_root.mkdir(parents=True, exist_ok=True)
    tmp = out_root / "byo_applied_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    kept_path = tmp / "kept_applies.parquet"
    t = pa.table({
        "apply_id": kept["apply_id"].astype(str).tolist(),
        "xy_user_id": kept["xy_user_id"].astype(str).tolist(),
        "apply_date": pa.Array.from_pandas(kept["apply_date"]).cast(pa.timestamp("us")),
        "split": kept["split"].astype(str).tolist(),
        "has_label": kept["has_label"].astype(bool).tolist(),
        "bucket": pa.array(kept["bucket"].to_numpy(), type=pa.int32()),
    })
    pq.write_table(t, kept_path, compression="zstd")
    for b, g in kept.groupby("bucket", sort=True):
        pq.write_table(
            pa.table({
                "apply_id": g["apply_id"].astype(str).tolist(),
                "xy_user_id": g["xy_user_id"].astype(str).tolist(),
                "apply_date": pa.Array.from_pandas(g["apply_date"]).cast(pa.timestamp("us")),
                "split": g["split"].astype(str).tolist(),
            }),
            tmp / f"kept_bucket{int(b):04d}.parquet",
            compression="zstd",
        )

    stats = {
        "n_profile_rows": int(len(pr)),
        "n_labeled_file": len(labeled),
        "n_kept": int(len(kept)),
        "n_probe": int((kept["split"] == "probe").sum()),
        "n_train": int((kept["split"] == "train").sum()),
        "n_probe_user": int(kept.loc[kept["split"] == "probe", "xy_user_id"].nunique()),
        "n_train_user": int(kept.loc[kept["split"] == "train", "xy_user_id"].nunique()),
        "n_probe_labeled": int(kept.loc[kept["split"] == "probe", "has_label"].sum()),
        "n_train_labeled": int(kept.loc[kept["split"] == "train", "has_label"].sum()),
        "uid_overlap": 0,
        "apply_after": None if apply_after is None else str(pd.Timestamp(apply_after).date()),
        "apply_before": None if apply_before is None else str(pd.Timestamp(apply_before).date()),
        "labeled_only": bool(labeled_only),
        "kept_path": str(kept_path),
    }
    (out_root / "applied_keep_manifest.json").write_text(json.dumps(stats, indent=2) + "\n")
    _log(f"[keep] {json.dumps(stats)}")
    return stats


def _profile_slice(args: tuple[str, str, str, int, int, int, int]) -> dict[str, int]:
    """One worker: a slice of profile row groups → tmp profile parts."""
    profiles_path, kept_path, tmp_root, rg0, rg1, worker, row_group_size = args
    kept = pq.read_table(kept_path, columns=["apply_id", "split", "apply_date"])
    keep_ids = kept.column("apply_id").cast(pa.string())
    kept_df = pa.table({
        "apply_id": keep_ids,
        "split": kept.column("split"),
        "apply_date_kept": kept.column("apply_date"),
    }).to_pandas()
    pf = pq.ParquetFile(profiles_path)
    out_dir = Path(tmp_root) / "profile_parts" / f"w{worker:03d}"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    writers: dict[str, pq.ParquetWriter] = {}
    counts = {s: 0 for s in SPLITS}
    try:
        for i in range(rg0, rg1):
            t = pf.read_row_group(i)
            aid = t.column("apply_id")
            if not pa.types.is_string(aid.type) and not pa.types.is_large_string(aid.type):
                aid = aid.cast(pa.string())
                t = t.append_column("_aid", aid)
                key = "_aid"
            else:
                key = "apply_id"
            t = t.filter(pc.is_in(t.column(key), value_set=keep_ids))
            if t.num_rows == 0:
                continue
            df = t.to_pandas()
            df["user_id"] = df[key].astype(str)
            df = df.merge(kept_df, left_on="user_id", right_on="apply_id", how="inner")
            if df.empty:
                continue
            if "as_of" not in df.columns:
                df["as_of"] = pd.NaT
            df["as_of"] = pd.to_datetime(df["as_of"], errors="coerce")
            df["as_of"] = df["as_of"].fillna(pd.to_datetime(df["apply_date_kept"], errors="coerce"))
            if "attributes" not in df.columns:
                df["attributes"] = [[] for _ in range(len(df))]
            if "lifelong" not in df.columns:
                df["lifelong"] = [[] for _ in range(len(df))]
            table = profiles_df_to_arrow(df, progress=False)
            splits = df["split"].astype(str).to_numpy()
            for s in SPLITS:
                idx = np.flatnonzero(splits == s)
                if idx.size == 0:
                    continue
                if s not in writers:
                    writers[s] = pq.ParquetWriter(
                        out_dir / f"{s}.parquet", PROFILES_SCHEMA, compression="zstd",
                    )
                writers[s].write_table(table.take(pa.array(idx)), row_group_size=row_group_size)
                counts[s] += int(idx.size)
    finally:
        for w in writers.values():
            w.close()
    return counts


def phase_profiles(
    profiles_path: Path,
    out_root: Path,
    *,
    n_procs: int,
    row_group_size: int,
) -> dict[str, Any]:
    """Filter + cast profiles in parallel over row groups (keep already finished)."""
    tmp = out_root / "byo_applied_tmp"
    kept_path = tmp / "kept_applies.parquet"
    if not kept_path.exists():
        raise FileNotFoundError(f"{kept_path}; run --phases keep first")
    parts_root = tmp / "profile_parts"
    if parts_root.exists():
        shutil.rmtree(parts_root)
    parts_root.mkdir(parents=True)

    pf = pq.ParquetFile(profiles_path)
    n_rg = pf.metadata.num_row_groups
    n_procs = max(1, min(n_procs, n_rg))
    edges = np.linspace(0, n_rg, n_procs + 1, dtype=int)
    tasks = [
        (str(profiles_path), str(kept_path), str(tmp), int(edges[i]), int(edges[i + 1]), i, row_group_size)
        for i in range(n_procs) if edges[i + 1] > edges[i]
    ]
    _log(f"[profiles] {n_rg} row groups on {len(tasks)} procs")
    t0 = time.time()
    counts = {s: 0 for s in SPLITS}
    with ProcessPoolExecutor(max_workers=len(tasks)) as ex:
        for res in tqdm(ex.map(_profile_slice, tasks), total=len(tasks),
                        desc="profiles", mininterval=1.0):
            for s in SPLITS:
                counts[s] += int(res.get(s, 0))

    for split in SPLITS:
        out_dir = out_root / f"byo_applied_{split}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "profiles.parquet"
        files = sorted((tmp / "profile_parts").glob(f"w*/{split}.parquet"))
        writer = pq.ParquetWriter(out_path, PROFILES_SCHEMA, compression="zstd")
        try:
            for f in files:
                pf_out = pq.ParquetFile(f)
                for i in range(pf_out.num_row_groups):
                    writer.write_table(pf_out.read_row_group(i), row_group_size=row_group_size)
        finally:
            writer.close()
    _log(f"[profiles] train {counts['train']:,} probe {counts['probe']:,} "
         f"in {time.time() - t0:.1f}s")
    return counts


def phase_labels(labels_path: Path, out_root: Path) -> dict[str, Any]:
    kept = pq.read_table(
        out_root / "byo_applied_tmp" / "kept_applies.parquet",
        columns=["apply_id", "apply_date", "split"],
    ).to_pandas().rename(columns={"apply_date": "eval_ts"})
    lab = pq.read_table(labels_path).to_pandas()
    lab["apply_id"] = lab["apply_id"].astype(str)
    merged = lab.merge(kept, on="apply_id", how="inner")
    merged["user_id"] = merged["apply_id"].astype(str)
    extra = [c for c in merged.columns if c.startswith("if_")]
    out_stats = {}
    for split, g in merged.groupby("split", sort=False):
        d = out_root / f"byo_applied_{split}" / "labels"
        d.mkdir(parents=True, exist_ok=True)
        arrays = [
            pa.array(g["user_id"].tolist(), type=pa.string()),
            pa.Array.from_pandas(pd.to_datetime(g["eval_ts"])).cast(pa.timestamp("us")),
        ]
        names = ["user_id", "eval_ts"]
        for c in extra:
            arrays.append(pa.array(g[c].to_numpy()))
            names.append(c)
        pq.write_table(pa.table(dict(zip(names, arrays))), d / "byapplyid.parquet", compression="zstd")
        out_stats[str(split)] = int(len(g))
        _log(f"[labels] {split} {len(g):,}")
    return out_stats


def _scatter_slice(args: tuple[str, str, int, int, int, int]) -> dict[str, int]:
    events_path, tmp_root, rg0, rg1, n_buckets, worker = args
    pf = pq.ParquetFile(events_path)
    names = pf.schema_arrow.names
    uid_col = "user_id" if "user_id" in names else "xy_user_id"
    n_in = n_out = 0
    writers: dict[int, pq.ParquetWriter] = {}
    out_dir = Path(tmp_root) / "scatter" / f"w{worker:03d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        for i in range(rg0, rg1):
            t = pf.read_row_group(i)
            n_in += t.num_rows
            df = t.to_pandas()
            codes = bucket_codes(df[uid_col], n_buckets)
            for b in np.unique(codes):
                part = df.loc[codes == b]
                if part.empty:
                    continue
                table = pa.Table.from_pandas(part, preserve_index=False)
                if b not in writers:
                    writers[b] = pq.ParquetWriter(
                        out_dir / f"bucket{int(b):04d}.parquet", table.schema, compression="zstd",
                    )
                writers[b].write_table(table)
                n_out += len(part)
    finally:
        for w in writers.values():
            w.close()
    return {"worker": worker, "row_groups": rg1 - rg0, "rows_in": n_in, "rows_out": n_out}


def phase_scatter(
    events_path: Path, out_root: Path, *, n_buckets: int, n_procs: int,
) -> dict[str, Any]:
    pf = pq.ParquetFile(events_path)
    n_rg = pf.metadata.num_row_groups
    tmp = out_root / "byo_applied_tmp"
    scatter_root = tmp / "scatter"
    if scatter_root.exists():
        shutil.rmtree(scatter_root)
    scatter_root.mkdir(parents=True)
    n_procs = min(n_procs, n_rg)
    edges = np.linspace(0, n_rg, n_procs + 1, dtype=int)
    tasks = [
        (str(events_path), str(tmp), int(edges[i]), int(edges[i + 1]), n_buckets, i)
        for i in range(n_procs) if edges[i + 1] > edges[i]
    ]
    _log(f"[scatter] {n_rg} row groups on {len(tasks)} procs, {n_buckets} buckets")
    t0 = time.time()
    rows_in = rows_out = 0
    with ProcessPoolExecutor(max_workers=len(tasks)) as ex:
        for res in tqdm(ex.map(_scatter_slice, tasks), total=len(tasks),
                        desc="scatter", mininterval=2.0):
            rows_in += res["rows_in"]
            rows_out += res["rows_out"]
    stats = {"rows_in": rows_in, "rows_out": rows_out, "n_procs": len(tasks),
             "elapsed_sec": round(time.time() - t0, 1)}
    _log(f"[scatter] {stats}")
    return stats


def _transform_bucket(args: tuple[str, str, int, int]) -> dict[str, Any]:
    tmp_root, bucket, row_group_size, _n_buckets = args
    tmp = Path(tmp_root)
    kept_path = tmp / f"kept_bucket{bucket:04d}.parquet"
    if not kept_path.exists():
        return {"bucket": bucket, "rows": 0, "train": 0, "probe": 0}
    kept = pq.read_table(kept_path).to_pandas()
    parts = sorted((tmp / "scatter").glob(f"w*/bucket{bucket:04d}.parquet"))
    if not parts:
        return {"bucket": bucket, "rows": 0, "train": 0, "probe": 0}
    ev = ds.dataset(parts, format="parquet").to_table().to_pandas()
    out = attach_events(ev, kept)
    counts = {}
    for split in SPLITS:
        sub = out.loc[out["split"] == split]
        dest = tmp / "sorted" / split
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / f"bucket{bucket:04d}.parquet"
        if sub.empty:
            counts[split] = 0
            continue
        pq.write_table(
            events_df_to_arrow(sub, progress=False), path,
            compression="zstd", row_group_size=row_group_size,
        )
        counts[split] = int(len(sub))
    return {"bucket": bucket, "rows": int(len(out)), **counts}


def phase_transform(out_root: Path, *, n_buckets: int, n_procs: int, row_group_size: int) -> dict[str, Any]:
    tmp = out_root / "byo_applied_tmp"
    sorted_root = tmp / "sorted"
    if sorted_root.exists():
        shutil.rmtree(sorted_root)
    tasks = [(str(tmp), b, row_group_size, n_buckets) for b in range(n_buckets)]
    _log(f"[transform] {n_buckets} buckets on {n_procs} procs")
    t0 = time.time()
    tot = {s: 0 for s in SPLITS}
    with ProcessPoolExecutor(max_workers=n_procs) as ex:
        for res in tqdm(ex.map(_transform_bucket, tasks), total=len(tasks),
                        desc="transform", mininterval=1.0):
            for s in SPLITS:
                tot[s] += int(res.get(s, 0))
    stats = {**tot, "elapsed_sec": round(time.time() - t0, 1)}
    _log(f"[transform] {stats}")
    return stats


def phase_concat(out_root: Path, *, row_group_size: int) -> dict[str, Any]:
    tmp = out_root / "byo_applied_tmp"
    stats: dict[str, Any] = {}
    for split in SPLITS:
        buckets = sorted((tmp / "sorted" / split).glob("bucket*.parquet"))
        out_dir = out_root / f"byo_applied_{split}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "events.parquet"
        rows = 0
        writer = pq.ParquetWriter(out_path, EVENTS_SCHEMA, compression="zstd")
        try:
            for b in tqdm(buckets, desc=f"concat {split}", mininterval=1.0):
                pf = pq.ParquetFile(b)
                for i in range(pf.num_row_groups):
                    t = pf.read_row_group(i)
                    writer.write_table(t, row_group_size=row_group_size)
                    rows += t.num_rows
        finally:
            writer.close()
        stats[split] = {"rows": rows, "path": str(out_path), "n_files": len(buckets)}
        _log(f"[concat] {split} {rows:,} → {out_path}")
    return stats


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--events", type=Path, default=EVENTS_PATH)
    p.add_argument("--profiles", type=Path, default=PROFILES_PATH)
    p.add_argument("--labels", type=Path, default=LABELS_PATH)
    p.add_argument("--out-root", type=Path, default=DATA_DIR)
    p.add_argument("--phases", default=",".join(ALL_PHASES))
    p.add_argument("--n-procs", type=int, default=96)
    p.add_argument("--n-buckets", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=262_144)
    p.add_argument("--row-group-size", type=int, default=65_536)
    p.add_argument("--apply-after", default=None,
                   help="exclusive lower bound YYYY-MM-DD on apply day, before the probe cutoff")
    p.add_argument("--apply-before", default=None,
                   help="exclusive upper bound YYYY-MM-DD on apply day")
    p.add_argument("--labeled-only", dest="labeled_only", action="store_true",
                   help="keep only applies with a label (split first, then drop unlabeled)")
    args = p.parse_args(argv)
    apply_after = None if args.apply_after is None else pd.Timestamp(args.apply_after)
    apply_before = None if args.apply_before is None else pd.Timestamp(args.apply_before)

    if args.events.name in UID_0811 or args.profiles.name in UID_0811:
        raise ValueError("refusing *_0811")
    phases = [x.strip() for x in args.phases.split(",") if x.strip()]
    unknown = [x for x in phases if x not in ALL_PHASES]
    if unknown:
        raise ValueError(f"unknown phases {unknown}; allowed {ALL_PHASES}")

    t0 = time.time()
    stats: dict[str, Any] = {"phases": phases}
    if "keep" in phases:
        stats["keep"] = phase_keep(
            args.profiles, args.labels, args.out_root,
            n_buckets=args.n_buckets, batch_size=args.batch_size,
            apply_after=apply_after, apply_before=apply_before,
            labeled_only=args.labeled_only,
        )
    if "profiles" in phases:
        stats["profiles"] = phase_profiles(
            args.profiles, args.out_root,
            n_procs=args.n_procs, row_group_size=args.row_group_size,
        )
    if "labels" in phases:
        stats["labels"] = phase_labels(args.labels, args.out_root)
    if "scatter" in phases:
        stats["scatter"] = phase_scatter(
            args.events, args.out_root, n_buckets=args.n_buckets, n_procs=args.n_procs,
        )
    if "transform" in phases:
        stats["transform"] = phase_transform(
            args.out_root, n_buckets=args.n_buckets, n_procs=args.n_procs,
            row_group_size=args.row_group_size,
        )
    if "concat" in phases:
        stats["concat"] = phase_concat(args.out_root, row_group_size=args.row_group_size)
    stats["elapsed_sec"] = round(time.time() - t0, 1)
    man = args.out_root / "applied_prepare_manifest.json"
    man.write_text(json.dumps(stats, indent=2, default=str) + "\n")
    _log(f"[done] {man} {stats['elapsed_sec']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
