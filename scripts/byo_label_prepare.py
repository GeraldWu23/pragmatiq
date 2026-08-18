#!/usr/bin/env python3
"""Turn apply-level labels into user-level label tables + a coverage report.

``labels.parquet`` is keyed by ``apply_id``, but the model represents *users* and
the preprocessed events no longer carry ``apply_id`` (``ByoPreprocessor`` drops
it — it is a second identity key that would blow up the vocabulary). The bridge
has to come from the raw export, where ``apply_id`` sits in ``fields`` on
``source == 'apply'`` rows only.

Phases (``--phases`` runs a subset):

``map``     parallel scan of the raw events for apply rows → ``apply_map.parquet``
            (``apply_id``, ``user_id``, ``ts``): the apply_id → user bridge.
``report``  join labels onto the bridge, print/persist coverage against the
            train/eval user lists, and write user-level label tables.

Run this **before** launching pretraining: if the eval split turns out to hold
too few labeled users, the fix is a different split, which means redoing prepare
and tokenize.

Example::

    python scripts/byo_label_prepare.py --n-procs 16          # both phases
    python scripts/byo_label_prepare.py --phases report --agg last
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Iterable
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

ALL_PHASES = ("map", "report")
APPLY_SOURCE = "apply"  # raw source value that carries apply_id
APPLY_ID_KEY = "apply_id"

MAP_SCHEMA = pa.schema([
    pa.field("apply_id", pa.int64(), nullable=False),
    pa.field("user_id", pa.string(), nullable=False),
    pa.field("ts", pa.timestamp("us"), nullable=False),
])
LABEL_SCHEMA = pa.schema([
    pa.field("user_id", pa.string(), nullable=False),
    pa.field("label", pa.int64(), nullable=False),
    pa.field("eval_ts", pa.timestamp("us"), nullable=False),
])


def _log(msg: str) -> None:
    tqdm.write(msg)


# ---------------------------------------------------------------------------
# phase: map
# ---------------------------------------------------------------------------


def _map_row_groups(args: tuple[str, str, list[int]]) -> dict[str, Any]:
    """Worker: extract (apply_id, user_id, ts) from the apply rows of some row groups."""
    events_path, out_path, row_groups = args[0], Path(args[1]), args[2]
    pf = pq.ParquetFile(events_path)
    ids: list[int] = []
    uids: list[str] = []
    tss: list[Any] = []
    n_apply = n_missing = n_unparsable = 0
    for rg in row_groups:
        table = pf.read_row_group(rg, columns=["user_id", "ts", "source", "fields"])
        table = table.filter(pc.equal(table.column("source"), APPLY_SOURCE))
        if table.num_rows == 0:
            continue
        n_apply += table.num_rows
        u = table.column("user_id").to_pylist()
        t = table.column("ts").to_pylist()
        for uid, ts, row in zip(u, t, table.column("fields").to_pylist()):
            raw = dict(row).get(APPLY_ID_KEY) if row else None
            if raw is None:
                n_missing += 1
                continue
            try:
                ids.append(int(str(raw).strip()))
            except ValueError:
                n_unparsable += 1
                continue
            uids.append(uid)
            tss.append(ts)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"apply_id": pa.array(ids, type=pa.int64()),
                  "user_id": pa.array(uids, type=pa.string()),
                  "ts": pa.array(tss, type=pa.timestamp("us"))}, schema=MAP_SCHEMA),
        out_path, compression="zstd",
    )
    return {"apply_rows": n_apply, "mapped": len(ids),
            "missing_apply_id": n_missing, "unparsable_apply_id": n_unparsable}


def build_apply_map(events_path: Path, out_root: Path, *, n_procs: int) -> dict[str, Any]:
    """Scan the raw events once and write the apply_id → (user_id, ts) bridge."""
    pf = pq.ParquetFile(events_path)
    n_rg = pf.metadata.num_row_groups
    tmp = out_root / "apply_map_tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    chunks = np.array_split(np.arange(n_rg), max(1, min(n_procs * 4, n_rg)))
    tasks = [(str(events_path), str(tmp / f"part-{i:05d}.parquet"), c.tolist())
             for i, c in enumerate(chunks) if len(c)]
    _log(f"[map] {n_rg} row groups → {len(tasks)} task(s) on {n_procs} process(es)")

    totals: dict[str, int] = {"apply_rows": 0, "mapped": 0, "missing_apply_id": 0,
                              "unparsable_apply_id": 0}
    with ProcessPoolExecutor(max_workers=n_procs) as ex:
        for res in tqdm(ex.map(_map_row_groups, tasks), total=len(tasks),
                        desc="scan apply rows", mininterval=1.0, dynamic_ncols=True):
            for k in totals:
                totals[k] += res[k]

    out_path = out_root / "apply_map.parquet"
    writer = pq.ParquetWriter(out_path, MAP_SCHEMA, compression="zstd")
    try:
        for part in tqdm(sorted(tmp.glob("part-*.parquet")), desc="merge apply map",
                         mininterval=1.0, dynamic_ncols=True):
            writer.write_table(pq.read_table(part), row_group_size=1_000_000)
    finally:
        writer.close()
    shutil.rmtree(tmp, ignore_errors=True)
    totals["path"] = str(out_path)
    _log(f"[map] {totals['mapped']:,} apply_id → user pairs "
         f"({totals['missing_apply_id']:,} apply rows without apply_id) → {out_path}")
    return totals


# ---------------------------------------------------------------------------
# phase: report
# ---------------------------------------------------------------------------


def _pick_per_user(labeled: pd.DataFrame, agg: str) -> pd.DataFrame:
    """Reduce one row per user: ``last``/``first`` apply, or ``max`` (ever positive).

    ``eval_ts`` is the chosen apply's timestamp, and the collator truncates
    strictly before it, so the application event itself never enters the
    features. ``max`` deliberately pairs the ever-positive label with the
    *earliest* apply time — the only cutoff that cannot see any labeled outcome.
    """
    labeled = labeled.sort_values(["user_id", "ts"], kind="mergesort")
    if agg == "last":
        out = labeled.groupby("user_id", sort=False).tail(1)
    elif agg == "first":
        out = labeled.groupby("user_id", sort=False).head(1)
    elif agg == "max":
        g = labeled.groupby("user_id", sort=False)
        out = g.head(1).copy()
        out["label"] = g["label"].max().to_numpy()
    else:
        raise ValueError(f"unknown --agg {agg!r}; choose last, first or max")
    return out[["user_id", "label", "ts"]].rename(columns={"ts": "eval_ts"})


def _split_stats(name: str, ids: set[str], per_user: pd.DataFrame,
                 labeled: pd.DataFrame) -> dict[str, Any]:
    mine = per_user[per_user["user_id"].isin(ids)]
    mine_applies = labeled[labeled["user_id"].isin(ids)]
    n = len(mine)
    pos = int(mine["label"].sum())
    per = mine_applies.groupby("user_id", sort=False).size() if len(mine_applies) else pd.Series(dtype=int)
    return {
        "split_users": len(ids),
        "labeled_users": n,
        "labeled_user_share": round(n / max(1, len(ids)), 6),
        "labeled_applies": int(len(mine_applies)),
        "positives": pos,
        "prevalence": round(pos / n, 6) if n else None,
        "applies_per_labeled_user": {
            "mean": round(float(per.mean()), 3) if len(per) else None,
            "max": int(per.max()) if len(per) else None,
        },
        "eval_ts_range": [str(mine["eval_ts"].min()), str(mine["eval_ts"].max())] if n else None,
    }


def report_and_write(out_root: Path, labels_path: Path, *, agg: str,
                     min_labeled_eval_users: int) -> dict[str, Any]:
    """Join labels onto the bridge, write per-split label tables, return the report."""
    labels = pq.read_table(labels_path).to_pandas()
    if not {"apply_id", "label"} <= set(labels.columns):
        raise KeyError(f"labels need apply_id + label, got {list(labels.columns)}")
    labels["apply_id"] = labels["apply_id"].astype("int64")

    _log("[report] loading apply map…")
    amap = ds.dataset(out_root / "apply_map.parquet", format="parquet").to_table().to_pandas()
    # One apply can emit several rows (status updates); the first one is the
    # application moment, which is the cutoff we want.
    amap = amap.sort_values(["apply_id", "ts"], kind="mergesort")
    multi_user = int(amap.groupby("apply_id", sort=False)["user_id"].nunique().gt(1).sum())
    amap = amap.groupby("apply_id", sort=False).head(1)

    labeled = labels.merge(amap, on="apply_id", how="inner")
    per_user = _pick_per_user(labeled, agg)

    report: dict[str, Any] = {
        "labels_rows": int(len(labels)),
        "labels_positive": int(labels["label"].sum()),
        "labels_prevalence": round(float(labels["label"].mean()), 6),
        "apply_map_pairs": int(len(amap)),
        "apply_ids_with_multiple_users": multi_user,
        "labels_matched_to_user": int(len(labeled)),
        "labels_unmatched": int(len(labels) - len(labeled)),
        "labeled_users_total": int(per_user["user_id"].nunique()),
        "agg": agg,
        "splits": {},
    }

    for split in ("train", "eval"):
        path = out_root / f"user_ids_{split}.parquet"
        if not path.exists():
            _log(f"[report] {path} missing — skipping {split}")
            continue
        ids = set(pq.read_table(path, columns=["user_id"])["user_id"].to_pylist())
        report["splits"][split] = _split_stats(split, ids, per_user, labeled)
        mine = per_user[per_user["user_id"].isin(ids)]
        out_path = out_root / f"labels_user_{split}.parquet"
        pq.write_table(
            pa.table({"user_id": pa.array(mine["user_id"].astype(str), type=pa.string()),
                      "label": pa.array(mine["label"].astype("int64"), type=pa.int64()),
                      "eval_ts": pa.array(mine["eval_ts"], type=pa.timestamp("us"))},
                     schema=LABEL_SCHEMA),
            out_path, compression="zstd",
        )
        _log(f"[report] {split}: {len(mine):,} labeled users → {out_path}")

    ev = report["splits"].get("eval", {})
    report["eval_gate"] = {
        "min_labeled_eval_users": min_labeled_eval_users,
        "labeled_eval_users": ev.get("labeled_users", 0),
        "ok": ev.get("labeled_users", 0) >= min_labeled_eval_users,
    }
    (out_root / "labels_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Iterable[str] | None = None) -> None:
    """Parse args, run the requested phases, print the coverage verdict."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", type=Path,
                    default=Path("/ldata/share_data/pragmatiq/events_0811.parquet"),
                    help="RAW events (the preprocessed ones no longer carry apply_id).")
    ap.add_argument("--labels", type=Path,
                    default=Path("/ldata/share_data/pragmatiq/labels.parquet"))
    ap.add_argument("--out-root", type=Path, default=Path("/ldata/share_data/pragmatiq"))
    ap.add_argument("--n-procs", type=int, default=16)
    ap.add_argument("--agg", choices=("last", "first", "max"), default="last",
                    help="Per-user reduction when a user has several labeled applies.")
    ap.add_argument("--min-labeled-eval-users", type=int, default=20_000,
                    help="Gate: below this the eval split is too thin for a probe.")
    ap.add_argument("--phases", type=str, default=",".join(ALL_PHASES))
    args = ap.parse_args(list(argv) if argv is not None else None)

    phases = tuple(p.strip() for p in args.phases.split(",") if p.strip())
    unknown = [p for p in phases if p not in ALL_PHASES]
    if unknown:
        raise SystemExit(f"unknown phase(s) {unknown}; known: {list(ALL_PHASES)}")

    out: dict[str, Any] = {}
    if "map" in phases:
        out["map"] = build_apply_map(args.events, args.out_root, n_procs=args.n_procs)
    if "report" in phases:
        rep = report_and_write(args.out_root, args.labels, agg=args.agg,
                               min_labeled_eval_users=args.min_labeled_eval_users)
        out["report"] = rep
        _log(json.dumps(rep, indent=2, default=str))
        gate = rep["eval_gate"]
        verdict = "OK" if gate["ok"] else "TOO FEW"
        _log(f"[verdict] {verdict}: eval split holds {gate['labeled_eval_users']:,} labeled "
             f"users (gate {gate['min_labeled_eval_users']:,}). "
             f"{'Safe to pretrain.' if gate['ok'] else 'Re-think the split BEFORE pretraining.'}")
    _log(f"→ {args.out_root / 'labels_report.json'}")


if __name__ == "__main__":
    main()
