#!/usr/bin/env python3
"""What does the "labeled first" train tie-break cost in events?

``byo_applied_prepare.pick_kept`` keeps one apply per train person and prefers a
labeled one over a later unlabeled one. When those differ, the kept window ends
at the earlier apply, so every event in ``[labeled_apply, latest_apply)`` is
dropped — the only case where dropping historical applies loses events at all
(otherwise an earlier apply's window is a strict subset of the kept one's).

Two phases, both resumable via ``--phases``:

``select``
    Scan ``profiles`` ids only (3 columns) and record, per train person, the
    apply the current rule keeps vs the latest apply. Writes the disagreeing
    subset so the events pass can filter cheaply.
``count``
    Scan ``events`` row groups in parallel and count, for those people, events
    before the kept apply (the base we already have) and events in the gap (what
    dropping the label preference would add).

Example::

    python scripts/byo_label_pref_gain.py --n-procs 96
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from byo_applied_prepare import (  # noqa: E402
    DATA_DIR,
    EVENTS_PATH,
    LABELS_PATH,
    PROBE_AFTER,
    PROFILES_PATH,
    UID_0811,
    load_labeled_ids,
)

ALL_PHASES = ("select", "count")


def _log(msg: str) -> None:
    tqdm.write(msg)


def pick_pair(profiles: pd.DataFrame, labeled_ids: set[str]) -> pd.DataFrame:
    """Per train person: the apply the current rule keeps vs their latest apply.

    Mirrors :func:`byo_applied_prepare.pick_kept` for the probe holdout and the
    current tie-break, then repeats the dedup without the ``has_label`` key.
    """
    pr = profiles.dropna(subset=["apply_id", "xy_user_id", "apply_date"]).copy()
    pr["apply_id"] = pr["apply_id"].astype(str)
    pr["xy_user_id"] = pr["xy_user_id"].astype(str)
    pr["apply_date"] = pd.to_datetime(pr["apply_date"], errors="coerce")
    pr = pr.dropna(subset=["apply_date"])
    pr["apply_day"] = pr["apply_date"].dt.normalize()
    pr["has_label"] = pr["apply_id"].isin(labeled_ids)

    probe_uids = set(pr.loc[pr["apply_day"] > PROBE_AFTER, "xy_user_id"])
    pool = pr.loc[~pr["xy_user_id"].isin(probe_uids)]

    cur = pool.sort_values(
        ["xy_user_id", "has_label", "apply_day", "apply_id"], kind="mergesort",
    ).groupby("xy_user_id", sort=False).tail(1)
    latest = pool.sort_values(
        ["xy_user_id", "apply_day", "apply_id"], kind="mergesort",
    ).groupby("xy_user_id", sort=False).tail(1)

    cols = ["xy_user_id", "apply_id", "apply_date", "has_label"]
    return cur[cols].merge(latest[cols], on="xy_user_id", suffixes=("_cur", "_latest"))


def phase_select(
    profiles_path: Path, labels_path: Path, out_root: Path, *, batch_size: int,
) -> dict[str, Any]:
    labeled = load_labeled_ids(labels_path)
    _log(f"[select] labeled apply_id {len(labeled):,}")

    pf = pq.ParquetFile(profiles_path)
    cols = [c for c in ("apply_id", "xy_user_id", "apply_date") if c in pf.schema_arrow.names]
    parts: list[pd.DataFrame] = []
    for batch in tqdm(
        pf.iter_batches(columns=cols, batch_size=batch_size),
        total=max(1, (pf.metadata.num_rows + batch_size - 1) // batch_size),
        desc="scan profile ids", mininterval=1.0,
    ):
        parts.append(pa.Table.from_batches([batch]).to_pandas())
    pr = pd.concat(parts, ignore_index=True)
    del parts

    pair = pick_pair(pr, labeled)
    del pr
    diff = pair.loc[pair["apply_id_cur"] != pair["apply_id_latest"]].copy()
    gap_days = (diff["apply_date_latest"] - diff["apply_date_cur"]).dt.total_seconds() / 86400.0

    out_root.mkdir(parents=True, exist_ok=True)
    diff_path = out_root / "label_pref_diff.parquet"
    pq.write_table(
        pa.table({
            "xy_user_id": diff["xy_user_id"].astype(str).tolist(),
            "ts_cur": pa.Array.from_pandas(diff["apply_date_cur"]).cast(pa.timestamp("us")),
            "ts_latest": pa.Array.from_pandas(diff["apply_date_latest"]).cast(pa.timestamp("us")),
        }),
        diff_path, compression="zstd",
    )

    stats = {
        "n_train_people": int(len(pair)),
        "n_train_labeled_kept": int(pair["has_label_cur"].sum()),
        "n_diff": int(len(diff)),
        "share_diff": round(len(diff) / max(1, len(pair)), 6),
        # the latest apply is unlabeled by construction when the rules disagree,
        # so switching rules trades these labels for a longer history
        "n_labels_lost_if_latest": int(diff["has_label_cur"].sum()),
        "gap_days_p50": float(np.percentile(gap_days, 50)) if len(diff) else 0.0,
        "gap_days_p90": float(np.percentile(gap_days, 90)) if len(diff) else 0.0,
        "gap_days_max": float(gap_days.max()) if len(diff) else 0.0,
        "diff_path": str(diff_path),
    }
    (out_root / "label_pref_select_manifest.json").write_text(json.dumps(stats, indent=2) + "\n")
    _log(f"[select] {json.dumps(stats)}")
    return stats


def _count_slice(args: tuple[str, str, int, int]) -> dict[str, int]:
    """One worker: count base + gap events over a slice of event row groups."""
    events_path, diff_path, rg0, rg1 = args
    d = pq.read_table(diff_path).to_pandas()
    keys = pa.array(d["xy_user_id"].astype(str).tolist(), type=pa.string())
    pf = pq.ParquetFile(events_path)
    names = pf.schema_arrow.names
    uid_col = "user_id" if "user_id" in names else "xy_user_id"
    n_base = n_gap = 0
    for i in range(rg0, rg1):
        t = pf.read_row_group(i, columns=[uid_col, "ts"])
        uid = t.column(uid_col)
        if not (pa.types.is_string(uid.type) or pa.types.is_large_string(uid.type)):
            uid = uid.cast(pa.string())
        t = pa.table({"xy_user_id": uid, "ts": t.column("ts")})
        t = t.filter(pc.is_in(t.column("xy_user_id"), value_set=keys))
        if t.num_rows == 0:
            continue
        df = t.to_pandas().merge(d, on="xy_user_id", how="inner")
        ts = pd.to_datetime(df["ts"], errors="coerce")
        n_base += int((ts < df["ts_cur"]).sum())
        n_gap += int(((ts >= df["ts_cur"]) & (ts < df["ts_latest"])).sum())
    return {"base": n_base, "gap": n_gap}


def phase_count(
    events_path: Path, out_root: Path, *, n_procs: int, train_events: int | None,
) -> dict[str, Any]:
    diff_path = out_root / "label_pref_diff.parquet"
    if not diff_path.exists():
        raise FileNotFoundError(f"{diff_path}; run --phases select first")
    n_diff = pq.ParquetFile(diff_path).metadata.num_rows
    if n_diff == 0:
        _log("[count] the two rules agree everywhere; nothing to count")
        return {"base": 0, "gap": 0, "n_diff": 0}

    pf = pq.ParquetFile(events_path)
    n_rg = pf.metadata.num_row_groups
    n_procs = max(1, min(n_procs, n_rg))
    edges = np.linspace(0, n_rg, n_procs + 1, dtype=int)
    tasks = [
        (str(events_path), str(diff_path), int(edges[i]), int(edges[i + 1]))
        for i in range(n_procs) if edges[i + 1] > edges[i]
    ]
    _log(f"[count] {n_rg} row groups on {len(tasks)} procs, {n_diff:,} people")
    t0 = time.time()
    base = gap = 0
    if len(tasks) == 1:
        res = _count_slice(tasks[0])
        base, gap = res["base"], res["gap"]
    else:
        with ProcessPoolExecutor(max_workers=len(tasks)) as ex:
            for res in tqdm(ex.map(_count_slice, tasks), total=len(tasks),
                            desc="count", mininterval=2.0):
                base += res["base"]
                gap += res["gap"]

    stats: dict[str, Any] = {
        "n_diff": int(n_diff),
        "base_events": base,
        "gap_events": gap,
        "gap_per_person": round(gap / max(1, n_diff), 2),
        "gap_over_base": round(gap / base, 6) if base else None,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    if train_events:
        stats["train_events"] = train_events
        stats["gap_over_train_events"] = round(gap / train_events, 6)
    (out_root / "label_pref_count_manifest.json").write_text(json.dumps(stats, indent=2) + "\n")
    _log(f"[count] {json.dumps(stats)}")
    return stats


def _train_events_from_manifest(out_root: Path) -> int | None:
    """Current train event count, so the gap can be reported as a share."""
    path = out_root / "applied_prepare_manifest.json"
    if not path.exists():
        return None
    try:
        return int(json.loads(path.read_text())["concat"]["train"]["rows"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--events", type=Path, default=EVENTS_PATH)
    p.add_argument("--profiles", type=Path, default=PROFILES_PATH)
    p.add_argument("--labels", type=Path, default=LABELS_PATH)
    p.add_argument("--out-root", type=Path, default=DATA_DIR)
    p.add_argument("--phases", default=",".join(ALL_PHASES))
    p.add_argument("--n-procs", type=int, default=96)
    p.add_argument("--batch-size", type=int, default=262_144)
    p.add_argument("--train-events", type=int, default=None,
                   help="Current train event count (default: read applied_prepare_manifest.json).")
    args = p.parse_args(argv)

    if args.events.name in UID_0811 or args.profiles.name in UID_0811:
        raise ValueError("refusing *_0811")
    phases = [x.strip() for x in args.phases.split(",") if x.strip()]
    unknown = [x for x in phases if x not in ALL_PHASES]
    if unknown:
        raise ValueError(f"unknown phases {unknown}; allowed {ALL_PHASES}")

    stats: dict[str, Any] = {"phases": phases}
    if "select" in phases:
        stats["select"] = phase_select(
            args.profiles, args.labels, args.out_root, batch_size=args.batch_size,
        )
    if "count" in phases:
        stats["count"] = phase_count(
            args.events, args.out_root, n_procs=args.n_procs,
            train_events=args.train_events or _train_events_from_manifest(args.out_root),
        )
    man = args.out_root / "label_pref_gain_manifest.json"
    man.write_text(json.dumps(stats, indent=2, default=str) + "\n")
    _log(f"[done] {man}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
