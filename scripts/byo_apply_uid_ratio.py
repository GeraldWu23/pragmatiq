#!/usr/bin/env python3
"""apply_id vs xy_user_id multiplicity on random peeks (notebook 07).

Source events label the person column ``user_id``; that value is ``xy_user_id``.
Profiles are one row per ``apply_id`` and also carry ``xy_user_id``.

This script does not attach events. It only reports, per draw:

- ``n_apply / n_xy_user`` on the profile peek (mean applies per person)
- share of persons with exactly one apply
- overlap of event persons with profile persons (two independent peeks)

Notebook 07 chapter ``apply_id xy_user_id map`` calls ``apply_uid_ratio_report``
on the already-loaded frames (one draw). CLI repeats the peek ``--n-draws`` times.

Example::

    python scripts/byo_apply_uid_ratio.py --n-draws 10
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm.auto import tqdm

DATA_DIR = Path("/ldata/share_data/pragmatiq")
EVENTS_PATH = DATA_DIR / "events_v2_20260831.parquet"
PROFILES_PATH = DATA_DIR / "profiles_byapplyid_20260831.parquet"
UID_0811 = ("events_0811.parquet", "profiles_0811.parquet")
SAMPLE_K_PROFILES = 100_000
SAMPLE_K_EVENTS = 2_000_000

# Only id / time cols — do not pull attributes / fields on the 10-draw path.
EVENT_PEEK_COLS = ("user_id", "xy_user_id", "ts")
PROFILE_PEEK_COLS = ("apply_id", "xy_user_id", "apply_date")


def rename_event_uid(events: pd.DataFrame) -> pd.DataFrame:
    """Source events.user_id is the person id (xy_user_id). Idempotent."""
    if "xy_user_id" in events.columns and "user_id" not in events.columns:
        return events
    if "user_id" in events.columns:
        return events.rename(columns={"user_id": "xy_user_id"})
    raise KeyError(f"events need user_id or xy_user_id; got {list(events.columns)}")


def applies_per_user(profiles: pd.DataFrame) -> pd.Series:
    if "apply_id" not in profiles.columns or "xy_user_id" not in profiles.columns:
        raise KeyError(f"profiles need apply_id + xy_user_id; got {list(profiles.columns)}")
    uid = profiles["xy_user_id"].astype(str)
    aid = profiles["apply_id"].astype(str)
    return aid.groupby(uid, sort=False).nunique()


def apply_uid_ratio_report(events: pd.DataFrame, profiles: pd.DataFrame) -> dict[str, float | int]:
    """One-draw summary after event rename. Safe to call from the notebook."""
    ev = rename_event_uid(events)
    per = applies_per_user(profiles)
    n_apply = int(profiles["apply_id"].astype(str).nunique())
    n_user = int(per.size)
    ratio = float(n_apply / n_user) if n_user else float("nan")
    e_uid = ev["xy_user_id"].astype(str)
    p_uid = profiles["xy_user_id"].astype(str)
    e_set = set(e_uid)
    p_set = set(p_uid)
    n_overlap = len(e_set & p_set)
    n_e = len(e_set)
    out: dict[str, float | int] = {
        "n_profile_rows": int(len(profiles)),
        "n_event_rows": int(len(ev)),
        "n_apply": n_apply,
        "n_xy_user": n_user,
        "apply_per_user": ratio,
        "share_user_one_apply": float((per == 1).mean()) if n_user else float("nan"),
        "p50_apply_per_user": float(per.median()) if n_user else float("nan"),
        "p90_apply_per_user": float(per.quantile(0.9)) if n_user else float("nan"),
        "max_apply_per_user": int(per.max()) if n_user else 0,
        "n_event_user": n_e,
        "n_overlap_user": n_overlap,
        "overlap_frac_of_event_user": float(n_overlap / n_e) if n_e else float("nan"),
    }
    return out


def format_ratio_report(row: dict[str, float | int]) -> str:
    return (
        f"apply_id : xy_user_id = {row['n_apply']:,} : {row['n_xy_user']:,} "
        f"(apply_per_user={row['apply_per_user']:.4f}, "
        f"share_one={row['share_user_one_apply']:.4f}, "
        f"p50={row['p50_apply_per_user']:.2f}, p90={row['p90_apply_per_user']:.2f}, "
        f"max={row['max_apply_per_user']}) "
        f"event∩profile users={row['n_overlap_user']:,}/{row['n_event_user']:,} "
        f"({row['overlap_frac_of_event_user']:.4f})"
    )


def peek_row_groups(
    path: Path,
    k: int,
    *,
    seed: int,
    desc: str,
    min_groups: int = 32,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Read a random subset of row groups, then downsample to k."""
    if not path.exists():
        raise FileNotFoundError(path)
    pf = pq.ParquetFile(path)
    names = set(pf.schema_arrow.names)
    cols = [c for c in (columns or []) if c in names] or None
    n = pf.metadata.num_rows
    n_rg = pf.metadata.num_row_groups
    avg = max(1, n // n_rg)
    n_take = min(n_rg, max(min_groups, int(np.ceil(k / avg) * 3)))
    rng = np.random.default_rng(seed)
    chosen = (
        np.sort(rng.choice(n_rg, size=n_take, replace=False))
        if n_take < n_rg
        else np.arange(n_rg)
    )
    print(
        f"{desc}: num_rows={n:,} row_groups={n_rg} reading {n_take} groups → {k:,} rows"
        + (f" cols={cols}" if cols else ""),
        flush=True,
    )
    parts: list[pa.Table] = []
    n_read = 0
    for i in tqdm(chosen, desc=desc, mininterval=1.0, file=sys.stderr):
        t = pf.read_row_group(int(i), columns=cols)
        parts.append(t)
        n_read += t.num_rows
    if not parts:
        raise RuntimeError(f"{desc}: read 0 rows from {path}")
    df = pa.concat_tables(parts).to_pandas()
    print(f"{desc}: row-group rows {n_read:,}", flush=True)
    if len(df) > k:
        df = df.sample(n=k, random_state=seed).reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)
    print(f"{desc}: got {len(df):,} rows", flush=True)
    return df


def one_draw(*, events_path: Path, profiles_path: Path, k_events: int, k_profiles: int, seed: int) -> dict[str, float | int]:
    events = peek_row_groups(
        events_path, k_events, seed=seed, desc="peek events", columns=list(EVENT_PEEK_COLS),
    )
    profiles = peek_row_groups(
        profiles_path, k_profiles, seed=seed + 1, desc="peek profiles", columns=list(PROFILE_PEEK_COLS),
    )
    row = apply_uid_ratio_report(events, profiles)
    row["SAMPLE_SEED"] = seed
    return row


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--events-path", type=Path, default=EVENTS_PATH)
    p.add_argument("--profiles-path", type=Path, default=PROFILES_PATH)
    p.add_argument("--k-events", type=int, default=SAMPLE_K_EVENTS)
    p.add_argument("--k-profiles", type=int, default=SAMPLE_K_PROFILES)
    p.add_argument("--n-draws", type=int, default=10)
    p.add_argument("--seed", type=int, default=None, help="first draw; later draws add 1000*i")
    args = p.parse_args(argv)

    if args.events_path.name in UID_0811 or args.profiles_path.name in UID_0811:
        raise ValueError("refusing *_0811 (uid-level).")

    base = args.seed
    if base is None:
        base = int(np.random.default_rng().integers(0, 2**31 - 1))
    print("base_seed", base, "n_draws", args.n_draws, flush=True)

    rows = []
    for i in range(args.n_draws):
        seed = int(base + 1000 * i)
        print(f"\n=== draw {i + 1}/{args.n_draws} seed={seed} ===", flush=True)
        row = one_draw(
            events_path=args.events_path,
            profiles_path=args.profiles_path,
            k_events=args.k_events,
            k_profiles=args.k_profiles,
            seed=seed,
        )
        print(format_ratio_report(row), flush=True)
        rows.append(row)

    summary = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    print("\n=== all draws ===", flush=True)
    print(summary.to_string(index=False), flush=True)
    print(
        "mean apply_per_user",
        float(summary["apply_per_user"].mean()),
        "std",
        float(summary["apply_per_user"].std(ddof=0)),
        "mean share_one",
        float(summary["share_user_one_apply"].mean()),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
