#!/usr/bin/env python3
"""Random event-row-group peek → field_key_df (same grain as notebook 07).

Does not scan the full events file and does not load profiles. Safe to run
several processes at once; each draw is a fresh seed unless ``--seed`` is set.

Example::

    python scripts/byo_field_key_peek.py
    python scripts/byo_field_key_peek.py --seed 7
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm.auto import tqdm

DATA_DIR = Path("/ldata/share_data/pragmatiq")
EVENTS_PATH = DATA_DIR / "events_v2_20260831.parquet"
UID_0811 = ("events_0811.parquet", "profiles_0811.parquet")
SAMPLE_K_EVENTS = 2_000_000
FIELD_KEY_MAP: dict[str, dict[str, str]] = {
    "kefu": {
        "title1": "archive_title1",
        "title2": "archive_title2",
        "title3": "archive_title3",
    },
    "apply": {},
}


def as_pairs(fields):
    if fields is None or (isinstance(fields, float) and np.isnan(fields)):
        return []
    if isinstance(fields, dict):
        return [(str(k), "" if v is None else str(v)) for k, v in fields.items()]
    return [(str(k), "" if v is None else str(v)) for k, v in fields]


def raw_source(src, fields) -> str:
    """Original source: xy_business_type if present, else ``source``."""
    for k, v in as_pairs(fields):
        if str(k) == "xy_business_type" and v not in (None, ""):
            return str(v)
    return str(src)


def peek_row_groups(
    path: Path, k: int, *, seed: int, desc: str, min_groups: int = 32
) -> pd.DataFrame:
    """Read a random subset of row groups, then downsample to k."""
    if not path.exists():
        raise FileNotFoundError(path)
    pf = pq.ParquetFile(path)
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
    print(f"{desc}: num_rows={n:,} row_groups={n_rg} reading {n_take} groups → {k:,} rows", flush=True)

    parts: list[pa.Table] = []
    n_read = 0
    for i in tqdm(chosen, desc=desc, mininterval=1.0, file=sys.stderr):
        t = pf.read_row_group(int(i))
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


def build_field_key_df(
    events: pd.DataFrame,
    field_key_map: dict[str, dict[str, str]] | None = None,
) -> pd.DataFrame:
    """One row per (raw source, key); apply FIELD_KEY_MAP like notebook 07."""
    fmap = field_key_map if field_key_map is not None else FIELD_KEY_MAP
    examples: dict[tuple[str, str], list[str]] = defaultdict(list)
    n_occ: dict[tuple[str, str], int] = defaultdict(int)
    srcs = events["source"].astype(str)

    for src, fields in tqdm(
        zip(srcs, events["fields"]),
        total=len(events),
        desc="scan field keys",
        mininterval=1.0,
        file=sys.stderr,
    ):
        if fields is None:
            continue
        orig = raw_source(src, fields)
        key_map = fmap.get(orig) or {}
        for k, v in as_pairs(fields):
            k = key_map.get(str(k), str(k))
            if k == "xy_business_type":
                continue
            tok = (orig, k)
            n_occ[tok] += 1
            if len(examples[tok]) < 2:
                sv = "" if v is None else str(v)
                if sv not in examples[tok]:
                    examples[tok].append(sv)

    rows = []
    for src, k in sorted(examples):
        ex = examples[(src, k)] + [None] * (2 - len(examples[(src, k)]))
        rows.append({
            "source": src,
            "key": k,
            "n": n_occ[(src, k)],
            "example_1": ex[0],
            "example_2": ex[1],
        })
    return (
        pd.DataFrame(rows)
        .sort_values(["source", "n", "key"], ascending=[True, False, True])
        .reset_index(drop=True)
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--events-path", type=Path, default=EVENTS_PATH)
    p.add_argument("--k", type=int, default=SAMPLE_K_EVENTS)
    p.add_argument("--seed", type=int, default=None, help="omit for a fresh draw")
    p.add_argument("--min-groups", type=int, default=32)
    args = p.parse_args(argv)

    if args.events_path.name in UID_0811:
        raise ValueError("refusing *_0811 (uid-level). Point at events_v2_*.")

    seed = args.seed
    if seed is None:
        seed = int(np.random.default_rng().integers(0, 2**31 - 1))
    print("SAMPLE_SEED", seed, flush=True)

    pd.set_option("display.max_colwidth", None)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.max_rows", None)
    pd.set_option("display.max_seq_items", None)

    events = peek_row_groups(
        args.events_path, args.k, seed=seed, desc="peek events", min_groups=args.min_groups,
    )
    if "source" not in events.columns or "fields" not in events.columns:
        raise KeyError(f"need source+fields; got {list(events.columns)}")

    print("events source counts:", flush=True)
    print(events["source"].astype(str).value_counts().to_string(), flush=True)

    field_key_df = build_field_key_df(events, FIELD_KEY_MAP)
    print(field_key_df.to_string(index=False), flush=True)
    print("n_rows", len(field_key_df), "n_sources", field_key_df["source"].nunique(), flush=True)
    print("field_key_df['key'].nunique()", int(field_key_df["key"].nunique()), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
