#!/usr/bin/env python3
"""BYO (XY ``*_0811``) preprocessing — all steps from ``docs/plan-pragma.md`` 实验四.

Use :class:`ByoPreprocessor` on in-memory frames or shard directories.

Example::

    from byo_preprocess import ByoPreprocessor
    pp = ByoPreprocessor()
    events = pp.transform_events(events)
    profiles = pp.transform_profiles(profiles)
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from tqdm.auto import tqdm

try:
    from pragmatiq.data.schema import EVENTS_SCHEMA, PROFILES_SCHEMA
except ImportError:  # script-only fallback
    EVENTS_SCHEMA = pa.schema(
        [
            pa.field("user_id", pa.string(), nullable=False),
            pa.field("ts", pa.timestamp("us"), nullable=False),
            pa.field("source", pa.string(), nullable=False),
            pa.field("fields", pa.map_(pa.string(), pa.string()), nullable=False),
        ]
    )
    PROFILES_SCHEMA = pa.schema(
        [
            pa.field("user_id", pa.string(), nullable=False),
            pa.field("as_of", pa.timestamp("us"), nullable=False),
            pa.field("attributes", pa.map_(pa.string(), pa.string()), nullable=False),
            pa.field(
                "lifelong",
                pa.list_(
                    pa.struct(
                        [pa.field("key", pa.string()), pa.field("ts", pa.timestamp("us"))]
                    )
                ),
                nullable=False,
            ),
        ]
    )

ALLOWED_SOURCES = ("transaction", "app", "trading", "communication")
_MAP_STR = pa.map_(pa.string(), pa.string())
_LIFELONG_TYPE = PROFILES_SCHEMA.field("lifelong").type

DEFAULT_SOURCE_MAP: dict[str, str] = {
    "action": "app",
    "apply": "communication",
    "repay": "transaction",
    "adj_limit": "communication",
}

DROP_EVENT_KEYS = frozenset({"apply_id", "plan_date"})

DEFAULT_DROP_ATTRIBUTE_KEYS = frozenset(
    {
        "birthday",
        "UPPA007",
        "UPPA008",
    }
)

_DATE_YMD = re.compile(r"^\d{4}-\d{2}-\d{2}")
_DATE_YMD_COMPACT = re.compile(r"^\d{8}$")


def _log(msg: str) -> None:
    tqdm.write(msg)


def _as_pairs(fields: Any) -> list[tuple[str, str]]:
    if fields is None or (isinstance(fields, float) and np.isnan(fields)):
        return []
    items = fields.items() if isinstance(fields, Mapping) else fields
    out: list[tuple[str, str]] = []
    for item in items:
        k, v = item[0], item[1]
        if v is None:
            continue
        out.append((str(k), str(v)))
    return out


def _parse_ts(x: Any) -> pd.Timestamp | None:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    ts = pd.Timestamp(x)
    return None if pd.isna(ts) else ts


def _cell_to_pairs(cell: Any) -> list[tuple[str, str]]:
    """Normalize a fields/attributes cell to ``[(k, v), ...]`` for Arrow map."""
    if cell is None or (isinstance(cell, float) and np.isnan(cell)):
        return []
    if isinstance(cell, Mapping):
        return [(str(k), "" if v is None else str(v)) for k, v in cell.items()]
    out: list[tuple[str, str]] = []
    for item in cell:
        k, v = item[0], item[1]
        if v is None:
            continue
        out.append((str(k), str(v)))
    return out


def events_df_to_arrow(events: pd.DataFrame, *, progress: bool = True) -> pa.Table:
    """Build an ``EVENTS_SCHEMA`` table (utf8 string + map, not large_string/list)."""
    cells = events["fields"].tolist()
    it = cells
    if progress:
        it = tqdm(cells, desc="cast event fields→map", mininterval=1.0, dynamic_ncols=True)
    fields = [_cell_to_pairs(x) for x in it]
    ts = pa.Array.from_pandas(events["ts"]).cast(pa.timestamp("us"))
    return pa.Table.from_arrays(
        [
            pa.array(events["user_id"].astype(str).tolist(), type=pa.string()),
            ts,
            pa.array(events["source"].astype(str).tolist(), type=pa.string()),
            pa.array(fields, type=_MAP_STR),
        ],
        schema=EVENTS_SCHEMA,
    )


def profiles_df_to_arrow(profiles: pd.DataFrame, *, progress: bool = True) -> pa.Table:
    """Build a ``PROFILES_SCHEMA`` table."""
    cells = profiles["attributes"].tolist()
    it = cells
    if progress:
        it = tqdm(cells, desc="cast profile attrs→map", mininterval=1.0, dynamic_ncols=True)
    attrs = [_cell_to_pairs(x) for x in it]
    lifelong_col = (
        profiles["lifelong"].tolist()
        if "lifelong" in profiles.columns
        else [[] for _ in range(len(profiles))]
    )
    lifelong: list[list[dict[str, Any]]] = []
    for row in lifelong_col:
        if row is None:
            lifelong.append([])
            continue
        items: list[dict[str, Any]] = []
        for it_row in row:
            if isinstance(it_row, Mapping):
                items.append({"key": str(it_row.get("key", "")), "ts": it_row.get("ts")})
            else:
                items.append({"key": str(it_row[0]), "ts": it_row[1]})
        lifelong.append(items)
    as_of = pa.Array.from_pandas(profiles["as_of"]).cast(pa.timestamp("us"))
    return pa.Table.from_arrays(
        [
            pa.array(profiles["user_id"].astype(str).tolist(), type=pa.string()),
            as_of,
            pa.array(attrs, type=_MAP_STR),
            pa.array(lifelong, type=_LIFELONG_TYPE),
        ],
        schema=PROFILES_SCHEMA,
    )


def recast_dataset_dir(out_dir: Path | str, *, batch_size: int = 65_536) -> dict[str, Any]:
    """Re-write existing ``events.parquet`` / ``profiles.parquet`` with contract dtypes.

    Use after a preprocess run that wrote pandas ``large_string`` / nested ``list`` types.
    Does **not** re-apply field drops — only casts.
    """
    out_dir = Path(out_dir)
    stats: dict[str, Any] = {}

    ev_path = out_dir / "events.parquet"
    _log(f"[recast] reading {ev_path}")
    ev = pq.read_table(ev_path).to_pandas()
    _log(f"[recast] events rows={len(ev):,} → typed write")
    # map conversion can be slow; show a cheap progress by chunking write via one table
    pq.write_table(events_df_to_arrow(ev), ev_path, compression="zstd")
    stats["events"] = {"rows": len(ev), "path": str(ev_path), "schema": str(EVENTS_SCHEMA)}

    pr_path = out_dir / "profiles.parquet"
    _log(f"[recast] reading {pr_path}")
    pr = pq.read_table(pr_path).to_pandas()
    if "user_id" not in pr.columns and "xy_user_id" in pr.columns:
        pr = pr.rename(columns={"xy_user_id": "user_id"})
    _log(f"[recast] profiles rows={len(pr):,} → typed write")
    pq.write_table(profiles_df_to_arrow(pr), pr_path, compression="zstd")
    stats["profiles"] = {"rows": len(pr), "path": str(pr_path), "schema": str(PROFILES_SCHEMA)}

    man = out_dir / "recast_manifest.json"
    man.write_text(json.dumps(stats, indent=2, default=str) + "\n")
    _log(f"[recast done] {man}")
    return stats


def _parse_date_value(s: str) -> pd.Timestamp | None:
    s = s.strip()
    if not s:
        return None
    try:
        if _DATE_YMD.match(s):
            return pd.Timestamp(s[:10])
        if _DATE_YMD_COMPACT.match(s):
            return pd.Timestamp(datetime.strptime(s, "%Y%m%d"))
    except (ValueError, TypeError):
        return None
    try:
        ts = pd.Timestamp(s)
        return None if pd.isna(ts) else ts
    except (ValueError, TypeError):
        return None


@dataclass
class ByoPreprocessor:
    """All plan-实验四 event/profile preprocessing rules in one place.

    Events
    ------
    1. Copy original ``source`` into ``fields`` as ``xy_business_type``.
    2. Remap ``source`` via :attr:`source_map` (must land in ``ALLOWED_SOURCES``).
    3. Drop ``apply_id``.
    4. Drop ``plan_date``; keep / derive ``days_diff`` vs event ``ts``.
    5. Stringify remaining field values; omit nulls.
    6. Optionally sort by ``(user_id, ts)``.

    Profiles
    --------
    1. Rename ``xy_user_id`` → ``user_id`` if needed.
    2. Drop listed attribute keys; derive ``age_years`` from ``birthday`` + ``as_of``.
    3. Stringify attribute values; omit nulls.
    """

    source_map: Mapping[str, str] = field(default_factory=lambda: dict(DEFAULT_SOURCE_MAP))
    drop_event_keys: frozenset[str] = DROP_EVENT_KEYS
    drop_attribute_keys: frozenset[str] = field(
        default_factory=lambda: frozenset(DEFAULT_DROP_ATTRIBUTE_KEYS)
    )
    derive_age_from_birthday: bool = True
    business_type_key: str = "xy_business_type"
    days_diff_key: str = "days_diff"
    plan_date_key: str = "plan_date"

    def transform_event_fields(
        self,
        source: Any,
        fields: Any,
        ts: Any,
    ) -> tuple[str, list[tuple[str, str]]]:
        """Return ``(new_source, new_fields_pairs)`` for one event."""
        raw_src = str(source)
        orig = _as_pairs(fields)
        pairs = {
            k: v
            for k, v in orig
            if k not in self.drop_event_keys and k != self.business_type_key
        }

        plan_raw = next((v for k, v in orig if k == self.plan_date_key), None)
        if self.days_diff_key not in pairs and plan_raw is not None:
            plan_ts = _parse_date_value(plan_raw)
            event_ts = _parse_ts(ts)
            if plan_ts is not None and event_ts is not None:
                delta = int((plan_ts.normalize() - event_ts.normalize()).days)
                pairs[self.days_diff_key] = str(delta)

        pairs[self.business_type_key] = raw_src

        if raw_src in ALLOWED_SOURCES:
            new_source = raw_src
        else:
            new_source = self.source_map.get(raw_src)
            if new_source is None:
                raise KeyError(
                    f"unmapped source {raw_src!r}; extend source_map "
                    f"(allowed={list(ALLOWED_SOURCES)})"
                )
            if new_source not in ALLOWED_SOURCES:
                raise ValueError(
                    f"source_map[{raw_src!r}]={new_source!r} not in ALLOWED_SOURCES"
                )

        ordered = [(k, pairs[k]) for k in pairs if k != self.business_type_key]
        ordered.append((self.business_type_key, pairs[self.business_type_key]))
        return new_source, ordered

    def transform_attributes(
        self,
        attributes: Any,
        as_of: Any = None,
    ) -> list[tuple[str, str]]:
        """Clean profile ``attributes`` map → list of pairs."""
        pairs = _as_pairs(attributes)
        by_key = {k: v for k, v in pairs}

        age: str | None = None
        if self.derive_age_from_birthday and "birthday" in by_key:
            bday = _parse_date_value(by_key["birthday"])
            asof = _parse_ts(as_of)
            if bday is not None and asof is not None:
                age = str(int((asof.normalize() - bday.normalize()).days // 365.25))

        out = [(k, v) for k, v in pairs if k not in self.drop_attribute_keys]
        if age is not None:
            out = [(k, v) for k, v in out if k != "age_years"]
            out.append(("age_years", age))
        return out

    def transform_events(
        self,
        events: pd.DataFrame,
        *,
        sort: bool = True,
        progress: bool = True,
    ) -> pd.DataFrame:
        """Apply event rules; optionally sort by ``(user_id, ts)``."""
        required = {"user_id", "ts", "source", "fields"}
        missing = required - set(events.columns)
        if missing:
            raise KeyError(f"events missing columns: {sorted(missing)}")

        new_source: list[str] = []
        new_fields: list[list[tuple[str, str]]] = []
        rows = zip(events["source"].tolist(), events["fields"].tolist(), events["ts"].tolist())
        if progress:
            rows = tqdm(
                rows,
                total=len(events),
                desc="transform events",
                mininterval=1.0,
                dynamic_ncols=True,
            )
        for src, fields, ts in rows:
            s, f = self.transform_event_fields(src, fields, ts)
            new_source.append(s)
            new_fields.append(f)

        out = events.copy()
        out["source"] = np.array(new_source, dtype=object)
        out["fields"] = new_fields
        if sort:
            out = self.sort_events(out)
        return out

    def transform_profiles(
        self,
        profiles: pd.DataFrame,
        *,
        progress: bool = True,
    ) -> pd.DataFrame:
        """Rename uid column + clean attributes."""
        out = profiles.copy()
        if "user_id" not in out.columns and "xy_user_id" in out.columns:
            out = out.rename(columns={"xy_user_id": "user_id"})
        if "user_id" not in out.columns:
            raise KeyError("profiles need user_id or xy_user_id")

        attrs = out["attributes"].tolist() if "attributes" in out.columns else [None] * len(out)
        asofs = out["as_of"].tolist() if "as_of" in out.columns else [None] * len(out)
        rows = zip(attrs, asofs)
        if progress:
            rows = tqdm(
                rows,
                total=len(out),
                desc="transform profiles",
                mininterval=1.0,
                dynamic_ncols=True,
            )
        new_attrs = [self.transform_attributes(a, t) for a, t in rows]
        out["attributes"] = new_attrs
        return out

    @staticmethod
    def sort_events(events: pd.DataFrame) -> pd.DataFrame:
        """``ORDER BY (user_id, ts)`` for validate contiguous users."""
        return events.sort_values(["user_id", "ts"], kind="mergesort").reset_index(drop=True)

    def transform_events_shards(
        self,
        in_dir: Path | str,
        out_path: Path | str,
        *,
        sort: bool = True,
        batch_size: int = 65_536,
    ) -> dict[str, Any]:
        """Read event shards / single parquet → one sorted ``events.parquet``."""
        in_dir = Path(in_dir)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if in_dir.is_dir():
            batches = ds.dataset(in_dir, format="parquet").scanner(batch_size=batch_size).to_batches()
            it = tqdm(batches, desc="transform event shards", mininterval=1.0, dynamic_ncols=True)
        else:
            pf = pq.ParquetFile(in_dir)
            n = max(1, (pf.metadata.num_rows + batch_size - 1) // batch_size)
            it = tqdm(
                pf.iter_batches(batch_size=batch_size),
                total=n,
                desc="transform events file",
                mininterval=1.0,
                dynamic_ncols=True,
            )

        parts: list[pd.DataFrame] = []
        n_in = 0
        for batch in it:
            df = pa.Table.from_batches([batch]).to_pandas()
            n_in += len(df)
            parts.append(self.transform_events(df, sort=False, progress=False))

        events = pd.concat(parts, ignore_index=True)
        if sort:
            _log("[events] sorting by (user_id, ts)…")
            events = self.sort_events(events)
        _log("[events] writing EVENTS_SCHEMA parquet…")
        pq.write_table(events_df_to_arrow(events), out_path, compression="zstd")
        stats = {"rows_in": n_in, "rows_out": len(events), "path": str(out_path)}
        _log(f"[events] wrote {stats}")
        return stats

    def transform_profiles_shards(
        self,
        in_dir: Path | str,
        out_path: Path | str,
        *,
        batch_size: int = 65_536,
    ) -> dict[str, Any]:
        """Read profile shards / file → one ``profiles.parquet``."""
        in_dir = Path(in_dir)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if in_dir.is_dir():
            batches = ds.dataset(in_dir, format="parquet").scanner(batch_size=batch_size).to_batches()
            it = tqdm(batches, desc="transform profile shards", mininterval=1.0, dynamic_ncols=True)
        else:
            pf = pq.ParquetFile(in_dir)
            n = max(1, (pf.metadata.num_rows + batch_size - 1) // batch_size)
            it = tqdm(
                pf.iter_batches(batch_size=batch_size),
                total=n,
                desc="transform profiles file",
                mininterval=1.0,
                dynamic_ncols=True,
            )

        parts: list[pd.DataFrame] = []
        n_in = 0
        for batch in it:
            df = pa.Table.from_batches([batch]).to_pandas()
            n_in += len(df)
            parts.append(self.transform_profiles(df, progress=False))

        profiles = pd.concat(parts, ignore_index=True)
        _log("[profiles] writing PROFILES_SCHEMA parquet…")
        pq.write_table(profiles_df_to_arrow(profiles), out_path, compression="zstd")
        stats = {"rows_in": n_in, "rows_out": len(profiles), "path": str(out_path)}
        _log(f"[profiles] wrote {stats}")
        return stats

    def transform_raw_dir(
        self,
        raw_dir: Path | str,
        out_dir: Path | str,
        *,
        sort_events: bool = True,
    ) -> dict[str, Any]:
        """``byo_500k_raw/{events,profiles}`` → ``out_dir/{events,profiles}.parquet``."""
        raw_dir = Path(raw_dir)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        ev_in = raw_dir / "events"
        pr_in = raw_dir / "profiles"
        if not ev_in.exists():
            ev_in = raw_dir / "events.parquet"
        if not pr_in.exists():
            pr_in = raw_dir / "profiles.parquet"

        ev_stats = self.transform_events_shards(ev_in, out_dir / "events.parquet", sort=sort_events)
        pr_stats = self.transform_profiles_shards(pr_in, out_dir / "profiles.parquet")

        manifest = {
            "raw_dir": str(raw_dir),
            "out_dir": str(out_dir),
            "source_map": dict(self.source_map),
            "drop_event_keys": sorted(self.drop_event_keys),
            "drop_attribute_keys": sorted(self.drop_attribute_keys),
            "events": ev_stats,
            "profiles": pr_stats,
        }
        man_path = out_dir / "preprocess_manifest.json"
        man_path.write_text(json.dumps(manifest, indent=2) + "\n")
        _log(f"[done] {man_path}")
        return manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("/ldata/share_data/pragmatiq/byo_500k_raw"),
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/ldata/share_data/pragmatiq/byo_500k"),
    )
    p.add_argument("--no-sort", action="store_true")
    p.add_argument(
        "--recast-only",
        action="store_true",
        help="Only cast existing out-dir parquet to EVENTS/PROFILES schema (no re-transform)",
    )
    args = p.parse_args()
    if args.recast_only:
        recast_dataset_dir(args.out_dir)
    else:
        ByoPreprocessor().transform_raw_dir(
            args.raw_dir, args.out_dir, sort_events=not args.no_sort
        )


if __name__ == "__main__":
    main()
