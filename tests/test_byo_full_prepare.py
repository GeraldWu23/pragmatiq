"""``scripts/byo_full_prepare.py`` — user-split + streaming preprocess at small scale.

The full-scale run is a multi-hour job on 2.28B events, so the properties that
would be expensive to discover late are pinned here on a tiny fake export: the
split is exact and disjoint, every user's rows end up adjacent and ts-ascending
after bucket-wise sorting, the field rules fire, and both outputs pass
``pragmatiq validate``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pragmatiq.data.schema import EVENTS_SCHEMA, PROFILES_SCHEMA, SOURCES
from pragmatiq.validate import validate_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import byo_full_prepare as bfp  # noqa: E402

_MAP_STR = pa.map_(pa.string(), pa.string())
N_USERS, N_EVAL, N_BUCKETS = 200, 40, 8


def _write_raw(root: Path) -> tuple[Path, Path, int]:
    """Write fake ``*_0811``-shaped exports: xy_user_id profiles + unsorted events."""
    rng = np.random.default_rng(7)
    uids = [f"U{i:05d}" for i in range(N_USERS)]
    as_of = pd.Timestamp("2026-08-01")
    attrs = [[("birthday", "1990-05-01"), ("city", "SH"), ("UPPA007", "9")]] * (N_USERS + 5)
    pq.write_table(
        pa.table({
            "xy_user_id": pa.array(uids + uids[:5], type=pa.string()),  # duplicate rows
            "as_of": pa.array([as_of] * (N_USERS + 5), type=pa.timestamp("us")),
            "attributes": pa.array(attrs, type=_MAP_STR),
        }),
        root / "profiles_raw.parquet",
    )

    rows = []
    for u in uids:
        for k in range(int(rng.integers(1, 12))):
            rows.append({
                "user_id": u,
                "ts": pd.Timestamp("2026-01-01") + pd.Timedelta(days=int(rng.integers(0, 200))),
                "source": str(rng.choice(["action", "apply", "repay", "adj_limit"])),
                "fields": [("amount", f"{rng.random() * 1000:.2f}"), ("product_id", "p3"),
                           ("apply_id", f"A{u}{k}"), ("plan_date", "2026-09-15")],
            })
    rows.append({"user_id": "GHOST", "ts": pd.Timestamp("2026-02-02"), "source": "repay",
                 "fields": [("amount", "1.0")]})  # no profile row => dropped
    ev = pd.DataFrame(rows).sample(frac=1.0, random_state=3)  # deliberately unsorted
    pq.write_table(
        pa.table({
            "user_id": pa.array(ev["user_id"], type=pa.string()),
            "ts": pa.array(ev["ts"], type=pa.timestamp("us")),
            "source": pa.array(ev["source"], type=pa.string()),
            "fields": pa.array(ev["fields"].tolist(), type=_MAP_STR),
        }),
        root / "events_raw.parquet", row_group_size=97,
    )
    return root / "events_raw.parquet", root / "profiles_raw.parquet", len(rows)


@pytest.fixture(scope="module")
def prepared(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, int]:
    root = tmp_path_factory.mktemp("byo_full")
    events, profiles, n_raw = _write_raw(root)
    bfp.main([
        "--events", str(events), "--profiles", str(profiles), "--out-root", str(root),
        "--n-eval", str(N_EVAL), "--n-buckets", str(N_BUCKETS), "--n-procs", "2",
        # tiny knobs so the scatter buffers actually flush and evict
        "--batch-size", "64", "--flush-rows", "50", "--max-buffer-rows", "200",
        "--row-group-size", "128",
    ])
    return root, n_raw


def _splits(root: Path) -> dict[str, set[str]]:
    return {
        s: set(pq.read_table(root / f"user_ids_{s}.parquet")["user_id"].to_pylist())
        for s in ("train", "eval")
    }


class TestSplit:
    def test_exact_size_and_disjoint(self, prepared) -> None:
        root, _ = prepared
        ids = _splits(root)
        assert len(ids["eval"]) == N_EVAL
        assert len(ids["train"]) == N_USERS - N_EVAL
        assert not ids["train"] & ids["eval"]

    def test_users_never_straddle_splits(self, prepared) -> None:
        root, _ = prepared
        ids = _splits(root)
        for split, expected in ids.items():
            ev = pq.read_table(root / f"byo_full_{split}" / "events.parquet").to_pandas()
            assert set(ev["user_id"]) <= expected
            pr = pq.read_table(root / f"byo_full_{split}" / "profiles.parquet").to_pandas()
            assert set(pr["user_id"]) == expected
            assert not pr["user_id"].duplicated().any()

    def test_all_events_kept_except_unprofiled(self, prepared) -> None:
        root, n_raw = prepared
        kept = sum(
            pq.ParquetFile(root / f"byo_full_{s}" / "events.parquet").metadata.num_rows
            for s in ("train", "eval")
        )
        assert kept == n_raw - 1  # the GHOST row has no profile


class TestContract:
    @pytest.mark.parametrize("split", ["train", "eval"])
    def test_schema_and_validate(self, prepared, split: str) -> None:
        root, _ = prepared
        d = root / f"byo_full_{split}"
        assert pq.read_table(d / "events.parquet").schema.equals(EVENTS_SCHEMA)
        assert pq.read_table(d / "profiles.parquet").schema.equals(PROFILES_SCHEMA)
        res = validate_dataset(d, max_rows=None)
        assert not res.errors, res.errors

    @pytest.mark.parametrize("split", ["train", "eval"])
    def test_user_major_and_ts_sorted(self, prepared, split: str) -> None:
        root, _ = prepared
        df = pq.read_table(root / f"byo_full_{split}" / "events.parquet").to_pandas()
        runs = (df["user_id"] != df["user_id"].shift()).cumsum()
        assert runs.max() == df["user_id"].nunique()  # one contiguous run per user
        assert df.groupby("user_id", sort=False)["ts"].apply(
            lambda s: s.is_monotonic_increasing).all()


class TestFieldRules:
    @pytest.mark.parametrize("split", ["train", "eval"])
    def test_events(self, prepared, split: str) -> None:
        root, _ = prepared
        df = pq.read_table(root / f"byo_full_{split}" / "events.parquet").to_pandas()
        assert set(df["source"]) <= set(SOURCES)
        keys = {k for row in df["fields"] for k, _ in row}
        assert {"xy_business_type", "days_diff"} <= keys
        assert not {"apply_id", "plan_date"} & keys

    @pytest.mark.parametrize("split", ["train", "eval"])
    def test_profiles(self, prepared, split: str) -> None:
        root, _ = prepared
        df = pq.read_table(root / f"byo_full_{split}" / "profiles.parquet").to_pandas()
        keys = {k for row in df["attributes"] for k, _ in row}
        assert "age_years" in keys
        assert not {"birthday", "UPPA007"} & keys


class TestIdempotence:
    def test_rerun_transform_concat_is_stable(self, prepared) -> None:
        root, _ = prepared
        before = {
            s: pq.read_table(root / f"byo_full_{s}" / "events.parquet")
            for s in ("train", "eval")
        }
        bfp.main(["--out-root", str(root), "--n-buckets", str(N_BUCKETS),
                  "--phases", "transform,concat", "--row-group-size", "128"])
        for s, table in before.items():
            assert pq.read_table(root / f"byo_full_{s}" / "events.parquet").equals(table)
