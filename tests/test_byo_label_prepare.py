"""``scripts/byo_label_prepare.py`` — apply-level labels → user-level tables.

The join has two failure modes that are silent and expensive: picking up
``apply_id`` from rows that are not applications, and emitting an ``eval_ts``
that lets the labeled application into the features. Both are pinned here, along
with the per-user reduction and the exact output contract that
``pragmatiq.training.probe._load_label_table`` reads.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pragmatiq.training.probe import _load_label_table, cutoffs_from_labels

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import byo_label_prepare as blp  # noqa: E402

_MAP_STR = pa.map_(pa.string(), pa.string())
_TS = pd.Timestamp("2026-03-01")


def _write_inputs(root: Path) -> None:
    """Raw-shaped events + apply-keyed labels + train/eval id lists."""
    rows = [
        # u1: two labeled applies -> exercises first/last/max
        ("u1", _TS, "apply", [("amt_apply", "100"), ("apply_id", "1001")]),
        ("u1", _TS + pd.Timedelta(days=30), "apply", [("apply_id", "1002")]),
        ("u1", _TS + pd.Timedelta(days=1), "repay", [("amt_paid", "10")]),
        # a non-apply row carrying an apply_id-looking key must be ignored
        ("u1", _TS + pd.Timedelta(days=2), "action", [("apply_id", "9999")]),
        # u2: one labeled apply
        ("u2", _TS + pd.Timedelta(days=5), "apply", [("apply_id", "2001")]),
        # u3: apply exists but is not in labels (not disbursed)
        ("u3", _TS, "apply", [("apply_id", "3001")]),
        # u4: apply row without apply_id, plus a non-numeric one
        ("u4", _TS, "apply", [("amt_apply", "5")]),
        ("u4", _TS, "apply", [("apply_id", "not-a-number")]),
        # u5: eval-split user with a label
        ("u5", _TS + pd.Timedelta(days=9), "apply", [("apply_id", "5001")]),
    ]
    df = pd.DataFrame(rows, columns=["user_id", "ts", "source", "fields"])
    pq.write_table(
        pa.table({
            "user_id": pa.array(df["user_id"], type=pa.string()),
            "ts": pa.array(df["ts"], type=pa.timestamp("us")),
            "source": pa.array(df["source"], type=pa.string()),
            "fields": pa.array(df["fields"].tolist(), type=_MAP_STR),
        }),
        root / "events_raw.parquet", row_group_size=3,  # several row groups
    )
    pq.write_table(
        pa.table({
            "apply_id": pa.array([1001, 1002, 2001, 5001, 7777], type=pa.int64()),
            "label": pa.array([0, 1, 1, 0, 1], type=pa.int64()),  # 7777 has no apply row
        }),
        root / "labels.parquet",
    )
    for split, ids in (("train", ["u1", "u2", "u3", "u4"]), ("eval", ["u5"])):
        pq.write_table(pa.table({"user_id": pa.array(ids, type=pa.string())}),
                       root / f"user_ids_{split}.parquet")


@pytest.fixture()
def prepared(tmp_path: Path) -> Path:
    _write_inputs(tmp_path)
    blp.main(["--events", str(tmp_path / "events_raw.parquet"),
              "--labels", str(tmp_path / "labels.parquet"),
              "--out-root", str(tmp_path), "--n-procs", "2", "--agg", "last",
              "--min-labeled-eval-users", "1"])
    return tmp_path


class TestApplyMap:
    def test_only_apply_rows_contribute(self, prepared: Path) -> None:
        amap = pq.read_table(prepared / "apply_map.parquet").to_pandas()
        assert set(amap["apply_id"]) == {1001, 1002, 2001, 3001, 5001}
        assert 9999 not in set(amap["apply_id"])  # the action row must be ignored

    def test_unparsable_and_missing_counted(self, prepared: Path) -> None:
        rep = json.loads((prepared / "labels_report.json").read_text())
        assert rep["labels_unmatched"] == 1  # apply_id 7777 has no apply row
        amap = pq.read_table(prepared / "apply_map.parquet").to_pandas()
        assert (amap["user_id"] == "u4").sum() == 0  # both u4 rows are unusable


class TestUserLevelTable:
    def test_contract_readable_by_probe(self, prepared: Path) -> None:
        path = prepared / "labels_user_train.parquet"
        assert pq.read_table(path).schema.equals(blp.LABEL_SCHEMA)
        uids, labels, eval_us = _load_label_table(path)
        assert set(uids) == {"u1", "u2"}
        assert eval_us is not None
        cutoffs = cutoffs_from_labels(uids, eval_us)
        assert cutoffs is not None and set(cutoffs) == {"u1", "u2"}

    def test_eval_ts_is_the_chosen_apply_time(self, prepared: Path) -> None:
        df = pq.read_table(prepared / "labels_user_train.parquet").to_pandas()
        u1 = df[df["user_id"] == "u1"].iloc[0]
        assert u1["eval_ts"] == _TS + pd.Timedelta(days=30)  # agg=last
        assert u1["label"] == 1
        # truncation is strict (<) in TruncatingCollator, so the labeled apply
        # itself is excluded — the cutoff must equal, not exceed, its ts
        assert u1["eval_ts"] == pd.Timestamp(_TS + pd.Timedelta(days=30))

    def test_split_isolation(self, prepared: Path) -> None:
        tr = pq.read_table(prepared / "labels_user_train.parquet").to_pandas()
        ev = pq.read_table(prepared / "labels_user_eval.parquet").to_pandas()
        assert set(tr["user_id"]) == {"u1", "u2"}
        assert set(ev["user_id"]) == {"u5"}


class TestAggModes:
    @pytest.mark.parametrize(
        ("agg", "want_label", "want_days"),
        [("last", 1, 30), ("first", 0, 0), ("max", 1, 0)],
    )
    def test_reduction(self, prepared: Path, agg: str, want_label: int,
                       want_days: int) -> None:
        blp.main(["--labels", str(prepared / "labels.parquet"),
                  "--out-root", str(prepared), "--phases", "report", "--agg", agg,
                  "--min-labeled-eval-users", "1"])
        df = pq.read_table(prepared / "labels_user_train.parquet").to_pandas()
        u1 = df[df["user_id"] == "u1"].iloc[0]
        assert u1["label"] == want_label
        assert u1["eval_ts"] == _TS + pd.Timedelta(days=want_days)


class TestGate:
    def test_gate_flags_thin_eval(self, prepared: Path) -> None:
        blp.main(["--labels", str(prepared / "labels.parquet"),
                  "--out-root", str(prepared), "--phases", "report",
                  "--min-labeled-eval-users", "10_000".replace("_", "")])
        rep = json.loads((prepared / "labels_report.json").read_text())
        assert rep["eval_gate"]["ok"] is False
        assert rep["splits"]["eval"]["labeled_users"] == 1
        assert rep["splits"]["train"]["prevalence"] == pytest.approx(1.0)
