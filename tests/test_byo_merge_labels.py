"""Label-table merge over the column intersection."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import byo_merge_labels as merge  # noqa: E402


def _write(path: Path, cols: dict[str, list]) -> None:
    pq.write_table(pa.table(cols), path)


def test_keeps_only_shared_columns(tmp_path: Path) -> None:
    a = tmp_path / "a.parquet"
    b = tmp_path / "b.parquet"
    _write(a, {"apply_id": ["1", "2"], "apply_date": ["2025-10-01", "2025-11-01"],
               "xy_user_id": ["u1", "u2"], "if_P6M2": [1, 0], "if_P12M2": [0, 1]})
    _write(b, {"apply_id": ["3"], "apply_date": ["2026-01-01"],
               "xy_user_id": ["u3"], "if_P6M2": [1], "if_P12M2": [None]})
    out = tmp_path / "merged.parquet"
    stats = merge.merge_labels([a, b], out)

    assert stats["rows_out"] == 3
    assert "if_P12M2" in stats["columns"]  # present in both, even if null in one
    assert stats["non_null"]["if_P12M2"] == 2

    df = pq.read_table(out).to_pandas()
    assert df["apply_id"].tolist() == ["1", "2", "3"]
    assert df["if_P6M2"].tolist() == [1, 0, 1]


def test_drops_column_missing_from_one_file(tmp_path: Path) -> None:
    a = tmp_path / "a.parquet"
    b = tmp_path / "b.parquet"
    _write(a, {"apply_id": ["1"], "xy_user_id": ["u1"], "if_P6M2": [1], "if_P9M2": [0]})
    _write(b, {"apply_id": ["2"], "xy_user_id": ["u2"], "if_P6M2": [0]})
    stats = merge.merge_labels([a, b], tmp_path / "m.parquet")
    assert "if_P9M2" not in stats["columns"]
    assert stats["columns"][:3] == ["apply_id", "xy_user_id", "if_P6M2"]


def test_duplicate_apply_id_keeps_first(tmp_path: Path) -> None:
    a = tmp_path / "a.parquet"
    b = tmp_path / "b.parquet"
    _write(a, {"apply_id": ["1"], "xy_user_id": ["u1"], "if_P6M2": [1]})
    _write(b, {"apply_id": ["1"], "xy_user_id": ["u1"], "if_P6M2": [0]})
    out = tmp_path / "m.parquet"
    stats = merge.merge_labels([a, b], out)
    assert stats["rows_in"] == 2 and stats["rows_out"] == 1
    assert pq.read_table(out).to_pandas()["if_P6M2"].tolist() == [1]


def test_missing_apply_id_is_an_error(tmp_path: Path) -> None:
    a = tmp_path / "a.parquet"
    _write(a, {"xy_user_id": ["u1"], "if_P6M2": [1]})
    with pytest.raises(SystemExit, match="apply_id"):
        merge.common_columns([a])


def test_null_labels_survive(tmp_path: Path) -> None:
    a = tmp_path / "a.parquet"
    _write(a, {"apply_id": ["1", "2"], "xy_user_id": ["u1", "u2"], "if_P6M2": [1, None]})
    out = tmp_path / "m.parquet"
    stats = merge.merge_labels([a], out)
    assert stats["non_null"]["if_P6M2"] == 1
    assert np.isnan(pq.read_table(out).to_pandas()["if_P6M2"].tolist()[1])
