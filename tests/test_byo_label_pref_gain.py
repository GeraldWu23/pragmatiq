"""``scripts/byo_label_pref_gain.py`` — cost of the "labeled first" tie-break.

The full run scans 3.65B event rows, so the accounting is pinned here on a tiny
fake export: only people whose labeled apply is not their latest count as a
disagreement, probe people are excluded entirely, and the gap window is
half-open at the kept apply and open at the latest one.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import byo_label_pref_gain as lpg  # noqa: E402

# (apply_id, xy_user_id, apply_date)
#   U1  labeled Mar apply + later unlabeled Aug apply  -> the rules disagree
#   U2  unlabeled Jan apply + later labeled Jun apply  -> both rules pick Jun
#   U3  single apply after the cutoff                  -> probe person, excluded
#   U4  two unlabeled applies                          -> both rules pick the later
_PROFILES = [
    ("A1a", "U1", "2025-03-01T00:00:00"),
    ("A1b", "U1", "2025-08-01T00:00:00"),
    ("A2a", "U2", "2025-01-01T00:00:00"),
    ("A2b", "U2", "2025-06-01T00:00:00"),
    ("A3", "U3", "2025-11-15T00:00:00"),
    ("A4a", "U4", "2025-02-01T00:00:00"),
    ("A4b", "U4", "2025-04-01T00:00:00"),
]
_LABELED = ["A1a", "A2b"]
# U1: one event before the kept (Mar) apply, two inside the gap, one past Aug
_EVENTS = [
    ("U1", "2025-02-01T00:00:00"),
    ("U1", "2025-05-01T00:00:00"),
    ("U1", "2025-06-01T00:00:00"),
    ("U1", "2025-09-01T00:00:00"),
    ("U2", "2025-05-01T00:00:00"),
    ("U3", "2025-05-01T00:00:00"),
]


@pytest.fixture(scope="module")
def report(tmp_path_factory: pytest.TempPathFactory) -> dict:
    src = tmp_path_factory.mktemp("src")
    out = tmp_path_factory.mktemp("out")

    ts = pa.timestamp("us")
    pq.write_table(pa.table({
        "apply_id": [r[0] for r in _PROFILES],
        "xy_user_id": [r[1] for r in _PROFILES],
        "apply_date": pa.array([r[2] for r in _PROFILES], pa.string()).cast(ts),
    }), src / "profiles.parquet")
    pq.write_table(pa.table({"apply_id": _LABELED}), src / "labels.parquet")
    pq.write_table(pa.table({
        "user_id": [r[0] for r in _EVENTS],
        "ts": pa.array([r[1] for r in _EVENTS], pa.string()).cast(ts),
    }), src / "events.parquet")

    assert lpg.main([
        "--events", str(src / "events.parquet"),
        "--profiles", str(src / "profiles.parquet"),
        "--labels", str(src / "labels.parquet"),
        "--out-root", str(out),
        "--n-procs", "1",
        "--train-events", "10",
    ]) == 0
    return json.loads((out / "label_pref_gain_manifest.json").read_text())


def test_probe_person_excluded_from_train_pool(report: dict) -> None:
    assert report["select"]["n_train_people"] == 3  # U1, U2, U4 (U3 is probe)


def test_only_label_preference_disagreements_counted(report: dict) -> None:
    sel = report["select"]
    assert sel["n_diff"] == 1  # U1 only
    assert sel["n_labels_lost_if_latest"] == 1
    assert sel["gap_days_p50"] == pytest.approx(153.0)


def test_gap_events_are_half_open_on_the_kept_apply(report: dict) -> None:
    cnt = report["count"]
    assert cnt["base_events"] == 1  # U1's Feb event
    assert cnt["gap_events"] == 2  # U1's May + Jun events; Sep is past the latest apply
    assert cnt["gap_over_train_events"] == pytest.approx(0.2)


def test_rules_agreeing_yields_no_work(tmp_path: Path) -> None:
    ts = pa.timestamp("us")
    pq.write_table(pa.table({
        "apply_id": ["A", "B"],
        "xy_user_id": ["U", "U"],
        "apply_date": pa.array(["2025-01-01T00:00:00", "2025-02-01T00:00:00"], pa.string()).cast(ts),
    }), tmp_path / "profiles.parquet")
    pq.write_table(pa.table({"apply_id": ["B"]}), tmp_path / "labels.parquet")  # latest is labeled
    pq.write_table(pa.table({
        "user_id": ["U"],
        "ts": pa.array(["2024-12-01T00:00:00"], pa.string()).cast(ts),
    }), tmp_path / "events.parquet")

    assert lpg.main([
        "--events", str(tmp_path / "events.parquet"),
        "--profiles", str(tmp_path / "profiles.parquet"),
        "--labels", str(tmp_path / "labels.parquet"),
        "--out-root", str(tmp_path),
        "--n-procs", "1",
    ]) == 0
    report = json.loads((tmp_path / "label_pref_gain_manifest.json").read_text())
    assert report["select"]["n_diff"] == 0
    assert report["count"] == {"base": 0, "gap": 0, "n_diff": 0}
