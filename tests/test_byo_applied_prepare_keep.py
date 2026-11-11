"""``pick_kept`` window and labeled-only behaviour."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import byo_applied_prepare as prep  # noqa: E402


def _profiles(rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    return pd.DataFrame({
        "apply_id": [r[0] for r in rows],
        "xy_user_id": [r[1] for r in rows],
        "apply_date": pd.to_datetime([r[2] for r in rows]),
    })


def test_window_keeps_only_probe_split() -> None:
    df = _profiles([
        ("a1", "u1", "2025-06-01"),  # before the window
        ("a2", "u2", "2025-10-15"),
        ("a3", "u3", "2026-03-31"),
        ("a4", "u4", "2026-04-01"),  # after the window
    ])
    kept = prep.pick_kept(
        df, set(), apply_after=pd.Timestamp("2025-09-30"), apply_before=pd.Timestamp("2026-04-01"),
    )
    assert sorted(kept["apply_id"]) == ["a2", "a3"]
    assert set(kept["split"]) == {"probe"}  # nothing left for train inside the window


def test_labeled_only_drops_unlabeled_after_split() -> None:
    df = _profiles([("a1", "u1", "2025-10-15"), ("a2", "u2", "2025-11-01")])
    labeled = prep.pick_kept(df, {"a2"}, apply_after=pd.Timestamp("2025-09-30"))
    assert sorted(labeled["apply_id"]) == ["a1", "a2"] and labeled["has_label"].sum() == 1

    only = prep.pick_kept(
        df, {"a2"}, apply_after=pd.Timestamp("2025-09-30"), labeled_only=True,
    )
    assert only["apply_id"].tolist() == ["a2"]
    assert only["split"].tolist() == ["probe"]


def test_labeled_only_still_excludes_train_people_from_probe() -> None:
    """A person with an in-window apply stays out of train, labeled or not."""
    df = _profiles([("a1", "u1", "2025-06-01"), ("a2", "u1", "2026-01-05")])
    kept = prep.pick_kept(df, {"a2"}, labeled_only=True)
    assert kept["apply_id"].tolist() == ["a2"]
    assert kept["split"].tolist() == ["probe"]
