"""Population id lists for unlabeled train and OOT applies."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import byo_applied_embed_population as pop  # noqa: E402


def _kept(rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["apply_id", "xy_user_id", "apply_date"])


def test_population_keeps_unlabeled_and_filters_months() -> None:
    kept = _kept([
        ("a1", "p1", "2025-09-30"),
        ("a2", "p1", "2025-10-01"),
        ("a3", "p2", "2025-12-15"),
        ("a4", "p3", "2026-01-02"),
    ])
    frame = pop.population_frame(kept, ("2025-10", "2025-11", "2025-12"))
    assert frame["user_id"].tolist() == ["a2", "a3"]
    assert frame["month"].tolist() == ["2025-10", "2025-12"]


def test_ids_roundtrip_preserves_null_label(tmp_path: Path) -> None:
    frame = pop.population_frame(
        _kept([("a2", "p1", "2025-10-01 08:00:00"), ("a3", "p2", "2025-12-15")]),
        ("2025-10", "2025-11", "2025-12"),
    )
    frame = pop.attach_labels(
        frame, pd.DataFrame({"user_id": ["a2"], "if_P6M2": [0]}), "if_P6M2",
    )
    path = tmp_path / "ids_train.parquet"
    pop.write_ids(frame, path)
    back = pop.read_ids(path)
    assert back["user_id"].tolist() == ["a2", "a3"]
    assert int(back.loc[back["user_id"].eq("a2"), "label"].iloc[0]) == 0
    assert pd.isna(back.loc[back["user_id"].eq("a3"), "label"].iloc[0])
    assert str(back["month"].iloc[0]) == "2025-10"


def test_attach_labels_keeps_missing_and_non_binary() -> None:
    frame = pop.population_frame(
        _kept([
            ("a2", "p1", "2025-10-01"),
            ("a3", "p2", "2025-12-15"),
            ("a5", "p4", "2025-11-01"),
        ]),
        ("2025-10", "2025-11", "2025-12"),
    )
    labels = pd.DataFrame({
        "apply_id": ["a2", "a3", "a5"],
        "if_P6M2": [1, 2, 0],
    })
    out = pop.attach_labels(frame, labels, "if_P6M2")
    got = dict(zip(out["user_id"], out["label"].tolist()))
    assert got["a2"] == 1
    assert got["a5"] == 0
    assert pd.isna(got["a3"])
    assert len(out) == 3


def test_oot_drops_train_people_but_keeps_unlabeled_strangers() -> None:
    train = pop.population_frame(
        _kept([
            ("t1", "p1", "2025-10-02"),
            ("t2", "p2", "2025-11-03"),
        ]),
        ("2025-10", "2025-11", "2025-12"),
    )
    oot = pop.population_frame(
        _kept([
            ("o1", "p1", "2026-01-05"),
            ("o2", "p9", "2026-02-05"),
            ("o3", "p9", "2026-03-01"),
            ("o4", "p8", "2026-04-01"),
        ]),
        ("2026-01", "2026-02", "2026-03"),
    )
    kept = pop.exclude_people(oot, set(train["xy_user_id"]))
    assert kept["user_id"].tolist() == ["o2", "o3"]
    labeled = pop.attach_labels(kept, None, "if_P6M2")
    assert labeled["label"].isna().all()
    assert len(labeled) == 2


def test_safe_out_rejects_probe_dirs() -> None:
    try:
        pop.assert_safe_out(Path("logs/applied_oot_v3_26q1"))
    except SystemExit as exc:
        assert "applied_embed_v3_population" in str(exc)
    else:
        raise AssertionError("probe out dir was accepted")
