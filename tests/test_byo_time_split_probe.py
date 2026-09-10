"""Time-split helpers: January-prefix months, ranking slices, stability."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import byo_time_split_probe as tsp  # noqa: E402


def _rows(counts: dict[str, int]) -> list[dict]:
    return [{"month": m, "n": n, "n_pos": max(1, n // 10)} for m, n in counts.items()]


class TestPickTrainMonths:
    def test_uniform_twelve_months_takes_jan_mar(self) -> None:
        # 98824 / 12 ≈ 8235; three months = 25.0%.
        rows = _rows({f"2025-{m:02d}": 8235 for m in range(1, 13)})
        chosen, share = tsp.pick_train_months(rows, total_n=8235 * 12)
        assert chosen == ["2025-01", "2025-02", "2025-03"]
        assert share == pytest.approx(0.25)

    def test_stops_at_first_month_inside_the_window(self) -> None:
        rows = _rows({"2025-01": 30, "2025-02": 10, "2025-03": 60})
        chosen, share = tsp.pick_train_months(rows, total_n=100)
        assert chosen == ["2025-01"]  # 30% already in [25%, 33%]
        assert share == pytest.approx(0.30)

    def test_keeps_adding_while_below_a_quarter(self) -> None:
        rows = _rows({"2025-01": 10, "2025-02": 10, "2025-03": 10, "2025-04": 70})
        chosen, share = tsp.pick_train_months(rows, total_n=100)
        assert chosen == ["2025-01", "2025-02", "2025-03"]
        assert share == pytest.approx(0.30)

    def test_single_fat_january_is_still_taken(self) -> None:
        rows = _rows({"2025-01": 50, "2025-02": 50})
        chosen, share = tsp.pick_train_months(rows, total_n=100)
        assert chosen == ["2025-01"]
        assert share == pytest.approx(0.50)

    def test_ignores_months_before_start(self) -> None:
        rows = _rows({"2024-12": 80, "2025-01": 10, "2025-02": 10, "2025-03": 10})
        chosen, _ = tsp.pick_train_months(rows, total_n=110)
        assert chosen == ["2025-01", "2025-02", "2025-03"]


class TestApplySplit:
    def test_partitions_and_preserves_everyone(self) -> None:
        df = pd.DataFrame({
            "user_id": ["a", "b", "c"],
            "label": [0, 1, 0],
            "eval_ts": pd.to_datetime(["2025-01-15", "2025-03-01", "2025-07-01"]),
            "month": ["2025-01", "2025-03", "2025-07"],
        })
        train, test = tsp.apply_split(df, ["2025-01", "2025-02", "2025-03"])
        assert set(train["user_id"]) == {"a", "b"}
        assert set(test["user_id"]) == {"c"}
        assert len(train) + len(test) == 3


class TestScoreAndStability:
    def test_thin_month_is_not_ok(self) -> None:
        y = np.array([0, 0, 1])
        p = np.array([0.1, 0.2, 0.3])
        row = tsp.score_split(y, p, min_n=30, min_pos=2)
        assert row["ok"] is False and row["auc"] is None

    def test_monthly_and_range(self) -> None:
        rng = np.random.default_rng(0)
        months = ["2025-04", "2025-05"]
        y = np.array([0, 1] * 40)
        # later month more shuffled → worse AUC
        proba = np.concatenate([
            np.where(y[:40] == 1, 0.8, 0.2),
            rng.random(40),
        ])
        keys = ["2025-04"] * 40 + ["2025-05"] * 40
        rows = tsp.monthly_scores(months, y, proba, keys)
        assert rows[0]["ok"] and rows[1]["ok"]
        assert rows[0]["auc"] > rows[1]["auc"]
        stab = tsp.stability_summary(rows)
        assert stab["n_scored_months"] == 2
        assert stab["first_minus_last"] > 0
        assert stab["auc_range"] == pytest.approx(rows[0]["auc"] - rows[1]["auc"])
