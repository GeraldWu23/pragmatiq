"""Actionable-error and warning guards on the public API / ingest paths."""

from __future__ import annotations

import datetime as dt
import logging

import pytest

import pragmatiq.data.schema as schema
from pragmatiq import api
from pragmatiq.data.schema import UserRecord


def test_pretrain_byo_large_v3_yaml_is_a_new_run() -> None:
    from pathlib import Path

    from pragmatiq.training.pretrainer import TrainConfig

    path = Path(__file__).resolve().parents[1] / "configs" / "pretrain_byo_large_v3.yaml"
    raw = api._load_yaml(path)
    known = set(TrainConfig.__dataclass_fields__)
    assert set(raw) <= known
    cfg = TrainConfig(**raw)
    assert cfg.max_steps == 130_986
    assert cfg.token_budget == 12_800
    assert cfg.max_batch_tokens == 12_800
    assert cfg.checkpoint_at_steps == ()
    assert cfg.checkpoint_every_min == 15.0
    assert cfg.warmup_steps == 7_000
    assert cfg.devices == 8
    assert cfg.wandb is True
    assert cfg.wandb_project == "pragmatiq-byo"


def test_load_yaml_rejects_non_mapping(tmp_path) -> None:
    p = tmp_path / "bad.yaml"
    p.write_text("- a\n- b\n")  # a top-level sequence, not a mapping
    with pytest.raises(ValueError, match="top-level mapping"):
        api._load_yaml(p)


def test_naive_datetime_warns_once(caplog) -> None:
    schema._warned_naive_ts = False  # reset the module-level one-time guard
    with caplog.at_level(logging.WARNING):
        UserRecord.from_dict({
            "user_id": "u",
            "events": [{"ts": dt.datetime(2024, 1, 1, 9, 0), "source": "transaction", "fields": {}}],
        })
        UserRecord.from_dict({
            "user_id": "v",
            "events": [{"ts": dt.datetime(2024, 1, 2, 9, 0), "source": "transaction", "fields": {}}],
        })
    naive_warnings = [r for r in caplog.records if "naive datetime" in r.getMessage()]
    assert len(naive_warnings) == 1  # warned, and only once
