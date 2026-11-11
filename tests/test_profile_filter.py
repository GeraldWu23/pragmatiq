"""Profile-key filtering: keeps only allow-listed items, never mutates its input."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from pragmatiq.data.profile_filter import (
    ProfileFilteredDataset,
    ProfileKeyFilter,
    keep_profile_keys,
    parse_key_list,
    profile_item_keys,
)
from pragmatiq.data.tokenizer import TokenizedRecord, truncate_record

KEY_VOCAB = {"city": 10, "gender": 11, "bio": 12, "score": 13, "opened_at": 14}


def _rec(uid: str = "u1") -> TokenizedRecord:
    """Profile items: city(1 tok), bio(3 text toks), gender(1), score(1), opened_at(lifelong)."""
    prof_key = np.array([10, 12, 12, 12, 11, 13, 14], dtype=np.int64)
    prof_val = np.array([100, 200, 201, 202, 300, 400, 14], dtype=np.int64)
    return TokenizedRecord(
        user_id=uid,
        key_ids=np.array([5, 5], dtype=np.int64),
        value_ids=np.array([6, 7], dtype=np.int64),
        positions=np.zeros(2, dtype=np.int64),
        event_offsets=np.array([0, 1, 2], dtype=np.int64),
        event_ts=np.array([1_000, 2_000], dtype=np.int64),
        time_log=np.zeros(2, dtype=np.float32),
        hour=np.zeros(2, dtype=np.int64),
        dow=np.zeros(2, dtype=np.int64),
        dom=np.ones(2, dtype=np.int64),
        source_ids=np.zeros(2, dtype=np.int64),
        prof_key_ids=prof_key,
        prof_value_ids=prof_val,
        prof_positions=np.array([0, 0, 1, 2, 0, 0, 0], dtype=np.int64),
        prof_offsets=np.array([0, 1, 4, 5, 6, 7], dtype=np.int64),
        prof_time_log=np.array([0, 0, 0, 0, 5.0], dtype=np.float32),
        prof_ts=np.array([-1, -1, -1, -1, 1_500], dtype=np.int64),
        is_text=np.zeros(2, dtype=np.int8),
        text_values=[],
    )


def test_item_keys_one_per_item() -> None:
    assert profile_item_keys(_rec()).tolist() == [10, 12, 11, 13, 14]


def test_keeps_only_allowlisted_items_and_keeps_csr_consistent() -> None:
    out = keep_profile_keys(_rec(), [10, 11], keep_lifelong=False)
    assert out.prof_key_ids.tolist() == [10, 11]
    assert out.prof_value_ids.tolist() == [100, 300]
    assert out.prof_offsets.tolist() == [0, 1, 2]
    assert out.prof_time_log.shape == (2,)
    assert out.prof_ts.tolist() == [-1, -1]


def test_multi_token_text_item_kept_whole() -> None:
    out = keep_profile_keys(_rec(), [12], keep_lifelong=False)
    assert out.prof_value_ids.tolist() == [200, 201, 202]
    assert out.prof_positions.tolist() == [0, 1, 2]
    assert out.prof_offsets.tolist() == [0, 3]


def test_lifelong_item_kept_by_default() -> None:
    out = keep_profile_keys(_rec(), [10])
    assert out.prof_key_ids.tolist() == [10, 14]
    assert out.prof_ts.tolist() == [-1, 1_500]
    assert out.prof_time_log.tolist() == [0.0, 5.0]


def test_lifelong_item_droppable() -> None:
    out = keep_profile_keys(_rec(), [10], keep_lifelong=False)
    assert out.prof_key_ids.tolist() == [10]
    assert out.prof_ts.tolist() == [-1]


def test_keeping_lifelong_requires_prof_ts() -> None:
    rec = dataclasses.replace(_rec(), prof_ts=np.zeros(0, dtype=np.int64))
    with pytest.raises(ValueError, match="prof_ts"):
        keep_profile_keys(rec, [10])
    # without milestones there is nothing to disambiguate
    assert keep_profile_keys(rec, [10], keep_lifelong=False).prof_key_ids.tolist() == [10]


def test_kept_values_are_byte_identical() -> None:
    rec = _rec()
    out = keep_profile_keys(rec, [10, 12, 11, 13])
    assert np.array_equal(out.prof_key_ids, rec.prof_key_ids)
    assert np.array_equal(out.prof_value_ids, rec.prof_value_ids)
    assert np.array_equal(out.prof_positions, rec.prof_positions)


def test_input_record_is_not_mutated() -> None:
    rec = _rec()
    before = {k: np.array(v, copy=True) for k, v in vars(rec).items() if isinstance(v, np.ndarray)}
    out = keep_profile_keys(rec, [10])
    assert out is not rec
    for name, arr in before.items():
        assert np.array_equal(getattr(rec, name), arr), name
    # events are untouched in the copy too
    assert np.array_equal(out.key_ids, rec.key_ids)
    assert np.array_equal(out.event_ts, rec.event_ts)


def test_empty_keep_set_yields_valid_empty_profile() -> None:
    out = keep_profile_keys(_rec(), [999], keep_lifelong=False)
    assert out.prof_key_ids.size == 0
    assert out.prof_offsets.tolist() == [0]
    assert out.prof_time_log.size == 0 and out.prof_ts.size == 0
    assert out.n_events == 2


def test_record_without_profile_is_fine() -> None:
    rec = keep_profile_keys(_rec(), [999], keep_lifelong=False)
    again = keep_profile_keys(rec, [10])
    assert again.prof_offsets.tolist() == [0]


def test_truncate_record_still_works_after_filter() -> None:
    out = truncate_record(keep_profile_keys(_rec(), [10, 11]), cutoff_us=1_200)
    assert out.n_events == 1
    assert out.prof_key_ids.tolist() == [10, 11]  # milestone at 1_500 is past the cutoff


def test_filter_resolves_names_and_rejects_unknown() -> None:
    flt = ProfileKeyFilter.from_key_vocab(KEY_VOCAB, ["city", " gender ", "city"])
    assert flt.keys == ("city", "gender") and flt.key_ids == (10, 11)
    assert flt(_rec()).prof_key_ids.tolist() == [10, 11, 14]  # milestone passes through
    with pytest.raises(ValueError, match="nope"):
        ProfileKeyFilter.from_key_vocab(KEY_VOCAB, ["city", "nope"])
    with pytest.raises(ValueError):
        ProfileKeyFilter.from_key_vocab(KEY_VOCAB, [])


def test_parse_key_list() -> None:
    assert parse_key_list(" a, b ,,c") == ["a", "b", "c"]
    assert parse_key_list(None) == [] and parse_key_list("") == []


class _FakeDataset:
    def __init__(self) -> None:
        self.index = "idx"
        self.closed = False
        self.recs = {"u1": _rec("u1"), "u2": _rec("u2")}

    def get(self, uid: str) -> TokenizedRecord:
        return self.recs[uid]

    def get_many(self, uids):  # type: ignore[no-untyped-def]
        return [self.recs[u] for u in uids]

    def close(self) -> None:
        self.closed = True


def test_filtered_dataset_delegates_and_filters() -> None:
    inner = _FakeDataset()
    ds = ProfileFilteredDataset(inner, ProfileKeyFilter.from_key_vocab(KEY_VOCAB, ["city"]))  # type: ignore[arg-type]
    assert ds.index == "idx"
    got = ds.get_many(["u2", "u1"])
    assert [r.user_id for r in got] == ["u2", "u1"]
    assert all(r.prof_key_ids.tolist() == [10, 14] for r in got)
    assert inner.recs["u1"].prof_key_ids.size == 7  # source untouched
    ds.close()
    assert inner.closed
