"""Rank sharding and train sampling for Experiment-8 8-card embed."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import byo_applied_oot_probe as oot  # noqa: E402


def test_embed_coverage_counts() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import byo_applied_oot_embed_coverage as cov  # noqa: E402

    have = {"a", "b", "extra"}
    labeled = {"a", "c"}
    c = cov.coverage_counts(have, labeled)
    assert c["n_embed"] == 3
    assert c["n_labeled"] == 2
    assert c["n_labeled_with_embed"] == 1
    assert c["n_labeled_missing"] == 1
    assert c["n_embed_not_in_label"] == 2


def test_assign_embed_rank_stable_and_in_range() -> None:
    uid = "9673640001"
    assert oot.assign_embed_rank(uid, 8) == oot.assign_embed_rank(uid, 8)
    assert 0 <= oot.assign_embed_rank(uid, 8) < 8


def test_shard_user_ids_partition() -> None:
    ids = [str(i) for i in range(10_000)]
    world = 8
    parts = [oot.shard_user_ids(ids, rank=r, world_size=world) for r in range(world)]
    merged = [u for p in parts for u in p]
    assert set(merged) == set(ids)
    assert len(merged) == len(ids)
    sizes = [len(p) for p in parts]
    assert max(sizes) - min(sizes) < 250
    assert oot.shard_user_ids(ids, rank=0, world_size=world) == parts[0]


def test_fill_shard_names_do_not_collide() -> None:
    pack = Path("/tmp/oot/emb")
    old = oot.embed_shard_file(pack, 0, 0)
    fill = oot.embed_shard_file(pack, 0, 0, prefix=oot.FILL_SHARD_PREFIX)
    assert old.name == "r00_s00000.npz"
    assert fill.name == "fill_r00_s00000.npz"
    assert old.name != fill.name


def test_collect_embedded_ids_and_next_fill_index(tmp_path: Path) -> None:
    emb = tmp_path / "emb"
    ev = emb / "eval"
    ev.mkdir(parents=True)
    oot.write_apply_embed_shard(
        ev / "r00_s00000.npz", ["a", "b"], np.zeros((2, 2), dtype=np.float32), {},
    )
    np.savez(
        emb / "train_n2_rank0of8.npz",
        apply_id=np.array(["c"], dtype=object),
        z=np.zeros((1, 2), dtype=np.float32),
    )
    oot.write_apply_embed_shard(
        emb / "fill_r00_s00000.npz", ["d"], np.zeros((1, 2), dtype=np.float32), {},
    )
    oot.write_apply_embed_shard(
        emb / "fill_r00_s00003.npz", ["e"], np.zeros((1, 2), dtype=np.float32), {},
    )
    have = oot.collect_embedded_ids(emb)
    assert have == {"a", "b", "c", "d", "e"}
    assert oot.next_fill_shard_index(emb, 0) == 4
    assert oot.next_fill_shard_index(emb, 1) == 0
    df = pd.DataFrame({
        "user_id": ["a", "x", "c"],
        "label": [0, 1, 0],
        "eval_ts": pd.Timestamp("2025-10-01"),
    })
    miss = oot.labeled_without_embeddings(df, have)
    assert list(miss["user_id"]) == ["x"]


def test_embed_pack_shard_names() -> None:
    pack = oot.embed_pack_dir(Path("/tmp/oot"), "eval")
    assert pack.as_posix().endswith("emb/eval")
    p = oot.embed_shard_file(pack, 3, 12)
    assert p.name == "r03_s00012.npz"


def test_discover_embed_prefers_pack_dir(tmp_path: Path) -> None:
    pack = oot.embed_pack_dir(tmp_path, "eval")
    pack.mkdir(parents=True)
    shard = oot.embed_shard_file(pack, 0, 0)
    oot.write_apply_embed_shard(shard, ["a"], np.zeros((1, 2), dtype=np.float32), {"n": 1})
    (tmp_path / "emb" / "eval_n1_rank0of1.npz").write_bytes(b"nope")
    found = oot.discover_embed_npz(tmp_path, "eval")
    assert found == [shard]


def test_load_packed_z_legacy_and_dedupe(tmp_path: Path) -> None:
    emb = tmp_path / "emb"
    emb.mkdir()
    z = np.arange(6, dtype=np.float32).reshape(3, 2)
    np.savez(emb / "train_n3_rank0of1.npz", apply_id=np.array(["u0", "u1", "u0"], dtype=object), z=z)
    ids, mat = oot.load_packed_z(oot.discover_embed_npz(tmp_path, "train"))
    assert list(ids) == ["u0", "u1"]
    assert mat.shape == (2, 2)
    np.testing.assert_array_equal(mat[0], z[0])


def test_align_labels_to_z() -> None:
    ids = np.array(["a", "b", "c"])
    z = np.eye(3, dtype=np.float32)
    df = pd.DataFrame({
        "user_id": ["b", "missing", "a"],
        "label": [1, 0, 0],
        "eval_ts": pd.to_datetime(["2025-11-01", "2025-11-02", "2025-12-01"]),
        "month": ["2025-11", "2025-11", "2025-12"],
    })
    X, y, uids, months, n_miss = oot.align_labels_to_z(df, ids, z)
    assert n_miss == 1
    assert uids == ["b", "a"]
    assert list(y) == [1, 0]
    assert months == ["2025-11", "2025-12"]
    np.testing.assert_array_equal(X[0], z[1])


def test_run_probe_from_pack_writes_metrics(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    train_ids = [f"t{i}" for i in range(40)]
    eval_ids = [f"e{i}" for i in range(30)]
    ytr = np.array([1] * 8 + [0] * 32)
    yte = np.array([1] * 6 + [0] * 24)
    ztr = rng.normal(size=(40, 8)).astype(np.float32)
    ztr[ytr == 1] += 1.5
    zte = rng.normal(size=(30, 8)).astype(np.float32)
    zte[yte == 1] += 1.5
    pack_tr = oot.embed_pack_dir(tmp_path, "train")
    pack_te = oot.embed_pack_dir(tmp_path, "eval")
    oot.write_apply_embed_shard(
        oot.embed_shard_file(pack_tr, 0, 0), train_ids, ztr, {"n": 40},
    )
    oot.write_apply_embed_shard(
        oot.embed_shard_file(pack_te, 0, 0), eval_ids, zte, {"n": 30},
    )
    train = pd.DataFrame({
        "user_id": train_ids, "label": ytr,
        "eval_ts": pd.Timestamp("2025-10-15"),
    })
    test = pd.DataFrame({
        "user_id": eval_ids, "label": yte,
        "eval_ts": [pd.Timestamp("2025-11-15")] * 15 + [pd.Timestamp("2025-12-15")] * 15,
    })
    args = type("A", (), {
        "out": tmp_path, "train_sample_n": 0, "seed": 0,
        "probe_model": "gbdt", "skip_baseline": True, "shards": tmp_path / "no_shards",
    })()
    result = oot._run_probe_from_pack(
        args, train, test,
        {"train_months": ["2025-10"], "eval_months": ["2025-11", "2025-12"],
         "train_n": 40, "eval_n": 30, "train_share": 0.5},
    )
    assert result["packed"] is True
    assert result["overall"]["probe"]["ok"] is True
    assert (tmp_path / "scores.parquet").exists()
    assert result["n_eval_embed_miss"] == 0


def test_stratified_sample_train_stable_and_balanced() -> None:
    df = pd.DataFrame({
        "user_id": [str(i) for i in range(1000)],
        "label": [1] * 80 + [0] * 920,
        "eval_ts": pd.Timestamp("2025-10-01"),
    })
    a = oot.stratified_sample_train(df, 200, seed=0)
    b = oot.stratified_sample_train(df, 200, seed=0)
    assert list(a["user_id"]) == list(b["user_id"])
    assert len(a) == 200
    assert int(a["label"].sum()) == 16
    assert oot.stratified_sample_train(df, 0, seed=0).shape[0] == 1000
    assert oot.stratified_sample_train(df, 5000, seed=0).shape[0] == 1000


def test_apply_oot_split_default_is_october_versus_nov_dec() -> None:
    df = pd.DataFrame({
        "user_id": ["a", "b", "c"],
        "month": ["2025-10", "2025-11", "2025-12"],
        "xy_user_id": ["A", "A", "B"],
        "label": [1, 0, 1],
    })
    train, test = oot.apply_oot_split(df)
    assert list(train["user_id"]) == ["a"]
    assert list(test["user_id"]) == ["c"]


def test_apply_oot_split_drops_every_train_month_uid() -> None:
    df = pd.DataFrame({
        "user_id": ["a1", "b1", "c1", "d1", "d2", "e1"],
        "month": ["2025-10", "2025-11", "2025-12", "2026-01", "2026-02", "2026-03"],
        "xy_user_id": ["A", "B", "C", "A", "D", "E"],
        "label": [1, 0, 1, 1, 0, 1],
    })
    train, test = oot.apply_oot_split(
        df,
        train_months=("2025-10", "2025-11", "2025-12"),
        eval_months=("2026-01", "2026-02", "2026-03"),
    )
    assert set(train["user_id"]) == {"a1", "b1", "c1"}
    assert set(test["user_id"]) == {"d2", "e1"}


def test_parse_months_rejects_bad_token() -> None:
    assert oot.parse_months("2025-10, 2025-11") == ("2025-10", "2025-11")
    try:
        oot.parse_months("2025-10,Oct")
    except SystemExit as exc:
        assert "YYYY-MM" in str(exc)
    else:
        raise AssertionError("expected SystemExit")


def test_select_eval_labels_drops_train_people() -> None:
    raw = pd.DataFrame({
        "apply_id": ["j1", "j2", "f1", "a1"],
        "apply_date": ["2026-01-15", "2026-01-20", "2026-02-01", "2026-04-01"],
        "xy_user_id": ["A", "D", "E", "F"],
        "if_P6M2": [1, 0, 1, 0],
    })
    kept = pd.DataFrame({"apply_id": ["t1"], "xy_user_id": ["A"]})
    out = oot.select_eval_labels(raw, pd.Series(["t1"]), kept, ("2026-01", "2026-02", "2026-03"))
    assert set(out["user_id"]) == {"j2", "f1"}
    assert int(out.loc[out["user_id"] == "f1", "label"].iloc[0]) == 1


def test_pick_kept_window_is_jan_through_march_probe_only() -> None:
    import byo_applied_prepare as prep

    profiles = pd.DataFrame({
        "apply_id": ["p0", "j", "m", "a"],
        "xy_user_id": ["U0", "U1", "U2", "U3"],
        "apply_date": ["2025-11-01", "2026-01-15", "2026-03-31", "2026-04-01"],
    })
    kept = prep.pick_kept(
        profiles, set(),
        apply_after=pd.Timestamp("2025-12-31"),
        apply_before=pd.Timestamp("2026-04-01"),
    )
    assert set(kept["apply_id"]) == {"j", "m"}
    assert set(kept["split"]) == {"probe"}
