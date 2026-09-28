#!/usr/bin/env python3
"""Experiment-8 OOT probe: Oct GBDT head, Nov+Dec eval minus train uids.

Frozen ``byo_applied_large`` embeddings with ``eval_ts`` truncation. Same
``gbdt`` head and raw-count floor as ``scripts/byo_time_split_probe.py``.

Do **not** call ``pragmatiq probe`` / ``api.probe`` (random 70/30).

``label`` is ``if_P6M2`` (0/1 only; other values dropped). Shard ``user_id``
is ``apply_id``; person leak uses ``xy_user_id`` from ``kept_applies``.

Phases (``--phases`` runs a subset):

``split``   build Oct / Nov+Dec-minus-train-uid label tables.
``embed``   frozen forward on one rank's slice of ``--embed-split``.
``fill``    embed every labeled Oct–Dec apply that is not already in
            ``emb/**/*.npz``. Writes ``emb/fill_rXX_sYYYYY.npz`` (never
            ``rXX_sYYYYY.npz`` / ``train_n*_rank*.npz``). Resume continues
            the next free ``fill_`` shard index.
``probe``   fit the GBDT head on packed train embeddings and score packed
            eval. Does **not** re-embed; refuses if the packs are missing.

Oct train is stratified to ``--train-sample-n`` (default 50_000) before
embed; eval is never sampled. Embeddings flush every ``--embed-shard-size``
users into ``logs/applied_oot_probe/emb/<split>/`` as ``rXX_sYYYYY.npz``
(``apply_id`` + float32 ``z``). Kill any in-flight embed before re-running.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from byo_time_split_probe import (  # noqa: E402
    _force_tqdm_in_nohup_logs,
    _write_report_md,
    month_table,
    monthly_scores,
    score_split,
    stability_summary,
    write_label_table,
)

ALL_PHASES = ("split", "embed", "fill", "probe")
FILL_SHARD_PREFIX = "fill_"
EMBED_SPLITS = ("train", "eval")
TRAIN_SAMPLE_N = 50_000
EMBED_SHARD_SIZE = 10_000
DATA_DIR = Path("/ldata/share_data/pragmatiq")
LABEL_COL = "if_P6M2"
TRAIN_MONTH = "2025-10"
EVAL_MONTHS = ("2025-11", "2025-12")
FOCUS_MONTHS = (TRAIN_MONTH,) + EVAL_MONTHS


def _log(msg: str) -> None:
    print(msg, flush=True)


def load_oot_labeled(
    labels_path: Path,
    kept_path: Path,
    *,
    label_col: str,
) -> pd.DataFrame:
    """OOT labeled applies with ``label`` = ``label_col`` (0/1) and ``xy_user_id``."""
    lab = pq.read_table(labels_path).to_pandas()
    if "user_id" not in lab.columns or "eval_ts" not in lab.columns:
        raise KeyError(f"{labels_path} needs user_id + eval_ts; got {list(lab.columns)}")
    if label_col not in lab.columns:
        raise KeyError(f"{labels_path} missing {label_col}; got {list(lab.columns)}")

    n0 = len(lab)
    lab = lab.dropna(subset=["user_id", "eval_ts"]).copy()
    lab["user_id"] = lab["user_id"].astype(str)
    lab["eval_ts"] = pd.to_datetime(lab["eval_ts"])
    lab["month"] = lab["eval_ts"].dt.to_period("M").astype(str)
    lab["label"] = pd.to_numeric(lab[label_col], errors="coerce")
    n1 = len(lab)
    _log(f"dropna user_id/eval_ts: {n0:,} -> {n1:,} ({(n0 - n1) / max(n0, 1) * 100:.2f}%)")

    n2 = len(lab)
    lab = lab[lab["month"].isin(FOCUS_MONTHS)].copy()
    _log(f"keep {list(FOCUS_MONTHS)}: {n2:,} -> {len(lab):,} ({len(lab) / max(n2, 1) * 100:.2f}%)")

    n3 = len(lab)
    ok = lab["label"].isin((0, 1))
    lab = lab.loc[ok].copy()
    lab["label"] = lab["label"].astype("int64")
    _log(f"keep {label_col} in {{0,1}}: {n3:,} -> {len(lab):,} ({(n3 - len(lab)) / max(n3, 1) * 100:.2f}% dropped)")

    kept_names = pq.ParquetFile(kept_path).schema_arrow.names
    cols = [c for c in ("apply_id", "xy_user_id", "split") if c in kept_names]
    kept = pq.read_table(kept_path, columns=cols).to_pandas()
    if "xy_user_id" not in kept.columns:
        raise KeyError(f"{kept_path} needs xy_user_id; got {list(kept.columns)}")
    kept["apply_id"] = kept["apply_id"].astype(str)
    kept["xy_user_id"] = kept["xy_user_id"].astype(str)
    if "split" in kept.columns:
        kept = kept.loc[kept["split"].astype(str) == "probe"].copy()

    n4 = len(lab)
    out = lab.merge(kept[["apply_id", "xy_user_id"]], left_on="user_id", right_on="apply_id", how="left")
    n_miss = int(out["xy_user_id"].isna().sum())
    _log(f"join xy_user_id: {n4:,} rows, missing uid {n_miss:,} ({n_miss / max(n4, 1) * 100:.2f}%)")
    out = out.dropna(subset=["xy_user_id"]).copy()
    out["xy_user_id"] = out["xy_user_id"].astype(str)
    return out[["user_id", "label", "eval_ts", "month", "xy_user_id"]]


def apply_oot_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Oct = train; Nov+Dec minus Oct train ``xy_user_id`` = eval."""
    train = df.loc[df["month"] == TRAIN_MONTH].copy()
    train_uids = set(train["xy_user_id"].astype(str))
    ev = df.loc[df["month"].isin(EVAL_MONTHS)].copy()
    n_src = len(ev)
    test = ev.loc[~ev["xy_user_id"].astype(str).isin(train_uids)].copy()
    _log(
        f"drop oct train uid from 11+12: {n_src:,} -> {len(test):,} "
        f"({(n_src - len(test)) / max(n_src, 1) * 100:.2f}%)"
    )
    return train, test


def stratified_sample_train(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Stratify by ``label``; sort by ``user_id`` so every rank draws the same rows.

    ``n >= len(df)`` or ``n <= 0`` returns the full table. Eval is never sampled.
    """
    if n <= 0 or n >= len(df):
        return df.reset_index(drop=True)
    from sklearn.model_selection import train_test_split

    sampled, _ = train_test_split(
        df, train_size=n, stratify=df["label"], random_state=seed, shuffle=True,
    )
    return sampled.sort_values("user_id", kind="mergesort").reset_index(drop=True)


def assign_embed_rank(user_id: str, world_size: int) -> int:
    """Stable rank in ``[0, world_size)`` from ``user_id`` (MD5, not table order)."""
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")
    digest = hashlib.md5(user_id.encode("utf-8"), usedforsecurity=False).digest()
    return int.from_bytes(digest[:4], "little") % world_size


def shard_user_ids(user_ids: Iterable[str], *, rank: int, world_size: int) -> list[str]:
    """Keep ids whose :func:`assign_embed_rank` equals ``rank``; order preserved."""
    if not 0 <= rank < world_size:
        raise ValueError(f"rank must be in [0, {world_size}), got {rank}")
    return [u for u in user_ids if assign_embed_rank(u, world_size) == rank]


def _label_parquet_path(out: Path, split: str) -> Path:
    return out / f"labels_oot_{split}.parquet"


def load_split_labels(path: Path) -> pd.DataFrame:
    """Read a ``write_label_table`` parquet (``user_id``, ``label``, ``eval_ts``)."""
    if not path.exists():
        raise SystemExit(f"missing {path}; run --phases split first")
    df = pq.read_table(path).to_pandas()
    df["user_id"] = df["user_id"].astype(str)
    df["label"] = df["label"].astype("int64")
    df["eval_ts"] = pd.to_datetime(df["eval_ts"])
    return df


def embed_pack_dir(out: Path, split: str) -> Path:
    """Directory for ``apply_id`` embedding shards of one split (all ranks)."""
    return out / "emb" / split


def embed_shard_file(pack_dir: Path, rank: int, shard_i: int, prefix: str = "") -> Path:
    """``rXX_sYYYYY.npz`` by default; ``prefix='fill_'`` → ``fill_rXX_sYYYYY.npz``."""
    return pack_dir / f"{prefix}r{rank:02d}_s{shard_i:05d}.npz"


def iter_existing_embed_npz(emb_root: Path) -> list[Path]:
    """Every ``.npz`` under ``emb/`` (legacy train, ``eval/`` shards, ``fill_``)."""
    if not emb_root.is_dir():
        return []
    return sorted(p for p in emb_root.rglob("*.npz") if p.is_file())


def collect_embedded_ids(emb_root: Path) -> set[str]:
    """Union of ``apply_id`` / ``user_id`` already written under ``emb/``."""
    have: set[str] = set()
    for path in iter_existing_embed_npz(emb_root):
        with np.load(path, allow_pickle=True) as data:
            key = "apply_id" if "apply_id" in data.files else "user_id"
            if key not in data.files:
                _log(f"[fill] skip {path} (no apply_id/user_id)")
                continue
            have.update(np.asarray(data[key]).astype(str).tolist())
    return have


def parse_fill_shard_index(path: Path, rank: int) -> int | None:
    """Index from ``fill_r{rank:02d}_sNNNNN.npz``, else ``None``."""
    prefix = f"{FILL_SHARD_PREFIX}r{rank:02d}_s"
    name = path.name
    if not name.startswith(prefix) or not name.endswith(".npz"):
        return None
    mid = name[len(prefix):-len(".npz")]
    return int(mid) if mid.isdigit() else None


def next_fill_shard_index(emb_dir: Path, rank: int) -> int:
    """First shard index that does not yet exist for this rank's ``fill_`` files."""
    idxs = [
        parse_fill_shard_index(p, rank)
        for p in emb_dir.glob(f"{FILL_SHARD_PREFIX}r{rank:02d}_s*.npz")
    ]
    present = [i for i in idxs if i is not None]
    return (max(present) + 1) if present else 0


def labeled_without_embeddings(df: pd.DataFrame, have: set[str]) -> pd.DataFrame:
    """Rows whose ``user_id`` is not in ``have``; order preserved."""
    mask = ~df["user_id"].astype(str).isin(have)
    return df.loc[mask].copy()


def discover_embed_npz(out: Path, split: str) -> list[Path]:
    """Packed ``rXX_sYYYYY.npz`` under ``emb/<split>/``, else legacy rank npz."""
    pack = embed_pack_dir(out, split)
    shards = sorted(p for p in pack.glob("r*_s*.npz") if p.is_file())
    if shards:
        return shards
    emb = out / "emb"
    if not emb.is_dir():
        return []
    if split == "train":
        legacy = sorted(emb.glob("train_n*_rank*.npz"))
        if legacy:
            return legacy
    return sorted(emb.glob(f"{split}_n*_rank*.npz"))


def load_packed_z(paths: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate shard ``apply_id`` / ``z``; keep the first row per id."""
    if not paths:
        raise ValueError("no embedding npz files")
    id_parts: list[np.ndarray] = []
    z_parts: list[np.ndarray] = []
    for path in paths:
        with np.load(path, allow_pickle=True) as data:
            key = "apply_id" if "apply_id" in data.files else "user_id"
            id_parts.append(np.asarray(data[key]).astype(str))
            z_parts.append(np.asarray(data["z"], dtype=np.float32))
    ids = np.concatenate(id_parts, axis=0)
    z = np.concatenate(z_parts, axis=0)
    _, first = np.unique(ids, return_index=True)
    first.sort()
    return ids[first], z[first]


def _ensure_month(df: pd.DataFrame) -> pd.DataFrame:
    if "month" in df.columns:
        return df
    out = df.copy()
    out["month"] = pd.to_datetime(out["eval_ts"]).dt.to_period("M").astype(str)
    return out


def align_labels_to_z(
    df: pd.DataFrame, ids: np.ndarray, z: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str], int]:
    """Inner-join label rows to packed vectors; return ``X, y, uids, months, n_miss``."""
    df = _ensure_month(df)
    pos = {u: i for i, u in enumerate(ids.tolist())}
    keep: list[int] = []
    ys: list[int] = []
    uids: list[str] = []
    months: list[str] = []
    for rec in df.itertuples(index=False):
        uid = str(rec.user_id)
        i = pos.get(uid)
        if i is None:
            continue
        keep.append(i)
        ys.append(int(rec.label))
        uids.append(uid)
        months.append(str(rec.month))
    n_miss = len(df) - len(keep)
    if not keep:
        return np.empty((0, z.shape[1]), dtype=z.dtype), np.asarray([], dtype=np.int64), [], [], n_miss
    return z[np.asarray(keep)], np.asarray(ys, dtype=np.int64), uids, months, n_miss


def _predict_chunks(clf: Any, X: np.ndarray, scaler: Any, chunk: int = 65_536) -> np.ndarray:
    out = np.empty(len(X), dtype=np.float64)
    for start in range(0, len(X), chunk):
        sl = X[start:start + chunk]
        if scaler is not None:
            sl = scaler.transform(sl)
        out[start:start + chunk] = clf.predict_proba(sl)[:, 1]
    return out


def _fit_clf(Xtr: np.ndarray, ytr: np.ndarray, model: str, seed: int) -> tuple[Any, Any]:
    from sklearn.preprocessing import StandardScaler

    from pragmatiq.training.probe import build_probe_classifier

    clf, needs_scaling = build_probe_classifier(model, seed)
    scaler = StandardScaler().fit(Xtr) if needs_scaling else None
    fit_x = scaler.transform(Xtr) if scaler is not None else Xtr
    clf.fit(fit_x, ytr)
    return clf, scaler


def resolve_probe_train(out: Path, train: pd.DataFrame, sample_n: int, seed: int) -> pd.DataFrame:
    """Use the sampled Oct table written at embed time when it exists."""
    if sample_n > 0:
        sample_path = out / f"labels_oot_train_n{sample_n}.parquet"
        if sample_path.exists():
            _log(f"[probe] train labels from {sample_path}")
            return load_split_labels(sample_path)
        _log(f"[probe] {sample_path} missing; stratifying train n={sample_n} seed={seed}")
        return stratified_sample_train(train, sample_n, seed)
    return train


def _raw_count_features(shards: Path, uids: list[str], df: pd.DataFrame) -> np.ndarray:
    from pragmatiq.data.dataset import ShardDataset
    from pragmatiq.training.probe import RawCountBaseline

    ds = ShardDataset(shards)
    ts_us = {str(u): int(pd.Timestamp(t).value // 1000)
             for u, t in zip(df["user_id"].astype(str), df["eval_ts"])}
    cutoffs = {u: ts_us[u] for u in uids if u in ts_us}
    _log(f"[probe] raw-count features n={len(uids):,}")
    feats = RawCountBaseline().features(ds, uids, cutoffs=cutoffs)
    ds.close()
    return feats


def _run_probe_from_pack(
    args: argparse.Namespace, train: pd.DataFrame, test: pd.DataFrame,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Fit/score from packed embeddings. Never loads the frozen backbone."""
    train_files = discover_embed_npz(args.out, "train")
    eval_files = discover_embed_npz(args.out, "eval")
    if not train_files:
        raise SystemExit(
            f"missing train embeddings under {args.out / 'emb'}; "
            "run --phases embed --embed-split train first"
        )
    if not eval_files:
        raise SystemExit(
            f"missing eval embeddings under {embed_pack_dir(args.out, 'eval')}; "
            "run --phases embed --embed-split eval first"
        )
    _log(f"[probe] loading train pack files={len(train_files)}")
    tr_ids, tr_z = load_packed_z(train_files)
    _log(f"[probe] loading eval pack files={len(eval_files)}")
    te_ids, te_z = load_packed_z(eval_files)
    train = resolve_probe_train(args.out, train, int(args.train_sample_n), args.seed)
    test = _ensure_month(test)
    Xtr, ytr, tr_uids, _, n_tr_miss = align_labels_to_z(train, tr_ids, tr_z)
    Xte, yte, te_uids, te_months, n_te_miss = align_labels_to_z(test, te_ids, te_z)
    if len(tr_uids) < 10 or len(te_uids) < 10:
        raise SystemExit(
            f"need >= 10 labeled rows with embeddings on each split; "
            f"got train {len(tr_uids)} eval {len(te_uids)}"
        )
    _log(
        f"[probe] aligned train {len(tr_uids):,}/{len(train):,} (miss {n_tr_miss:,}); "
        f"eval {len(te_uids):,}/{len(test):,} (miss {n_te_miss:,})"
    )
    _log(f"[probe] fitting {args.probe_model} on {Xtr.shape}")
    clf, scaler = _fit_clf(Xtr, ytr, args.probe_model, args.seed)
    probe_proba = _predict_chunks(clf, Xte, scaler)

    if args.skip_baseline:
        base_proba = np.full(len(yte), np.nan)
        overall_base = {"n": int(len(yte)), "n_pos": int(yte.sum()),
                        "prevalence": None, "auc": None, "pr_auc": None, "ok": False}
        monthly_b = [{"month": m, **overall_base} for m in sorted(set(te_months))]
        _log("[probe] skipped raw-count baseline")
    else:
        if not args.shards.exists():
            raise SystemExit(
                f"missing shards {args.shards}; tokenize byo_applied_probe or pass --skip-baseline"
            )
        both = pd.concat([
            train.loc[train["user_id"].astype(str).isin(tr_uids)],
            test.loc[test["user_id"].astype(str).isin(te_uids)],
        ], ignore_index=True)
        feats = _raw_count_features(args.shards, tr_uids + te_uids, both)
        n_tr = len(tr_uids)
        base_clf, base_scaler = _fit_clf(feats[:n_tr], ytr, args.probe_model, args.seed)
        base_proba = _predict_chunks(base_clf, feats[n_tr:], base_scaler)
        overall_base = score_split(yte, base_proba)
        monthly_b = monthly_scores(sorted(set(te_months)), yte, base_proba, te_months)

    eval_months = sorted(set(te_months))
    overall = {"probe": score_split(yte, probe_proba), "baseline": overall_base}
    monthly = monthly_scores(eval_months, yte, probe_proba, te_months)
    out = {
        **payload,
        "probe_model": args.probe_model,
        "train_n_split": payload.get("train_n"),
        "eval_n_split": payload.get("eval_n"),
        "train_n": int(len(tr_uids)),
        "eval_n": int(len(te_uids)),
        "train_share": (len(tr_uids) / max(len(tr_uids) + len(te_uids), 1)),
        "train_sample_n": int(args.train_sample_n),
        "n_train_embed_miss": int(n_tr_miss),
        "n_eval_embed_miss": int(n_te_miss),
        "packed": True,
        "skip_baseline": bool(args.skip_baseline),
        "overall": overall,
        "monthly": monthly,
        "monthly_baseline": monthly_b,
        "stability": stability_summary(monthly),
        "stability_baseline": stability_summary(monthly_b),
    }
    scores = pd.DataFrame({
        "user_id": te_uids,
        "label": yte,
        "month": te_months,
        "probe": probe_proba,
        "baseline": base_proba,
    })
    score_path = args.out / "scores.parquet"
    scores.to_parquet(score_path, index=False)
    _log(f"[probe] wrote {score_path} n={len(scores):,}")
    return out


def _release_embed_buffers() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def write_apply_embed_shard(
    path: Path, apply_ids: list[str], z: np.ndarray, meta: dict[str, Any],
) -> None:
    """Write one shard: ``apply_id`` (same as sequence ``user_id``) and ``z``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ids = np.asarray(apply_ids, dtype=object)
    np.savez(
        path,
        apply_id=ids,
        user_id=ids,
        z=np.asarray(z, dtype=np.float32),
        meta=np.array(json.dumps(meta, default=str)),
    )
    _log(f"[embed] wrote {len(apply_ids):,} vectors → {path}")


def _run_embed_split(
    args: argparse.Namespace, df: pd.DataFrame, split: str,
    *,
    pack_dir: Path | None = None,
    shard_prefix: str = "",
    start_shard: int = 0,
    manifest_prefix: str = "",
) -> None:
    """Embed this rank's users; flush ``apply_id``+``z`` shards into ``pack_dir``."""
    from pragmatiq import api
    from pragmatiq.data.dataset import ShardDataset
    from pragmatiq.models.pragmatiq import PragmaModel
    from pragmatiq.training.probe import cutoffs_from_labels, iter_embed_users

    sample_n = int(args.train_sample_n) if split == "train" else 0
    if split == "train" and sample_n > 0:
        sample_n = min(sample_n, len(df))
    rank = args.embed_rank
    world = args.embed_world_size
    shard_size = int(args.embed_shard_size)
    if pack_dir is None:
        pack_dir = embed_pack_dir(args.out, split)
    pack_dir.mkdir(parents=True, exist_ok=True)
    uids_all = df["user_id"].astype(str).tolist()
    uids = shard_user_ids(uids_all, rank=rank, world_size=world)
    extra = f" train_sample_n={sample_n}" if split == "train" else ""
    _log(
        f"[embed] split={split} rank={rank}/{world} ids {len(uids):,}/{len(uids_all):,}"
        f" shard_size={shard_size} dir={pack_dir} prefix={shard_prefix!r} "
        f"start_shard={start_shard}{extra}"
    )

    def _write_rank_manifest(n_embedded: int, n_files: int, files: list[str]) -> None:
        meta = {
            "split": split, "rank": rank, "world_size": world,
            "n_requested": len(uids), "n_embedded": n_embedded,
            "n_shards": n_files, "shard_size": shard_size,
            "token_budget": args.token_budget, "train_sample_n": sample_n,
            "seed": args.seed, "files": files, "pack_dir": str(pack_dir),
            "shard_prefix": shard_prefix, "start_shard": start_shard,
        }
        man = pack_dir / f"{manifest_prefix}r{rank:02d}_manifest.json"
        man.write_text(json.dumps(meta, indent=2) + "\n")

    if not uids:
        _write_rank_manifest(0, 0, [])
        return
    if not args.shards.exists():
        raise SystemExit(
            f"missing shards {args.shards}; tokenize byo_applied_probe with the v1 "
            "tokenizer first (hash 26e61241…)"
        )
    device = api._resolve_device(args.device)
    _log(f"[embed] device={device}; checking tokenizer hash")
    api._ensure_shard_tokenizer_matches_run(args.shards, args.run)
    _log(f"[embed] loading checkpoint {args.run}")
    model = PragmaModel.from_pretrained(args.run, device=device)
    _log(f"[embed] opening shards {args.shards}")
    ds = ShardDataset(args.shards)
    sub = df.set_index("user_id").loc[uids]
    eval_us = np.array([int(pd.Timestamp(t).value // 1000) for t in sub["eval_ts"]])
    cutoffs = cutoffs_from_labels(uids, eval_us)

    buf_ids: list[str] = []
    buf_z: list[np.ndarray] = []
    n_buf = 0
    shard_i = int(start_shard)
    n_embedded = 0
    files: list[str] = []

    def flush() -> None:
        nonlocal buf_ids, buf_z, n_buf, shard_i, n_embedded
        if n_buf == 0:
            return
        z = np.concatenate(buf_z, axis=0)
        path = embed_shard_file(pack_dir, rank, shard_i, prefix=shard_prefix)
        if path.exists():
            raise SystemExit(f"refusing to overwrite existing shard {path}")
        write_apply_embed_shard(path, buf_ids, z, {
            "split": split, "rank": rank, "shard": shard_i, "n": n_buf,
        })
        files.append(path.name)
        n_embedded += n_buf
        shard_i += 1
        buf_ids = []
        buf_z = []
        n_buf = 0
        del z
        _release_embed_buffers()

    for batch_ids, z in iter_embed_users(
        model, ds, token_budget=args.token_budget, device=device,
        user_ids=uids, cutoffs=cutoffs,
    ):
        buf_ids.extend(batch_ids)
        buf_z.append(np.asarray(z, dtype=np.float32))
        n_buf += len(batch_ids)
        del z
        if n_buf >= shard_size:
            flush()
    flush()
    ds.close()
    missing = len(uids) - n_embedded
    if missing:
        _log(f"[embed] {missing:,} requested ids missing from shards")
    _write_rank_manifest(n_embedded, len(files), files)
    _log(f"[embed] rank {rank} done n_embedded={n_embedded:,} files={len(files)} → {pack_dir}")


def main(argv: Iterable[str] | None = None) -> None:
    """Parse args, write the OOT split, optionally embed + fit + score."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", type=Path,
                    default=DATA_DIR / "byo_applied_probe" / "labels" / "byapplyid.parquet")
    ap.add_argument("--kept", type=Path,
                    default=DATA_DIR / "byo_applied_tmp" / "kept_applies.parquet")
    ap.add_argument("--shards", type=Path,
                    default=DATA_DIR / "tokenized_byo_applied_probe")
    ap.add_argument("--run", type=Path, default=Path("runs/byo_applied_large"))
    ap.add_argument("--out", type=Path, default=Path("logs/applied_oot_probe"))
    ap.add_argument("--label-col", dest="label_col", default=LABEL_COL)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--token-budget", dest="token_budget", type=int, default=12_800)
    ap.add_argument("--probe-model", dest="probe_model", default="gbdt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--phases", default="split,probe")
    ap.add_argument("--embed-split", dest="embed_split", default="train",
                    choices=EMBED_SPLITS,
                    help="label table to embed: train (Oct) or eval (Nov+Dec minus train uid)")
    ap.add_argument("--embed-rank", dest="embed_rank", type=int, default=0)
    ap.add_argument("--embed-world-size", dest="embed_world_size", type=int, default=1)
    ap.add_argument("--train-sample-n", dest="train_sample_n", type=int, default=TRAIN_SAMPLE_N,
                    help="stratified Oct train size for the GBDT head; 0 = full. eval is never sampled")
    ap.add_argument("--embed-shard-size", dest="embed_shard_size", type=int, default=EMBED_SHARD_SIZE,
                    help="flush apply_id embeddings to a new npz every this many users")
    ap.add_argument("--skip-baseline", dest="skip_baseline", action="store_true",
                    help="fit/score the embedding head only; skip raw-count floor")
    args = ap.parse_args(list(argv) if argv is not None else None)

    phases = tuple(p.strip() for p in args.phases.split(",") if p.strip())
    unknown = [p for p in phases if p not in ALL_PHASES]
    if unknown:
        raise SystemExit(f"unknown phase(s) {unknown}; known: {list(ALL_PHASES)}")
    if args.embed_world_size < 1:
        raise SystemExit(f"--embed-world-size must be >= 1, got {args.embed_world_size}")
    if not 0 <= args.embed_rank < args.embed_world_size:
        raise SystemExit(
            f"--embed-rank must be in [0, {args.embed_world_size}), got {args.embed_rank}"
        )

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        datefmt="%H:%M:%S", stream=sys.stderr, force=True)
    args.out.mkdir(parents=True, exist_ok=True)
    _force_tqdm_in_nohup_logs()
    _log(f"[start] phases={phases} label_col={args.label_col} out={args.out}")

    if "embed" in phases and "fill" not in phases:
        embed_labels = _label_parquet_path(args.out, args.embed_split)
        if not embed_labels.exists():
            raise SystemExit(f"missing {embed_labels}; run --phases split first")
    need_split = "split" in phases or (
        "probe" in phases and not _label_parquet_path(args.out, "train").exists()
    )
    if need_split:
        df = load_oot_labeled(args.labels, args.kept, label_col=args.label_col)
        rows = month_table(df)
        (args.out / "months.json").write_text(
            json.dumps({"n": int(len(df)), "label_col": args.label_col, "months": rows}, indent=2)
            + "\n"
        )
        _log(json.dumps({"n": int(len(df)), "months": rows}, indent=2))

        train, test = apply_oot_split(df)
        split_payload: dict[str, Any] = {
            "label_col": args.label_col,
            "train_months": [TRAIN_MONTH],
            "eval_months": list(EVAL_MONTHS),
            "train_n": int(len(train)),
            "eval_n": int(len(test)),
            "train_share": (len(train) / len(df)) if len(df) else None,
            "train_pos": int(train["label"].sum()),
            "eval_pos": int(test["label"].sum()),
            "n_train_uid": int(train["xy_user_id"].nunique()),
            "n_eval_uid": int(test["xy_user_id"].nunique()),
            "months": rows,
        }
        (args.out / "split.json").write_text(json.dumps(split_payload, indent=2) + "\n")
        write_label_table(train, _label_parquet_path(args.out, "train"))
        write_label_table(test, _label_parquet_path(args.out, "eval"))
        _log(
            f"[split] train {TRAIN_MONTH} n={len(train):,} pos={int(train['label'].sum()):,}; "
            f"eval {list(EVAL_MONTHS)} n={len(test):,} pos={int(test['label'].sum()):,}"
        )
    elif "probe" in phases:
        train = load_split_labels(_label_parquet_path(args.out, "train"))
        test = load_split_labels(_label_parquet_path(args.out, "eval"))
        split_path = args.out / "split.json"
        split_payload = json.loads(split_path.read_text()) if split_path.exists() else {}
        _log(f"[split] reused train n={len(train):,} eval n={len(test):,}")
    else:
        train = pd.DataFrame()
        test = pd.DataFrame()
        split_payload = {}

    if "embed" in phases:
        embed_df = load_split_labels(_label_parquet_path(args.out, args.embed_split))
        _log(f"[embed] loaded {args.embed_split} labels n={len(embed_df):,}")
        if args.embed_split == "train" and args.train_sample_n > 0:
            n0 = len(embed_df)
            pos0 = int(embed_df["label"].sum())
            embed_df = stratified_sample_train(embed_df, args.train_sample_n, args.seed)
            _log(
                f"[embed] sampled train {n0:,} (pos={pos0:,}) -> {len(embed_df):,} "
                f"pos={int(embed_df['label'].sum()):,} seed={args.seed}"
            )
            if args.embed_rank == 0:
                sample_path = args.out / f"labels_oot_train_n{len(embed_df)}.parquet"
                write_label_table(embed_df, sample_path)
                _log(f"[embed] wrote {sample_path}")
        _run_embed_split(args, embed_df, args.embed_split)

    if "fill" in phases:
        labeled = load_oot_labeled(args.labels, args.kept, label_col=args.label_col)
        emb_root = args.out / "emb"
        _log(f"[fill] scanning existing npz under {emb_root}")
        have = collect_embedded_ids(emb_root)
        miss = labeled_without_embeddings(labeled, have)
        _log(
            f"[fill] labeled Oct-Dec {len(labeled):,}; already embedded {len(have):,}; "
            f"missing {len(miss):,}"
        )
        if args.embed_rank == 0:
            fill_labels = args.out / "labels_oot_fill.parquet"
            write_label_table(miss, fill_labels)
            _log(f"[fill] wrote {fill_labels}")
        start = next_fill_shard_index(emb_root, args.embed_rank)
        _run_embed_split(
            args, miss, "fill",
            pack_dir=emb_root,
            shard_prefix=FILL_SHARD_PREFIX,
            start_shard=start,
            manifest_prefix=FILL_SHARD_PREFIX,
        )

    if "probe" not in phases:
        if "fill" in phases:
            _log(f"→ {args.out / 'emb'}")
        elif "embed" in phases:
            _log(f"→ {embed_pack_dir(args.out, args.embed_split)}")
        else:
            _log(f"→ {args.out / 'split.json'}")
        return

    result = _run_probe_from_pack(args, train, test, split_payload)
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    _write_report_md(args.out / "report.md", result)
    _log(json.dumps(result["overall"], indent=2, default=str))
    _log(f"→ {args.out / 'metrics.json'}")
    _log(f"→ {args.out / 'report.md'}")
    _log(f"→ {args.out / 'scores.parquet'}")


if __name__ == "__main__":
    main()
