#!/usr/bin/env python3
"""Experiment-8 OOT probe: Oct GBDT head, Nov+Dec eval minus train uids.

Frozen ``byo_applied_large`` embeddings with ``eval_ts`` truncation. Same
``gbdt`` head and raw-count floor as ``scripts/byo_time_split_probe.py``.

Do **not** call ``pragmatiq probe`` / ``api.probe`` (random 70/30).

``label`` is ``if_P6M2`` (0/1 only; other values dropped). Shard ``user_id``
is ``apply_id``; person leak uses ``xy_user_id`` from ``kept_applies``.

Phases (``--phases`` runs a subset):

``split``   build Oct / Nov+Dec-minus-train-uid label tables.
``embed``   frozen forward on one rank's slice of ``--embed-split`` (``train`` or ``eval``).
``probe``   single-process embed+fit (do not use with 8-card embed).

8-card embed (independent processes, no NCCL); wait until train ranks finish
before starting eval on the same GPUs::

    python scripts/byo_applied_oot_probe.py --phases split
    CUDA_VISIBLE_DEVICES=0 python -u scripts/byo_applied_oot_probe.py --phases embed --embed-split train --embed-rank 0 --embed-world-size 8
    CUDA_VISIBLE_DEVICES=0 python -u scripts/byo_applied_oot_probe.py --phases embed --embed-split eval --embed-rank 0 --embed-world-size 8
"""

from __future__ import annotations

import argparse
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
    _run_probe,
    _write_report_md,
    month_table,
    write_label_table,
)

ALL_PHASES = ("split", "embed", "probe")
EMBED_SPLITS = ("train", "eval")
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


def embed_npz_path(out: Path, split: str, rank: int, world_size: int) -> Path:
    return out / "emb" / f"{split}_rank{rank}of{world_size}.npz"


def save_embeddings(path: Path, emb: dict[str, np.ndarray], meta: dict[str, Any]) -> None:
    """Write ``user_id`` + ``z`` arrays plus a JSON ``meta`` string."""
    path.parent.mkdir(parents=True, exist_ok=True)
    uids = list(emb)
    if uids:
        z = np.stack([np.asarray(emb[u], dtype=np.float32) for u in uids])
    else:
        z = np.zeros((0, 0), dtype=np.float32)
    np.savez_compressed(
        path,
        user_id=np.array(uids, dtype=object),
        z=z,
        meta=np.array(json.dumps(meta, default=str)),
    )
    _log(f"[embed] wrote {len(uids):,} vectors → {path}")


def _run_embed_split(args: argparse.Namespace, df: pd.DataFrame, split: str) -> None:
    """Embed ``df``'s users on this rank; write ``emb/{split}_rank{{k}}of{{w}}.npz``."""
    from pragmatiq import api
    from pragmatiq.data.dataset import ShardDataset
    from pragmatiq.models.pragmatiq import PragmaModel
    from pragmatiq.training.probe import cutoffs_from_labels, embed_users

    rank = args.embed_rank
    world = args.embed_world_size
    uids_all = df["user_id"].astype(str).tolist()
    uids = shard_user_ids(uids_all, rank=rank, world_size=world)
    _log(f"[embed] split={split} rank={rank}/{world} ids {len(uids):,}/{len(uids_all):,}")
    if not uids:
        meta = {
            "split": split, "rank": rank, "world_size": world,
            "n_requested": 0, "n_embedded": 0, "token_budget": args.token_budget,
        }
        out_path = embed_npz_path(args.out, split, rank, world)
        save_embeddings(out_path, {}, meta)
        (out_path.with_suffix(".json")).write_text(json.dumps(meta, indent=2) + "\n")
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
    emb = embed_users(model, ds, token_budget=args.token_budget, device=device,
                      user_ids=uids, cutoffs=cutoffs)
    ds.close()
    missing = len(uids) - len(emb)
    if missing:
        _log(f"[embed] {missing:,} requested ids missing from shards")
    meta = {
        "split": split,
        "rank": rank,
        "world_size": world,
        "n_requested": len(uids),
        "n_embedded": len(emb),
        "token_budget": args.token_budget,
    }
    out_path = embed_npz_path(args.out, split, rank, world)
    save_embeddings(out_path, emb, meta)
    (out_path.with_suffix(".json")).write_text(json.dumps(meta, indent=2) + "\n")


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

    if "embed" in phases:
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
        _run_embed_split(args, embed_df, args.embed_split)

    if "probe" not in phases:
        if "embed" in phases:
            _log(f"→ {embed_npz_path(args.out, args.embed_split, args.embed_rank, args.embed_world_size)}")
        else:
            _log(f"→ {args.out / 'split.json'}")
        return

    if not args.shards.exists():
        raise SystemExit(
            f"missing shards {args.shards}; tokenize byo_applied_probe with the v1 "
            "tokenizer first (hash 26e61241…)"
        )
    result = _run_probe(args, train, test, [TRAIN_MONTH], split_payload)
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    _write_report_md(args.out / "report.md", result)
    _log(json.dumps(result["overall"], indent=2, default=str))
    _log(f"→ {args.out / 'metrics.json'}")
    _log(f"→ {args.out / 'report.md'}")
    _log(f"→ {args.out / 'scores.parquet'}")


if __name__ == "__main__":
    main()
