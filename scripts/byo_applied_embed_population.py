#!/usr/bin/env python3
"""Embed every train-month and OOT apply, including rows with no label.

The 2026 probe only embedded labeled applies (and, for train, a 100k
sample). This script takes the full kept population in those months.
A missing ``if_P6M2`` does not drop the apply. OOT still drops every
person who has any kept apply in the train months, labeled or not, so
the two sets stay the same person partition as the probe. Pass
``--keep-train-people`` to embed those 2026 applies too.

Defaults are ``byo_applied_large_v3``. Train months read
``tokenized_byo_applied_v3_probe``; OOT months read
``tokenized_byo_applied_v3_26q1``. History is cut at ``apply_date``.

Writes ``<out>/ids_<split>.parquet`` and ``<out>/emb/<split>/rXX_sYYYYY.npz``.
Refuses ``logs/applied_oot_probe*`` and ``logs/applied_oot*_26q1`` so a
finished probe pack is not overwritten. Run ``--phases ids`` once, then
one embed process per GPU with ``CUDA_VISIBLE_DEVICES`` set to that rank.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from byo_applied_oot_probe import (  # noqa: E402
    DATA_DIR,
    EMBED_SHARD_SIZE,
    LABEL_COL,
    _force_tqdm_in_nohup_logs,
    _log,
    _run_embed_split,
    parse_months,
)

TRAIN_MONTHS = ("2025-10", "2025-11", "2025-12")
OOT_MONTHS = ("2026-01", "2026-02", "2026-03")
SPLITS = ("train", "oot")
FORBIDDEN_OUT_NAMES = frozenset({
    "applied_oot_probe",
    "applied_oot_probe_v3",
    "applied_oot_26q1",
    "applied_oot_v3_26q1",
})
KEPT_COLS = ("apply_id", "xy_user_id", "apply_date")


def population_frame(kept: pd.DataFrame, months: tuple[str, ...]) -> pd.DataFrame:
    """Kept applies whose month is in ``months``. Label is not consulted.

    ``user_id`` is ``apply_id`` (the shard slot). ``eval_ts`` is the apply
    timestamp used later to truncate history. Duplicate apply ids keep the
    first row.
    """
    missing = [c for c in KEPT_COLS if c not in kept.columns]
    if missing:
        raise KeyError(f"kept missing {missing}")
    df = kept.loc[:, list(KEPT_COLS)].copy()
    df["apply_id"] = df["apply_id"].astype(str)
    df["xy_user_id"] = df["xy_user_id"].astype(str)
    raw_ts = df["apply_date"]
    if pd.api.types.is_datetime64_any_dtype(raw_ts):
        df["eval_ts"] = pd.to_datetime(raw_ts, errors="coerce")
    else:
        # format="mixed" so a date and a datetime in one column both parse.
        df["eval_ts"] = pd.to_datetime(raw_ts, errors="coerce", format="mixed")
    df = df.dropna(subset=["eval_ts", "xy_user_id", "apply_id"])
    df = df.loc[df["apply_id"].ne("") & df["xy_user_id"].ne("")].copy()
    df["month"] = df["eval_ts"].dt.strftime("%Y-%m")
    df = df.loc[df["month"].isin(months)].copy()
    df = df.drop_duplicates("apply_id", keep="first")
    df = df.sort_values("apply_id", kind="mergesort")
    out = pd.DataFrame({
        "user_id": df["apply_id"].to_numpy(),
        "xy_user_id": df["xy_user_id"].to_numpy(),
        "eval_ts": df["eval_ts"].to_numpy(),
        "month": df["month"].to_numpy(),
    })
    return out.reset_index(drop=True)


def exclude_people(frame: pd.DataFrame, person_ids: set[str]) -> pd.DataFrame:
    """Drop rows whose ``xy_user_id`` is in ``person_ids``. Order preserved."""
    if not person_ids:
        return frame.reset_index(drop=True)
    keep = ~frame["xy_user_id"].astype(str).isin(person_ids)
    return frame.loc[keep].reset_index(drop=True)


def attach_labels(
    frame: pd.DataFrame, labels: pd.DataFrame | None, label_col: str,
) -> pd.DataFrame:
    """Left-join 0/1 labels. Other values and missing ids become null.

    The row stays either way. ``labels`` may key on ``apply_id`` or
    ``user_id``.
    """
    out = frame.copy()
    out["label"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    if labels is None or labels.empty:
        return out
    id_col = "apply_id" if "apply_id" in labels.columns else "user_id"
    if id_col not in labels.columns:
        raise KeyError("labels need apply_id or user_id")
    if label_col not in labels.columns:
        raise KeyError(f"labels missing {label_col}")
    lab = labels.loc[:, [id_col, label_col]].copy()
    lab[id_col] = lab[id_col].astype(str)
    y = pd.to_numeric(lab[label_col], errors="coerce")
    ok = y.isin((0, 1))
    lab = lab.loc[ok, [id_col]].copy()
    lab["label"] = y.loc[ok].astype("int64")
    lab = lab.drop_duplicates(id_col, keep="first")
    lab = lab.rename(columns={id_col: "user_id"})
    merged = out.drop(columns=["label"]).merge(lab, on="user_id", how="left")
    merged["label"] = merged["label"].astype("Int64")
    return merged


def assert_safe_out(out: Path) -> None:
    """Refuse probe directories that already hold a finished score pack."""
    if out.name in FORBIDDEN_OUT_NAMES:
        raise SystemExit(
            f"refusing to write into {out}; use a new directory such as "
            "logs/applied_embed_v3_population"
        )


def ids_path(out: Path, split: str) -> Path:
    return out / f"ids_{split}.parquet"


def write_ids(frame: pd.DataFrame, path: Path) -> None:
    """Write the population table. Null labels stay null."""
    path.parent.mkdir(parents=True, exist_ok=True)
    label_values = [
        None if pd.isna(v) else int(v) for v in frame["label"].tolist()
    ]
    table = pa.table({
        "user_id": pa.array(frame["user_id"].astype(str).tolist(), type=pa.string()),
        "xy_user_id": pa.array(frame["xy_user_id"].astype(str).tolist(), type=pa.string()),
        "eval_ts": pa.Array.from_pandas(pd.to_datetime(frame["eval_ts"])).cast(pa.timestamp("us")),
        "month": pa.array(frame["month"].astype(str).tolist(), type=pa.string()),
        "label": pa.array(label_values, type=pa.int64()),
    })
    pq.write_table(table, path, compression="zstd")


def read_ids(path: Path) -> pd.DataFrame:
    """Read ``write_ids`` output. ``label`` is nullable Int64."""
    if not path.exists():
        raise SystemExit(f"missing {path}; run --phases ids first")
    df = pq.read_table(path).to_pandas()
    df["user_id"] = df["user_id"].astype(str)
    df["xy_user_id"] = df["xy_user_id"].astype(str)
    df["eval_ts"] = pd.to_datetime(df["eval_ts"])
    df["label"] = df["label"].astype("Int64")
    return df


def read_kept(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"missing kept {path}")
    return pq.read_table(path, columns=list(KEPT_COLS)).to_pandas()


def read_label_file(path: Path | None, label_col: str) -> pd.DataFrame | None:
    if path is None:
        return None
    if not path.exists():
        raise SystemExit(f"missing labels {path}")
    schema_names = pq.ParquetFile(path).schema_arrow.names
    id_col = "apply_id" if "apply_id" in schema_names else "user_id"
    col = label_col if label_col in schema_names else "label"
    if col not in schema_names:
        raise SystemExit(f"{path} has neither {label_col!r} nor 'label'")
    return pq.read_table(path, columns=[id_col, col]).to_pandas().rename(columns={col: label_col})


def build_population(args: argparse.Namespace) -> pd.DataFrame:
    """Train months, or OOT months minus train-month people."""
    months = parse_months(args.months)
    frame = population_frame(read_kept(args.kept), months)
    n_window = len(frame)
    dropped = 0
    if args.split == "oot" and not args.keep_train_people:
        train_months = parse_months(args.train_months)
        people = set(population_frame(read_kept(args.train_kept), train_months)["xy_user_id"])
        n_before = len(frame)
        frame = exclude_people(frame, people)
        dropped = n_before - len(frame)
        _log(
            f"[ids] drop train-month people {n_before:,} -> {len(frame):,} "
            f"(people={len(people):,})"
        )
    labels = read_label_file(args.labels, args.label_col)
    frame = attach_labels(frame, labels, args.label_col)
    if args.labeled_only:
        n_before = len(frame)
        frame = frame.loc[frame["label"].notna()].reset_index(drop=True)
        _log(f"[ids] labeled-only {n_before:,} -> {len(frame):,}")
    n_lab = int(frame["label"].notna().sum())
    _log(
        f"[ids] split={args.split} months={list(months)} window={n_window:,} "
        f"dropped_people={dropped:,} kept={len(frame):,} labeled={n_lab:,} "
        f"unlabeled={len(frame) - n_lab:,}"
    )
    return frame


def split_defaults(split: str) -> dict[str, Any]:
    """v3 paths. OOT uses the 2026 shards; train uses the 2025 probe shards."""
    if split == "train":
        return {
            "kept": DATA_DIR / "applied_v3/byo_applied_tmp/kept_applies.parquet",
            "months": ",".join(TRAIN_MONTHS),
            "shards": DATA_DIR / "tokenized_byo_applied_v3_probe",
            "labels": DATA_DIR / "applied_v3/byo_applied_probe/labels/byapplyid.parquet",
        }
    return {
        "kept": DATA_DIR / "applied_26q1/byo_applied_tmp/kept_applies.parquet",
        "months": ",".join(OOT_MONTHS),
        "shards": DATA_DIR / "tokenized_byo_applied_v3_26q1",
        "labels": DATA_DIR / "labels_byapplyid_26.parquet",
    }


def main(argv: list[str] | None = None) -> None:
    """Write the id list, then embed this rank's slice."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--split", choices=SPLITS, required=True)
    known, _ = pre.parse_known_args(argv)
    defaults = split_defaults(known.split)

    ap = argparse.ArgumentParser(description=__doc__, parents=[pre])
    ap.add_argument("--kept", type=Path, default=defaults["kept"])
    ap.add_argument("--months", default=defaults["months"])
    ap.add_argument("--train-kept", dest="train_kept", type=Path,
                    default=DATA_DIR / "applied_v3/byo_applied_tmp/kept_applies.parquet")
    ap.add_argument("--train-months", dest="train_months", default=",".join(TRAIN_MONTHS))
    ap.add_argument("--labels", type=Path, default=defaults["labels"])
    ap.add_argument("--label-col", dest="label_col", default=LABEL_COL)
    ap.add_argument("--shards", type=Path, default=defaults["shards"])
    ap.add_argument("--run", type=Path, default=Path("runs/byo_applied_large_v3"))
    ap.add_argument("--out", type=Path, default=Path("logs/applied_embed_v3_population"))
    ap.add_argument("--phases", default="ids,embed")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--token-budget", dest="token_budget", type=int, default=12_800)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--embed-rank", dest="embed_rank", type=int, default=0)
    ap.add_argument("--embed-world-size", dest="embed_world_size", type=int, default=1)
    ap.add_argument("--embed-shard-size", dest="embed_shard_size", type=int, default=EMBED_SHARD_SIZE)
    ap.add_argument("--train-sample-n", dest="train_sample_n", type=int, default=0)
    ap.add_argument("--keep-train-people", dest="keep_train_people", action="store_true",
                    help="OOT only: also embed 2026 applies of people seen in the train months")
    ap.add_argument("--labeled-only", dest="labeled_only", action="store_true",
                    help="ids phase: keep only applies that have a 0/1 label")
    ap.add_argument("--keep-profile-keys", dest="keep_profile_keys", default="",
                    help="comma-separated profile keys; the model sees only these profile "
                         "attributes (everything else is dropped at read time). blank = full profile")
    args = ap.parse_args(argv)

    phases = tuple(p.strip() for p in args.phases.split(",") if p.strip())
    unknown = [p for p in phases if p not in ("ids", "embed")]
    if unknown:
        raise SystemExit(f"unknown phase(s) {unknown}; known: ids, embed")
    if args.embed_world_size < 1 or not 0 <= args.embed_rank < args.embed_world_size:
        raise SystemExit(
            f"--embed-rank must be in [0, {args.embed_world_size}), got {args.embed_rank}"
        )
    if args.split == "oot" and not args.keep_train_people and not args.train_kept:
        raise SystemExit("oot requires --train-kept so train-month people can be dropped")
    assert_safe_out(args.out)
    if args.keep_profile_keys.strip() and args.out.name == "applied_embed_v3_population":
        raise SystemExit(
            "filtered-profile embeddings must not share the unfiltered pack; "
            "use e.g. --out logs/applied_embed_v3_basic6"
        )

    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        datefmt="%H:%M:%S", stream=sys.stderr, force=True)
    _force_tqdm_in_nohup_logs()
    _log(f"[start] split={args.split} phases={phases} out={args.out}")

    path = ids_path(args.out, args.split)
    if "ids" in phases:
        if args.embed_rank != 0:
            raise SystemExit("run --phases ids on rank 0 only, then embed")
        frame = build_population(args)
        write_ids(frame, path)
        summary = {
            "split": args.split,
            "n": int(len(frame)),
            "n_labeled": int(frame["label"].notna().sum()),
            "n_unlabeled": int(frame["label"].isna().sum()),
            "months": frame["month"].value_counts().sort_index().to_dict(),
        }
        (args.out / f"ids_{args.split}.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )
        _log(f"[ids] wrote {path} {json.dumps(summary)}")
        if phases == ("ids",):
            return

    if "embed" in phases:
        frame = read_ids(path)
        _log(f"[embed] loaded {path} n={len(frame):,}")
        _run_embed_split(args, frame, args.split)


if __name__ == "__main__":
    main()
