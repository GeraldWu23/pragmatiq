#!/usr/bin/env python3
"""Time-split probe on the labeled eval cohort.

The random 70/30 probe mixes 2025-01 and 2025-12 in both folds. This script
cuts **complete calendar months** from January 2025 so the GBDT head is fit on
the earliest 1/4–1/3 of applies and scored on later months — overall, and
month-by-month, to see whether the frozen embedding stays stable.

Phases (``--phases`` runs a subset):

``months``  read ``labels_user_eval.parquet``, write the per-month table.
``split``   lock train months (prefix of 2025 starting in January) and write
            the two label tables.
``probe``   embed once (eval_ts truncation), fit on train months, score the
            remaining months overall and per month; same head on raw-count
            features as the floor.

Example::

    python scripts/byo_time_split_probe.py --phases months,split
    CUDA_VISIBLE_DEVICES=0 python scripts/byo_time_split_probe.py
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ALL_PHASES = ("months", "split", "probe")
FRAC_LO = 0.25
FRAC_HI = 1.0 / 3.0
START_MONTH = "2025-01"
MIN_MONTH_N = 30
MIN_MONTH_POS = 2
LABEL_SCHEMA = pa.schema([
    pa.field("user_id", pa.string(), nullable=False),
    pa.field("label", pa.int64(), nullable=False),
    pa.field("eval_ts", pa.timestamp("us"), nullable=False),
])


def _log(msg: str) -> None:
    print(msg, flush=True)


def _force_tqdm_in_nohup_logs() -> None:
    """``progress()`` skips tqdm when stderr is not a TTY, so ``nohup`` logs
    stay blank. Tokenize writes a tqdm bar into the same kind of log; do that."""
    import pragmatiq.progress as _progress

    def _bar(iterable, total=None, desc="", unit="it", enabled=True):
        if not enabled:
            yield from iterable
            return
        from tqdm.auto import tqdm

        yield from tqdm(iterable, total=total, desc=desc, unit=unit,
                        disable=False, file=sys.stderr, mininterval=1.0)

    _progress.progress = _bar


def month_key(ts: Any) -> str:
    """Calendar month ``YYYY-MM`` of an apply timestamp."""
    t = pd.Timestamp(ts)
    return f"{t.year:04d}-{t.month:02d}"


def load_labels(path: str | Path) -> pd.DataFrame:
    """Read the user-level label table and attach a ``month`` column."""
    df = pq.read_table(path).to_pandas()
    need = {"user_id", "label", "eval_ts"}
    if not need <= set(df.columns):
        raise KeyError(f"{path} needs {sorted(need)}, got {list(df.columns)}")
    df = df.copy()
    df["user_id"] = df["user_id"].astype(str)
    df["label"] = df["label"].astype("int64")
    df["eval_ts"] = pd.to_datetime(df["eval_ts"])
    df["month"] = df["eval_ts"].map(month_key)
    return df


def month_table(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Per-month counts in calendar order."""
    rows: list[dict[str, Any]] = []
    for month, sub in df.groupby("month", sort=True):
        n = int(len(sub))
        n_pos = int(sub["label"].sum())
        rows.append({
            "month": str(month),
            "n": n,
            "n_pos": n_pos,
            "prevalence": round(n_pos / n, 6) if n else None,
            "share": round(n / len(df), 6) if len(df) else None,
        })
    return rows


def pick_train_months(
    rows: list[dict[str, Any]],
    *,
    frac_lo: float = FRAC_LO,
    frac_hi: float = FRAC_HI,
    start: str = START_MONTH,
    total_n: int | None = None,
) -> tuple[list[str], float]:
    """Take the shortest January-starting prefix whose share is in ``[lo, hi]``.

    Complete months only. If the first month already exceeds ``hi``, it is still
    taken (cannot split a month). Months before ``start`` are never training.
    """
    total = int(total_n if total_n is not None else sum(int(r["n"]) for r in rows))
    if total <= 0:
        raise ValueError("no labeled users to split")
    chosen: list[str] = []
    acc = 0
    for row in rows:
        month = str(row["month"])
        if month < start:
            continue
        nxt = acc + int(row["n"])
        frac = nxt / total
        if frac < frac_lo:
            chosen.append(month)
            acc = nxt
            continue
        if frac <= frac_hi:
            chosen.append(month)
            acc = nxt
            break
        if not chosen:
            chosen.append(month)
            acc = nxt
        break
    if not chosen:
        raise ValueError(f"no month on or after {start} in { [r['month'] for r in rows] }")
    return chosen, acc / total


def apply_split(df: pd.DataFrame, train_months: Iterable[str]
                ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Partition labeled users by whether ``month`` is in the train prefix."""
    train_set = set(train_months)
    train = df[df["month"].isin(train_set)].copy()
    test = df[~df["month"].isin(train_set)].copy()
    return train, test


def write_label_table(df: pd.DataFrame, path: Path) -> None:
    """Write the probe contract: ``user_id, label, eval_ts``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {"user_id": pa.array(df["user_id"].astype(str), type=pa.string()),
         "label": pa.array(df["label"].astype("int64"), type=pa.int64()),
         "eval_ts": pa.array(pd.to_datetime(df["eval_ts"]), type=pa.timestamp("us"))},
        schema=LABEL_SCHEMA,
    )
    pq.write_table(table, path, compression="zstd")


def score_split(y: np.ndarray, proba: np.ndarray, *,
                min_n: int = MIN_MONTH_N, min_pos: int = MIN_MONTH_POS
                ) -> dict[str, Any]:
    """ROC-AUC / PR-AUC; ``ok=False`` when a slice is too thin to rank."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    n = int(len(y))
    n_pos = int(np.asarray(y).sum())
    out: dict[str, Any] = {
        "n": n, "n_pos": n_pos,
        "prevalence": round(n_pos / n, 6) if n else None,
        "auc": None, "pr_auc": None, "ok": False,
    }
    if n < min_n or n_pos < min_pos or n_pos >= n:
        return out
    yb = np.asarray(y)
    pb = np.asarray(proba)
    out["auc"] = float(roc_auc_score(yb, pb))
    out["pr_auc"] = float(average_precision_score(yb, pb))
    out["ok"] = True
    return out


def monthly_scores(months: list[str], y: np.ndarray, proba: np.ndarray,
                   month_of: list[str], **kw: Any) -> list[dict[str, Any]]:
    """Per-month ranking using one already-fitted model's scores."""
    y = np.asarray(y)
    proba = np.asarray(proba)
    keys = np.asarray(month_of)
    rows = []
    for month in months:
        mask = keys == month
        row = score_split(y[mask], proba[mask], **kw)
        row["month"] = month
        rows.append(row)
    return rows


def stability_summary(monthly: list[dict[str, Any]]) -> dict[str, Any]:
    """How much monthly AUC moves; only months with a finite AUC."""
    aucs = [(r["month"], r["auc"]) for r in monthly if r.get("ok") and r.get("auc") is not None]
    if len(aucs) < 2:
        return {"n_scored_months": len(aucs), "auc_min": None, "auc_max": None,
                "auc_range": None, "first_month": None, "last_month": None,
                "first_minus_last": None}
    vals = [a for _, a in aucs]
    first_m, first_a = aucs[0]
    last_m, last_a = aucs[-1]
    return {
        "n_scored_months": len(aucs),
        "auc_min": min(vals),
        "auc_max": max(vals),
        "auc_range": max(vals) - min(vals),
        "first_month": first_m,
        "last_month": last_m,
        "first_minus_last": first_a - last_a,
    }


def _stack_xy(df: pd.DataFrame, embeddings: dict[str, np.ndarray]
              ) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    xs: list[np.ndarray] = []
    ys: list[int] = []
    uids: list[str] = []
    months: list[str] = []
    for rec in df.itertuples(index=False):
        uid = str(rec.user_id)
        if uid not in embeddings:
            continue
        xs.append(embeddings[uid])
        ys.append(int(rec.label))
        uids.append(uid)
        months.append(str(rec.month))
    if len(xs) < 10:
        raise ValueError(f"only {len(xs)} labeled users have embeddings; need >= 10")
    return np.stack(xs), np.asarray(ys), uids, months


def _fit_predict(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray,
                 model: str, seed: int) -> np.ndarray:
    from sklearn.preprocessing import StandardScaler

    from pragmatiq.training.probe import build_probe_classifier

    clf, needs_scaling = build_probe_classifier(model, seed)
    if needs_scaling:
        scaler = StandardScaler().fit(Xtr)
        Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)
    clf.fit(Xtr, ytr)
    return clf.predict_proba(Xte)[:, 1]


def _write_report_md(path: Path, payload: dict[str, Any]) -> None:
    ov = payload["overall"]
    lines = [
        "# Time-split probe",
        "",
        f"- train months: {', '.join(payload['train_months'])} "
        f"({payload['train_n']:,} users, share {payload['train_share']:.3f})",
        f"- eval months: {', '.join(payload['eval_months'])} ({payload['eval_n']:,} users)",
        "",
        "## Overall (eval months)",
        "",
        "| | ROC-AUC | PR-AUC | n | n_pos |",
        "| --- | --- | --- | --- | --- |",
        f"| probe | {ov['probe']['auc']} | {ov['probe']['pr_auc']} | "
        f"{ov['probe']['n']} | {ov['probe']['n_pos']} |",
        f"| raw-count | {ov['baseline']['auc']} | {ov['baseline']['pr_auc']} | "
        f"{ov['baseline']['n']} | {ov['baseline']['n_pos']} |",
        "",
        "## Per eval month",
        "",
        "| month | n | n_pos | probe AUC | probe PR | baseline AUC | baseline PR |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    by_m = {r["month"]: r for r in payload["monthly"]}
    by_b = {r["month"]: r for r in payload["monthly_baseline"]}
    for month in payload["eval_months"]:
        p = by_m[month]
        b = by_b[month]
        def fmt(row: dict[str, Any], key: str) -> str:
            v = row.get(key)
            return "" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.4f}"
        lines.append(
            f"| {month} | {p['n']} | {p['n_pos']} | {fmt(p, 'auc')} | {fmt(p, 'pr_auc')} | "
            f"{fmt(b, 'auc')} | {fmt(b, 'pr_auc')} |"
        )
    stab = payload["stability"]
    lines += [
        "",
        "## Stability",
        "",
        f"- scored months: {stab['n_scored_months']}",
        f"- probe AUC range (max−min): {stab['auc_range']}",
        f"- first ({stab['first_month']}) − last ({stab['last_month']}): "
        f"{stab['first_minus_last']}",
        "",
    ]
    path.write_text("\n".join(lines) + "\n")


def _run_probe(args: argparse.Namespace, train: pd.DataFrame, test: pd.DataFrame,
               train_months: list[str], payload: dict[str, Any]) -> dict[str, Any]:
    _log("[probe] importing pragmatiq / torch (can sit here a while)")
    from pragmatiq import api
    from pragmatiq.data.dataset import ShardDataset
    from pragmatiq.models.pragmatiq import PragmaModel
    from pragmatiq.training.probe import RawCountBaseline, cutoffs_from_labels, embed_users

    device = api._resolve_device(args.device)
    _log(f"[probe] device={device}; checking tokenizer hash")
    api._ensure_shard_tokenizer_matches_run(args.shards, args.run)
    _log(f"[probe] loading checkpoint {args.run}")
    model = PragmaModel.from_pretrained(args.run, device=device)
    _log(f"[probe] opening shards {args.shards}")
    ds = ShardDataset(args.shards)
    both = pd.concat([train, test], ignore_index=True)
    uids = both["user_id"].astype(str).tolist()
    eval_us = np.array([int(pd.Timestamp(t).value // 1000) for t in both["eval_ts"]])
    cutoffs = cutoffs_from_labels(uids, eval_us)
    _log(f"[probe] embedding {len(uids):,} labeled users on {device}")
    emb = embed_users(model, ds, token_budget=args.token_budget, device=device,
                      user_ids=uids, cutoffs=cutoffs)
    _log(f"[probe] embedded {len(emb):,} users; fitting {args.probe_model}")
    Xtr, ytr, tr_uids, _ = _stack_xy(train, emb)
    Xte, yte, te_uids, te_months = _stack_xy(test, emb)
    probe_proba = _fit_predict(Xtr, ytr, Xte, args.probe_model, args.seed)
    _log("[probe] scoring raw-count baseline")

    base = RawCountBaseline(seed=args.seed, model=args.probe_model)
    feat_users = tr_uids + te_uids
    # pandas stores datetimes in ns; probe cutoffs are µs (arrow timestamp[us]).
    ts_us = {str(u): int(pd.Timestamp(t).value // 1000)
             for u, t in zip(both["user_id"].astype(str), both["eval_ts"])}
    feat_cutoffs = {u: ts_us[u] for u in feat_users}
    feats = base.features(ds, feat_users, cutoffs=feat_cutoffs)
    n_tr = len(tr_uids)
    Btr, Bte = feats[:n_tr], feats[n_tr:]
    base_proba = _fit_predict(Btr, ytr, Bte, args.probe_model, args.seed)
    ds.close()

    eval_months = sorted(set(te_months))
    overall = {
        "probe": score_split(yte, probe_proba),
        "baseline": score_split(yte, base_proba),
    }
    monthly = monthly_scores(eval_months, yte, probe_proba, te_months)
    monthly_b = monthly_scores(eval_months, yte, base_proba, te_months)
    out = {
        **payload,
        "probe_model": args.probe_model,
        "overall": overall,
        "monthly": monthly,
        "monthly_baseline": monthly_b,
        "stability": stability_summary(monthly),
        "stability_baseline": stability_summary(monthly_b),
    }
    return out


def main(argv: Iterable[str] | None = None) -> None:
    """Parse args, run the requested phases, write JSON + markdown."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", type=Path,
                    default=Path("/ldata/share_data/pragmatiq/labels_user_eval.parquet"))
    ap.add_argument("--shards", type=Path,
                    default=Path("/ldata/share_data/pragmatiq/tokenized_byo_full_eval"))
    ap.add_argument("--run", type=Path, default=Path("runs/byo_full_medium"))
    ap.add_argument("--out", type=Path, default=Path("logs/time_split_probe"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--token-budget", dest="token_budget", type=int, default=16_384)
    ap.add_argument("--probe-model", dest="probe_model", default="gbdt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-end-month", dest="train_end_month", default=None,
                    help="Override: train = 2025-01 .. this month inclusive.")
    ap.add_argument("--frac-lo", dest="frac_lo", type=float, default=FRAC_LO)
    ap.add_argument("--frac-hi", dest="frac_hi", type=float, default=FRAC_HI)
    ap.add_argument("--phases", default=",".join(ALL_PHASES))
    args = ap.parse_args(list(argv) if argv is not None else None)

    phases = tuple(p.strip() for p in args.phases.split(",") if p.strip())
    unknown = [p for p in phases if p not in ALL_PHASES]
    if unknown:
        raise SystemExit(f"unknown phase(s) {unknown}; known: {list(ALL_PHASES)}")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        datefmt="%H:%M:%S", stream=sys.stderr, force=True)
    args.out.mkdir(parents=True, exist_ok=True)
    _force_tqdm_in_nohup_logs()
    _log(f"[start] phases={phases} out={args.out}")
    df = load_labels(args.labels)
    rows = month_table(df)
    months_path = args.out / "months.json"
    months_path.write_text(json.dumps({"n": len(df), "months": rows}, indent=2) + "\n")
    _log(json.dumps({"n": len(df), "months": rows}, indent=2))

    if "split" not in phases and "probe" not in phases:
        _log(f"→ {months_path}")
        return

    if args.train_end_month:
        train_months = [r["month"] for r in rows
                        if START_MONTH <= r["month"] <= args.train_end_month]
        if not train_months:
            raise SystemExit(f"no month in [{START_MONTH}, {args.train_end_month}]")
        train_share = sum(r["n"] for r in rows if r["month"] in train_months) / len(df)
    else:
        train_months, train_share = pick_train_months(
            rows, frac_lo=args.frac_lo, frac_hi=args.frac_hi, start=START_MONTH,
            total_n=len(df),
        )
    train, test = apply_split(df, train_months)
    eval_months = sorted(test["month"].unique())
    split_payload = {
        "train_months": train_months,
        "eval_months": eval_months,
        "train_n": int(len(train)),
        "eval_n": int(len(test)),
        "train_share": train_share,
        "train_pos": int(train["label"].sum()),
        "eval_pos": int(test["label"].sum()),
        "months": rows,
    }
    (args.out / "split.json").write_text(json.dumps(split_payload, indent=2) + "\n")
    write_label_table(train, args.out / "labels_time_train.parquet")
    write_label_table(test, args.out / "labels_time_eval.parquet")
    _log(f"[split] train {train_months} n={len(train):,} share={train_share:.3f}; "
         f"eval {eval_months} n={len(test):,}")

    if "probe" not in phases:
        _log(f"→ {args.out / 'split.json'}")
        return

    result = _run_probe(args, train, test, train_months, split_payload)
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    _write_report_md(args.out / "report.md", result)
    _log(json.dumps(result["overall"], indent=2, default=str))
    _log(json.dumps(result["stability"], indent=2, default=str))
    _log(f"→ {args.out / 'metrics.json'}")
    _log(f"→ {args.out / 'report.md'}")


if __name__ == "__main__":
    main()
