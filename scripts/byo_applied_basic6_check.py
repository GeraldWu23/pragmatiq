#!/usr/bin/env python3
"""Sample tokenized users, locate the basic-6 profile keys, and verify the profile filter.

CPU only, no model. Reads a few small shards, samples users, then writes under ``--out``:
``presence.csv`` (every profile key's record count), ``examples.json`` (top decoded values
of the watched keys) and ``checks.json`` (non-mutation / only-basic-6 / CSR checks).
Exits non-zero if a watched key has no example or a check fails.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pragmatiq.data.collate import VarlenCollator
from pragmatiq.data.profile_filter import ProfileKeyFilter, decode_profile, parse_key_list, profile_item_keys
from pragmatiq.data.sharding import record_from_row
from pragmatiq.data.tokenizer import PragmaTokenizer, TokenizedRecord

BASIC6 = "city_fromip,os_type,gender,birthday,id_num6_scr,ocr_score_v5"


def _digest(rec: TokenizedRecord) -> str:
    h = hashlib.sha1()
    for f in fields(rec):
        v = getattr(rec, f.name)
        h.update(v.tobytes() if isinstance(v, np.ndarray) else repr(v).encode())
    return h.hexdigest()


def main(argv: list[str] | None = None) -> None:
    """Run the sampling + filter checks and write the summary files."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shards", type=Path, default=Path("/ldata/share_data/pragmatiq/tokenized_byo_applied_v3_to_sep"))
    ap.add_argument("--run", type=Path, default=Path("/ldata/share_data/pragmatiq/runs/byo_applied_large_v3"))
    ap.add_argument("--out", type=Path, default=Path("logs/basic6_check"))
    ap.add_argument("--keys", default=BASIC6)
    ap.add_argument("--band", type=int, default=0)
    ap.add_argument("--sample-n", type=int, default=50_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    keys = parse_key_list(args.keys)
    args.out.mkdir(parents=True, exist_ok=True)

    tok = PragmaTokenizer.load(args.run / "tokenizer")
    shard_tok = PragmaTokenizer.load(args.shards / "tokenizer")
    if tok.content_hash != shard_tok.content_hash:
        raise SystemExit("tokenizer hash differs between run and shards")
    flt = ProfileKeyFilter.from_tokenizer(tok, keys)

    paths = sorted((args.shards / "shards").glob(f"band{args.band}_shard*.parquet"))
    rng = np.random.default_rng(args.seed)
    chosen, total = [], 0
    for i in rng.permutation(len(paths)):
        chosen.append(paths[i])
        total += pq.ParquetFile(paths[i]).metadata.num_rows
        if total >= args.sample_n:
            break
    table = pa.concat_tables([pq.read_table(p) for p in chosen])
    idx = np.sort(rng.choice(table.num_rows, size=min(args.sample_n, table.num_rows), replace=False))
    recs = [record_from_row(r) for r in table.take(pa.array(idx)).to_pylist()]
    del table
    print(f"band{args.band}: read {len(chosen)}/{len(paths)} shards, sampled {len(recs):,} records", flush=True)

    key_lists = [profile_item_keys(r) for r in recs]
    all_keys = np.concatenate(key_lists)
    cnt = np.bincount(all_keys[all_keys >= 0], minlength=max(tok.key_vocab.values()) + 1)
    inv_key = {v: k for k, v in tok.key_vocab.items()}
    presence = pd.DataFrame({"key": [inv_key.get(i, "[UNK]") for i in range(len(cnt))], "n_records": cnt})
    presence["pct"] = (presence["n_records"] / len(recs) * 100).round(2)
    presence["kind"] = presence["key"].map(tok.field_kind)
    presence = presence[presence["n_records"] > 0].sort_values("n_records", ascending=False)
    presence.to_csv(args.out / "presence.csv", index=False)

    counters = {k: Counter() for k in keys}
    cache: dict = {}
    for r in recs:
        for k, v in decode_profile(tok, r, only_keys=set(keys), cache=cache):
            counters[k][v] += 1
    examples = {k: {"kind": tok.field_kind.get(k), "n_records": sum(c.values()),
                    "n_distinct": len(c), "top5": c.most_common(5)} for k, c in counters.items()}
    (args.out / "examples.json").write_text(json.dumps(examples, ensure_ascii=False, indent=2) + "\n")

    before = [_digest(r) for r in recs]
    filtered = [flt(r) for r in recs]
    keep_ids = set(flt.key_ids)
    f_keys = [profile_item_keys(r) for r in filtered]
    f_ts = [np.asarray(r.prof_ts) for r in filtered]
    cnt_after = np.bincount(np.concatenate(f_keys), minlength=len(cnt))
    # Static attributes must be allow-listed; milestones (prof_ts >= 0) must all survive.
    only_allowlisted = all(
        set(ks[ts < 0].tolist()) <= keep_ids for ks, ts in zip(f_keys, f_ts, strict=True)
    )
    lifelong_preserved = all(
        int((ts >= 0).sum()) == int((np.asarray(r.prof_ts) >= 0).sum())
        for r, ts in zip(recs, f_ts, strict=True)
    )
    csr_ok = all(
        r1.prof_offsets[0] == 0 and r1.prof_offsets[-1] == len(r1.prof_key_ids)
        and len(r1.prof_time_log) == len(r1.prof_offsets) - 1 == len(r1.prof_ts)
        and np.array_equal(r0.key_ids, r1.key_ids) and np.array_equal(r0.event_ts, r1.event_ts)
        for r0, r1 in zip(recs, filtered, strict=True)
    )
    batch = VarlenCollator()(filtered[:256])
    per_user = (batch.cu_seqlens_profile[1:] - batch.cu_seqlens_profile[:-1]).tolist()
    checks = {
        "n_records": len(recs),
        "keys": keys,
        "keep_lifelong": flt.keep_lifelong,
        "originals_unchanged": before == [_digest(r) for r in recs],
        "only_allowlisted_static_keys_left": only_allowlisted,
        "lifelong_items_preserved": lifelong_preserved,
        "allowlisted_counts_preserved": all(int(cnt_after[i]) == int(cnt[i]) for i in flt.key_ids),
        "csr_and_events_consistent": bool(csr_ok),
        "keys_without_example": [k for k in keys if examples[k]["n_records"] == 0],
        "profile_tokens_before_mean": float(np.mean([r.prof_offsets[-1] for r in recs])),
        "profile_tokens_after_mean": float(np.mean([r.prof_offsets[-1] for r in filtered])),
        "items_after_value_counts": {str(k): int(v) for k, v in
                                     pd.Series([len(r.prof_offsets) - 1 for r in filtered]).value_counts().sort_index().items()},
        "collate_items_per_user_min_max": [min(per_user), max(per_user)],
    }
    (args.out / "checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    ok = (checks["originals_unchanged"] and checks["only_allowlisted_static_keys_left"]
          and checks["lifelong_items_preserved"] and checks["allowlisted_counts_preserved"]
          and checks["csr_and_events_consistent"] and not checks["keys_without_example"])
    if not ok:
        sys.exit("basic6 check FAILED; see checks.json")
    print(f"OK -> {args.out}")


if __name__ == "__main__":
    main()
