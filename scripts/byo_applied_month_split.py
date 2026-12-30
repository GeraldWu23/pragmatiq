#!/usr/bin/env python3
"""Split a prepared Experiment-7 train dir by profile ``as_of``.

Fit corpus is ``as_of < 2025-09-01`` (includes earlier years, not only Jan–Aug
2025). September 2025 is the fake OOT and must be tokenized later with
``--tokenizer-dir``, never refit. Rows at or after 2025-10-01 are counted and
left out of both outputs.

Events are scanned once. Workers keep row-group order and write zstd parts;
those parts are byte-stitched so the final file is not compressed a second time.
Profiles and labels stay single-process (they are small next to events).

Example (one physical line when pasting)::

    python scripts/byo_applied_month_split.py --train-dir /ldata/share_data/pragmatiq/applied_v3/byo_applied_train --out-root /ldata/share_data/pragmatiq/applied_v3 --n-procs 32
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import struct
import sys
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

CUT_AUG = pa.scalar(1_756_684_800_000_000, type=pa.timestamp("us"))  # 2025-09-01 UTC
CUT_OCT = pa.scalar(1_759_276_800_000_000, type=pa.timestamp("us"))  # 2025-10-01 UTC
SPLITS = ("to_aug", "sep2025")

# Thrift compact types. Booleans are encoded as the field type itself.
_BOOL_TRUE, _BOOL_FALSE, _BYTE, _I16, _I32, _I64 = 1, 2, 3, 4, 5, 6
_DOUBLE, _BINARY, _LIST, _SET, _MAP, _STRUCT = 7, 8, 9, 10, 11, 12
_INT_TYPES = frozenset({_I16, _I32, _I64})
# ColumnChunk / ColumnMetaData / RowGroup fields that are file offsets.
_CHUNK_OFFSETS = frozenset({2, 4, 6})
_META_OFFSETS = frozenset({9, 10, 11, 14})


class _FooterCodecError(RuntimeError):
    """Raised when a parquet footer cannot be rewritten losslessly."""


def classify_as_of(as_of: pa.Array) -> pa.Array:
    """Return ``to_aug`` / ``sep2025`` / ``other`` for each timestamp."""
    ts = as_of.cast(pa.timestamp("us"))
    to_aug = pc.less(ts, CUT_AUG)
    sep = pc.and_(pc.greater_equal(ts, CUT_AUG), pc.less(ts, CUT_OCT))
    return pc.if_else(to_aug, "to_aug", pc.if_else(sep, "sep2025", "other"))


def _id_set(table: pa.Table, id_col: str, split: str, labels: pa.Array) -> pa.Array:
    mask = pc.equal(labels, split)
    return pc.unique(table.filter(mask).column(id_col).cast(pa.string()))


def _write_filtered(src: Path, dest: Path, id_col: str, keep: pa.Array) -> int:
    pf = pq.ParquetFile(src)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        dest.unlink()
    writer: pq.ParquetWriter | None = None
    n = 0
    try:
        for i in range(pf.metadata.num_row_groups):
            t = pf.read_row_group(i)
            ids = t.column(id_col).cast(pa.string())
            part = t.filter(pc.is_in(ids, value_set=keep))
            if part.num_rows == 0:
                continue
            if writer is None:
                writer = pq.ParquetWriter(dest, part.schema, compression="zstd")
            writer.write_table(part)
            n += part.num_rows
    finally:
        if writer is not None:
            writer.close()
    if n == 0:
        empty = pf.read_row_group(0).slice(0, 0)
        pq.write_table(empty, dest, compression="zstd")
    return n


def _uv(buf: bytes, i: int) -> tuple[int, int]:
    shift = 0
    n = 0
    while True:
        b = buf[i]
        i += 1
        n |= (b & 0x7F) << shift
        if b < 0x80:
            return n, i
        shift += 7
        if shift > 70:
            raise _FooterCodecError("varint too long")


def _zz_dec(n: int) -> int:
    return (n >> 1) ^ -(n & 1)


def _zz_enc(n: int) -> int:
    return ((n << 1) ^ (n >> 63)) & ((1 << 64) - 1)


def _write_varint(n: int, out: list[int]) -> None:
    n &= (1 << 64) - 1
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return


def _write_zz(n: int, out: list[int]) -> None:
    _write_varint(_zz_enc(n), out)


def _read_value(buf: bytes, i: int, typ: int) -> tuple[object, int]:
    if typ in (_BOOL_TRUE, _BOOL_FALSE):
        return typ == _BOOL_TRUE, i
    if typ == _BYTE:
        v = buf[i]
        return v - 256 if v >= 128 else v, i + 1
    if typ in _INT_TYPES:
        n, i = _uv(buf, i)
        return _zz_dec(n), i
    if typ == _DOUBLE:
        return buf[i : i + 8], i + 8
    if typ == _BINARY:
        n, i = _uv(buf, i)
        return bytes(buf[i : i + n]), i + n
    if typ in (_LIST, _SET):
        h = buf[i]
        i += 1
        et = h & 0x0F
        sz = h >> 4
        if sz == 15:
            sz, i = _uv(buf, i)
        items = []
        for _ in range(sz):
            v, i = _read_value(buf, i, et)
            items.append(v)
        return (et, items), i
    if typ == _MAP:
        sz, i = _uv(buf, i)
        if sz == 0:
            return (0, 0, []), i
        types = buf[i]
        i += 1
        kt, vt = types >> 4, types & 0x0F
        pairs = []
        for _ in range(sz):
            k, i = _read_value(buf, i, kt)
            v, i = _read_value(buf, i, vt)
            pairs.append((k, v))
        return (kt, vt, pairs), i
    if typ == _STRUCT:
        fields: list[tuple[int, int, object]] = []
        last = 0
        while True:
            b = buf[i]
            i += 1
            if b == 0:
                break
            t = b & 0x0F
            delta = b >> 4
            if delta == 0:
                fid, i = _uv(buf, i)
                fid = _zz_dec(fid)
            else:
                fid = last + delta
            val, i = _read_value(buf, i, t)
            fields.append((fid, t, val))
            last = fid
        return fields, i
    raise _FooterCodecError(f"unknown thrift type {typ}")


def _write_value(typ: int, val: object, out: list[int]) -> None:
    if typ in (_BOOL_TRUE, _BOOL_FALSE):
        return
    if typ == _BYTE:
        out.append(int(val) & 0xFF)
        return
    if typ in _INT_TYPES:
        _write_zz(int(val), out)
        return
    if typ == _DOUBLE:
        out.extend(val)  # type: ignore[arg-type]
        return
    if typ == _BINARY:
        if not isinstance(val, bytes | bytearray):
            raise _FooterCodecError("binary field is not bytes")
        _write_varint(len(val), out)
        out.extend(val)
        return
    if typ in (_LIST, _SET):
        et, items = val  # type: ignore[misc]
        if len(items) <= 14:
            out.append((len(items) << 4) | et)
        else:
            out.append(0xF0 | et)
            _write_varint(len(items), out)
        for it in items:
            _write_value(et, it, out)
        return
    if typ == _MAP:
        kt, vt, pairs = val  # type: ignore[misc]
        if not pairs:
            out.append(0)
            return
        _write_varint(len(pairs), out)
        out.append((kt << 4) | vt)
        for k, v in pairs:
            _write_value(kt, k, out)
            _write_value(vt, v, out)
        return
    if typ == _STRUCT:
        last = 0
        for fid, t, v in val:  # type: ignore[misc]
            delta = fid - last
            if 0 < delta <= 15:
                out.append((delta << 4) | t)
            else:
                out.append(t)
                _write_zz(fid, out)
            _write_value(t, v, out)
            last = fid
        out.append(0)
        return
    raise _FooterCodecError(f"unknown thrift type {typ}")


def _parse_footer(footer: bytes) -> list[tuple[int, int, object]]:
    fields, i = _read_value(footer, 0, _STRUCT)
    if i != len(footer) or not isinstance(fields, list):
        raise _FooterCodecError(f"footer trailing bytes {len(footer) - i}")
    return fields


def _dump_footer(fields: list[tuple[int, int, object]]) -> bytes:
    out: list[int] = []
    _write_value(_STRUCT, fields, out)
    return bytes(out)


def _find(fields: list[tuple[int, int, object]], fid: int) -> tuple[int, int, object] | None:
    for item in fields:
        if item[0] == fid:
            return item
    return None


def _set_field(fields: list[tuple[int, int, object]], fid: int, val: object) -> None:
    for i, (f, t, _) in enumerate(fields):
        if f == fid:
            fields[i] = (f, t, val)
            return
    raise _FooterCodecError(f"missing footer field {fid}")


def _shift_offsets(fields: list[tuple[int, int, object]], delta: int) -> None:
    """Add ``delta`` to column-chunk page offsets. Sizes and statistics stay put."""
    hit = _find(fields, 4)
    if hit is None:
        return
    _, typ, val = hit
    if typ not in (_LIST, _SET):
        raise _FooterCodecError("row_groups is not a list")
    _et, groups = val  # type: ignore[misc]
    for group in groups:
        for i, (fid, ft, fv) in enumerate(group):
            if fid == 5 and ft == _I64 and int(fv) > 0:
                group[i] = (fid, ft, int(fv) + delta)
            if fid != 1 or ft not in (_LIST, _SET):
                continue
            _cet, cols = fv  # type: ignore[misc]
            for col in cols:
                for j, (cf, ct, cv) in enumerate(col):
                    if cf in _CHUNK_OFFSETS and ct == _I64 and int(cv) > 0:
                        col[j] = (cf, ct, int(cv) + delta)
                    if cf == 3 and ct == _STRUCT:
                        for k, (mf, mt, mv) in enumerate(cv):
                            if mf in _META_OFFSETS and mt == _I64 and int(mv) > 0:
                                cv[k] = (mf, mt, int(mv) + delta)


def _read_footer(path: Path) -> tuple[bytes, int]:
    size = path.stat().st_size
    if size < 12:
        raise _FooterCodecError(f"{path} is not a parquet file")
    with path.open("rb") as f:
        if f.read(4) != b"PAR1":
            raise _FooterCodecError(f"{path} missing PAR1 magic")
        f.seek(size - 8)
        tail = f.read(8)
        if tail[4:] != b"PAR1":
            raise _FooterCodecError(f"{path} missing footer magic")
        flen = struct.unpack("<I", tail[:4])[0]
        if flen <= 0 or 8 + flen >= size:
            raise _FooterCodecError(f"{path} bad footer length {flen}")
        f.seek(size - 8 - flen)
        footer = f.read(flen)
    return footer, size - 8 - flen - 4


def _stitch_parquets(parts: list[Path], dest: Path) -> None:
    """Concatenate parquet row groups without recompressing.

    ``ParquetWriter.write_table`` would zstd the column again. A raw body
    concat is only valid after page offsets in later footers move forward by
    the number of body bytes already written.
    """
    metas: list[list[tuple[int, int, object]]] = []
    body_lens: list[int] = []
    delta = 0
    schema0: object | None = None
    for part in parts:
        footer, body_len = _read_footer(part)
        fields = _parse_footer(footer)
        if _dump_footer(fields) != footer:
            raise _FooterCodecError(f"footer rewrite is not lossless for {part}")
        schema = _find(fields, 2)
        if schema is None:
            raise _FooterCodecError(f"{part} footer has no schema")
        if schema0 is None:
            schema0 = schema[2]
        elif schema[2] != schema0:
            raise _FooterCodecError(f"schema mismatch at {part}")
        if delta:
            _shift_offsets(fields, delta)
        metas.append(fields)
        body_lens.append(body_len)
        delta += body_len
    base = metas[0]
    nrows = 0
    groups: list[object] = []
    list_type = _LIST
    for meta in metas:
        hit = _find(meta, 3)
        nrows += int(hit[2]) if hit is not None else 0
        rg = _find(meta, 4)
        if rg is None:
            continue
        list_type = rg[1]
        _et, items = rg[2]  # type: ignore[misc]
        groups.extend(items)
    _set_field(base, 3, nrows)
    rg0 = _find(base, 4)
    if rg0 is None:
        raise _FooterCodecError("first part has no row_groups field")
    et0 = rg0[2][0]  # type: ignore[index]
    _set_field(base, 4, (et0, groups))
    if list_type not in (_LIST, _SET):
        raise _FooterCodecError("row_groups type")
    footer = _dump_footer(base)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        dest.unlink()
    with dest.open("wb") as out:
        out.write(b"PAR1")
        for part, body_len in zip(parts, body_lens, strict=True):
            with part.open("rb") as src:
                src.seek(4)
                remaining = body_len
                while remaining:
                    block = src.read(min(8 * 1024 * 1024, remaining))
                    if not block:
                        raise _FooterCodecError(f"short body in {part}")
                    out.write(block)
                    remaining -= len(block)
        out.write(footer)
        out.write(struct.pack("<I", len(footer)))
        out.write(b"PAR1")


def _recompress_parts(parts: list[Path], dest: Path) -> None:
    if dest.exists():
        dest.unlink()
    writer: pq.ParquetWriter | None = None
    try:
        for part in parts:
            table = pq.read_table(part)
            if table.num_rows == 0:
                continue
            if writer is None:
                writer = pq.ParquetWriter(dest, table.schema, compression="zstd")
            writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()


def _concat_parts(parts: list[Path], dest: Path, expected_rows: int) -> None:
    if not parts:
        raise ValueError("no parquet parts to concat")
    try:
        _stitch_parquets(parts, dest)
    except _FooterCodecError as exc:
        print(f"[events] byte stitch failed ({exc}); recompressing", file=sys.stderr, flush=True)
        _recompress_parts(parts, dest)
    got = pq.ParquetFile(dest).metadata.num_rows
    if got != expected_rows:
        raise RuntimeError(f"{dest} has {got} rows, expected {expected_rows}")


def _chunk_bounds(n_items: int, n_workers: int) -> list[tuple[int, int]]:
    if n_items <= 0:
        return []
    n_workers = max(1, min(n_workers, n_items))
    edges = [int(i * n_items / n_workers) for i in range(n_workers + 1)]
    edges[-1] = n_items
    return [(edges[i], edges[i + 1]) for i in range(n_workers) if edges[i] < edges[i + 1]]


def _load_id_set(path: str) -> set[str]:
    col = pq.read_table(path, columns=["user_id"]).column("user_id").combine_chunks()
    return set(col.to_pylist())


def _mask_ids(ids: pa.ChunkedArray, keep: set[str]) -> pa.Array:
    flat = ids.cast(pa.string()).combine_chunks()
    if not keep:
        return pa.array([False] * len(flat), type=pa.bool_())
    # is_in rebuilds a hash of `keep` on every row group. One Python set per
    # worker stays hot across the chunk.
    return pa.array([v in keep for v in flat.to_pylist()], type=pa.bool_())


def _filter_event_chunk(
    events_path: str,
    ids_aug: str,
    ids_sep: str,
    start: int,
    end: int,
    aug_part: str,
    sep_part: str,
) -> tuple[int, int, str, str]:
    """Filter one contiguous row-group range into two zstd parts."""
    keeps = {"to_aug": _load_id_set(ids_aug), "sep2025": _load_id_set(ids_sep)}
    paths = {"to_aug": Path(aug_part), "sep2025": Path(sep_part)}
    pf = pq.ParquetFile(events_path)
    writers: dict[str, pq.ParquetWriter] = {}
    counts = {"to_aug": 0, "sep2025": 0}
    try:
        for i in range(start, end):
            table = pf.read_row_group(i)
            ids = table.column("user_id")
            for split, keep in keeps.items():
                part = table.filter(_mask_ids(ids, keep))
                if part.num_rows == 0:
                    continue
                writer = writers.get(split)
                if writer is None:
                    paths[split].parent.mkdir(parents=True, exist_ok=True)
                    writer = pq.ParquetWriter(paths[split], part.schema, compression="zstd")
                    writers[split] = writer
                writer.write_table(part)
                counts[split] += part.num_rows
    finally:
        for writer in writers.values():
            writer.close()
    print(
        f"[events] row_groups {start}:{end} to_aug={counts['to_aug']} sep2025={counts['sep2025']}",
        file=sys.stderr,
        flush=True,
    )
    return (
        counts["to_aug"],
        counts["sep2025"],
        aug_part if paths["to_aug"].exists() else "",
        sep_part if paths["sep2025"].exists() else "",
    )


def _write_events(
    events_path: Path,
    out_root: Path,
    keep: dict[str, pa.Array],
    n_procs: int,
    tmp: Path,
) -> dict[str, int]:
    id_paths: dict[str, Path] = {}
    for split in SPLITS:
        id_paths[split] = tmp / f"ids_{split}.parquet"
        pq.write_table(pa.table({"user_id": keep[split]}), id_paths[split], compression="zstd")
    n_rg = pq.ParquetFile(events_path).metadata.num_row_groups
    bounds = _chunk_bounds(n_rg, n_procs)
    print(f"[events] row_groups={n_rg} procs={len(bounds)}", file=sys.stderr, flush=True)
    tasks = []
    for idx, (start, end) in enumerate(bounds):
        tasks.append((
            str(events_path),
            str(id_paths["to_aug"]),
            str(id_paths["sep2025"]),
            start,
            end,
            str(tmp / f"to_aug-{idx:05d}.parquet"),
            str(tmp / f"sep2025-{idx:05d}.parquet"),
        ))
    if len(tasks) <= 1:
        results = [_filter_event_chunk(*tasks[0])] if tasks else []
    else:
        # spawn, not fork: the parent has already touched pyarrow.
        ctx = mp.get_context("spawn")
        with ctx.Pool(len(tasks)) as pool:
            results = pool.starmap(_filter_event_chunk, tasks)
    counts = {"to_aug": 0, "sep2025": 0}
    part_lists: dict[str, list[Path]] = {split: [] for split in SPLITS}
    for n_aug, n_sep, aug_path, sep_path in results:
        counts["to_aug"] += n_aug
        counts["sep2025"] += n_sep
        if aug_path:
            part_lists["to_aug"].append(Path(aug_path))
        if sep_path:
            part_lists["sep2025"].append(Path(sep_path))
    for split in SPLITS:
        dest = out_root / f"byo_applied_train_{split}" / "events.parquet"
        parts = sorted(part_lists[split])
        if not parts:
            empty = pq.ParquetFile(events_path).read_row_group(0).slice(0, 0)
            dest.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(empty, dest, compression="zstd")
            continue
        _concat_parts(parts, dest, counts[split])
    return counts


def split_train(train_dir: Path, out_root: Path, *, n_procs: int = 1) -> dict[str, int]:
    """Write ``byo_applied_train_{to_aug,sep2025}`` under ``out_root``.

    ``n_procs`` applies to the events scan only. ``1`` stays in-process so tests
    do not spawn. The CLI default is 32.
    """
    if n_procs < 1:
        raise ValueError("n_procs must be >= 1")
    profiles_path = train_dir / "profiles.parquet"
    events_path = train_dir / "events.parquet"
    if not profiles_path.exists() or not events_path.exists():
        raise FileNotFoundError(f"need profiles.parquet and events.parquet in {train_dir}")
    profiles = pq.read_table(profiles_path, columns=["user_id", "as_of"])
    labels = classify_as_of(profiles.column("as_of"))
    counts = {
        name: int(pc.sum(pc.cast(pc.equal(labels, name), pa.int64())).as_py() or 0)
        for name in ("to_aug", "sep2025", "other")
    }
    stats: dict[str, int] = dict(counts)
    keep = {split: _id_set(profiles, "user_id", split, labels) for split in SPLITS}
    out_root.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        dest = out_root / f"byo_applied_train_{split}"
        stats[f"{split}_profiles"] = _write_filtered(
            profiles_path, dest / "profiles.parquet", "user_id", keep[split],
        )
        labels_path = train_dir / "labels" / "byapplyid.parquet"
        if labels_path.exists():
            stats[f"{split}_labels"] = _write_filtered(
                labels_path, dest / "labels" / "byapplyid.parquet", "user_id", keep[split],
            )
    with tempfile.TemporaryDirectory(dir=out_root, prefix="_month_split_") as raw_tmp:
        event_counts = _write_events(events_path, out_root, keep, n_procs, Path(raw_tmp))
    for split in SPLITS:
        stats[f"{split}_events"] = event_counts[split]
    (out_root / "month_split.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-dir", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--n-procs", type=int, default=32)
    args = p.parse_args(argv)
    stats = split_train(args.train_dir, args.out_root, n_procs=args.n_procs)
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
