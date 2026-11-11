"""Non-destructive profile-key filtering for tokenized user records.

A user's profile is a CSR list of *items*; each item is one attribute (a static
attribute, or a lifelong milestone presence token) and spans one or more tokens
that all carry the same key id. The filter keeps only the *static* attributes
whose key is on an allow-list, so the encoder cannot see any other third-party
attribute, while lifelong milestones pass through untouched. It never edits
shard files or the input record: every call builds fresh profile arrays and
shares the (read-only) event arrays.

No value is ever rewritten — kept items are byte-identical to the originals —
so a frozen model sees exactly the values it was trained on.

Typical use at embedding time::

    flt = ProfileKeyFilter.from_tokenizer(tok, ["city_fromip", "gender"])
    ds = ProfileFilteredDataset(ShardDataset(shards), flt)
    iter_embed_users(model, ds, ...)

A user left with zero profile items still embeds: the profile encoder always
prepends a ``[USR]`` token, so an empty profile is a valid (attribute-free)
input rather than a crash.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .tokenizer import UNK, TokenizedRecord

if TYPE_CHECKING:
    from .dataset import ShardDataset
    from .tokenizer import PragmaTokenizer


def profile_item_keys(rec: TokenizedRecord) -> np.ndarray:
    """Key id of every profile item (first token of each CSR slice); ``-1`` for an empty slice."""
    offsets = np.asarray(rec.prof_offsets, dtype=np.int64)
    n_items = offsets.size - 1
    if n_items <= 0:
        return np.zeros(0, dtype=np.int64)
    starts = offsets[:-1]
    nonempty = offsets[1:] > starts
    if rec.prof_key_ids.size == 0:
        return np.full(n_items, -1, dtype=np.int64)
    first = np.asarray(rec.prof_key_ids, dtype=np.int64)[np.minimum(starts, rec.prof_key_ids.size - 1)]
    return np.where(nonempty, first, -1)


def keep_profile_keys(
    rec: TokenizedRecord, keep_key_ids: Iterable[int], *, keep_lifelong: bool = True
) -> TokenizedRecord:
    """Return a copy of ``rec`` whose static profile attributes are allow-listed.

    Values are never rewritten: the kept items are byte-identical to the
    originals, so a frozen model sees exactly the values it was trained on.
    Only whole *static* attributes are dropped, which is what keeps the input
    distribution inside what the model already knows.

    Args:
        rec: Source record; never modified (profile arrays are rebuilt, event
            arrays are shared by reference and only read downstream).
        keep_key_ids: Allow-listed key ids for static attributes (``prof_ts < 0``).
            Static items with any other key are dropped.
        keep_lifelong: Keep lifelong milestone items (``prof_ts >= 0``) untouched.
            Their keys are event keys too, so they are *not* subject to the
            allow-list — only static attributes are.

    Returns:
        A new :class:`TokenizedRecord` with a consistent CSR profile
        (``prof_offsets`` / ``prof_time_log`` / ``prof_ts`` re-aligned to the kept items).

    Raises:
        ValueError: if ``keep_lifelong`` is set but the record has no usable
            ``prof_ts``, so milestones could not be told apart from attributes.
    """
    keep = np.fromiter((int(k) for k in keep_key_ids), dtype=np.int64)
    offsets = np.asarray(rec.prof_offsets, dtype=np.int64)
    n_items = offsets.size - 1
    item_keys = profile_item_keys(rec)
    item_keep = np.isin(item_keys, keep) & (item_keys >= 0)
    if keep_lifelong and n_items > 0:
        prof_ts = np.asarray(rec.prof_ts)
        if prof_ts.size != n_items:
            raise ValueError(
                f"cannot keep lifelong milestones for user {rec.user_id!r}: prof_ts has "
                f"{prof_ts.size} entries for {n_items} profile items"
            )
        item_keep = item_keep | (prof_ts >= 0)
    lens = np.diff(offsets) if n_items > 0 else np.zeros(0, dtype=np.int64)
    tok_keep = np.repeat(item_keep, lens)

    new_offsets = np.zeros(int(item_keep.sum()) + 1, dtype=np.int64)
    np.cumsum(lens[item_keep], out=new_offsets[1:])
    prof_ts = rec.prof_ts
    if prof_ts is not None and np.asarray(prof_ts).size == n_items:
        prof_ts = np.asarray(prof_ts)[item_keep]
    return dataclasses.replace(
        rec,
        prof_key_ids=np.asarray(rec.prof_key_ids)[tok_keep],
        prof_value_ids=np.asarray(rec.prof_value_ids)[tok_keep],
        prof_positions=np.asarray(rec.prof_positions)[tok_keep],
        prof_offsets=new_offsets,
        prof_time_log=np.asarray(rec.prof_time_log)[item_keep],
        prof_ts=prof_ts,
    )


@dataclass(frozen=True)
class ProfileKeyFilter:
    """Allow-list of static profile keys, resolved to the tokenizer's key ids.

    Lifelong milestone items are always passed through untouched: they are
    per-user facts (account opened, first loan, ...), not the third-party
    scored attributes this filter exists to hide, and their values carry
    timestamps the model was trained on.

    Attributes:
        keys: Allowed static key names, in the order given.
        key_ids: Matching key ids from the tokenizer's ``key_vocab``.
        keep_lifelong: Whether milestone items survive (default ``True``).
    """

    keys: tuple[str, ...]
    key_ids: tuple[int, ...]
    keep_lifelong: bool = True

    @classmethod
    def from_key_vocab(cls, key_vocab: Mapping[str, int], keys: Sequence[str]) -> ProfileKeyFilter:
        """Resolve ``keys`` against a ``key -> id`` vocabulary.

        Raises:
            ValueError: if ``keys`` is empty or any key is not in the vocabulary
                (a key the model never saw would silently filter to nothing).
        """
        names = tuple(dict.fromkeys(k.strip() for k in keys if k.strip()))
        if not names:
            raise ValueError("ProfileKeyFilter needs at least one key")
        missing = [k for k in names if k not in key_vocab or int(key_vocab[k]) == UNK]
        if missing:
            raise ValueError(f"profile keys not in tokenizer key_vocab: {missing}")
        return cls(keys=names, key_ids=tuple(int(key_vocab[k]) for k in names))

    @classmethod
    def from_tokenizer(cls, tok: PragmaTokenizer, keys: Sequence[str]) -> ProfileKeyFilter:
        """Resolve ``keys`` with a fitted tokenizer's ``key_vocab``."""
        return cls.from_key_vocab(tok.key_vocab, keys)

    def __call__(self, rec: TokenizedRecord) -> TokenizedRecord:
        """Filter one record (see :func:`keep_profile_keys`)."""
        return keep_profile_keys(rec, self.key_ids, keep_lifelong=self.keep_lifelong)

    def describe(self) -> dict[str, Any]:
        """JSON-friendly summary, stored next to the embeddings it produced."""
        return {
            "keep_profile_keys": list(self.keys),
            "keep_profile_key_ids": list(self.key_ids),
            "keep_lifelong": self.keep_lifelong,
        }


def parse_key_list(text: str | None) -> list[str]:
    """Split a comma-separated CLI value into key names (``None`` / blank -> empty list)."""
    return [k.strip() for k in (text or "").split(",") if k.strip()]


class ProfileFilteredDataset:
    """Read-through wrapper that filters each record's profile on the way out.

    Delegates everything else (``index``, ``close``, ...) to the wrapped
    :class:`ShardDataset`, so it plugs into ``iter_embed_users`` unchanged. The
    sampler still budgets tokens from the unfiltered index, which is only a
    conservative over-estimate of the (smaller) filtered batches.
    """

    def __init__(self, inner: ShardDataset, flt: ProfileKeyFilter) -> None:
        self._inner = inner
        self.filter = flt

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def get(self, user_id: str) -> TokenizedRecord:
        """One filtered record."""
        return self.filter(self._inner.get(user_id))

    def get_many(self, user_ids: Sequence[str]) -> list[TokenizedRecord]:
        """Filtered records for ``user_ids``, in the given order."""
        return [self.filter(r) for r in self._inner.get_many(user_ids)]

    def close(self) -> None:
        """Close the wrapped dataset."""
        self._inner.close()


def decode_profile(
    tok: PragmaTokenizer,
    rec: TokenizedRecord,
    only_keys: Collection[str] | None = None,
    cache: dict[str, Any] | None = None,
) -> list[tuple[str, str]]:
    """Decode a record's profile into ``(key, value)`` pairs, one per item.

    Categorical/text values round-trip exactly; numeric values come back as
    bucket interval strings (binning is lossy). Lifelong milestone items carry
    no value and decode to ``"<present>"``.

    Args:
        tok: Tokenizer the record was encoded with.
        rec: Record to decode.
        only_keys: If given, decode just these keys (cheap scan of one attribute).
        cache: Optional dict reused across calls to avoid rebuilding the
            key / categorical inverse maps for every record.
    """
    cache = {} if cache is None else cache
    if "inv_key" not in cache:
        cache["inv_key"] = {v: k for k, v in tok.key_vocab.items()}
    inv_key: dict[int, str] = cache["inv_key"]
    wanted = None if only_keys is None else set(only_keys)
    out: list[tuple[str, str]] = []
    offsets = np.asarray(rec.prof_offsets, dtype=np.int64)
    for i in range(offsets.size - 1):
        lo, hi = int(offsets[i]), int(offsets[i + 1])
        if hi <= lo:
            continue
        key = inv_key.get(int(rec.prof_key_ids[lo]), "[UNK]")
        if wanted is not None and key not in wanted:
            continue
        kind = tok.field_kind.get(key)
        vids = [int(v) for v in rec.prof_value_ids[lo:hi]]
        if kind == "text":
            value = tok.bpe.decode([v - tok.bpe_offset for v in vids]) if tok.bpe else "[UNK]"
        elif kind == "numeric":
            value = "[UNK]" if vids[0] == UNK else tok.binners[key].bucket_repr(vids[0] - tok.binner_base[key])
        elif kind == "categorical":
            inv = cache.setdefault(f"cat:{key}", {v: k for k, v in tok.cat_vocab[key].items()})
            value = inv.get(vids[0], "[UNK]")
        else:
            value = "<present>"
        out.append((key, value))
    return out
