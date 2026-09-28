"""MLM masking strategy.

Three selection modes are unioned per batch:

- **token**  each token selected independently with ``p=0.15``;
- **event**  each event selected with ``p=0.10`` → all its tokens masked;
- **key**    per user, each key selected with ``p=0.10`` → all that user's tokens
  with that key masked ("all values of sampled keys").

Of the selected positions, **10% become ``[UNK]`` and are excluded from the loss**
(label ``-100``); the remaining 90% become ``[MASK]`` with the original value id
as the target. Non-selected positions have label ``-100``. The value token is
predicted while the key token is kept (we know the key, predict its value).

``mask_type`` records which mode selected each position (event > key > token
priority) so the trainer can log per-masking-type loss.

:class:`ProfileMaskingStrategy` keeps that event mask and, for a whitelist of
profile keys, also masks those values (the key id stays). :func:`get` builds
either strategy by registered name.

In the PRAGMA+Nemotron variant, text tokens (``batch.is_text``) carry a frozen text
embedding rather than a vocab id, so they are reconstructed with MSE instead of
cross-entropy: a masked text token is recorded in ``text_loss_idx`` (not the CE
``labels``), and ``feed_text`` marks the text tokens whose embedding the model may
still see (every text token except the masked/UNK-dropped ones).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import torch

from ..data.collate import PackedBatch
from ..data.tokenizer import MASK, UNK
from ..registry import get_masker, register_masker

# mask_type codes
T_NONE, T_TOKEN, T_KEY, T_EVENT = -1, 0, 1, 2
TYPE_NAMES = {T_TOKEN: "token", T_KEY: "key", T_EVENT: "event"}


@dataclass
class MaskedBatch:
    """Masking result aligned to a batch's flat token arrays."""

    input_value_ids: torch.Tensor  # [T] value ids with [MASK]/[UNK] substitutions
    labels: torch.Tensor  # [T] original value id where predicted, else -100
    mask_type: torch.Tensor  # [T] one of T_NONE/T_TOKEN/T_KEY/T_EVENT
    selected_idx: torch.Tensor  # [M] indices of positions contributing to CE loss
    # Nemotron variant: text tokens the model may still embed (all but masked/dropped
    # ones), and the masked text tokens reconstructed via MSE. Empty in BPE mode.
    feed_text: torch.Tensor = field(default_factory=lambda: torch.zeros(0, dtype=torch.bool))
    text_loss_idx: torch.Tensor = field(default_factory=lambda: torch.zeros(0, dtype=torch.int64))
    # Profile values. The event-only strategy leaves these identical to the batch
    # (no position selected). ProfileMaskingStrategy overwrites them for whitelist keys.
    input_prof_value_ids: torch.Tensor = field(default_factory=lambda: torch.zeros(0, dtype=torch.int64))
    prof_labels: torch.Tensor = field(default_factory=lambda: torch.zeros(0, dtype=torch.int64))
    prof_selected_idx: torch.Tensor = field(default_factory=lambda: torch.zeros(0, dtype=torch.int64))

    @property
    def n_selected(self) -> int:
        return int(self.selected_idx.numel())


@register_masker("pragma")
class MaskingStrategy:
    """The PRAGMA token/event/key masking scheme."""

    def __init__(self, p_token: float = 0.15, p_event: float = 0.10, p_key: float = 0.10,
                 p_unk: float = 0.10) -> None:
        self.p_token = p_token
        self.p_event = p_event
        self.p_key = p_key
        self.p_unk = p_unk  # GUESS-exposed: fraction of selected → [UNK], excluded

    def __call__(self, batch: PackedBatch, generator: torch.Generator | None = None) -> MaskedBatch:
        """Produce a :class:`MaskedBatch` for ``batch`` (deterministic given ``generator``)."""
        device = batch.key_ids.device
        T = batch.key_ids.numel()

        def rand(n: int) -> torch.Tensor:
            return torch.rand(n, generator=generator, device=device)

        mask_type = torch.full((T,), T_NONE, dtype=torch.int8, device=device)

        # token-level
        token_sel = rand(T) < self.p_token
        mask_type[token_sel] = T_TOKEN

        # key-level (per user): sample (user, key) pairs, mask all matching tokens
        user_of_token = batch.user_of_event[batch.event_of_token]  # [T]
        # encode (user, key) into a single id to sample uniquely per pair
        key_ids = batch.key_ids
        pair = user_of_token.to(torch.int64) * (int(key_ids.max().item()) + 1 if T else 1) + key_ids
        uniq, inv = torch.unique(pair, return_inverse=True)
        pair_sel = rand(uniq.numel()) < self.p_key
        key_sel = pair_sel[inv]
        mask_type[key_sel] = T_KEY  # key overrides token

        # event-level: sample events, mask all their tokens
        n_events = batch.n_events
        event_sel_e = rand(n_events) < self.p_event
        event_sel = event_sel_e[batch.event_of_token]
        mask_type[event_sel] = T_EVENT  # event overrides key/token

        selected = mask_type != T_NONE
        sel_idx = selected.nonzero(as_tuple=False).squeeze(1)

        input_value_ids = batch.value_ids.clone()
        labels = torch.full((T,), -100, dtype=torch.int64, device=device)
        # Text tokens carry a frozen embedding, not a vocab id: a masked one is an MSE
        # target, never a CE label. The model may embed every text token except those
        # masked or UNK-dropped this step.
        is_text = batch.is_text.bool() if batch.is_text.numel() == T else torch.zeros(T, dtype=torch.bool, device=device)
        text_loss_idx = torch.zeros(0, dtype=torch.int64, device=device)

        if sel_idx.numel():
            # 10% of selected → [UNK] (excluded from loss); 90% → [MASK] (predicted)
            is_unk = rand(sel_idx.numel()) < self.p_unk
            unk_idx = sel_idx[is_unk]
            mask_idx = sel_idx[~is_unk]
            input_value_ids[unk_idx] = UNK
            input_value_ids[mask_idx] = MASK  # text tokens too → hidden behind [MASK]
            mask_is_text = is_text[mask_idx]
            ce_mask_idx = mask_idx[~mask_is_text]
            text_loss_idx = mask_idx[mask_is_text]  # reconstructed via MSE, not CE
            labels[ce_mask_idx] = batch.value_ids[ce_mask_idx]
            mask_type[unk_idx] = T_NONE  # excluded positions don't count toward type loss
            mask_type[text_loss_idx] = T_NONE  # text loss is reported on its own, not per-CE-type

        feed_text = is_text & ~selected
        loss_idx = (labels != -100).nonzero(as_tuple=False).squeeze(1)
        prof_labels = torch.full((batch.prof_value_ids.numel(),), -100, dtype=torch.int64, device=device)
        return MaskedBatch(
            input_value_ids=input_value_ids, labels=labels,
            mask_type=mask_type, selected_idx=loss_idx,
            feed_text=feed_text, text_loss_idx=text_loss_idx,
            input_prof_value_ids=batch.prof_value_ids.clone(),
            prof_labels=prof_labels,
            prof_selected_idx=torch.zeros(0, dtype=torch.int64, device=device),
        )


def _profile_key_ids(
    profile_mask_keys: Sequence[str | int] | None,
    key_vocab: Mapping[str, int] | None,
) -> frozenset[int]:
    """Resolve a profile whitelist to key ids. Empty means profile masking is off."""
    if not profile_mask_keys:
        return frozenset()
    ids: list[int] = []
    for key in profile_mask_keys:
        if isinstance(key, str):
            if key_vocab is None:
                raise ValueError(
                    "profile_mask_keys contains names; pass key_vocab to resolve them to ids"
                )
            try:
                ids.append(int(key_vocab[key]))
            except KeyError:
                raise KeyError(f"profile mask key {key!r} is not in key_vocab") from None
        else:
            ids.append(int(key))
    return frozenset(ids)


@register_masker("profile")
class ProfileMaskingStrategy(MaskingStrategy):
    """Event masking plus whitelist profile-value masking.

    Profile has no events, so ``p_event`` is not applied there. A key is kept and
    its value is replaced: ``p_profile_key`` samples ``(user, key)`` pairs inside
    the whitelist, and ``p_profile_token`` (default 0) samples eligible tokens one
    by one. An empty whitelist leaves profile values untouched and does not draw
    extra random numbers, so the event mask matches :class:`MaskingStrategy`.
    """

    def __init__(
        self,
        p_token: float = 0.15,
        p_event: float = 0.10,
        p_key: float = 0.10,
        p_unk: float = 0.10,
        p_profile_key: float = 0.10,
        p_profile_token: float = 0.0,
        profile_mask_keys: Sequence[str | int] | None = None,
        key_vocab: Mapping[str, int] | None = None,
    ) -> None:
        super().__init__(p_token=p_token, p_event=p_event, p_key=p_key, p_unk=p_unk)
        self.p_profile_key = p_profile_key
        self.p_profile_token = p_profile_token
        self.profile_mask_key_ids = _profile_key_ids(profile_mask_keys, key_vocab)

    def __call__(self, batch: PackedBatch, generator: torch.Generator | None = None) -> MaskedBatch:
        """Event mask, then whitelist profile values (deterministic given ``generator``)."""
        masked = super().__call__(batch, generator)
        if not self.profile_mask_key_ids:
            return masked
        input_prof, prof_labels, prof_sel = self._mask_profile(batch, generator)
        return replace(
            masked,
            input_prof_value_ids=input_prof,
            prof_labels=prof_labels,
            prof_selected_idx=prof_sel,
        )

    def _mask_profile(
        self, batch: PackedBatch, generator: torch.Generator | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mask whitelist profile values. Key ids on ``batch`` are not modified."""
        device = batch.prof_key_ids.device
        values = batch.prof_value_ids
        P = values.numel()
        labels = torch.full((P,), -100, dtype=torch.int64, device=device)
        empty = torch.zeros(0, dtype=torch.int64, device=device)
        if P == 0 or (self.p_profile_key <= 0 and self.p_profile_token <= 0):
            return values.clone(), labels, empty

        def rand(n: int) -> torch.Tensor:
            return torch.rand(n, generator=generator, device=device)

        allow = torch.tensor(sorted(self.profile_mask_key_ids), dtype=torch.int64, device=device)
        eligible = torch.isin(batch.prof_key_ids, allow)
        if not bool(eligible.any()):
            return values.clone(), labels, empty

        selected = torch.zeros(P, dtype=torch.bool, device=device)
        if self.p_profile_token > 0:
            selected |= eligible & (rand(P) < self.p_profile_token)
        if self.p_profile_key > 0:
            user_of_token = batch.user_of_prof_item[batch.item_of_prof_token]
            idx = eligible.nonzero(as_tuple=False).flatten()
            key_ids = batch.prof_key_ids
            span = int(key_ids.max().item()) + 1
            pair = user_of_token[idx].to(torch.int64) * span + key_ids[idx]
            uniq, inv = torch.unique(pair, return_inverse=True)
            pair_sel = rand(int(uniq.numel())) < self.p_profile_key
            selected[idx] |= pair_sel[inv]

        sel_idx = selected.nonzero(as_tuple=False).flatten()
        input_values = values.clone()
        if not sel_idx.numel():
            return input_values, labels, empty
        is_unk = rand(int(sel_idx.numel())) < self.p_unk
        unk_idx = sel_idx[is_unk]
        mask_idx = sel_idx[~is_unk]
        input_values[unk_idx] = UNK
        input_values[mask_idx] = MASK
        labels[mask_idx] = values[mask_idx]
        return input_values, labels, mask_idx


def get(name: str, **kwargs: Any) -> MaskingStrategy:
    """Instantiate a registered masking strategy by name.

    ``pragma`` is event-only :class:`MaskingStrategy`. ``profile`` is
    :class:`ProfileMaskingStrategy`. Unknown names raise ``KeyError`` with the
    registered list. Keyword arguments are the strategy constructor's.
    """
    cls = get_masker(name)
    return cls(**kwargs)
