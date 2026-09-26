"""Explicit ESM-family pooling; torch is imported only when used.

``mean`` preserves the frozen computation over every nonpadding token,
including BOS/CLS and EOS. It is distinct from raw CLS and residue-only mean.
"""

MODES = ("mean", "cls", "residue_mean")
SPECIAL_TOKEN_POLICIES = {
    "mean": "all_nonpadding_tokens_including_bos_eos",
    "cls": "raw_position_zero_hidden_state",
    "residue_mean": "exclude_bos_cls_eos_and_padding",
}


def residue_mask(input_ids, attention_mask, tokenizer):
    import torch

    if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
        raise ValueError("input_ids and attention_mask must have matching [B,L] shape")
    starts = {value for value in (
        getattr(tokenizer, "cls_token_id", None), getattr(tokenizer, "bos_token_id", None)
    ) if value is not None}
    eos = getattr(tokenizer, "eos_token_id", None)
    if not starts or eos is None:
        raise ValueError("residue_mean requires explicit CLS/BOS and EOS token IDs")
    keep = attention_mask.bool()
    for token in (*starts, eos, getattr(tokenizer, "pad_token_id", None)):
        if token is not None:
            keep = keep & (input_ids != token)
    return keep.to(dtype=torch.float32).unsqueeze(-1)


def pool_hidden(hidden, mask, mode="mean"):
    import torch

    if mode not in MODES:
        raise ValueError(f"Unknown pooling: {mode!r}; expected {MODES}")
    if hidden.ndim != 3 or hidden.shape[1] == 0:
        raise ValueError("hidden must have nonempty [B,L,D] shape")
    if mode == "cls":
        return hidden[:, 0, :]
    if mask.shape != (*hidden.shape[:2], 1):
        raise ValueError("Pooling mask must have [B,L,1] shape")
    counts = mask.sum(dim=1)
    if torch.any(counts <= 0):
        raise ValueError("Mean pooling requires at least one selected token per sequence")
    # Preserve the original float-mask arithmetic; do not silently change its dtype.
    return (hidden * mask).sum(dim=1) / counts


def pooling_identity(model_name, pooling):
    """Keep alternate pooling methods separate in output/cache identities."""
    if pooling not in MODES:
        raise ValueError(f"Unknown pooling: {pooling!r}")
    return model_name if pooling == "mean" else f"{model_name}_{pooling}"
