"""Independent eager reference for quant_lightning_indexer."""

import torch

from .quant_lightning_indexer_metadata import ReferenceMetadata


def _fp8_to_float(value):
    if str(value.dtype).startswith("torch.float8_") and value.device.type != "cpu":
        return value.view(torch.uint8).cpu().view(value.dtype).float().to(value.device)
    return value.float()


def _validate_int8_inputs(q, k, weights, q_scale, k_scale, topk, quant_mode):
    # CANN validates these in tiling. Eager broadcasting would hide mismatches.
    if quant_mode != 2 or q.dtype != torch.int8 or k.dtype != torch.int8:
        raise TypeError("candidate_mode requires quant_mode=2 and INT8 q and k")
    if q.ndim != 3 or q.shape[1:] not in ((32, 128), (64, 128)):
        raise ValueError("Expected TND q with 32 or 64 heads of width 128")
    if k.ndim != 4 or k.shape[2:] != (1, 128):
        raise ValueError("Expected PA_BBND k with one head of width 128")
    if not 1 <= topk <= 2048:
        raise ValueError("INT8 topk must be in [1, 2048]")
    for name, tensor, rows in (
        ("weights", weights, q),
        ("q_scale", q_scale, q),
        ("k_scale", k_scale, k),
    ):
        if tensor.dtype != torch.float16:
            raise TypeError(f"{name} must be FP16 for INT8 indexing")
        if tensor.shape != rows.shape[:-1]:
            raise ValueError(f"{name} must have shape {tuple(rows.shape[:-1])}")


def quant_lightning_indexer(
    q,
    k,
    weights,
    q_scale,
    k_scale,
    topk,
    quant_mode,
    *,
    cu_seqlens_q,
    seqused_k,
    cmp_residual_k=None,
    block_table,
    metadata=None,
    candidate_mode=None,
    candidate_topk_index=None,
    candidate_topk_blocks=None,
    candidate_block_size=None,
    layout_q="TND",
    layout_k="PA_BBND",
    mask_mode=3,
    cmp_ratio=4,
    return_value=0,
):
    if (
        layout_q != "TND"
        or layout_k != "PA_BBND"
        or mask_mode != 3
        or quant_mode not in (1, 2)
    ):
        raise NotImplementedError(
            "reference supports causal TND/PA_BBND FP8 or INT8 indexing"
        )
    if candidate_mode is not None:
        _validate_int8_inputs(q, k, weights, q_scale, k_scale, topk, quant_mode)
    if metadata is not None and not isinstance(metadata, ReferenceMetadata):
        raise TypeError("torch_native requires torch_native metadata")
    if k.shape[-2] != 1:
        raise NotImplementedError("reference supports one shared key head")
    query = _fp8_to_float(q) * q_scale.float().unsqueeze(-1)
    keys = _fp8_to_float(k).reshape(-1, k.shape[-1]) * k_scale.float().reshape(-1, 1)
    indices = torch.full((q.shape[0], 1, topk), -1, dtype=torch.int32, device=q.device)
    values = torch.full((q.shape[0], 1, topk), -torch.inf, device=q.device)
    if cmp_ratio != 1 and cmp_residual_k is None:
        raise ValueError("Compressed causal indexing requires cmp_residual_k")
    if candidate_mode == 1:
        candidates = indices.new_full((q.shape[0], 1, candidate_topk_blocks), -1)
    cu = cu_seqlens_q.tolist()
    for b in range(len(seqused_k)):
        qlen = cu[b + 1] - cu[b]
        full_len = int(seqused_k[b]) * cmp_ratio
        if cmp_residual_k is not None:
            full_len += int(cmp_residual_k[b])
        for t in range(cu[b], cu[b + 1]):
            visible = min(
                int(seqused_k[b]), (full_len - qlen + t - cu[b] + 1) // cmp_ratio
            )
            if visible <= 0:
                continue
            logical = torch.arange(visible, device=q.device)
            slots = (
                block_table[b, logical // k.shape[1]].long() * k.shape[1]
                + logical % k.shape[1]
            )
            logits = (query[t] @ keys[slots].T).relu()
            scores = (logits * weights[t].float().unsqueeze(-1)).sum(0)
            if candidate_mode == 1:
                block_scores = torch.nn.functional.max_pool1d(
                    scores[None], candidate_block_size, ceil_mode=True
                )[0]
                # The final visible block is mandatory, even if only partially full.
                block_scores[-1] = torch.inf
                width = min(candidate_topk_blocks, block_scores.numel())
                candidates[t, 0, :width] = block_scores.topk(width).indices
            elif candidate_mode == 2:
                allowed = torch.isin(
                    logical // candidate_block_size, candidate_topk_index[t, 0]
                )
                # The arch22 consumer demotes other visible keys to NEG_HUGE,
                # not -inf: they may fill an underfull candidate selection.
                scores.masked_fill_(~allowed, -1e30)
            count = min(topk, visible)
            vals, ids = scores.topk(count)
            indices[t, 0, :count] = ids.to(torch.int32)
            values[t, 0, :count] = vals
    if not return_value:
        values = values.new_empty(0)
    if candidate_mode == 1:
        return indices, values, candidates
    return indices, values
