"""Public quant_lightning_indexer operator with registered implementations."""

import torch

from ..utils.cann import detect_cann_version
from ..utils.registry import get_impl_by_name, register_impl, register_operator
from .indexer_utils import _cann_9_1_indexer_kwargs, quant_indexer_ops

_CANDIDATE_BLOCKS = 2048
_CANDIDATE_BLOCK_SIZE = 8

_cann_910_fn = None
_torch_native_fn = None


@register_impl("indexer.quant_lightning_indexer", "auto")
def _auto_quant_lightning_indexer(
    q, k, weights, q_scale, k_scale, topk, quant_mode, **kwargs
):
    cann_version = detect_cann_version()
    if cann_version.startswith("9.1."):
        return _cann_9_1_quant_lightning_indexer(
            q, k, weights, q_scale, k_scale, topk, quant_mode, **kwargs
        )
    if cann_version.startswith(("9.2.", "9.3.")):
        return _cann_quant_lightning_indexer(
            q, k, weights, q_scale, k_scale, topk, quant_mode, **kwargs
        )
    raise RuntimeError(
        f"Unsupported CANN release {cann_version}; expected CANN 9.1.x, 9.2.x, or 9.3.x"
    )


@register_impl("indexer.quant_lightning_indexer", "cann_ops_transformers_cann920")
def _cann_quant_lightning_indexer(
    q, k, weights, q_scale, k_scale, topk, quant_mode, *, candidate_mode=None, **kwargs
):
    ops = quant_indexer_ops(
        detect_cann_version(), candidates=candidate_mode is not None
    )
    if candidate_mode == 1:
        op = ops.quant_lightning_indexer_candidate
    elif candidate_mode == 2:
        op = ops.quant_sparse_lightning_indexer
    else:
        op = ops.quant_lightning_indexer
    return op(q, k, weights, q_scale, k_scale, topk, quant_mode, **kwargs)


@register_impl("indexer.quant_lightning_indexer", "ops_transformers_cann910")
def _cann_9_1_quant_lightning_indexer(
    q, k, weights, q_scale, k_scale, topk, quant_mode, **kwargs
):
    global _cann_910_fn
    cann_version = detect_cann_version()
    if not cann_version.startswith("9.1."):
        raise RuntimeError(
            f"This implementation requires CANN 9.1.x, got {cann_version}"
        )
    if "candidate_mode" in kwargs:
        raise RuntimeError("candidate_mode requires A3 and CANN 9.2.x")
    if _cann_910_fn is None:
        from ..._third_party.sgl_cann_recipes_infer import npu_quant_lightning_indexer

        _cann_910_fn = npu_quant_lightning_indexer

    if quant_mode not in (1, 2):
        raise RuntimeError("cann_9_1 indexer supports the migrated FP8/INT8 modes only")
    return _cann_910_fn(
        query=q,
        key=k,
        weights=weights,
        query_dequant_scale=q_scale,
        key_dequant_scale=k_scale,
        sparse_count=topk,
        **_cann_9_1_indexer_kwargs(kwargs),
    )


@register_impl("indexer.quant_lightning_indexer", "torch_native")
def _torch_quant_lightning_indexer(
    q, k, weights, q_scale, k_scale, topk, quant_mode, **kwargs
):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.indexer.quant_lightning_indexer import (
            quant_lightning_indexer,
        )

        _torch_native_fn = quant_lightning_indexer
    return _torch_native_fn(q, k, weights, q_scale, k_scale, topk, quant_mode, **kwargs)


def _candidate_options(q, mode, index, blocks, block_size):
    """Translate public controls to the different source and consumer schemas."""
    if mode not in (1, 2, 3):
        raise ValueError("candidate_mode must be 1, 2 or 3")
    if blocks != _CANDIDATE_BLOCKS or block_size != _CANDIDATE_BLOCK_SIZE:
        raise ValueError("INT8 candidates require 2048 blocks of size 8")
    if mode == 1:
        return dict(candidate_topk_blocks=blocks, candidate_block_size=block_size)
    if mode == 2:
        shape = (*q.shape[:-2], 1, blocks)
        if (
            not isinstance(index, torch.Tensor)
            or index.shape != shape
            or index.dtype != torch.int32
            or index.device != q.device
            or not index.is_contiguous()
        ):
            raise ValueError(
                f"candidate_topk_index must be contiguous int32 {shape} on q.device"
            )
        return dict(candidate_topk_index=index, candidate_block_size=block_size)
    return {}


@register_operator("indexer.quant_lightning_indexer")
def quant_lightning_indexer(
    q,
    k,
    weights,
    q_scale,
    k_scale,
    topk,
    quant_mode,
    *,
    candidate_mode=None,
    candidate_topk_index=None,
    candidate_topk_blocks=_CANDIDATE_BLOCKS,
    candidate_block_size=_CANDIDATE_BLOCK_SIZE,
    impl="auto",
    **kwargs,
):
    """Return logical compressed-KV top-k indices and optional values.

    A3 + CANN 9.2 INT8: candidate_mode=1 produces block IDs, 2 consumes
    candidate_topk_index, and 3 selects ordinary Top-K. Explicit modes add
    a third int32 result, empty except for mode 1. Omit the mode for a pair.

    impl: auto (SDK-selected), ops_transformers_cann910, cann_ops_transformers_cann920, or torch_native.
    torch_native is an eager correctness reference, not a graph fallback.
    """
    if candidate_topk_index is not None and candidate_mode != 2:
        raise ValueError("candidate_topk_index is only valid for candidate_mode=2")
    if candidate_mode is not None:
        options = _candidate_options(
            q,
            candidate_mode,
            candidate_topk_index,
            candidate_topk_blocks,
            candidate_block_size,
        )
        if kwargs.pop("return_value", 0):
            raise ValueError("INT8 candidate modes require return_value=0")
        kwargs.update(candidate_mode=candidate_mode, **options)
    result = get_impl_by_name("indexer.quant_lightning_indexer", impl)(
        q, k, weights, q_scale, k_scale, topk, quant_mode, **kwargs
    )
    indices = result[0].to(torch.int32)
    values = (
        result[1]
        if kwargs.get("return_value", 0)
        else q.new_empty(0, dtype=torch.float32)
    )
    if candidate_mode is None:
        return indices, values
    blocks = result[2] if candidate_mode == 1 else indices.new_empty(0)
    return indices, values, blocks
