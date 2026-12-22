# Quantized lightning indexer

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `cann_ops_transformers_cann920` | supported | supported |
| `torch_native` | supported | supported |
| `ops_transformers_cann910` | supported | supported |

## Signature

```python
from sgl_kernel_npu.operators.indexer import quant_lightning_indexer

def quant_lightning_indexer(
    q, k, weights, q_scale, k_scale, topk, quant_mode, *,
    candidate_mode=None, candidate_topk_index=None, candidate_topk_blocks=2048,
    candidate_block_size=8, impl="auto", **kwargs,
):
    ...
```

`auto` uses the original bindings on CANN 9.1 and the bundled `cann_ops_transformers_cann920` on CANN 9.2.x and 9.3.x. Execution failures propagate to the caller.

## Description

Causal TND queries and PA_BBND keys; arch22 tests use INT8 with FP16 scales/weights, arch35 tests use FP8 with FP32 scales/weights.

`score[j] = Σ_h weights[h] × ReLU(dot(dequant(Q[h]), dequant(K[j])))`. Select logical compressed-key Top-K within the causal prefix. Ties can have different valid orders.

## Parameters

| Name | Type | Default | Contract |
| --- | --- | --- | --- |
| q | Tensor | required | [T,H,D] TND or [B,S,H,D] BSND; NPU in production |
| k | Tensor | required | Paged [pages,page_size,1,D] |
| weights | Tensor | required | [T,H], indexer head weights |
| q_scale | Tensor | required | [T,H], query dequantization scales |
| k_scale | Tensor | required | [pages,page_size,1] for per-row INT8 scales |
| topk | int | required | Number of logical compressed keys; 1..2048 for INT8 |
| quant_mode | int | required | 1=FP8, 2=INT8 |
| candidate_mode | int / None | None | 1=produce candidate blocks, 2=consume them, 3=ordinary Top-K. None keeps the legacy pair. |
| candidate_topk_index | Tensor / None | None | Mode 2 only. Contiguous int32 [T,1,2048] logical block IDs on q.device, from mode 1. |
| candidate_topk_blocks | int | 2048 | Fixed number of block slots per query. |
| candidate_block_size | int | 8 | Fixed number of logical key positions per block, independent of the page size. |
| impl | str | 'auto' | Registered implementation; auto selects the SDK path; never falls back to torch_native. |

### Keyword arguments

| Name | Type | Contract |
| --- | --- | --- |
| cu_seqlens_q | int32 Tensor | [B+1] cumulative query offsets, required by the reference. |
| seqused_k / cmp_residual_k | int32 Tensor | [B] compressed key lengths / uncompressed residual lengths. |
| block_table | int32 Tensor | [B,max_pages] paged key mapping. |
| metadata | Tensor / ReferenceMetadata / None | Matching metadata implementation only. |
| layout_q / layout_k | str | Reference defaults TND / PA_BBND. |
| mask_mode / cmp_ratio | int | Reference defaults causal 3 / compression ratio 4. |
| return_value | int | Default 0 produces empty values; nonzero score output is unsupported on CANN 9.1. |
| seqused_q / cu_seqlens_k / output_idx_offset / max_seqlen_q | optional vendor arguments | CANN 9.1 accepts query lengths as an alternative to cumulative offsets; non-null key offsets/output offsets are rejected. |

## Return value

| Name | Type | Contract |
| --- | --- | --- |
| indices | int32 Tensor | [T,1,topk] logical compressed-key positions, -1 padding. |
| values | Tensor | Optional selected scores; empty FP32 when return_value=0. |
| candidate_blocks | int32 Tensor | Third result only for explicit modes. Mode 1 returns [T,1,2048] block IDs padded with -1; modes 2 and 3 return an empty tensor. |

## cann_ops_transformers_cann920

On arch22 with CANN 9.2.x, compute and metadata come from the same bundled [experimental vendor](https://gitcode.com/cann/ops-transformer/tree/53f5c56996be158b52579d9cdd484b54a38dfb64/experimental/attention). Include `ops_transformer` when building a partial wheel. Arch35 and CANN 9.3.x keep the released DSV4 binding. CANN 9.1 uses its separate ABI.

Explicit modes require A3 + CANN 9.2.x, INT8 Q/K, FP16 scales and weights, 32 or 64 query heads, one key head, D=128 and `return_value=0`. Use matching [metadata](quant_lightning_indexer_metadata.md) for all modes. Mode 1 ranks blocks by their maximum token score and always includes the final visible block. Mode 2 prioritizes tokens in those blocks; if they cover fewer than `topk` visible tokens, other visible tokens may fill the result. Mode 3 ignores block selection. Block IDs are not physical page numbers.

## ops_transformers_cann910

Source: [ops-transformer experimental](https://gitcode.com/cann/ops-transformer/tree/6f0d3ec620b338cab4f2d00322ff2e0d141419d2/experimental/attention/quant_lightning_indexer). The kernel source is experimental ops-transformer. Its custom_ops Python/C++ bridge may be distributed from cann-recipes-infer; the implementation name records kernel provenance, not the bridge package name. The CANN 9.1 ABI conversion stays in this operator module; an initialized CANN 9.2 SDK is rejected.

## torch_native

Independent eager PyTorch reference for correctness; never an automatic production or graph-capture fallback. Metadata descriptors are not native tiling bytes. Modes outside the documented reference domain are rejected.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import (
    quant_lightning_indexer, quant_lightning_indexer_metadata,
)

q = torch.ones(1, 32, 128, device="npu", dtype=torch.int8)
k = torch.ones(1, 128, 1, 128, device="npu", dtype=torch.int8)
w = torch.ones(1, 32, device="npu", dtype=torch.float16)
qs = torch.ones_like(w)
ks = torch.ones(1, 128, 1, device="npu", dtype=torch.float16)
i32 = lambda values: torch.tensor(values, device="npu", dtype=torch.int32)
kw = dict(cu_seqlens_q=i32([0, 1]), seqused_k=i32([96]), cmp_residual_k=i32([1]),
          layout_q="TND", layout_k="PA_BBND", mask_mode=3, cmp_ratio=2)
meta = quant_lightning_indexer_metadata(32, 1, 128, 64, 2, **kw)
kw.update(metadata=meta, block_table=i32([[0]]))
args = (q, k, w, qs, ks, 64, 2)
indices, values = quant_lightning_indexer(*args, **kw)
_, _, blocks = quant_lightning_indexer(*args, candidate_mode=1, **kw)
selected, _, _ = quant_lightning_indexer(
    *args, candidate_mode=2, candidate_topk_index=blocks, **kw
)
```

Build/install the current wheel and initialize the SDK first. The example demonstrates the API; it does not establish NPU accuracy, performance or model inference.

Accuracy tests run the independent eager reference on CPU and compare sorted index sets on CPU. This isolates the reference Top-K and comparison Sort from the NPU execution path; index comparison remains exact. Performance timing uses the original NPU executor.

```bash
python3 -m pytest tests/python/operators/indexer/test_quant_lightning_indexer.py \
  --impl auto --impl-ref torch_native --skip-acc-check=false --enable-perf=false -v -s -rs
```

[Upstream operators](https://github.com/Ascend/ops-transformer)
