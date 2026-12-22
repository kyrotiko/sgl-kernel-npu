# 量化 Lightning 索引器

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `cann_ops_transformers_cann920` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |
| `ops_transformers_cann910` | 支持 | 支持 |

## 接口

```python
from sgl_kernel_npu.operators.indexer import quant_lightning_indexer

def quant_lightning_indexer(
    q, k, weights, q_scale, k_scale, topk, quant_mode, *,
    candidate_mode=None, candidate_topk_index=None, candidate_topk_blocks=2048,
    candidate_block_size=8, impl="auto", **kwargs,
):
    ...
```

`auto` 在 CANN 9.1 上使用旧绑定，在 9.2.x 和 9.3.x 上使用随包的 `cann_ops_transformers_cann920`。执行失败时直接返回错误。

## 说明

因果 TND 查询和 PA_BBND key；arch22 用例使用 INT8、FP16 scale/weight，arch35 用例使用 FP8、FP32 scale/weight。

`score[j] = Σ_h weights[h] × ReLU(dot(dequant(Q[h]), dequant(K[j])))`，在因果前缀中选择压缩 key 的逻辑 Top-K；并列分数可能产生不同合法顺序。

## 参数

| 参数 | 类型 | 默认值 | 约束 |
| --- | --- | --- | --- |
| q | Tensor | 必填 | [T,H,D] TND or [B,S,H,D] BSND; NPU in production |
| k | Tensor | 必填 | 分页 key，[pages,page_size,1,D] |
| weights | Tensor | 必填 | [T,H]，每个查询头的权重 |
| q_scale | Tensor | 必填 | [T,H]，查询反量化系数 |
| k_scale | Tensor | 必填 | INT8 逐行反量化系数，[pages,page_size,1] |
| topk | int | 必填 | 选择的逻辑压缩 key 数，INT8 取值 1..2048 |
| quant_mode | int | 必填 | 1=FP8，2=INT8 |
| candidate_mode | int / None | None | 1 生成候选块，2 消费候选块，3 普通 Top-K。None 保留原二元组返回值。 |
| candidate_topk_index | Tensor / None | None | 仅模式 2 必填。模式 1 输出的连续 int32 逻辑块号 [T,1,2048]，与 q 同设备。 |
| candidate_topk_blocks | int | 2048 | 每个查询的候选块槽数，固定为 2048。 |
| candidate_block_size | int | 8 | 每个候选块包含的逻辑 key 位置数，固定为 8，与页大小无关。 |
| impl | str | 'auto' | Registered implementation; auto selects the SDK path; never falls back to torch_native. |

### 关键字参数

| 名称 | 类型 | 约束 |
| --- | --- | --- |
| cu_seqlens_q | int32 Tensor | [B+1] cumulative query offsets, required by the reference. |
| seqused_k / cmp_residual_k | int32 Tensor | [B] compressed key lengths / uncompressed residual lengths. |
| block_table | int32 Tensor | [B,max_pages] paged key mapping. |
| metadata | Tensor / ReferenceMetadata / None | Matching metadata implementation only. |
| layout_q / layout_k | str | Reference defaults TND / PA_BBND. |
| mask_mode / cmp_ratio | int | Reference defaults causal 3 / compression ratio 4. |
| return_value | int | Default 0 produces empty values; nonzero score output is 不支持 on CANN 9.1. |
| seqused_q / cu_seqlens_k / output_idx_offset / max_seqlen_q | optional vendor arguments | CANN 9.1 accepts query lengths as an alternative to cumulative offsets; non-null key offsets/output offsets are rejected. |

## 返回值

| 名称 | 类型 | 约束 |
| --- | --- | --- |
| indices | int32 Tensor | [T,1,topk] logical compressed-key positions, -1 padding. |
| values | Tensor | 可选分数；return_value=0 时返回空 FP32 张量。 |
| candidate_blocks | int32 Tensor | 仅显式指定模式时返回第三项。模式 1 返回 [T,1,2048] 逻辑块号，空槽填 -1；模式 2 和 3 返回空张量。 |

## cann_ops_transformers_cann920

arch22 + CANN 9.2.x 使用同一套随包的 [experimental 算子](https://gitcode.com/cann/ops-transformer/tree/53f5c56996be158b52579d9cdd484b54a38dfb64/experimental/attention) 进行计算和元数据生成。按需构建 wheel 时须包含 `ops_transformer`。arch35 和 CANN 9.3.x 仍使用已发布的 DSV4 绑定，CANN 9.1 沿用独立 ABI。

显式模式要求 A3 + CANN 9.2.x、INT8 Q/K、FP16 scale 和权重、32 或 64 个查询头、1 个 key 头、D=128、`return_value=0`。三种模式均使用匹配的[元数据](quant_lightning_indexer_metadata.md)。模式 1 按块内 token 最高分选择候选块，始终保留最后一个可见块。模式 2 优先选择候选块内的 token；若其可见 token 数不足 `topk`，其他可见位置可能补足结果。模式 3 不进行候选块筛选。逻辑块号不是物理页号。

## ops_transformers_cann910

Source: [ops-transformer experimental](https://gitcode.com/cann/ops-transformer/tree/6f0d3ec620b338cab4f2d00322ff2e0d141419d2/experimental/attention/quant_lightning_indexer). The kernel source is experimental ops-transformer. Its custom_ops Python/C++ bridge may be distributed from cann-recipes-infer; the implementation name records kernel provenance, not the bridge package name. The CANN 9.1 ABI conversion stays in this operator module; an initialized CANN 9.2 SDK is rejected.

## torch_native

独立 eager PyTorch 参考；仅用于正确性检查，不自动替代生产实现，也不保证图捕获。元数据描述对象不等价于原生 tiling 字节。上述参考支持域外的模式会明确拒绝。

## 示例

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

先构建安装当前 wheel 并初始化 SDK。上例只演示接口，不能替代 NPU 精度、性能或端到端验证。

精度测试在 CPU 上执行独立 eager 参考，并在 CPU 上排序、精确比较索引集合，隔离参考 Top-K 与比较 Sort 对 NPU 执行路径的影响。性能计时仍使用原始 NPU executor。

```bash
python3 -m pytest tests/python/operators/indexer/test_quant_lightning_indexer.py \
  --impl auto --impl-ref torch_native --skip-acc-check=false --enable-perf=false -v -s -rs
```

[上游算子仓库](https://github.com/Ascend/ops-transformer)
