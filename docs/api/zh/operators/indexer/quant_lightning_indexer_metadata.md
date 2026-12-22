# 量化索引器元数据

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `cann_ops_transformers_cann920` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |
| `ops_transformers_cann910` | 支持 | 支持 |

## 接口

```python
from sgl_kernel_npu.operators.indexer import quant_lightning_indexer_metadata

def quant_lightning_indexer_metadata(num_heads_q, num_heads_k, head_dim, topk, quant_mode, *, impl='auto', **kwargs):
    ...
```

`auto` 在 CANN 9.1 上使用旧绑定，在 9.2.x 和 9.3.x 上使用随包的 `cann_ops_transformers_cann920`。执行失败时直接返回错误。

## 说明

A3 + CANN 9.2 的三种 INT8 候选模式共用本接口。头数、`topk`、`quant_mode=2`、序列长度、布局、掩码和压缩比须与计算算子一致。候选参数和页表仅传给计算算子。长度变化后需重新生成调度信息，不同实现的元数据不可混用。

根据头维度、Top-K、量化模式和请求长度生成调度信息。参考元数据是参数描述对象，不作为 tiling 字节精度基准。

## 参数

| 参数 | 类型 | 默认值 | 约束 |
| --- | --- | --- | --- |
| num_heads_q | int | 必填 | Number of query heads |
| num_heads_k | int | 必填 | Number of key heads; reference supports 1 |
| head_dim | int | 必填 | Head width D |
| topk | int | 必填 | Requested number of logical compressed keys |
| quant_mode | int / str | 必填 | Indexer 1=FP8, 2=INT8; packed KV None selects SDK format |
| impl | str | 'auto' | Registered implementation; auto selects the SDK path; never falls back to torch_native. |

### 关键字参数

| 名称 | 类型 | 约束 |
| --- | --- | --- |
| cu_seqlens_q | int32 Tensor | [B+1] cumulative query offsets, required by the reference. |
| seqused_k / cmp_residual_k | int32 Tensor | [B] compressed key lengths / uncompressed residual lengths. |
| batch_size | int | CANN 9.2.x 和 9.3.x 可选的请求数。 |
| layout_q / layout_k | str | 打包查询和分页 INT8 key 使用 TND / PA_BBND。 |
| mask_mode / cmp_ratio | int | 使用因果掩码（3）且 cmp_ratio 不为 1 时，必须传入 cmp_residual_k。 |
| seqused_q / cu_seqlens_k / max_seqlen_q / max_seqlen_k | 可选厂商参数 | CANN 9.1 可用查询长度替代累积偏移，不接受非空的 key 偏移。 |

## 返回值

| 名称 | 类型 | 约束 |
| --- | --- | --- |
| metadata | Native Tensor or ReferenceMetadata | Opaque native scheduling storage, or reference-only descriptor. Never compare bytes across implementations. |

## cann_ops_transformers_cann920

返回 1024 个连续的 int32 元素。CANN 9.2.x 的 arch22 wheel 在 `ops_transformer` 中一同构建 [QuantLightningIndexerV2Metadata](https://gitcode.com/cann/ops-transformer/tree/53f5c56996be158b52579d9cdd484b54a38dfb64/experimental/attention/quant_lightning_indexer_v2_metadata) 和 experimental 索引算子。arch35 和 CANN 9.3.x 仍使用已发布的 DSV4 绑定。

## ops_transformers_cann910

Source: [ops-transformer experimental AICPU metadata](https://gitcode.com/cann/ops-transformer/tree/6f0d3ec620b338cab4f2d00322ff2e0d141419d2/experimental/attention/quant_lightning_indexer_metadata). The kernel source is experimental ops-transformer. Its custom_ops Python/C++ bridge may be distributed from cann-recipes-infer; the implementation name records kernel provenance, not the bridge package name. The CANN 9.1 ABI conversion stays in this operator module; an initialized CANN 9.2 SDK is rejected.

## torch_native

独立 eager PyTorch 参考；仅用于正确性检查，不自动替代生产实现，也不保证图捕获。元数据描述对象不等价于原生 tiling 字节。上述参考支持域外的模式会明确拒绝。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import quant_lightning_indexer_metadata

i32 = lambda values: torch.tensor(values, device="npu", dtype=torch.int32)
kw = dict(cu_seqlens_q=i32([0, 1]), seqused_k=i32([96]), cmp_residual_k=i32([1]),
          layout_q="TND", layout_k="PA_BBND", mask_mode=3, cmp_ratio=2)
metadata = quant_lightning_indexer_metadata(32, 1, 128, 64, 2, batch_size=1, **kw)
```

先构建安装当前 wheel 并初始化 SDK。上例只演示接口，不能替代 NPU 精度、性能或端到端验证。

精度测试在 CPU 上执行独立 eager 参考，并在 CPU 上排序、精确比较索引集合，隔离参考 Top-K 与比较 Sort 对 NPU 执行路径的影响。性能计时仍使用原始 NPU executor。

```bash
python3 -m pytest tests/python/operators/indexer/test_quant_lightning_indexer_metadata.py \
  --impl auto --impl-ref torch_native --skip-acc-check=false --enable-perf=false -v -s -rs
```

[上游算子仓库](https://github.com/Ascend/ops-transformer)
