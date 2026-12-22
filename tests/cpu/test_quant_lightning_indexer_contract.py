"""Public QLI contracts without an installed vendor wheel or an NPU."""

import importlib
import inspect
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

PYTHON_ROOT = Path(__file__).resolve().parents[2] / "python/sgl_kernel_npu"


@pytest.fixture
def load_indexer(tmp_path, monkeypatch):
    # Bypass only the native library bootstrap. Exercise the checkout's real
    # public exports, generation detection, implementation registry and reference.
    package = ModuleType("_qli_test")
    package.__path__ = [str(PYTHON_ROOT / "sgl_kernel_npu")]
    monkeypatch.setenv("ASCEND_HOME_PATH", str(tmp_path))

    def load(version="9.2.0", soc=251):
        (tmp_path / "version.cfg").write_text(f"version={version}\n")
        sys.modules["torch_npu"] = SimpleNamespace(
            _C=SimpleNamespace(_npu_get_soc_version=lambda: soc)
        )
        return importlib.import_module("_qli_test.operators.indexer")

    with patch.dict(sys.modules, {package.__name__: package, "acl": None}):
        yield load


def inputs(tokens=1):
    args = (
        torch.ones(tokens, 32, 128, dtype=torch.int8),
        torch.ones(1, 32, 1, 128, dtype=torch.int8),
        torch.ones(tokens, 32, dtype=torch.float16),
        torch.ones(tokens, 32, dtype=torch.float16),
        torch.arange(1, 33, dtype=torch.float16).view(1, 32, 1),
        4,
        2,
    )
    common = dict(
        cu_seqlens_q=torch.tensor([0, tokens], dtype=torch.int32),
        seqused_k=torch.tensor([9], dtype=torch.int32),
        cmp_residual_k=None,
        layout_q="TND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=1,
    )
    return args, common


def test_registered_candidate_abi(load_indexer, monkeypatch):
    api = load_indexer()
    mode = inspect.signature(api.quant_lightning_indexer).parameters["candidate_mode"]
    assert mode.kind == inspect.Parameter.KEYWORD_ONLY and mode.default is None
    ops = Mock()
    monkeypatch.setattr(torch.ops, "cann_ops_transformer", ops)
    sys.modules["_qli_test._third_party.sgl_ops_transformer_experimental"] = Mock()
    args, common = inputs()
    meta = torch.empty(1024, dtype=torch.int32)
    ops.quant_lightning_indexer_metadata.return_value = meta
    assert (
        api.quant_lightning_indexer_metadata(32, 1, 128, 4, 2, batch_size=1, **common)
        is meta
    )
    ops.quant_lightning_indexer_metadata.assert_called_once_with(
        32, 1, 128, 4, 2, batch_size=1, **common
    )
    kwargs = dict(
        common, metadata=meta, block_table=torch.zeros(1, 1, dtype=torch.int32)
    )
    pair = torch.zeros(1, 1, 4, dtype=torch.int32), torch.empty(0, dtype=torch.bfloat16)
    blocks = torch.empty(1, 1, 2048, dtype=torch.int32)
    ops.quant_lightning_indexer.return_value = pair
    ops.quant_lightning_indexer_candidate.return_value = (*pair, blocks)
    ops.quant_sparse_lightning_indexer.return_value = pair
    assert len(api.quant_lightning_indexer(*args, **kwargs)) == 2
    _, values, source = api.quant_lightning_indexer(
        *args, **kwargs, candidate_mode=1, return_value=0
    )
    assert source is blocks and values.dtype == torch.float32 and not values.numel()
    ops.quant_lightning_indexer_candidate.assert_called_once_with(
        *args, **kwargs, candidate_topk_blocks=2048, candidate_block_size=8
    )
    for mode, options in ((2, {"candidate_topk_index": source}), (3, {})):
        _, _, empty = api.quant_lightning_indexer(
            *args, **kwargs, candidate_mode=mode, **options
        )
        assert empty.dtype == torch.int32 and empty.shape == (0,)
    ops.quant_sparse_lightning_indexer.assert_called_once_with(
        *args, **kwargs, candidate_topk_index=source, candidate_block_size=8
    )
    ops.quant_lightning_indexer.assert_called_with(*args, **kwargs)


@pytest.mark.parametrize(
    "version,soc",
    [("9.1.0", 251), ("9.2.0", 221), ("9.2.0", 261), ("9.3.0", 251), ("9.3.0", 261)],
)
def test_legacy_abi(load_indexer, monkeypatch, version, soc):
    api = load_indexer(version, soc)
    args, common = inputs()
    scores = int(soc == 261)
    if scores:
        q, k, w, qs, ks, topk, _ = args
        args = (
            q.to(torch.float8_e4m3fn),
            k.to(torch.float8_e4m3fn),
            w.float(),
            qs.float(),
            ks.float(),
            topk,
            1,
        )
    pair = torch.zeros(1, 1, 4, dtype=torch.int32), torch.ones(1, 1, 4)
    ops = Mock()
    if version == "9.1.0":
        sys.modules["_qli_test._third_party.sgl_cann_recipes_infer"] = ops
        ops.npu_quant_lightning_indexer.return_value = pair
    elif version == "9.2.0" and soc == 221:
        sys.modules["_qli_test._third_party.sgl_ops_transformer_experimental"] = Mock()
        monkeypatch.setattr(torch.ops, "cann_ops_transformer", ops)
    else:
        sys.modules["_qli_test._third_party.sgl_ops_transformer_dsv4"] = (
            SimpleNamespace(ops=ops)
        )
    ops.quant_lightning_indexer.return_value = pair
    indices, values = api.quant_lightning_indexer(*args, **common, return_value=scores)
    assert indices is pair[0]
    assert values is pair[1] if scores else not values.numel()
    if version != "9.1.0":
        ops.quant_lightning_indexer.assert_called_once_with(
            *args, **common, return_value=scores
        )
        metadata = api.quant_lightning_indexer_metadata(
            32, 1, 128, 4, args[-1], **common
        )
        assert metadata is ops.quant_lightning_indexer_metadata.return_value
    with pytest.raises(RuntimeError, match="A3"):
        api.quant_lightning_indexer(*inputs()[0], **common, candidate_mode=3)


def test_reference_causal_candidates_and_padding(load_indexer):
    api = load_indexer()
    args, common = inputs(tokens=3)
    common.update(cmp_ratio=2, cmp_residual_k=torch.tensor([1], dtype=torch.int32))
    metadata = api.quant_lightning_indexer_metadata(
        32, 1, 128, 4, 2, **common, impl="torch_native"
    )
    kwargs = dict(
        common,
        metadata=metadata,
        block_table=torch.zeros(1, 1, dtype=torch.int32),
        impl="torch_native",
    )
    indices, _, blocks = api.quant_lightning_indexer(*args, **kwargs, candidate_mode=1)
    assert indices[:, 0, 0].tolist() == [7, 8, 8]
    assert blocks[:, 0, :2].tolist() == [[0, -1], [1, 0], [1, 0]]
    assert (blocks[..., 2:] == -1).all()
    blocks.fill_(-1)
    blocks[:, 0, :3] = torch.tensor([1, 1, 9999])
    selected, _, _ = api.quant_lightning_indexer(
        *args, **kwargs, candidate_mode=2, candidate_topk_index=blocks
    )
    # The vendor demotes noncandidate keys, but they can fill the remaining slots.
    assert selected[1:, 0, 0].tolist() == [8, 8]
    assert ((selected[0] >= 0) & (selected[0] < 8)).all()
    assert ((selected[1:, 0, 1:] >= 0) & (selected[1:, 0, 1:] < 8)).all()
    kwargs["seqused_k"].zero_()
    kwargs["cmp_residual_k"].zero_()
    empty, _, blocks = api.quant_lightning_indexer(*args, **kwargs, candidate_mode=1)
    assert (empty == -1).all() and (blocks == -1).all()


@pytest.mark.parametrize(
    "options,reason",
    [
        ({"candidate_mode": 0}, "candidate_mode"),
        ({"candidate_mode": 1, "return_value": 1}, "return_value"),
        ({"candidate_mode": 1, "candidate_topk_blocks": 64}, "2048"),
        ({"candidate_mode": 1, "candidate_block_size": 16}, "size 8"),
        ({"candidate_mode": 2}, "candidate_topk_index"),
        (
            {"candidate_mode": 2, "candidate_topk_index": torch.empty(1, 1, 2048)},
            "int32",
        ),
        (
            {
                "candidate_mode": 2,
                "candidate_topk_index": torch.empty(1, 1, 8, dtype=torch.int32),
            },
            "2048",
        ),
        ({"candidate_mode": 3, "candidate_topk_index": torch.empty(0)}, "only valid"),
    ],
)
def test_invalid_candidates_rejected_before_dispatch(load_indexer, options, reason):
    api = load_indexer()
    args, common = inputs()
    with pytest.raises(ValueError, match=reason):
        api.quant_lightning_indexer(*args, **common, **options)


@pytest.mark.parametrize(
    "index,value,reason",
    [
        (0, torch.ones(1, 32, 128), "INT8"),
        (0, torch.ones(1, 16, 128, dtype=torch.int8), "heads"),
        (2, torch.ones(1, 32, dtype=torch.bfloat16), "weights"),
        (4, torch.ones(1, 32, 1, 1, dtype=torch.float16), "k_scale"),
        (5, 2049, "topk"),
        (6, 1, "quant_mode"),
    ],
)
def test_int8_contract(load_indexer, index, value, reason):
    api = load_indexer()
    args, common = inputs()
    args = list(args)
    args[index] = value
    with pytest.raises((TypeError, ValueError), match=reason):
        api.quant_lightning_indexer(
            *args,
            **common,
            candidate_mode=1,
            block_table=torch.zeros(1, 1, dtype=torch.int32),
            impl="torch_native",
        )


def test_pinned_partial_block_across_reordered_pages(load_indexer):
    api = load_indexer()
    args, common = inputs()
    q, _, w, qs, _, topk, mode = args
    # 2049 logical blocks, laid out in reverse page order. The last block
    # has only one visible key with a lower score than any complete block.
    pages = 513
    k = torch.ones(pages, 32, 1, 128, dtype=torch.int8)
    logical = torch.arange(pages * 32) // 8
    scale = (2048 - logical).clamp_min(0.5).half().view(pages, 32, 1).flip(0)
    common["seqused_k"].fill_(16385)
    table = torch.arange(pages - 1, -1, -1, dtype=torch.int32)[None]
    _, _, blocks = api.quant_lightning_indexer(
        q,
        k,
        w,
        qs,
        scale,
        topk,
        mode,
        candidate_mode=1,
        block_table=table,
        impl="torch_native",
        **common,
    )
    assert blocks.flatten().sort().values.tolist() == [*range(2047), 2048]


@pytest.mark.parametrize("version", ["9.2.0", "9.3.0"])
@pytest.mark.parametrize("arch", [2201, 3510])
def test_single_qli_vendor(monkeypatch, version, arch):
    monkeypatch.syspath_prepend(str(PYTHON_ROOT))
    from build_tools.third_party import resolve_plan

    plan = resolve_plan(version, arch)
    experimental = version == "9.2.0" and arch == 2201
    owner = (
        "sgl_ops_transformer_experimental"
        if experimental
        else "sgl_ops_transformer_dsv4"
    )
    for op in (
        "quant_lightning_indexer_v2",
        "quant_lightning_indexer_v2_metadata",
        "quant_sparse_lightning_indexer",
    ):
        owners = [item["name"] for item in plan if op in item["ops"]]
        assert owners == ([] if "sparse" in op and not experimental else [owner])
    for item in plan:
        if item["name"] in (
            "sgl_ops_transformer_experimental",
            "sgl_ops_transformer_dsv4",
        ):
            assert item["has_aicpu"] is (item["name"] == owner)
            if item["name"] == owner:
                assert all(
                    ("--experimental" in cmd) == experimental
                    for cmd in item["commands"]
                )
