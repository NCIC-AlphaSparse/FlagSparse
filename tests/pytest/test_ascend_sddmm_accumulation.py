import pytest
import torch

import flagsparse as fs
from flagsparse.sparse_operations import sddmm_csr
from flagsparse.sparse_operations._common import _is_ascend_runtime
from tests.pytest.accuracy_utils import accelerator_available, accelerator_device


pytestmark = [
    pytest.mark.sddmm_csr,
    pytest.mark.skipif(
        not _is_ascend_runtime() or not accelerator_available(),
        reason="requires an Ascend NPU",
    ),
]


@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize("output_dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("provided_output", [False, True])
@pytest.mark.parametrize("alpha,beta", [(1.0, 0.0), (0.731, -0.317), (-0.25, 1.5)])
@pytest.mark.parametrize("transposed", [False, True])
def test_half_sddmm_accumulates_in_float32(
    monkeypatch, prepared, output_dtype, provided_output, alpha, beta, transposed
):
    monkeypatch.setattr(sddmm_csr, "_ASCEND_SDDMM_CHUNK_NNZ", 2)
    generator = torch.Generator().manual_seed(97)
    lhs_cpu = torch.randn(5, 63, generator=generator).half()
    rhs_cpu = torch.randn(7, 63, generator=generator).half()
    data_cpu = torch.randn(6, generator=generator).half()
    columns_cpu = torch.tensor([0, 5, 1, 2, 4, 6], dtype=torch.int32)
    rows_cpu = torch.tensor([0, 0, 2, 3, 3, 4])
    expected = (
        (lhs_cpu.double()[rows_cpu] * rhs_cpu.double()[columns_cpu.long()]).sum(1) * alpha
        + beta * data_cpu.double()
    ).to(output_dtype)
    device = accelerator_device()
    lhs, rhs, data, columns = (
        tensor.to(device) for tensor in (lhs_cpu, rhs_cpu, data_cpu, columns_cpu)
    )
    pointer = torch.tensor([0, 2, 2, 3, 5, 6], dtype=torch.int32, device=device)
    plan = fs.prepare_sddmm_csr(columns, pointer, (5, 7), k_hint=63) if prepared else None
    target = torch.empty(6, dtype=output_dtype, device=device) if provided_output else None
    result = fs.flagsparse_sddmm_csr(
        data, columns, pointer,
        lhs.t() if transposed else lhs,
        rhs if transposed else rhs.t(),
        shape=(5, 7), prepared=plan, alpha=alpha, beta=beta, out=target,
        op_a="trans" if transposed else "non",
        op_b="trans" if transposed else "non", out_dtype=output_dtype,
    )
    if provided_output:
        assert result is target
    assert result.dtype == output_dtype
    torch.testing.assert_close(result.cpu(), expected, atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.complex64])
def test_ascend_sddmm_tiled_tail_and_strided_values(dtype):
    generator = torch.Generator().manual_seed(74)
    device = accelerator_device()
    pointer = torch.tensor([0, 7, 7, 19, 41])
    rows = torch.repeat_interleave(torch.arange(4), pointer.diff())
    columns = torch.arange(41, dtype=torch.int64) % 13
    left = torch.randn(4, 23, dtype=dtype, generator=generator)
    right = torch.randn(13, 23, dtype=dtype, generator=generator)
    values = torch.randn(82, dtype=dtype, generator=generator)
    wide = torch.complex128 if dtype.is_complex else torch.float64
    out_dtype = torch.complex64 if dtype.is_complex else torch.float32
    expected = 0.75 * (left[rows].to(wide) * right[columns].to(wide)).sum(1) - 0.25 * values[::2].to(wide)
    storage = torch.zeros(82, dtype=out_dtype, device=device)
    out = storage[::2]
    result, meta = fs.flagsparse_sddmm_csr(
        data=values.to(device)[::2], indices=columns.to(device), indptr=pointer.to(device),
        x=left.to(device), y=right.to(device), shape=(4, 13), out=out,
        alpha=0.75, beta=-0.25, return_meta=True, allow_fallback=True,
    )
    assert result is out and meta["backend"] == "triton" and meta["block_p"] > 8
    torch.testing.assert_close(out.cpu(), expected.to(out_dtype), atol=2e-5, rtol=2e-5)
    assert not storage[1::2].cpu().any()


def test_ascend_sddmm_strided_k33_uses_masked_tile():
    device = accelerator_device()
    generator = torch.Generator().manual_seed(107)
    n_rows, n_cols, width = 65, 49, 33
    left = torch.randn(n_rows, width, generator=generator)
    right = torch.randn(width, n_cols, generator=generator)
    columns = torch.arange(n_rows, dtype=torch.int32) % n_cols
    pointer = torch.arange(n_rows + 1, dtype=torch.int32)
    lhs = left.t().contiguous().t().to(device)
    rhs = right.t().contiguous().t().to(device)
    result, meta = fs.flagsparse_sddmm_csr(
        indices=columns.to(device), indptr=pointer.to(device), x=lhs, y=rhs,
        shape=(n_rows, n_cols), op_a="non", op_b="non", dense_layout="col",
        return_meta=True,
    )
    expected = (left * right[:, columns.long()].t()).sum(1)
    assert meta["block_k"] == 64
    torch.testing.assert_close(result.cpu(), expected, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_ascend_sddmm_large_contiguous_tile(index_dtype, dtype):
    device = accelerator_device()
    generator = torch.Generator().manual_seed(84)
    pointer = torch.cat((torch.arange(65) * 1024, torch.tensor([65536 + 17])))
    rows = torch.repeat_interleave(torch.arange(65), pointer.diff())
    columns = torch.arange(rows.numel(), dtype=index_dtype) % 1024
    lhs = torch.randn(65, 32, generator=generator).to(dtype)
    rhs = torch.randn(1024, 32, generator=generator).to(dtype)
    expected = 0.75 * (lhs[rows].double() * rhs[columns.long()].double()).sum(1)

    plan = fs.prepare_sddmm_csr(columns.to(device), pointer.to(device), (65, 1024))
    out = torch.empty(rows.numel(), dtype=torch.float32, device=device)
    result, meta = fs.flagsparse_sddmm_csr(
        x=lhs.to(device), y=rhs.to(device), prepared=plan, alpha=0.75, out=out, return_meta=True,
    )

    assert result is out
    assert meta["backend"] == "triton" and not meta["fallback_used"]
    assert meta["block_p"] == 256 and plan.indices.dtype == index_dtype
    torch.testing.assert_close(out.cpu(), expected.float(), atol=2e-5, rtol=2e-5)


def test_ascend_sddmm_prepare_triton_pack_and_validation():
    device = accelerator_device()
    indices = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.int64, device=device)[::2]
    pointer = torch.tensor([0, 1, 1, 3], dtype=torch.int32, device=device)
    plan = fs.prepare_sddmm_csr(indices, pointer, (3, 3))
    assert plan.indices.is_contiguous() and plan.indices.dtype == torch.int64
    assert plan.indptr.is_contiguous() and plan.indptr.dtype == torch.int64
    assert plan.indices.tolist() == [0, 2, 1]
    assert plan.row_ids.tolist() == [0, 2, 2]

    for columns, indptr, message in (
        (torch.tensor([3], dtype=torch.int32, device=device),
         torch.tensor([0, 1], dtype=torch.int32, device=device), "indices out of range"),
        (torch.tensor([0], dtype=torch.int32, device=device),
         torch.tensor([0, 0], dtype=torch.int32, device=device), r"indptr\[-1\]"),
        (torch.tensor([0], dtype=torch.int32, device=device),
         torch.tensor([1, 1], dtype=torch.int32, device=device), r"indptr\[0\]"),
        (torch.tensor([0], dtype=torch.int32, device=device),
         torch.tensor([0, 2, 1], dtype=torch.int32, device=device), "nondecreasing"),
    ):
        with pytest.raises((ValueError, IndexError), match=message):
            fs.prepare_sddmm_csr(columns, indptr, (len(indptr) - 1, 3))


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_ascend_sddmm_packs_noncontiguous_values(dtype, monkeypatch):
    device = accelerator_device()
    generator = torch.Generator().manual_seed(125)
    lhs = torch.randn(2, 17, dtype=dtype, generator=generator)
    rhs = torch.randn(3, 17, dtype=dtype, generator=generator)
    values = torch.randn(3, 2, dtype=dtype, generator=generator).t()
    rows = torch.tensor([0, 0, 0, 1, 1, 1])
    columns = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.int64)
    ptr = torch.tensor([0, 3, 6], dtype=torch.int32)
    prepared = fs.prepare_sddmm_csr(columns.to(device), ptr.to(device), (2, 3))
    lhs_dev, rhs_dev = lhs.to(device), rhs.to(device)
    data = torch._neg_view(values.t().to(device).t())
    if dtype.is_complex:
        data = data.conj()
    expected = (lhs[rows] * rhs[columns]).sum(dim=1) - 0.5 * values.conj().reshape(-1)

    def forbid(*args, **kwargs):
        pytest.fail("SDDMM materialized noncontiguous values with Torch")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "reshape", forbid)
        patch.setattr(sddmm_csr, "_ascend_sddmm_dot", forbid)
        result = fs.flagsparse_sddmm_csr(data=data, x=lhs_dev, y=rhs_dev, prepared=prepared, beta=0.5)
    torch.testing.assert_close(result.cpu(), expected, atol=2e-5, rtol=2e-5)
