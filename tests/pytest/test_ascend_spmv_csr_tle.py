import pytest
import torch

import flagsparse as fs
from flagsparse.sparse_operations._common import _is_ascend_runtime
from tests.pytest.accuracy_utils import accelerator_available, accelerator_device


pytestmark = pytest.mark.skipif(
    not _is_ascend_runtime() or not accelerator_available(),
    reason="requires an Ascend NPU",
)


def _case(device):
    generator = torch.Generator().manual_seed(23)
    row_lengths = torch.randint(0, 9, (131,), generator=generator)
    row_lengths[0] = 0
    row_lengths[1] = 8
    indptr = torch.cat((torch.zeros(1, dtype=torch.int32), row_lengths.cumsum(0)))
    nnz = int(indptr[-1])
    indices = torch.randint(0, 97, (nnz,), generator=generator, dtype=torch.int32)
    values = torch.randn(nnz, generator=generator, dtype=torch.float32)
    x = torch.randn(97, generator=generator, dtype=torch.float32)
    return (
        values.to(device),
        indices.to(device),
        indptr.to(device),
        x.to(device),
        row_lengths,
    )


def _reference(values, indices, indptr, x):
    rows = torch.arange(indptr.numel() - 1).repeat_interleave(
        (indptr[1:] - indptr[:-1]).cpu().long()
    )
    result = torch.zeros(indptr.numel() - 1, dtype=torch.float64)
    result.index_add_(
        0,
        rows,
        values.cpu().double() * x.cpu().double().index_select(0, indices.cpu().long()),
    )
    return result.float()


def test_ascend_prepared_short_fp32_uses_tle_and_handles_partial_batch():
    device = accelerator_device()
    values, indices, indptr, x, _ = _case(device)
    prepared = fs.prepare_spmv_csr(values, indices, indptr, (131, 97))
    result, meta = fs.flagsparse_spmv_csr(prepared=prepared, x=x, return_meta=True)
    assert meta["route"] == "ascend_tle_short_fp32"
    torch.testing.assert_close(result.cpu(), _reference(values, indices, indptr, x), rtol=1e-3, atol=1e-3)


def test_ascend_prepared_short_fp32_refreshes_row_bound_after_indptr_change():
    device = accelerator_device()
    values, indices, indptr, x, row_lengths = _case(device)
    prepared = fs.prepare_spmv_csr(values, indices, indptr, (131, 97))
    row_lengths[0] = 2
    row_lengths[1] = 6
    updated = torch.cat((torch.zeros(1, dtype=torch.int32), row_lengths.cumsum(0)))
    prepared.kernel_indptr.copy_(updated.to(device))
    result = fs.flagsparse_spmv_csr(prepared=prepared, x=x)
    torch.testing.assert_close(result.cpu(), _reference(values, indices, updated, x), rtol=1e-3, atol=1e-3)


def test_ascend_prepared_fp32_rows_up_to_210_use_tle():
    device = accelerator_device()
    row_lengths = torch.tensor([0, 210, 17, 1], dtype=torch.int32)
    indptr = torch.cat((torch.zeros(1, dtype=torch.int32), row_lengths.cumsum(0)))
    nnz = int(indptr[-1])
    values = torch.randn(nnz, dtype=torch.float32)
    indices = torch.randint(0, 131, (nnz,), dtype=torch.int32)
    x = torch.randn(131, dtype=torch.float32)
    prepared = fs.prepare_spmv_csr(
        values.to(device), indices.to(device), indptr.to(device), (4, 131)
    )

    result, meta = fs.flagsparse_spmv_csr(
        prepared=prepared, x=x.to(device), return_meta=True
    )

    assert meta["route"] == "ascend_tle_short_fp32"
    torch.testing.assert_close(
        result.cpu(),
        _reference(values, indices, indptr, x),
        rtol=1e-3,
        atol=1e-3,
    )
