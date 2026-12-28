import pytest
import torch

import flagsparse as fs
from flagsparse.sparse_operations._common import _is_ascend_runtime
from flagsparse.sparse_operations import vector_ops
from tests.pytest.accuracy_utils import accelerator_available, accelerator_device


@pytest.fixture
def device():
    if not _is_ascend_runtime() or not accelerator_available():
        pytest.skip("requires an Ascend NPU")
    return accelerator_device()


def operands(dtype, device, nnz=1500):
    generator = torch.Generator().manual_seed(17)
    indices = torch.randperm(nnz + 37, generator=generator)[:nnz].to(torch.int64)
    values = torch.randn(nnz, generator=generator)
    dense = torch.randn(nnz + 37, generator=generator)
    if dtype.is_complex:
        values = torch.complex(values, torch.randn(nnz, generator=generator))
        dense = torch.complex(dense, torch.randn(nnz + 37, generator=generator))
    return values.to(dtype).to(device), indices.to(device), dense.to(dtype).to(device)


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64, torch.float16, torch.bfloat16])
def test_ascend_axpby_uses_triton(dtype, device, monkeypatch):
    values, indices, dense = operands(dtype, device)
    initial = dense.clone()

    def unexpected_torch_path(*args, **kwargs):
        pytest.fail("Ascend Axpby should use its Triton compute kernels")

    monkeypatch.setattr(vector_ops, "_torch_axpby", unexpected_torch_path)
    result = fs.flagsparse_axpby(values, indices, dense, 1.25, -0.5)
    if dtype in (torch.float16, torch.bfloat16):
        expected = initial.cpu().float() * -0.5
        expected.index_add_(0, indices.cpu(), values.cpu().float() * 1.25)
        expected = expected.to(dtype)
    else:
        expected = initial.cpu() * -0.5
        if dtype.is_complex:
            torch.view_as_real(expected).index_add_(0, indices.cpu(), torch.view_as_real(values.cpu() * 1.25))
        else:
            expected.index_add_(0, indices.cpu(), values.cpu() * 1.25)
    torch.testing.assert_close(result.cpu(), expected, rtol=3e-3, atol=3e-3)
    prepared = fs.prepare_axpby(values, indices, dense, alpha=1.25, beta=-0.5)
    dense.copy_(initial)
    prepared_result = fs.flagsparse_axpby(y=dense, prepared=prepared)
    torch.testing.assert_close(prepared_result.cpu(), expected, rtol=3e-3, atol=3e-3)


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64, torch.float16, torch.bfloat16, torch.int8])
@pytest.mark.parametrize("op", ["non", "conj"])
def test_ascend_spvv_uses_triton(dtype, op, device, monkeypatch):
    values, indices, dense = operands(dtype, device)

    def unexpected_torch_path(*args, **kwargs):
        pytest.fail("Ascend SpVV should use its Triton compute kernels")

    monkeypatch.setattr(vector_ops, "_torch_spvv", unexpected_torch_path)
    result = fs.flagsparse_spvv(values, indices, dense, op=op)
    values_cpu = values.cpu()
    if op == "conj":
        values_cpu = values_cpu.conj()
    dense_cpu = dense.cpu().index_select(0, indices.cpu())
    if dtype in (torch.float16, torch.bfloat16):
        expected = (values_cpu.float() * dense_cpu.float()).sum()
    elif dtype == torch.int8:
        expected = (values_cpu.int() * dense_cpu.int()).sum(dtype=torch.int32)
    else:
        expected = (values_cpu * dense_cpu).sum()
    torch.testing.assert_close(result.cpu(), expected, rtol=3e-3, atol=3e-3)
    prepared = fs.prepare_spvv(values, indices, dense, op=op)
    prepared_result = fs.flagsparse_spvv(y=dense, prepared=prepared)
    torch.testing.assert_close(prepared_result.cpu(), expected, rtol=3e-3, atol=3e-3)


@pytest.mark.parametrize("dtype,out_dtype", [
    (torch.float32, None), (torch.float16, None), (torch.bfloat16, None),
    (torch.int8, None), (torch.int8, torch.float32),
])
def test_ascend_spvv_prepared_sorted_tle_path(dtype, out_dtype, device, monkeypatch):
    if not vector_ops._SPVV_TLE_AVAILABLE:
        pytest.skip("requires Ascend TLE")
    nnz = 32771
    dense_size = nnz * 2 + 1
    generator = torch.Generator().manual_seed(31)
    host_indices = torch.randperm(dense_size - 1, generator=generator)[:nnz].to(torch.int32)
    host_indices[0] = dense_size - 1
    indices = host_indices.to(device)
    if dtype == torch.int8:
        values = torch.randint(-4, 5, (nnz,), generator=generator, dtype=dtype).to(device)
        dense = torch.randint(-4, 5, (dense_size,), generator=generator, dtype=dtype).to(device)
        compute = out_dtype or torch.int32
    else:
        values = torch.randn(nnz, generator=generator).to(dtype).to(device)
        dense = torch.randn(dense_size, generator=generator).to(dtype).to(device)
        compute = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype

    def forbid(*args, **kwargs):
        pytest.fail("expected the prepared sorted-index TLE path")

    monkeypatch.setattr(vector_ops, "_spvv_real_kernel", forbid)
    monkeypatch.setattr(vector_ops, "_torch_spvv", forbid)
    if dtype != torch.bfloat16:
        monkeypatch.setattr(vector_ops, "_spvv_reduce_real", forbid)
    prepared = fs.prepare_spvv(values, indices, dense, validate=False, out_dtype=out_dtype)
    assert prepared.sorted_operands is not None
    actual = fs.flagsparse_spvv(y=dense, prepared=prepared)
    expected = (
        values.cpu().to(compute)
        * dense.cpu().index_select(0, indices.cpu().long()).to(compute)
    ).sum(dtype=compute)
    torch.testing.assert_close(actual.cpu(), expected, rtol=3e-3, atol=3e-3)


@pytest.mark.parametrize("dtype,compute", [
    (torch.float32, torch.float32), (torch.float16, torch.float32),
    (torch.int8, torch.int32), (torch.int8, torch.float32),
])
@pytest.mark.parametrize("nnz,width", [(1024, 32767), (2051, 65537)])
def test_ascend_spvv_prepared_single_tle_tile(dtype, compute, nnz, width, device, monkeypatch):
    if not vector_ops._SPVV_TLE_AVAILABLE:
        pytest.skip("requires Ascend TLE")
    generator = torch.Generator().manual_seed(42)
    indices = torch.randperm(width - 1, generator=generator)[:nnz].to(torch.int64)
    indices[-1] = width - 1
    if dtype == torch.int8:
        values = torch.randint(-128, 128, (nnz,), dtype=dtype, generator=generator)
        dense = torch.randint(-128, 127, (width,), dtype=dtype, generator=generator)
    else:
        values = torch.randn(nnz, generator=generator).to(dtype)
        dense = torch.randn(width, generator=generator).to(dtype)

    def forbid(*args, **kwargs):
        pytest.fail("expected a single TLE kernel without a partial reduction")

    monkeypatch.setattr(vector_ops, "_spvv_real_kernel", forbid)
    monkeypatch.setattr(vector_ops, "_spvv_reduce_real", forbid)
    monkeypatch.setattr(vector_ops, "_torch_spvv", forbid)
    dense_device = dense.to(device)
    prepared = fs.prepare_spvv(values.to(device), indices.to(device), dense_device, out_dtype=compute)
    first = fs.flagsparse_spvv(y=dense_device, prepared=prepared)
    dense_device.copy_(-dense)
    second = fs.flagsparse_spvv(y=dense_device, prepared=prepared)
    expected = (values.to(compute) * dense[indices].to(compute)).sum(dtype=compute)
    updated = (values.to(compute) * (-dense)[indices].to(compute)).sum(dtype=compute)
    rtol, atol = (0, 0) if dtype == torch.int8 else (3e-4, 3e-4)
    torch.testing.assert_close(first.cpu(), expected, rtol=rtol, atol=atol)
    torch.testing.assert_close(second.cpu(), updated, rtol=rtol, atol=atol)


def test_ascend_spvv_window_plan_refresh(device, monkeypatch):
    if not vector_ops._SPVV_TLE_AVAILABLE:
        pytest.skip("requires Ascend TLE")
    width = 131071
    indices = torch.arange(6, width, 16, dtype=torch.int32)
    indices[-1] = width - 1
    values = torch.arange(indices.numel(), dtype=torch.float32).remainder(5)
    dense = torch.arange(width, dtype=torch.float32).remainder(11)
    device_indices, device_values, device_dense = (item.to(device) for item in (indices, values, dense))
    prepared = fs.prepare_spvv(device_values, device_indices, device_dense)
    assert prepared.dense_windows is not None
    actual = fs.flagsparse_spvv(y=device_dense, prepared=prepared)
    torch.testing.assert_close(actual.cpu(), (values * dense[indices.long()]).sum())

    def forbid(*args, **kwargs):
        pytest.fail("the window plan is stale")

    monkeypatch.setattr(vector_ops, "_spvv_tle_window_kernel", forbid)
    device_indices.copy_(device_indices.roll(1))
    actual = fs.flagsparse_spvv(y=device_dense, prepared=prepared)
    torch.testing.assert_close(actual.cpu(), (values * dense[indices.roll(1).long()]).sum())


def test_ascend_spvv_prepared_reads_updated_inputs(device, monkeypatch):
    if not vector_ops._SPVV_TLE_AVAILABLE:
        pytest.skip("requires Ascend TLE")
    values, indices, dense = operands(torch.float32, device, nnz=32768)
    indices = indices.to(torch.int32)
    prepared = fs.prepare_spvv(values, indices, dense, validate=False)
    assert prepared.sorted_operands is not None

    def forbid(*args, **kwargs):
        pytest.fail("the sorted operands are stale")

    monkeypatch.setattr(vector_ops, "_spvv_tle_real_kernel", forbid)
    monkeypatch.setattr(vector_ops, "_spvv_tle_stream_kernel", forbid)
    values.mul_(0.5)
    indices.copy_(indices.roll(1))
    actual = fs.flagsparse_spvv(y=dense, prepared=prepared)
    expected = (values.cpu() * dense.cpu()[indices.cpu().long()]).sum()
    torch.testing.assert_close(actual.cpu(), expected, rtol=3e-3, atol=3e-3)
