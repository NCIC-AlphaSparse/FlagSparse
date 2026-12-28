import importlib

import pytest
import torch

import flagsparse as fs
from flagsparse.sparse_operations import _ascend_mixed, _ascend_spmm_rows, _ascend_spmx, mixed_spmx
from flagsparse.sparse_operations._common import _is_ascend_runtime
from flagsparse.sparse_operations.spmv_sell import csr_to_sell
from .accuracy_utils import accelerator_available


pytestmark = pytest.mark.skipif(
    not (_is_ascend_runtime() and accelerator_available()), reason="requires Ascend"
)


def _matrix_and_args(fmt, dtype):
    matrix = torch.tensor([[2, 0, 3], [0, 0, 0], [4, 5, 0], [0, 1, 0]], dtype=dtype)
    if matrix.is_complex():
        matrix[0, 2] += 2j
        matrix[2, 0] -= 1j
    if fmt == "csr":
        sparse = matrix.to_sparse_csr()
        args = sparse.values(), sparse.col_indices(), sparse.crow_indices()
    elif fmt == "csc":
        sparse = matrix.to_sparse_csc()
        args = sparse.values(), sparse.row_indices(), sparse.ccol_indices()
    elif fmt == "coo":
        sparse = matrix.to_sparse().coalesce()
        args = sparse.values(), *sparse.indices()
    else:
        sparse = matrix.to_sparse_csr()
        args = csr_to_sell(sparse.values().clone(), sparse.col_indices(), sparse.crow_indices(), 4, 2)
    return matrix, tuple(tensor.npu() for tensor in args)


def _forbid(*args, **kwargs):
    pytest.fail("wide input used a narrow kernel or a Torch fallback")


@pytest.mark.parametrize("fmt,dtype,op", [
    ("csr", torch.float32, "non"), ("coo", torch.float32, "non"),
    ("csc", torch.float32, "non"), ("csc", torch.complex64, "conj"),
    ("sell", torch.float32, "non"), ("sell", torch.complex64, "non"),
    ("sell", torch.float16, "non"), ("sell", torch.int8, "non"),
    ("csr", torch.float16, "non"), ("coo", torch.bfloat16, "non"),
    ("csc", torch.float16, "non"),
])
@pytest.mark.parametrize("prepared", [False, True])
def test_spmv_wide_dispatch(fmt, dtype, op, prepared, monkeypatch):
    matrix, args = _matrix_and_args(fmt, dtype)
    vector = torch.arange(1, matrix.shape[1 if op == "non" else 0] + 1).to(dtype)
    rhs = vector.npu()
    if dtype.is_complex:
        vector, rhs = vector.conj(), rhs.conj()
    monkeypatch.setattr(_ascend_spmx, "_MAX_OFFSET", 4)
    for kernel in ("run_spmv_coo_fp32", "run_spmv_csc_fp32", "_run_sell_slice"):
        monkeypatch.setattr(_ascend_spmx, kernel, _forbid)
    module = importlib.import_module(f"flagsparse.sparse_operations.spmv_{fmt}")
    fallback = {"coo": "_ascend_spmv_coo_index_add", "csc": "_ascend_spmv_csc_torch",
                "csr": "_index_add_values", "sell": "_torch_spmv_sell"}[fmt]
    monkeypatch.setattr(module, fallback, _forbid)
    kwargs = {"slice_size": 2} if fmt == "sell" else {"op": op}
    run = getattr(fs, f"flagsparse_spmv_{fmt}")
    if prepared:
        plan = getattr(fs, f"prepare_spmv_{fmt}")(*args, matrix.shape, **kwargs)
        result = run(prepared=plan, x=rhs)
        if fmt == "sell":
            assert plan.ascend_meta["execution_path"] == "triton"
    else:
        result = run(*args, rhs, matrix.shape, **kwargs)
    if dtype == torch.int8:
        matrix, vector = matrix.int(), vector.int()
        assert result.dtype == torch.int32
    expected = (matrix if op == "non" else matrix.mH) @ vector
    torch.testing.assert_close(result.cpu(), expected)


def test_csc_fp32_tile_column_bounds():
    values_cpu = torch.randn(700, dtype=torch.float32)
    rows_cpu = torch.arange(700, dtype=torch.int32).remainder(5)
    indptr_cpu = torch.tensor([0, 130, 130, 510, 700], dtype=torch.int32)
    dense_cpu = torch.tensor([1.0, -2.0, 0.5, 3.0])
    expected = torch.zeros(5, dtype=torch.float32)
    for column in range(indptr_cpu.numel() - 1):
        start, stop = indptr_cpu[column : column + 2].tolist()
        expected.index_add_(0, rows_cpu[start:stop].long(), values_cpu[start:stop] * dense_cpu[column])

    actual = _ascend_spmx.run_spmv_csc_fp32(
        values_cpu.npu(), rows_cpu.npu(), indptr_cpu.npu(), dense_cpu.npu(), 5
    )

    torch.testing.assert_close(actual.cpu(), expected)


def test_csc_fp32_many_tile_atomic_accumulation():
    nnz_per_column = 512
    n_columns = 100
    nnz = nnz_per_column * n_columns
    values_cpu = torch.randn(nnz, dtype=torch.float32)
    rows_cpu = torch.arange(nnz, dtype=torch.int32).remainder(7)
    indptr_cpu = torch.arange(0, nnz + 1, nnz_per_column, dtype=torch.int32)
    dense_cpu = torch.randn(n_columns, dtype=torch.float32)
    expected = torch.zeros(7, dtype=torch.float32)
    for column in range(n_columns):
        start = column * nnz_per_column
        stop = start + nnz_per_column
        expected.index_add_(
            0, rows_cpu[start:stop].long(), values_cpu[start:stop] * dense_cpu[column]
        )

    actual = _ascend_spmx.run_spmv_csc_fp32(
        values_cpu.npu(), rows_cpu.npu(), indptr_cpu.npu(), dense_cpu.npu(), 7
    )

    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-4, atol=1e-3)


def test_sell_complex_slice_reduction():
    generator = torch.Generator().manual_seed(41)
    real = torch.randn((65, 17), generator=generator)
    imag = torch.randn((65, 17), generator=generator)
    dense_cpu = torch.complex(real, imag)
    dense_cpu[dense_cpu.abs() < 1.0] = 0
    sparse = dense_cpu.to_sparse_csr()
    values, columns, offsets = csr_to_sell(
        sparse.values().npu(), sparse.col_indices().npu(), sparse.crow_indices().npu(), 65, 32
    )
    rhs_cpu = torch.complex(
        torch.randn(17, generator=generator), torch.randn(17, generator=generator)
    )
    rhs = rhs_cpu.npu()

    actual = _ascend_spmx.run_sell(values, columns, offsets, rhs, 65, 32)

    torch.testing.assert_close(actual.cpu(), dense_cpu @ rhs_cpu, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("fmt,dtype", [
    ("csr", torch.float32), ("coo", torch.float32), ("csc", torch.float32),
    ("csr", torch.float16), ("coo", torch.bfloat16), ("csc", torch.float16),
])
@pytest.mark.parametrize("prepared", [False, True])
def test_spmm_wide_dispatch(fmt, dtype, prepared, monkeypatch):
    matrix, args = _matrix_and_args(fmt, dtype)
    rhs = torch.arange(21, dtype=dtype).reshape(7, 3).t()
    monkeypatch.setattr(_ascend_spmx, "_MAX_OFFSET", 4)
    monkeypatch.setattr(_ascend_spmm_rows, "run_rows", _forbid)
    options = {"return_meta": True}
    if fmt == "coo" or (fmt == "csr" and prepared):
        options["dense_layout"] = "col"
    if prepared:
        plan = getattr(fs, f"prepare_spmm_{fmt}_route")(*args, matrix.shape)
        result, meta = getattr(fs, f"flagsparse_spmm_{fmt}_run")(plan, rhs.npu(), **options)
    else:
        result, meta = getattr(fs, f"flagsparse_spmm_{fmt}")(*args, rhs.npu(), matrix.shape, **options)
    assert meta["execution_path"] == "triton"
    assert meta["implementation"] == "ascend_spmx_scatter"
    torch.testing.assert_close(result.cpu(), matrix @ rhs)


@pytest.mark.parametrize("fmt", ["csr", "coo", "csc"])
@pytest.mark.parametrize("op", ["non", "trans"])
@pytest.mark.parametrize("prepared", [False, True])
def test_complex_spmm_uses_row_owned_path(fmt, op, prepared):
    matrix, args = _matrix_and_args(fmt, torch.complex64)
    effective = matrix if op == "non" else matrix.mT
    rhs_cpu = torch.randn((effective.shape[1], 5), dtype=torch.complex64)
    if prepared:
        plan = getattr(fs, f"prepare_spmm_{fmt}_route")(*args, matrix.shape, op=op)
        result, meta = getattr(fs, f"flagsparse_spmm_{fmt}_run")(
            plan, rhs_cpu.npu(), return_meta=True,
        )
    else:
        result, meta = getattr(fs, f"flagsparse_spmm_{fmt}")(
            *args, rhs_cpu.npu(), matrix.shape, op=op, return_meta=True,
        )

    assert meta["implementation"] == "ascend_spmm_rows"
    torch.testing.assert_close(result.cpu(), effective @ rhs_cpu, rtol=1e-5, atol=1e-5)


def test_coo_fp32_spmv_uses_row_owned_reduction(monkeypatch):
    matrix, args = _matrix_and_args("coo", torch.float32)
    values, rows, cols = args
    order = torch.tensor([3, 0, 4, 1, 2], device="npu")
    vector = torch.arange(1, matrix.shape[1] + 1, dtype=torch.float32)
    monkeypatch.setattr(_ascend_spmx, "run_spmv_coo_fp32", _forbid)
    monkeypatch.setattr(_ascend_spmx, "run", _forbid)

    result = fs.flagsparse_spmv_coo(
        values.index_select(0, order), rows.index_select(0, order),
        cols.index_select(0, order), vector.npu(), matrix.shape,
    )

    torch.testing.assert_close(result.cpu(), matrix @ vector)


def test_coo_trans_fp32_spmv_uses_row_owned_reduction(monkeypatch):
    matrix, (values, rows, cols) = _matrix_and_args("coo", torch.float32)
    rows, cols = rows.int(), cols.int()
    vector = torch.arange(1, matrix.shape[0] + 1, dtype=torch.float32)
    device_vector = vector.npu()
    monkeypatch.setattr(_ascend_mixed, "_run", _forbid)
    monkeypatch.setattr(_ascend_spmx, "run_spmv_coo_fp32", _forbid)
    for scale in (1, 2):
        if scale == 2:
            values.mul_(2)
        result = fs.flagsparse_spmv_coo(
            values, rows, cols, device_vector, matrix.shape, op="trans",
        )
        torch.testing.assert_close(result.cpu(), scale * (matrix.t() @ vector))


def test_csc_fp32_spmv_uses_row_owned_reduction(monkeypatch):
    matrix, args = _matrix_and_args("csc", torch.float32)
    vector = torch.arange(1, matrix.shape[1] + 1, dtype=torch.float32)
    monkeypatch.setattr(_ascend_spmx, "run_spmv_csc_fp32", _forbid)

    result, meta = fs.flagsparse_spmv_csc(
        *args, vector.npu(), matrix.shape, return_meta=True,
    )

    assert meta["implementation"] == "ascend_mixed_rows"
    torch.testing.assert_close(result.cpu(), matrix @ vector)


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("op", ["non", "trans"])
def test_csc_fp16_spmm_fp32_output(wide, op, monkeypatch):
    matrix, args = _matrix_and_args("csc", torch.float16)
    left = (matrix if op == "non" else matrix.t()).float()
    rhs = (torch.arange(left.shape[1] * 3) / 7).half().reshape(3, left.shape[1]).t()
    if wide:
        monkeypatch.setattr(_ascend_spmx, "_MAX_OFFSET", 4)
    module = importlib.import_module("flagsparse.sparse_operations.spmm_csc")
    monkeypatch.setattr(module, "_ascend_spmm_csc_torch", _forbid)
    out = torch.empty((3, left.shape[0]), dtype=torch.float32, device="npu").t()
    result, meta = fs.flagsparse_spmm_csc(*args, rhs.npu(), matrix.shape, op=op, out=out, return_meta=True)
    assert result is out
    assert meta["implementation"] == ("ascend_spmx_scatter" if wide else "ascend_spmm_rows")
    torch.testing.assert_close(result.cpu(), left @ rhs.float())


@pytest.mark.parametrize("fmt", ["csr", "coo", "csc"])
@pytest.mark.parametrize("row_limit_only", [False, True])
def test_int8_wide_spmm_exact(fmt, row_limit_only, monkeypatch):
    matrix, args = _matrix_and_args(fmt, torch.int8)
    rhs = torch.arange(21, dtype=torch.int8).reshape(7, 3).t()
    if row_limit_only:
        monkeypatch.setattr(_ascend_mixed, "_LIMIT", 4)
    else:
        monkeypatch.setattr(_ascend_spmx, "_MAX_OFFSET", 4)
    monkeypatch.setattr(_ascend_mixed, "_run", _forbid)
    monkeypatch.setattr(mixed_spmx, "_ascend_compile", _forbid)
    plan = getattr(mixed_spmx, f"prepare_spmm_{fmt}_mixed")(*args, matrix.shape)
    result = getattr(mixed_spmx, f"spmm_{fmt}_mixed_prepared")(plan, rhs.npu())
    assert plan.ascend_meta == {"execution_path": "triton", "implementation": "ascend_spmx_scatter"}
    torch.testing.assert_close(result.cpu(), matrix.int() @ rhs.int(), rtol=0, atol=0)
