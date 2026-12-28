"""Ascend mixed sparse-dense products with register casts and row-owned reductions."""

import torch
import triton
import triton.language as tl

from . import _ascend_spmm_rows, _ascend_spmx
from ._rocm_sparse_cache import TensorPlanCache


_TRANSPOSE_CACHE = TensorPlanCache(maxsize=4)
_SPMV_VALUES_CACHE = TensorPlanCache(maxsize=4)
_LIMIT = 2**31 - 256


def can_run(values, dense, n_rows, acc_dtype, *indices, allow_negative=False, allow_wide=False):
    if (
        values.device.type != "npu" or dense.device != values.device
        or values.dtype not in (torch.float16, torch.bfloat16, torch.int8, torch.float32)
        or dense.dtype not in (values.dtype, acc_dtype, torch.complex64)
        or acc_dtype not in (torch.float32, torch.int32)
        or (dense.is_complex() and (dense.ndim != 1 or values.dtype != torch.float32))
        or ((values.is_neg() or dense.is_neg()) and (not allow_negative or values.dtype == torch.int8))
        or (torch.is_grad_enabled() and (values.requires_grad or dense.requires_grad))
        or any(t.device != values.device or t.dtype not in (torch.int32, torch.int64) for t in indices)
    ):
        return False
    if allow_wide:
        return True
    components = 2 if dense.is_complex() else 1
    width = dense.shape[1] if dense.ndim == 2 else 1
    offset = sum(max(0, size - 1) * stride for size, stride in zip(dense.shape, dense.stride()))
    return (
        max(n_rows * max(1, width) * components, offset * components + components,
            dense.shape[0], values.numel() * width, values.numel() * values.stride(0)) < _LIMIT
        and _ascend_spmx.fits_narrow(values, dense, n_rows, *indices)
    )


def scatter_product(values, first, second, dense, n_rows, acc_dtype, result_dtype,
                    *, coordinate=False, transpose=False, major_size=None, dense_layout="row", out=None):
    if not can_run(values, dense, n_rows, acc_dtype, first, second, allow_negative=True, allow_wide=True):
        return None
    major, minor = (first, second) if coordinate else (second, first)
    return _ascend_spmx.run(
        values, major, minor, dense, n_rows, swap=transpose, major_size=major_size,
        acc_dtype=acc_dtype, result_dtype=result_dtype, dense_layout=dense_layout, out=out,
    )


@triton.jit
def _spmv_rows(values, columns, indptr, permutation, vector, output, rows, input_size,
               nnz, value_stride, vector_stride, GRID: tl.constexpr, ENTRIES: tl.constexpr,
               ACC: tl.constexpr, PERMUTE: tl.constexpr, COMPLEX: tl.constexpr,
               CONJ: tl.constexpr):
    lanes = tl.arange(0, ENTRIES)
    for row in range(tl.program_id(0), rows, GRID):
        start = tl.maximum(0, tl.load(indptr + row).to(tl.int32))
        end = tl.minimum(nnz, tl.load(indptr + row + 1).to(tl.int32))
        real = tl.full((ENTRIES,), 0, ACC)
        if COMPLEX:
            imag = tl.full((ENTRIES,), 0, ACC)
        for base in range(start, end, ENTRIES):
            entries = base + lanes
            active = entries < end
            col = tl.load(columns + entries, active, -1).to(tl.int32)
            valid = active & (col >= 0) & (col < input_size)
            source = tl.load(permutation + entries, valid, 0).to(tl.int32) if PERMUTE else entries
            coeff = tl.load(values + source * value_stride, valid, 0).to(ACC)
            address = vector + col * vector_stride
            real += coeff * tl.load(address, valid, 0).to(ACC)
            if COMPLEX:
                imag += coeff * tl.load(address + 1, valid, 0).to(ACC)
        if COMPLEX:
            tl.store(output + 2 * row, tl.sum(real, 0))
            tl.store(output + 2 * row + 1, (-1. if CONJ else 1.) * tl.sum(imag, 0))
        else:
            tl.store(output + row, tl.sum(real, 0))


@triton.jit
def _spmv_rows_batched(values, columns, indptr, vector, output, rows,
                       value_stride, vector_stride, GRID: tl.constexpr,
                       ROWS: tl.constexpr, ENTRIES: tl.constexpr, ACC: tl.constexpr,
                       COMPLEX: tl.constexpr = False, CONJ_VALUES: tl.constexpr = False,
                       CONJ_VECTOR: tl.constexpr = False):
    row_lanes = tl.arange(0, ROWS)
    entry_lanes = tl.arange(0, ENTRIES)
    for row_base in range(tl.program_id(0) * ROWS, rows, GRID * ROWS):
        row = row_base + row_lanes
        start = tl.load(indptr + row, row < rows, 0).to(tl.int32)
        stop = tl.load(indptr + row + 1, row < rows, 0).to(tl.int32)
        acc = tl.full((ROWS, ENTRIES), 0, ACC)
        if COMPLEX:
            imag = tl.full((ROWS, ENTRIES), 0, ACC)
        for base in range(0, tl.max(stop - start, 0), ENTRIES):
            entry = start[:, None] + base + entry_lanes[None, :]
            mask = (row[:, None] < rows) & (entry < stop[:, None])
            column = tl.load(columns + entry, mask, 0).to(tl.int32)
            value_addr = values + entry * value_stride
            dense_addr = vector + column * vector_stride
            value = tl.load(value_addr, mask, 0).to(ACC)
            dense_value = tl.load(dense_addr, mask, 0).to(ACC)
            if COMPLEX:
                value_imag = tl.load(value_addr + 1, mask, 0)
                dense_imag = tl.load(dense_addr + 1, mask, 0)
                if CONJ_VALUES:
                    value_imag = -value_imag
                if CONJ_VECTOR:
                    dense_imag = -dense_imag
                acc += value * dense_value - value_imag * dense_imag
                imag += value * dense_imag + value_imag * dense_value
            else:
                acc += value * dense_value
        if COMPLEX:
            tl.store(output + 2 * row, tl.sum(acc, 1), row < rows)
            tl.store(output + 2 * row + 1, tl.sum(imag, 1), row < rows)
        else:
            tl.store(output + row, tl.sum(acc, 1), row < rows)


def _run_spmv_rows_batched(values, columns, indptr, vector, rows, acc_dtype, result_dtype,
                           rows_per_program=32, conjugate=False):
    output = torch.empty(rows, dtype=result_dtype, device=values.device)
    if rows:
        columns, indptr = columns.contiguous(), indptr.contiguous()
        complex_values = values.is_complex()
        conj_values = conjugate != values.is_conj()
        conj_vector = vector.is_conj()
        target = output
        if complex_values:
            values = torch.view_as_real(values.conj() if values.is_conj() else values)
            vector = torch.view_as_real(vector.conj() if conj_vector else vector)
            target = torch.view_as_real(output)
        grid = min(65535, triton.cdiv(rows, rows_per_program))
        _spmv_rows_batched[(grid,)](
            values, columns, indptr, vector, target, rows,
            values.stride(0), vector.stride(0), GRID=grid, ROWS=rows_per_program, ENTRIES=8,
            ACC=tl.int32 if acc_dtype == torch.int32 else tl.float32,
            COMPLEX=complex_values, CONJ_VALUES=conj_values, CONJ_VECTOR=conj_vector,
        )
    return output


def complex_coordinate(values, rows, cols, dense, n_rows, *, conjugate=False):
    if (not _ascend_spmx.can_run(values, dense, n_rows)
            or not _ascend_spmx.fits_narrow(values, dense, n_rows, rows, cols)
            or any(t.is_inference() for t in (values, rows, cols))):
        return None
    columns, indptr, order = _ascend_spmm_rows.coo_topology(rows, cols, n_rows)
    if order is not None:
        sources = values, order
        sorted_values = _SPMV_VALUES_CACHE.get(sources)
        if sorted_values is None:
            base = values.conj() if values.is_conj() else values
            pair = torch.view_as_real(base).index_select(0, order.to(torch.int64))
            sorted_values = torch.view_as_complex(pair)
            _SPMV_VALUES_CACHE.put(sources, (), sorted_values)
        conjugate = conjugate != values.is_conj()
        values = sorted_values
    return _run_spmv_rows_batched(
        values, columns, indptr, dense, n_rows, torch.float32, torch.complex64,
        rows_per_program=16, conjugate=conjugate,
    )


def _run(values, columns, indptr, dense, n_rows, order, acc_dtype, result_dtype, dense_layout,
         fast_spmv=False):
    if dense.ndim == 2:
        return _ascend_spmm_rows.run_rows(
            values, columns, indptr, dense, n_rows, order=order, acc_dtype=acc_dtype,
            result_dtype=result_dtype, dense_layout=dense_layout,
        )
    if fast_spmv and order is not None and not torch.is_inference(values) and not torch.is_inference(order):
        sources = (values, order)
        sorted_values = _SPMV_VALUES_CACHE.get(sources)
        if sorted_values is None:
            sorted_values = values.index_select(0, order.to(torch.int64)).contiguous()
            _SPMV_VALUES_CACHE.put(sources, (), sorted_values)
        values, order = sorted_values, None
    if fast_spmv and order is None:
        return _run_spmv_rows_batched(
            values, columns, indptr, dense, n_rows, acc_dtype, result_dtype,
            rows_per_program=32 if values.dtype == torch.float32 else 16,
        )
    output = torch.empty(n_rows, dtype=result_dtype, device=values.device)
    if n_rows:
        complex_rhs, conjugate = dense.is_complex(), dense.is_conj()
        if complex_rhs:
            dense = torch.view_as_real(dense.conj() if conjugate else dense)
        target = torch.view_as_real(output) if complex_rhs else output
        grid = min(65535, n_rows)
        _spmv_rows[(grid,)](
            values, columns.contiguous(), indptr.contiguous(), columns if order is None else order,
            dense, target, n_rows, dense.shape[0], values.numel(), values.stride(0), dense.stride(0),
            GRID=grid, ENTRIES=32, ACC=tl.int32 if acc_dtype == torch.int32 else tl.float32,
            PERMUTE=order is not None, COMPLEX=complex_rhs, CONJ=conjugate,
        )
    return output


def compressed(values, indices, indptr, dense, shape, *, transpose, acc_dtype, result_dtype,
               cache=None, dense_layout="row", fast_spmv=False):
    n_rows, n_cols = shape
    order = None
    if transpose:
        indices, indptr, order = _ascend_spmm_rows.csc_topology(
            indices, indptr, n_cols, n_rows,
            cache=_TRANSPOSE_CACHE if cache is None else cache,
        )
        n_rows = n_cols
    return _run(values, indices, indptr, dense, n_rows, order, acc_dtype, result_dtype,
                dense_layout, fast_spmv=fast_spmv)


def coordinate(values, rows, cols, dense, n_rows, *, acc_dtype, result_dtype,
               cache=None, dense_layout="row", sorted_rows=False, fast_spmv=False):
    kwargs = {} if cache is None else {"cache": cache}
    columns, indptr, order = _ascend_spmm_rows.coo_topology(
        rows, cols, n_rows, sorted_rows=sorted_rows, **kwargs,
    )
    return _run(values, columns, indptr, dense, n_rows, order, acc_dtype, result_dtype,
                dense_layout, fast_spmv=fast_spmv and not dense.is_complex())
