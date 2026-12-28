"""Output-row-owned Triton SpMM on Ascend."""

import torch
import triton
import triton.language as tl

try:
    import triton.experimental.tle as tle
except ImportError:
    tle = None

from ._common import _csr_row_ids_torch
from ._rocm_sparse_cache import TensorPlanCache


_COO_TOPOLOGY_CACHE = TensorPlanCache(maxsize=4)


def prepared_topology_cache():
    return TensorPlanCache(maxsize=1)


@triton.jit
def _row_pointer_kernel(rows, output, nnz, n_boundaries, start, stride,
                        STEPS: tl.constexpr, BLOCK: tl.constexpr):
    boundary = start + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    low = tl.full((BLOCK,), 0, tl.int32)
    if STEPS == 1:
        low = (tl.load(rows) < boundary).to(tl.int32)
    elif STEPS > 1:
        high = tl.full((BLOCK,), nnz, tl.int32)
        for _ in range(STEPS):
            middle = low + (high - low) // 2
            value = tl.load(rows + middle * stride, (low < high) & (boundary < n_boundaries), 0)
            before = (low < high) & (value < boundary)
            low = tl.where(before, middle + 1, low)
            high = tl.where(before, high, middle)
    tl.store(output + boundary, low, boundary < n_boundaries)


def row_pointer(sorted_rows, n_rows):
    """Locate output-row boundaries without touching the sparse values."""
    n_boundaries, nnz = n_rows + 1, sorted_rows.numel()
    ptr = torch.empty(n_boundaries, dtype=torch.int32, device=sorted_rows.device)
    block = 128
    chunk = block * 65535
    stride = sorted_rows.stride(0)
    for start in range(0, n_boundaries, chunk):
        programs = triton.cdiv(min(chunk, n_boundaries - start), block)
        _row_pointer_kernel[(programs,)](
            sorted_rows, ptr, nnz, n_boundaries, start, stride, STEPS=nnz.bit_length(),
            BLOCK=block,
        )
    return ptr


def _coordinate_topology(row, col, n_rows):
    """Keep a value permutation; use AI Core sort when row IDs fit exactly in FP32."""
    row = row.to(torch.int32)
    col = col.to(torch.int32)
    if row.numel() == 0:
        return col, row_pointer(row, n_rows), None
    sort_keys = row.to(torch.float32) if n_rows <= 2**24 else row
    order = torch.argsort(sort_keys, stable=True)
    ptr = row_pointer(row.index_select(0, order), n_rows)
    return col.index_select(0, order), ptr, order.to(torch.int32)


def coo_topology(row, col, n_rows, *, sources=None, sorted_rows=False, cache=_COO_TOPOLOGY_CACHE):
    sources = (row, col) if sources is None else sources
    if cache is None:
        cache = _COO_TOPOLOGY_CACHE
    options = (n_rows,)
    plan = cache.get(sources, options)
    if plan is None:
        if sorted_rows:
            plan = col, row_pointer(row, n_rows), None
        else:
            plan = _coordinate_topology(row, col, n_rows)
        cache.put(sources, options, plan)
    return plan


def csc_topology(indices, indptr, n_rows, n_cols, *, cache, col_ids=None):
    if cache is None:
        cache = _COO_TOPOLOGY_CACHE
    sources, options = (indices, indptr), (n_rows, n_cols)
    plan = cache.get(sources, options)
    if plan is None:
        if col_ids is None:
            col_ids = (_csr_row_ids_torch(indptr, n_cols, cache=False)
                       if indices.numel() else indices)
        plan = _coordinate_topology(indices, col_ids, n_rows)
        cache.put(sources, options, plan)
    return plan


@triton.jit
def _rows_contiguous_rhs(
    values, columns, indptr, order, dense, output, row_count, rhs_count, input_rows,
    value_stride, dense_row_stride, dense_col_stride, out_row_stride, out_col_stride, rhs_offset,
    GRID: tl.constexpr, RHS: tl.constexpr, BATCH: tl.constexpr,
    PERMUTE: tl.constexpr, PIPELINE: tl.constexpr, ACC: tl.constexpr,
    COMPLEX_VALUES: tl.constexpr, COMPLEX_DENSE: tl.constexpr,
):
    rhs = rhs_offset + tl.program_id(1) * RHS + tl.arange(0, RHS)
    if PIPELINE:
        vector_ub = tle.dsa.alloc([RHS], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    for row_base in range(tl.program_id(0) * BATCH, row_count, GRID * BATCH):
        for local in range(BATCH):
            row = row_base + local
            if row < row_count:
                start = tl.load(indptr + row).to(tl.int32)
                stop = tl.load(indptr + row + 1).to(tl.int32)
                acc = tl.full((RHS,), 0, ACC)
                if COMPLEX_VALUES or COMPLEX_DENSE:
                    acc_imag = tl.full((RHS,), 0, ACC)
                if PIPELINE:
                    for index in tle.dsa.pipeline(start, stop, num_stages=2):
                        col = tl.load(columns + index).to(tl.int32)
                        valid_col = (col >= 0) & (col < input_rows)
                        value_index = tl.load(order + index).to(tl.int32) if PERMUTE else index
                        coeff = tl.load(values + value_index * value_stride, valid_col, 0)
                        block = dense + tl.where(valid_col, col, 0) * dense_row_stride + rhs
                        tle.dsa.copy(block, vector_ub, [RHS])
                        vector = tl.where(valid_col, tle.dsa.to_tensor(vector_ub), 0.)
                        acc += vector * coeff
                else:
                    for index in range(start, stop):
                        col = tl.load(columns + index).to(tl.int32)
                        valid = (col >= 0) & (col < input_rows)
                        value_index = tl.load(order + index).to(tl.int32) if PERMUTE else index
                        coeff = tl.load(values + value_index * value_stride, valid, 0).to(ACC)
                        if COMPLEX_VALUES:
                            coeff_imag = tl.load(values + value_index * value_stride + 1, valid, 0).to(ACC)
                        vector = tl.load(
                            dense + col * dense_row_stride + rhs * dense_col_stride,
                            valid & (rhs < rhs_count), 0,
                        ).to(ACC)
                        if COMPLEX_DENSE:
                            vector_imag = tl.load(
                                dense + col * dense_row_stride + rhs * dense_col_stride + 1,
                                valid & (rhs < rhs_count), 0,
                            ).to(ACC)
                        else:
                            vector_imag = tl.full((RHS,), 0, ACC)
                        if COMPLEX_VALUES:
                            acc += coeff * vector - coeff_imag * vector_imag
                            acc_imag += coeff * vector_imag + coeff_imag * vector
                        elif COMPLEX_DENSE:
                            acc += coeff * vector
                            acc_imag += coeff * vector_imag
                        else:
                            acc += vector * coeff
                tl.store(
                    output + row * out_row_stride + rhs * out_col_stride,
                    acc, rhs < rhs_count,
                )
                if COMPLEX_VALUES or COMPLEX_DENSE:
                    tl.store(
                        output + row * out_row_stride + rhs * out_col_stride + 1,
                        acc_imag, rhs < rhs_count,
                    )


def supports(values, dense):
    return (
        values.device.type == "npu"
        and dense.device == values.device
        and values.dtype == dense.dtype
        and values.dtype in (torch.float32, torch.complex64)
        and dense.ndim == 2
        and 0 < dense.shape[1] <= 4096
    )


def run_rows(values, columns, indptr, dense, n_rows, *, order=None, dense_layout="row", out=None,
             result_dtype=None, acc_dtype=torch.float32):
    n_rhs = dense.shape[1]
    shape = (n_rows, n_rhs)
    result_dtype = values.dtype if result_dtype is None else result_dtype
    if dense_layout == "col":
        output = torch.empty(shape[::-1], dtype=result_dtype, device=values.device).t()
    else:
        output = torch.empty(shape, dtype=result_dtype, device=values.device)
    if n_rows and n_rhs:
        complex_values = values.is_complex()
        complex_dense = dense.is_complex()
        if values.is_conj():
            values = values.resolve_conj()
        if dense.is_conj():
            dense = dense.resolve_conj()
        if values.is_neg():
            values = -values
        if dense.is_neg():
            dense = -dense
        output_target = output
        if complex_values:
            values = torch.view_as_real(values)
        if complex_dense:
            dense = torch.view_as_real(dense)
        if output.is_complex():
            output_target = torch.view_as_real(output)
        rhs_tile = min(32, triton.next_power_of_2(n_rhs))
        rhs_grid = triton.cdiv(n_rhs, rhs_tile)
        pipeline = (
            not complex_values and not complex_dense
            and tle is not None and values.dtype == dense.dtype == acc_dtype == torch.float32
            and dense.shape[0] > 0 and dense.stride(1) == 1 and dense.stride(0) % 8 == 0
            and rhs_tile >= 8 and n_rhs % rhs_tile == 0 and dense.data_ptr() % 32 == 0
        )
        batch = 16
        columns, indptr = columns.contiguous(), indptr.contiguous()
        dense_strides = dense.stride()[:2]
        output_strides = output_target.stride()[:2]
        for tile_start in range(0, rhs_grid, 65535):
            tile_count = min(rhs_grid - tile_start, 65535)
            grid = min(4096, 65535 // tile_count, triton.cdiv(n_rows, batch))
            _rows_contiguous_rhs[(grid, tile_count)](
                values, columns, indptr, order if order is not None else columns,
                dense, output_target, n_rows, n_rhs, dense.shape[0], values.stride(0),
                *dense_strides, *output_strides, tile_start * rhs_tile,
                GRID=grid, RHS=rhs_tile, BATCH=batch, PERMUTE=order is not None,
                PIPELINE=pipeline, ACC=tl.int32 if acc_dtype == torch.int32 else tl.float32,
                COMPLEX_VALUES=complex_values, COMPLEX_DENSE=complex_dense,
            )
    if out is not None:
        out.copy_(output)
        return out
    return output
