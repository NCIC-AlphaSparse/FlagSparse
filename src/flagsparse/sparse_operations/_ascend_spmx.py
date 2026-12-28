"""Triton sparse-dense kernels for Ascend."""

import torch
import triton
import triton.language as tl

from ._ascend_index_copy import _without_negative_view


_VALUE_DTYPES = (torch.float32, torch.complex64)
_BLOCK = 128
_CHUNK = _BLOCK * 65535
_SCATTER_BLOCK = 32
_NARROW_SCATTER_BLOCK = 16
_MAX_OFFSET = 2**31 - _BLOCK


@triton.jit
def _zero(output, size, offset, BLOCK: tl.constexpr, ADDRESS: tl.constexpr = tl.int32):
    lane = offset + (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(ADDRESS)
    tl.store(output + lane, 0, lane < size)


@triton.jit
def _scatter(
    values, major, minor, dense, output, slice_offsets, size, offset,
    dense_cols, source_rows, output_rows, value_stride, dense_row_stride, dense_col_stride,
    out_row_stride, out_col_stride, BLOCK: tl.constexpr, ADDRESS: tl.constexpr,
    SWAP: tl.constexpr, COMPLEX: tl.constexpr, COMPLEX_VALUES: tl.constexpr,
    ACC: tl.constexpr, SELL_SLICE: tl.constexpr,
    CONJ_VALUES: tl.constexpr, CONJ_DENSE: tl.constexpr, NEGATE: tl.constexpr,
):
    lane = offset + (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(ADDRESS)
    entry, rhs = lane // dense_cols, lane % dense_cols
    active = lane < size
    major_id = tl.load(major + entry, active, 0).to(ADDRESS)
    if SELL_SLICE:
        slice_start = tl.load(slice_offsets + major_id, active, 0).to(ADDRESS)
        major_id = major_id * SELL_SLICE + (entry - slice_start) % SELL_SLICE
    minor_id = tl.load(minor + entry, active, 0).to(ADDRESS)
    if SWAP:
        target, source = minor_id, major_id
    else:
        target, source = major_id, minor_id
    active &= (target >= 0) & (target < output_rows) & (source >= 0) & (source < source_rows)
    if SELL_SLICE:
        target = tl.where(active, target, 0)
        source = tl.where(active, source, 0)
        entry = tl.where(active, entry, 0)
    value_ptr = values + entry * value_stride
    dense_ptr = dense + source * dense_row_stride + rhs * dense_col_stride
    out_ptr = output + target * out_row_stride + rhs * out_col_stride
    value_re = tl.load(value_ptr, active, 0).to(ACC)
    dense_re = tl.load(dense_ptr, active, 0).to(ACC)
    if NEGATE:
        value_re = -value_re
    if COMPLEX:
        dense_im = tl.load(dense_ptr + 1, active, 0)
        if CONJ_DENSE:
            dense_im = -dense_im
        if COMPLEX_VALUES:
            value_im = tl.load(value_ptr + 1, active, 0)
            if CONJ_VALUES != NEGATE:
                value_im = -value_im
            tl.atomic_add(out_ptr, value_re * dense_re - value_im * dense_im, active, sem="relaxed")
            tl.atomic_add(out_ptr + 1, value_re * dense_im + value_im * dense_re, active, sem="relaxed")
        else:
            tl.atomic_add(out_ptr, value_re * dense_re, active, sem="relaxed")
            tl.atomic_add(out_ptr + 1, value_re * dense_im, active, sem="relaxed")
    else:
        tl.atomic_add(out_ptr, value_re * dense_re, active, sem="relaxed")


@triton.jit
def _cast_output(source, target, size, offset, BLOCK: tl.constexpr, ADDRESS: tl.constexpr):
    lane = offset + (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(ADDRESS)
    value = tl.load(source + lane, lane < size, 0)
    tl.store(target + lane, value, lane < size)


@triton.jit
def _spmv_coo_fp32(
    values, rows, cols, dense, output, nnz, n_rows, n_cols, offset,
    VALUE_STRIDE: tl.constexpr, ROW_STRIDE: tl.constexpr, COL_STRIDE: tl.constexpr,
    DENSE_STRIDE: tl.constexpr, BLOCK: tl.constexpr, NEGATE: tl.constexpr,
):
    entry = offset + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = entry < nnz
    row = tl.load(rows + (entry if ROW_STRIDE == 1 else entry.to(tl.int64) * ROW_STRIDE), active, -1)
    col = tl.load(cols + (entry if COL_STRIDE == 1 else entry.to(tl.int64) * COL_STRIDE), active, -1)
    active &= (row >= 0) & (row < n_rows) & (col >= 0) & (col < n_cols)
    value = tl.load(values + entry * VALUE_STRIDE, active, 0)
    rhs = tl.load(dense + col.to(tl.int32) * DENSE_STRIDE, active, 0)
    if NEGATE:
        value = -value
    tl.atomic_add(output + row.to(tl.int32), value * rhs, active, sem="relaxed")


def _spmv_fp32_zero(data, n_rows):
    output = torch.empty(n_rows, dtype=torch.float32, device=data.device)
    block = 2048
    chunk = block * 65535
    for offset in range(0, n_rows, chunk):
        _zero[(triton.cdiv(min(n_rows - offset, chunk), block),)](
            output, n_rows, offset, BLOCK=block,
        )
    return output


def run_spmv_coo_fp32(data, rows, cols, dense, n_rows):
    output = _spmv_fp32_zero(data, n_rows)
    if n_rows and dense.numel():
        negate = data.is_neg() != dense.is_neg()
        data, dense = _without_negative_view(data), _without_negative_view(dense)
        block = 2048
        chunk = block * 65535
        nnz = data.numel()
        for offset in range(0, nnz, chunk):
            _spmv_coo_fp32[(triton.cdiv(min(nnz - offset, chunk), block),)](
                data, rows, cols, dense, output, nnz, n_rows, dense.numel(), offset,
                data.stride(0), rows.stride(0), cols.stride(0), dense.stride(0),
                BLOCK=block, NEGATE=negate,
            )
    return output


@triton.jit
def _spmv_csc_tile_bounds(
    indptr, bounds, nnz, n_cols, n_bounds,
    PTR_STRIDE: tl.constexpr, BLOCK: tl.constexpr, TILE: tl.constexpr, STEPS: tl.constexpr,
):
    """Find the column containing the first entry of each nonzero tile."""
    tile = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    entry = tl.minimum(tile.to(tl.int64) * TILE, nnz - 1).to(tl.int32)
    low = tl.full((BLOCK,), 0, tl.int32)
    high = tl.full((BLOCK,), n_cols, tl.int32)
    for _ in range(STEPS):
        mid = low + ((high - low) >> 1)
        pos = tl.load(indptr + (mid + 1) * PTR_STRIDE).to(tl.int32)
        before = entry < pos
        high = tl.where(before, mid, high)
        low = tl.where(before, low, mid + 1)
    tl.store(bounds + tile, low, tile < n_bounds)


@triton.jit
def _spmv_csc_tile_search(indptr, entry, first, last, PTR_STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    low = tl.full((BLOCK,), first, tl.int32)
    high = tl.full((BLOCK,), last, tl.int32)
    remaining = last - first
    while remaining > 0:
        mid = low + ((high - low) >> 1)
        pos = tl.load(indptr + (mid + 1) * PTR_STRIDE).to(tl.int32)
        before = entry < pos
        low = tl.where(before, low, mid + 1)
        high = tl.where(before, mid, high)
        remaining >>= 1
    return low


@triton.jit
def _spmv_csc_fp32(
    values, rows, indptr, dense, bounds, output, nnz, n_rows, tile_offset,
    VALUE_STRIDE: tl.constexpr, ROW_STRIDE: tl.constexpr, PTR_STRIDE: tl.constexpr,
    DENSE_STRIDE: tl.constexpr, BLOCK: tl.constexpr, SCOPE: tl.constexpr, LOG_SCOPE: tl.constexpr,
    NEGATE: tl.constexpr,
):
    """Apply a CSC tile, restricting its column search to the adjacent hints."""
    tile = tile_offset + tl.program_id(0)
    base = tile * BLOCK
    lane = tl.arange(0, BLOCK)
    entry = base + lane
    first = tl.load(bounds + tile)
    last = tl.load(bounds + tile + 1)
    if SCOPE and last - first < SCOPE:
        local = tl.arange(0, SCOPE)
        valid_col = local <= last - first
        ends = tl.load(indptr + (first + local + 1) * PTR_STRIDE, valid_col, base).to(tl.int32)
        ends = tl.where(valid_col, tl.minimum(tl.maximum(ends - base, 0), BLOCK), BLOCK)
        ends_fp32 = ends.to(tl.float32)
        relative = tl.full((BLOCK,), 0, tl.int32)
        for shift in tl.static_range(LOG_SCOPE - 1, -1, -1):
            stride = 1 << shift
            pos = tl.gather(ends_fp32, relative + stride - 1, 0)
            relative += tl.where(lane.to(tl.float32) >= pos, stride, 0)
        col = first + relative
    else:
        col = _spmv_csc_tile_search(indptr, entry, first, last, PTR_STRIDE, BLOCK)
    active = entry < nnz
    row = tl.load(rows + entry * ROW_STRIDE, active, -1)
    active &= (row >= 0) & (row < n_rows)
    value = tl.load(values + entry * VALUE_STRIDE, active, 0)
    rhs = tl.load(dense + col * DENSE_STRIDE, active, 0)
    if NEGATE:
        value = -value
    tl.atomic_add(output + row.to(tl.int32), value * rhs, active, sem="relaxed")


def can_run_spmv_csc_fp32(data, rows, indptr, dense, n_rows):
    return (data.dtype == torch.float32 and can_run(data, dense, n_rows, allow_negative=True)
            and fits_narrow(data, dense, n_rows, rows, indptr))


def run_spmv_csc_fp32(data, rows, indptr, dense, n_rows):
    """Read the original CSC arrays using only one column hint per NNZ tile."""
    output = _spmv_fp32_zero(data, n_rows)
    nnz, n_cols = data.numel(), dense.numel()
    if not nnz or not n_rows or not n_cols:
        return output
    negate = data.is_neg() != dense.is_neg()
    data, dense = _without_negative_view(data), _without_negative_view(dense)
    block, scope = 256, 0
    n_tiles = triton.cdiv(nnz, block)
    bounds = torch.empty(n_tiles + 1, dtype=torch.int32, device=data.device)
    _spmv_csc_tile_bounds[(triton.cdiv(n_tiles + 1, 128),)](
        indptr, bounds, nnz, n_cols, n_tiles + 1, indptr.stride(0),
        BLOCK=128, TILE=block, STEPS=n_cols.bit_length(),
    )
    for offset in range(0, n_tiles, 65535):
        _spmv_csc_fp32[(min(n_tiles - offset, 65535),)](
            data, rows, indptr, dense, bounds, output, nnz, n_rows, offset,
            data.stride(0), rows.stride(0), indptr.stride(0), dense.stride(0),
            BLOCK=block, SCOPE=scope, LOG_SCOPE=max(0, scope.bit_length() - 1), NEGATE=negate,
        )
    return output


@triton.jit
def _sell(values, columns, indptr, dense, output, row_offset, slice_size, n_cols,
          value_stride, dense_stride, BLOCK: tl.constexpr, ADDRESS: tl.constexpr, COMPLEX: tl.constexpr,
          CONJ_VALUES: tl.constexpr, CONJ_DENSE: tl.constexpr, NEGATE: tl.constexpr,
          ACC: tl.constexpr):
    row = row_offset + tl.program_id(0).to(ADDRESS)
    slice_id = row // slice_size
    start = tl.load(indptr + slice_id).to(ADDRESS)
    stop = tl.load(indptr + slice_id + 1).to(ADDRESS)
    lane = tl.arange(0, BLOCK).to(ADDRESS)
    sum_re = tl.full((BLOCK,), 0, ACC)
    sum_im = tl.full((BLOCK,), 0, tl.float32)
    for cursor in range(start + row % slice_size, stop, BLOCK * slice_size):
        entry = cursor + lane * slice_size
        column = tl.load(columns + entry, entry < stop, -1).to(ADDRESS)
        valid = column >= 0
        if ADDRESS == tl.int64:
            valid &= column < n_cols
        value_re = tl.load(values + entry * value_stride, valid, 0).to(ACC)
        dense_re = tl.load(dense + column * dense_stride, valid, 0).to(ACC)
        if NEGATE:
            value_re = -value_re
        if COMPLEX:
            value_im = tl.load(values + entry * value_stride + 1, valid, 0)
            dense_im = tl.load(dense + column * dense_stride + 1, valid, 0)
            if CONJ_VALUES != NEGATE:
                value_im = -value_im
            if CONJ_DENSE:
                dense_im = -dense_im
            sum_re += value_re * dense_re - value_im * dense_im
            sum_im += value_re * dense_im + value_im * dense_re
        else:
            sum_re += value_re * dense_re
    if COMPLEX:
        tl.store(output + row * 2, tl.sum(sum_re, 0))
        tl.store(output + row * 2 + 1, tl.sum(sum_im, 0))
    else:
        tl.store(output + row, tl.sum(sum_re, 0))


@triton.jit
def _sell_slice(
    values, columns, indptr, dense, output, n_rows, n_slices, n_cols,
    value_stride, dense_stride, SLICE: tl.constexpr, ROWS: tl.constexpr,
    ENTRIES: tl.constexpr, GRID: tl.constexpr, NEGATE: tl.constexpr, ACC: tl.constexpr,
):
    local = tl.arange(0, ROWS)
    entries = tl.arange(0, ENTRIES)
    for slice_id in range(tl.program_id(0), n_slices, GRID):
        start = tl.load(indptr + slice_id).to(tl.int32)
        stop = tl.load(indptr + slice_id + 1).to(tl.int32)
        row = slice_id * SLICE + local
        acc = tl.full((ENTRIES, ROWS), 0, ACC)
        for base in range(start, stop, ENTRIES * SLICE):
            index = base + entries[:, None] * SLICE + local[None, :]
            mask = (local[None, :] < SLICE) & (index < stop)
            col = tl.load(columns + index, mask, -1).to(tl.int32)
            valid = (col >= 0) & (col < n_cols)
            lhs = tl.load(values + index * value_stride, valid, 0).to(ACC)
            rhs = tl.load(dense + col * dense_stride, valid, 0).to(ACC)
            if NEGATE:
                lhs = -lhs
            acc += lhs * rhs
        tl.store(output + row, tl.sum(acc, 0), (row < n_rows) & (local < SLICE))


def _run_sell_slice(values, columns, offsets, dense, n_rows, slice_size, result_dtype, acc, negate):
    output = torch.empty(n_rows, dtype=result_dtype, device=values.device)
    if n_rows:
        slices = triton.cdiv(n_rows, slice_size)
        grid = min(slices, 2048)
        _sell_slice[(grid,)](
            values, columns.contiguous(), offsets.contiguous(), dense, output,
            n_rows, slices, dense.numel(), values.stride(0), dense.stride(0), SLICE=slice_size,
            ROWS=triton.next_power_of_2(slice_size), ENTRIES=4, GRID=grid, NEGATE=negate, ACC=acc,
        )
    return output


@triton.jit
def _sell_slice_complex(
    values, columns, indptr, dense, output, n_rows, n_slices, n_cols,
    value_stride, dense_stride, SLICE: tl.constexpr, ROWS: tl.constexpr,
    ENTRIES: tl.constexpr, GRID: tl.constexpr, CONJ_VALUES: tl.constexpr,
    CONJ_DENSE: tl.constexpr, NEGATE: tl.constexpr,
):
    local = tl.arange(0, ROWS)
    entries = tl.arange(0, ENTRIES)
    for slice_id in range(tl.program_id(0), n_slices, GRID):
        start = tl.load(indptr + slice_id).to(tl.int32)
        stop = tl.load(indptr + slice_id + 1).to(tl.int32)
        row = slice_id * SLICE + local
        sum_re = tl.full((ENTRIES, ROWS), 0, tl.float32)
        sum_im = tl.full((ENTRIES, ROWS), 0, tl.float32)
        for base in range(start, stop, ENTRIES * SLICE):
            index = base + entries[:, None] * SLICE + local[None, :]
            mask = (local[None, :] < SLICE) & (index < stop)
            col = tl.load(columns + index, mask, -1).to(tl.int32)
            valid = mask & (col >= 0) & (col < n_cols)
            value_re = tl.load(values + index * value_stride, valid, 0)
            value_im = tl.load(values + index * value_stride + 1, valid, 0)
            dense_re = tl.load(dense + col * dense_stride, valid, 0)
            dense_im = tl.load(dense + col * dense_stride + 1, valid, 0)
            if NEGATE:
                value_re = -value_re
            if CONJ_VALUES != NEGATE:
                value_im = -value_im
            if CONJ_DENSE:
                dense_im = -dense_im
            sum_re += value_re * dense_re - value_im * dense_im
            sum_im += value_re * dense_im + value_im * dense_re
        tl.store(output + 2 * row, tl.sum(sum_re, 0), (row < n_rows) & (local < SLICE))
        tl.store(output + 2 * row + 1, tl.sum(sum_im, 0), (row < n_rows) & (local < SLICE))


def _run_sell_slice_complex(values, columns, offsets, dense, n_rows, slice_size, result_dtype, negate):
    output = torch.empty(n_rows, dtype=result_dtype, device=values.device)
    if n_rows:
        conjugate_values, conjugate_dense = values.is_conj(), dense.is_conj()
        values = torch.view_as_real(values.conj() if conjugate_values else values)
        dense = torch.view_as_real(dense.conj() if conjugate_dense else dense)
        slices = triton.cdiv(n_rows, slice_size)
        grid = min(slices, 2048)
        _sell_slice_complex[(grid,)](
            values, columns.contiguous(), offsets.contiguous(), dense, torch.view_as_real(output),
            n_rows, slices, dense.shape[0], values.stride(0), dense.stride(0),
            SLICE=slice_size, ROWS=triton.next_power_of_2(slice_size), ENTRIES=4,
            GRID=grid, CONJ_VALUES=conjugate_values, CONJ_DENSE=conjugate_dense, NEGATE=negate,
        )
    return output


def can_run_sell(values, columns, offsets, dense, n_rows, result_dtype):
    if result_dtype == values.dtype and can_run(values, dense, n_rows, allow_negative=True):
        return True
    return (
        values.device.type == "npu" and dense.device == values.device
        and values.dtype == dense.dtype and values.dtype in (torch.float16, torch.bfloat16, torch.int8)
        and not (values.dtype == torch.int8 and (values.is_neg() or dense.is_neg()))
        and not (torch.is_grad_enabled() and (values.requires_grad or dense.requires_grad))
        and all(t.device == values.device and t.dtype in (torch.int32, torch.int64)
                for t in (columns, offsets))
    )


def run_sell(values, columns, offsets, dense, n_rows, slice_size, *, result_dtype=None):
    result_dtype = values.dtype if result_dtype is None else result_dtype
    narrow = fits_narrow(values, dense, n_rows, columns, offsets) and (
        values.numel() + 32 * slice_size < _MAX_OFFSET
    )
    if not narrow:
        return run(
            values, offsets, columns, dense, n_rows,
            major_size=triton.cdiv(n_rows, slice_size), sell_slice_size=slice_size,
            acc_dtype=torch.int32 if result_dtype == torch.int32 else None, result_dtype=result_dtype,
        )
    acc = tl.int32 if result_dtype == torch.int32 else tl.float32
    negate = values.is_neg() != dense.is_neg()
    values, dense = _without_negative_view(values), _without_negative_view(dense)
    if not values.is_complex() and slice_size <= 64:
        return _run_sell_slice(values, columns, offsets, dense, n_rows, slice_size, result_dtype, acc, negate)
    if values.is_complex() and slice_size <= 64:
        return _run_sell_slice_complex(values, columns, offsets, dense, n_rows, slice_size, result_dtype, negate)
    output = torch.empty(n_rows, dtype=result_dtype, device=values.device)
    complex_values = values.is_complex()
    components = 2 if complex_values else 1
    conjugate_values, conjugate_dense = values.is_conj(), dense.is_conj()
    value_stride, dense_stride = values.stride(0) * components, dense.stride(0) * components
    target = output
    if complex_values:
        values = torch.view_as_real(values.conj() if conjugate_values else values)
        dense = torch.view_as_real(dense.conj() if conjugate_dense else dense)
        target = torch.view_as_real(output)
    columns, offsets = columns.contiguous(), offsets.contiguous()
    for start in range(0, n_rows, 65535):
        _sell[(min(n_rows - start, 65535),)](
            values, columns, offsets, dense, target, start, slice_size, dense.shape[0], value_stride,
            dense_stride, BLOCK=32, ADDRESS=tl.int32,
            COMPLEX=complex_values, CONJ_VALUES=conjugate_values,
            CONJ_DENSE=conjugate_dense, NEGATE=negate, ACC=acc,
        )
    return output


def _offset_fits(tensor, components):
    last = sum(max(0, size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride()))
    return (last + 1) * components < _MAX_OFFSET


def can_run(data, dense, n_rows, *, allow_negative=False):
    if data.dtype not in _VALUE_DTYPES or dense.dtype != data.dtype:
        return False
    if data.device.type != "npu" or dense.device != data.device:
        return False
    if torch.is_grad_enabled() and (data.requires_grad or dense.requires_grad):
        return False
    if not allow_negative and (data.is_neg() or dense.is_neg()):
        return False
    return True


def fits_narrow(data, dense, n_rows, *indices):
    dense_cols = dense.shape[1] if dense.ndim == 2 else 1
    components = 2 if dense.is_complex() else 1
    return (
        max(data.numel() * dense_cols, n_rows * dense_cols * components,
            n_rows, dense.shape[0]) < _MAX_OFFSET
        and _offset_fits(dense, components) and _offset_fits(data, components)
        and all(_offset_fits(index, 1) for index in indices)
    )


def run(
    data, major, minor, dense, n_rows, *, major_size=None, swap=False,
    major_ids=None, conjugate=False, dense_layout="row", out=None,
    acc_dtype=None, result_dtype=None, sell_slice_size=0,
):
    """Multiply COO or compressed sparse input without materializing products."""
    vector = dense.ndim == 1
    dense_cols = 1 if vector else dense.shape[1]
    matrix_shape = (n_rows, dense_cols)
    allocation_shape = matrix_shape[::-1] if dense_layout == "col" else matrix_shape
    result_dtype = data.dtype if result_dtype is None else result_dtype
    complex_result = result_dtype == torch.complex64
    if complex_result:
        acc_dtype = torch.complex64
    elif acc_dtype is None:
        acc_dtype = torch.float32
    output = torch.empty(allocation_shape, dtype=acc_dtype, device=data.device)
    if dense_layout == "col":
        output = output.t()
    address = tl.int32 if fits_narrow(data, dense, n_rows, major, minor) else tl.int64
    complex_values = data.is_complex()
    components = 2 if complex_result else 1
    negate = data.is_neg() != dense.is_neg()
    data, dense = _without_negative_view(data), _without_negative_view(dense)
    conjugate_values = conjugate != data.is_conj()
    conjugate_dense = dense.is_conj()
    value_stride = data.stride(0) * (2 if complex_values else 1)
    dense_strides = (dense.stride(0) * components, 0 if vector else dense.stride(1) * components)
    out_strides = tuple(stride * components for stride in output.stride())
    if complex_values:
        data = torch.view_as_real(data.conj() if data.is_conj() else data)
    if complex_result:
        dense = torch.view_as_real(dense.conj() if dense.is_conj() else dense)
        target = torch.view_as_real(output)
    else:
        target = output
    size = target.numel()
    for offset in range(0, size, _CHUNK):
        _zero[(triton.cdiv(min(size - offset, _CHUNK), _BLOCK),)](
            target, size, offset, BLOCK=_BLOCK, ADDRESS=address,
        )
    size = data.shape[0] * dense_cols
    if size and n_rows and dense.shape[0]:
        slice_offsets = major if sell_slice_size else minor
        if major_ids is not None:
            major = major_ids
        elif major_size is not None:
            from .sddmm_csr import _ascend_sddmm_row_ids

            major = _ascend_sddmm_row_ids(major, data.shape[0], major_size)
        major, minor = major.contiguous(), minor.contiguous()
        if sell_slice_size:
            slice_offsets = slice_offsets.contiguous()
        block = (
            _NARROW_SCATTER_BLOCK if dense_cols == 1 or complex_result else _SCATTER_BLOCK
        )
        if vector and major_ids is not None:
            block = 128
        chunk = block * 65535
        for offset in range(0, size, chunk):
            _scatter[(triton.cdiv(min(size - offset, chunk), block),)](
                data, major, minor, dense, target, slice_offsets, size, offset,
                dense_cols, dense.shape[0], n_rows, value_stride,
                *dense_strides, *out_strides, BLOCK=block, ADDRESS=address,
                SWAP=swap, COMPLEX=complex_result, COMPLEX_VALUES=complex_values,
                ACC=tl.int32 if acc_dtype == torch.int32 else tl.float32, CONJ_VALUES=conjugate_values,
                CONJ_DENSE=conjugate_dense, NEGATE=negate, SELL_SLICE=sell_slice_size,
            )
    if result_dtype != acc_dtype:
        cast = torch.empty(allocation_shape, dtype=result_dtype, device=data.device)
        size = cast.numel()
        for offset in range(0, size, _CHUNK):
            _cast_output[(triton.cdiv(min(size - offset, _CHUNK), _BLOCK),)](
                output, cast, size, offset, BLOCK=_BLOCK, ADDRESS=address,
            )
        output = cast.t() if dense_layout == "col" else cast
    result = output[:, 0] if vector else output
    if out is not None:
        out.copy_(result)
        return out
    return result
