# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Dense matrix times sparse vector (cusparse<t>gemvi).

``y = alpha * op(A) @ x + beta * y`` with ``A`` dense and ``x = (values, indices)``
a sparse vector over ``op(A)``'s columns. ``op`` is ``"non"`` or ``"trans"``;
cuSPARSE's gemvi has no conjugate transpose, so neither does this.

``A`` is read through its strides: cuSPARSE wants it column-major (``lda >= m``),
which is the layout the kernels coalesce best on, but any 2D view works.

- ``non``: each program owns a block of output rows and gathers, per stored
  ``x`` entry, the matching column of ``A`` (contiguous for column-major ``A``).
- ``trans``: each program owns a block of output columns and gathers the rows of
  ``A`` that ``x`` selects.

Neither direction writes the same output element twice, so there are no atomics.
Complex values go through ``view_as_real``. Ascend uses Triton for f32 and c64.

On CUDA the kernels go through the cached direct launcher (_musa_spmv_launch):
Triton's JIT dispatch costs more host time than a short gemvi runs.
"""

from ._common import *

import time
from types import SimpleNamespace

import triton
import triton.language as tl

try:
    from triton.experimental import tle
except ImportError:
    tle = None

from ._musa_spmv_launch import fast_path_allowed, launch as _launch_direct
from .mixed_spmx import _CUDA_DIRECT_LAUNCH

GEMVI_VALUE_DTYPES = (torch.float32, torch.float64, torch.complex64, torch.complex128)
_BLOCK_OUT = 64
_BLOCK_K = 32
_CUDA_GEMVI_HOT = None
_GEMVI_TLE = getattr(getattr(getattr(tle, "dsa", None), "ascend", None), "UB", None) is not None


def _cuda_gemvi_signature(sources):
    return tuple((t.data_ptr(), t.dtype, t.device, t.shape, t.stride(),
                  t.is_conj(), t.is_neg()) for t in sources)


def _try_cuda_gemvi(A, values, indices, y, op, alpha, beta):
    hot = _CUDA_GEMVI_HOT
    sources = (A, values, indices, y)
    if (hot is None or not all(a is b for a, b in zip(sources, hot.sources))
            or not isinstance(alpha, (int, float, complex))
            or not isinstance(beta, (int, float, complex))):
        return False
    if ((op, complex(alpha), complex(beta)) != hot.options
            or _cuda_gemvi_signature(sources) != hot.signature
            or not fast_path_allowed(hot.bound.kernel)
            or (hot.reduce is not None and not fast_path_allowed(hot.reduce[0].kernel))
            or torch._C._cuda_getDevice() != A.device.index
            or (hot.reduce is not None
                and (torch.cuda.is_current_stream_capturing()
                     or _ACCEL.current_stream(A.device).cuda_stream != hot.stream))):
        return False
    hot.bound(hot.tensors, hot.scalars, hot.constants, hot.addresses, checked=True)
    if hot.reduce is not None:
        bound, tensors, scalars, constants, addresses = hot.reduce
        bound(tensors, scalars, constants, addresses, checked=True)
    return True


def _normalize_gemvi_op(op):
    token = "non" if op is None else str(op).strip().lower()
    token = {"n": "non", "non_trans": "non", "0": "non", "t": "trans", "1": "trans"}.get(
        token, token
    )
    if token in ("conj", "c", "conj_trans", "2"):
        raise ValueError("gemvi has no conjugate transpose (cusparse<t>gemvi has none)")
    if token not in ("non", "trans"):
        raise ValueError("op must be 'non' or 'trans'")
    return token


@triton.jit
def _gemvi_real_kernel(
    y_ptr, a_ptr, x_ptr, idx_ptr, n_out, nnz,
    stride_out, stride_k, alpha, beta, k_chunk, part_stride,
    HAS_BETA: tl.constexpr, ACC: tl.constexpr,
    BLOCK_OUT: tl.constexpr, BLOCK_K: tl.constexpr, OUT_INNER: tl.constexpr,
    X_STRIDE: tl.constexpr = 1, OUT_STRIDE: tl.constexpr = 1,
    INDEX_STRIDE: tl.constexpr = 1, NEG_INDEX: tl.constexpr = False,
):
    # stride_out walks op(A)'s rows (the outputs), stride_k its columns, so the
    # same kernel serves both directions: trans just swaps the two strides.
    # Axis 1 splits x's entries into k_chunk-long runs; with more than one run
    # each writes a partial sum at y_ptr + split * part_stride (alpha = 1, no
    # beta) and _gemvi_reduce_kernel finishes.
    split = tl.program_id(1)
    k_begin = split * k_chunk
    k_end = tl.minimum(nnz, k_begin + k_chunk)
    out = tl.program_id(0) * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    out_mask = out < n_out
    acc = tl.zeros((BLOCK_OUT,), dtype=ACC)
    for k0 in range(k_begin, k_end, BLOCK_K):
        ks = k0 + tl.arange(0, BLOCK_K)
        k_mask = ks < k_end
        idx = tl.load(idx_ptr + ks * INDEX_STRIDE, mask=k_mask, other=0)
        if NEG_INDEX:
            idx = -idx
        xv = tl.load(x_ptr + ks * X_STRIDE, mask=k_mask, other=0).to(ACC)
        if OUT_INNER:
            # Outputs are adjacent in memory (column-major A, op='non'): put them on
            # the tile's last axis, which is the one Triton spreads lanes across.
            a = tl.load(
                a_ptr + idx[:, None].to(tl.int64) * stride_k + out[None, :] * stride_out,
                mask=k_mask[:, None] & out_mask[None, :],
                other=0,
            ).to(ACC)
            acc += tl.sum(a * xv[:, None], axis=0)
        else:
            a = tl.load(
                a_ptr + out[:, None] * stride_out + idx[None, :].to(tl.int64) * stride_k,
                mask=out_mask[:, None] & k_mask[None, :],
                other=0,
            ).to(ACC)
            acc += tl.sum(a * xv[None, :], axis=1)
    y_ptr += split * part_stride + out * OUT_STRIDE
    result = acc * alpha
    if HAS_BETA:
        result += tl.load(y_ptr, mask=out_mask, other=0).to(ACC) * beta
    tl.store(y_ptr, result.to(y_ptr.dtype.element_ty), mask=out_mask)


@triton.jit
def _gemvi_complex_kernel(
    y_ri_ptr, a_ri_ptr, x_ri_ptr, idx_ptr, n_out, nnz,
    stride_out, stride_k, alpha_re, alpha_im, beta_re, beta_im, k_chunk, part_stride,
    HAS_BETA: tl.constexpr, ACC: tl.constexpr,
    BLOCK_OUT: tl.constexpr, BLOCK_K: tl.constexpr,
    CONJ_A: tl.constexpr = False, CONJ_X: tl.constexpr = False,
    X_STRIDE: tl.constexpr = 1, OUT_STRIDE: tl.constexpr = 1,
    INDEX_STRIDE: tl.constexpr = 1, NEG_INDEX: tl.constexpr = False,
):
    # Strides are in real elements of the (..., 2) view; the imaginary part is +1.
    split = tl.program_id(1)
    k_begin = split * k_chunk
    k_end = tl.minimum(nnz, k_begin + k_chunk)
    out = tl.program_id(0) * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    out_mask = out < n_out
    acc_re = tl.zeros((BLOCK_OUT,), dtype=ACC)
    acc_im = tl.zeros((BLOCK_OUT,), dtype=ACC)
    for k0 in range(k_begin, k_end, BLOCK_K):
        ks = k0 + tl.arange(0, BLOCK_K)
        k_mask = ks < k_end
        idx = tl.load(idx_ptr + ks * INDEX_STRIDE, mask=k_mask, other=0)
        if NEG_INDEX:
            idx = -idx
        x_re = tl.load(x_ri_ptr + 2 * ks * X_STRIDE, mask=k_mask, other=0.0).to(ACC)
        x_im = tl.load(x_ri_ptr + 2 * ks * X_STRIDE + 1, mask=k_mask, other=0.0).to(ACC)
        if CONJ_X:
            x_im = -x_im
        # Outputs on the tile's first axis even for column-major A: measured faster
        # than the real kernel's OUT_INNER layout or a (re, im) trailing axis
        # (RTX 5090, 16384x8192 / 65536x4096 / 4096x65536: 1.0x vs 0.6-0.8x cuSPARSE).
        base = a_ri_ptr + out[:, None] * stride_out + idx[None, :].to(tl.int64) * stride_k
        mask = out_mask[:, None] & k_mask[None, :]
        a_re = tl.load(base, mask=mask, other=0.0).to(ACC)
        a_im = tl.load(base + 1, mask=mask, other=0.0).to(ACC)
        if CONJ_A:
            a_im = -a_im
        acc_re += tl.sum(a_re * x_re[None, :] - a_im * x_im[None, :], axis=1)
        acc_im += tl.sum(a_re * x_im[None, :] + a_im * x_re[None, :], axis=1)
    y_ri_ptr += split * part_stride + 2 * out * OUT_STRIDE
    res_re = acc_re * alpha_re - acc_im * alpha_im
    res_im = acc_re * alpha_im + acc_im * alpha_re
    if HAS_BETA:
        y_re = tl.load(y_ri_ptr, mask=out_mask, other=0.0).to(ACC)
        y_im = tl.load(y_ri_ptr + 1, mask=out_mask, other=0.0).to(ACC)
        res_re += y_re * beta_re - y_im * beta_im
        res_im += y_re * beta_im + y_im * beta_re
    tl.store(y_ri_ptr, res_re, mask=out_mask)
    tl.store(y_ri_ptr + 1, res_im, mask=out_mask)


@triton.jit
def _ascend_gemvi_tile(
    output, matrix, values, indices, n_out, nnz, stride_out, stride_k,
    alpha_re, alpha_im, beta_re, beta_im, HAS_BETA: tl.constexpr,
    COMPLEX: tl.constexpr, CONJ_A: tl.constexpr, CONJ_X: tl.constexpr,
    VALUE_STRIDE: tl.constexpr, OUT_STRIDE: tl.constexpr, INDEX64: tl.constexpr,
    OUT_INNER: tl.constexpr, BLOCK_OUT: tl.constexpr, BLOCK_K: tl.constexpr,
):
    split = tl.program_id(1)
    out = tl.program_id(0) * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    entries = split * BLOCK_K + tl.arange(0, BLOCK_K)
    valid_out = out < n_out
    valid_k = entries < nnz
    index = tl.load(indices + entries, valid_k, 0)
    if INDEX64:
        index = index.to(tl.int64)
        out_offset = out.to(tl.int64) * stride_out
    else:
        index = index.to(tl.int32)
        out_offset = out * stride_out
    if OUT_INNER:
        offsets = index[:, None] * stride_k + out_offset[None, :]
        mask = valid_k[:, None] & valid_out[None, :]
        axis: tl.constexpr = 0
    else:
        offsets = out_offset[:, None] + index[None, :] * stride_k
        mask = valid_out[:, None] & valid_k[None, :]
        axis: tl.constexpr = 1
    if COMPLEX:
        components = tl.arange(0, 2)
        pair = tl.load(matrix + 2 * offsets[:, :, None] + components[None, None, :],
                       mask[:, :, None], 0)
        matrix_re, matrix_im = tl.split(pair)
        values_re = tl.load(values + 2 * entries * VALUE_STRIDE, valid_k, 0)
        values_im = tl.load(values + 2 * entries * VALUE_STRIDE + 1, valid_k, 0)
        if CONJ_A:
            matrix_im = -matrix_im
        if CONJ_X:
            values_im = -values_im
        if OUT_INNER:
            values_re = values_re[:, None]
            values_im = values_im[:, None]
        else:
            values_re = values_re[None, :]
            values_im = values_im[None, :]
        acc_re = tl.sum(matrix_re * values_re - matrix_im * values_im, axis)
        acc_im = tl.sum(matrix_re * values_im + matrix_im * values_re, axis)
        target = output + 2 * (split * n_out + out * OUT_STRIDE)
        result_re = alpha_re * acc_re - alpha_im * acc_im
        result_im = alpha_re * acc_im + alpha_im * acc_re
        if HAS_BETA:
            out_re = tl.load(target, valid_out, 0)
            out_im = tl.load(target + 1, valid_out, 0)
            result_re += out_re * beta_re - out_im * beta_im
            result_im += out_im * beta_re + out_re * beta_im
        tl.store(target, result_re, valid_out)
        tl.store(target + 1, result_im, valid_out)
    else:
        elements = tl.load(matrix + offsets, mask, 0)
        coeff = tl.load(values + entries * VALUE_STRIDE, valid_k, 0)
        if OUT_INNER:
            acc = tl.sum(elements * coeff[:, None], axis)
        else:
            acc = tl.sum(elements * coeff[None, :], axis)
        target = output + split * n_out + out * OUT_STRIDE
        result = alpha_re * acc
        if HAS_BETA:
            result += beta_re * tl.load(target, valid_out, 0)
        tl.store(target, result, valid_out)


@triton.jit
def _ascend_gemvi_complex_columns(
    matrix, values, indices, partial, n_out, nnz, stride_k,
    VALUE_STRIDE: tl.constexpr, CONJ_A: tl.constexpr, CONJ_X: tl.constexpr,
    BLOCK_OUT: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Stream contiguous interleaved columns through UB; gather only once per tile."""
    split = tl.program_id(1)
    start = tl.program_id(0) * (2 * BLOCK_OUT)
    lane = tl.arange(0, 2 * BLOCK_OUT)
    offset = start + lane
    buf = tle.dsa.alloc([2 * BLOCK_OUT], tl.float32, tle.dsa.ascend.UB)
    same = tl.zeros((2 * BLOCK_OUT,), tl.float32)
    cross = tl.zeros((2 * BLOCK_OUT,), tl.float32)
    for entry in range(split * BLOCK_K, tl.minimum((split + 1) * BLOCK_K, nnz)):
        column = tl.load(indices + entry).to(tl.int32)
        real = tl.load(values + entry * (2 * VALUE_STRIDE))
        imag = tl.load(values + entry * (2 * VALUE_STRIDE) + 1)
        if CONJ_X:
            imag = -imag
        tle.dsa.copy(matrix + column * (2 * stride_k) + offset, buf,
                     [tl.minimum(2 * n_out - start, 2 * BLOCK_OUT)])
        tile = tle.dsa.to_tensor(buf)
        same += tile * real
        cross += tile * imag
    odd = (lane & 1) != 0
    if CONJ_A:
        same = tl.where(odd, -same, same)
        cross = tl.where(odd, -cross, cross)
    swapped = tl.gather(cross, lane ^ 1, 0)
    tl.store(partial + split * (2 * n_out) + offset, same + tl.where(odd, swapped, -swapped),
             offset < 2 * n_out)


@triton.jit
def _ascend_gemvi_complex_bucket(
    values, indices, packed_values, packed_indices, nnz,
    WINDOW: tl.constexpr, CAPACITY: tl.constexpr, VALUE_STRIDE: tl.constexpr,
):
    """Pack each window once, keeping all stored entries, including duplicates."""
    split = tl.program_id(0)
    entry = tl.arange(0, CAPACITY)
    column = tl.load(indices + entry, entry < nnz, 0).to(tl.int32)
    local = column - split * WINDOW
    active = (entry < nnz) & (local >= 0) & (local < WINDOW)
    prefix = tl.cumsum(active.to(tl.int32), 0)
    total = tl.sum(active.to(tl.int32), 0)
    rank = tl.where(active, prefix - 1, total + entry - prefix)
    source = entry * (2 * VALUE_STRIDE)
    real = tl.load(values + source, active, 0.)
    imag = tl.load(values + source + 1, active, 0.)
    dest = split * CAPACITY + rank
    tl.store(packed_indices + dest, tl.where(active, local, -1))
    tl.store(packed_values + 2 * dest, real)
    tl.store(packed_values + 2 * dest + 1, imag)


@triton.jit
def _ascend_gemvi_real_bucket(
    values, indices, packed_values, packed_indices, nnz,
    WINDOW: tl.constexpr, CAPACITY: tl.constexpr,
):
    """Compact each window without combining repeated sparse indices."""
    split = tl.program_id(0)
    entry = tl.arange(0, CAPACITY)
    index = tl.load(indices + entry, entry < nnz, 0).to(tl.int32)
    local = index - split * WINDOW
    active = (entry < nnz) & (local >= 0) & (local < WINDOW)
    prefix = tl.cumsum(active.to(tl.int32), 0)
    total = tl.sum(active.to(tl.int32), 0)
    rank = tl.where(active, prefix - 1, total + entry - prefix)
    value = tl.load(values + entry, active, 0.0)
    dest = split * CAPACITY + rank
    tl.store(packed_indices + dest, tl.where(active, local, -1))
    tl.store(packed_values + dest, value)


@triton.jit
def _ascend_gemvi_real_rows(
    matrix, values, indices, output, n_out: tl.constexpr, n_in: tl.constexpr,
    stride_out: tl.constexpr, window: tl.constexpr, capacity: tl.constexpr,
    splits: tl.constexpr, row_base: tl.constexpr, alpha: tl.constexpr,
    beta: tl.constexpr, has_beta: tl.constexpr, out_stride: tl.constexpr,
):
    row = row_base + tl.program_id(0)
    split = tl.program_id(1)
    source = split * capacity + tl.arange(0, capacity)
    local = tl.load(indices + source)
    active = local >= 0
    local = tl.maximum(local, 0)
    weight = tl.load(values + source, active, 0.0)
    offset = split * window + tl.arange(0, window)
    tile = tl.load(matrix + row * stride_out + offset, offset < n_in, 0.0)
    selected = tl.gather(tile, local, 0)
    result = tl.sum(tl.where(active, selected * weight, 0.0), 0)
    if splits == 1:
        target = output + row * out_stride
        result *= alpha
        if has_beta:
            result += beta * tl.load(target)
        tl.store(target, result)
    else:
        tl.store(output + split * n_out + row, result)


@triton.jit
def _ascend_gemvi_complex_rows(
    matrix, values, indices, partial, N_OUT: tl.constexpr, N_IN: tl.constexpr,
    STRIDE_OUT: tl.constexpr, ROW_BASE: tl.constexpr, WINDOW: tl.constexpr, CAPACITY: tl.constexpr,
    CONJ_A: tl.constexpr, CONJ_X: tl.constexpr,
):
    """Read a contiguous row window, then gather the stored columns on chip."""
    row = ROW_BASE + tl.program_id(0)
    split = tl.program_id(1)
    start = split * WINDOW
    entry = tl.arange(0, CAPACITY)
    source = split * CAPACITY + entry
    local = tl.load(indices + source)
    active = local >= 0
    local = tl.maximum(local, 0)
    x_re = tl.load(values + source * 2, active, 0.)
    x_im = tl.load(values + source * 2 + 1, active, 0.)
    offset = start * 2 + tl.arange(0, 2 * WINDOW)
    tile = tl.load(matrix + 2 * row * STRIDE_OUT + offset, offset < 2 * N_IN, 0.)
    a_re = tl.gather(tile, 2 * local, 0)
    a_im = tl.gather(tile, 2 * local + 1, 0)
    if CONJ_A:
        a_im = -a_im
    if CONJ_X:
        x_im = -x_im
    real_sum = tl.sum(tl.where(active, a_re * x_re - a_im * x_im, 0.), 0)
    imag_sum = tl.sum(tl.where(active, a_im * x_re + a_re * x_im, 0.), 0)
    dest = 2 * (split * N_OUT + row)
    tl.store(partial + dest, real_sum)
    tl.store(partial + dest + 1, imag_sum)


@triton.jit
def _ascend_gemvi_init(coefficients, present, n_in, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(coefficients + offsets, 0.0, offsets < n_in)
    tl.store(present + offsets, 0, offsets < n_in)


@triton.jit
def _ascend_gemvi_expand(values, indices, coefficients, present, nnz, BLOCK: tl.constexpr):
    entries = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = entries < nnz
    index = tl.load(indices + entries, valid, 0)
    value = tl.load(values + entries, valid, 0)
    tl.atomic_add(coefficients + index, value, valid, sem="relaxed")
    tl.atomic_max(present + index, 1, valid, sem="relaxed")


@triton.jit
def _ascend_gemvi_dense_tile(output, matrix, coefficients, present, n_out, n_in, stride_out,
                             alpha, beta, HAS_BETA: tl.constexpr,
                             SPLIT: tl.constexpr, BLOCK_OUT: tl.constexpr, BLOCK_K: tl.constexpr):
    split = tl.program_id(1)
    out = tl.program_id(0) * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    inner = split * BLOCK_K + tl.arange(0, BLOCK_K)
    valid = out < n_out
    vector = tl.load(coefficients + inner, inner < n_in, 0)
    active = tl.load(present + inner, inner < n_in, 0) != 0
    elements = tl.load(matrix + out[:, None] * stride_out + inner[None, :],
                       valid[:, None] & (inner[None, :] < n_in), 0)
    acc = tl.sum(tl.where(active[None, :], elements * vector[None, :], 0), 1)
    target = output + split * n_out + out
    if not SPLIT:
        acc *= alpha
        if HAS_BETA:
            acc += beta * tl.load(target, valid, 0)
    tl.store(target, acc, valid)


@triton.jit
def _gemvi_reduce_kernel(
    y_ptr, part_ptr, n_out, n_split, alpha_re, alpha_im, beta_re, beta_im,
    HAS_BETA: tl.constexpr, COMPLEX: tl.constexpr, ACC: tl.constexpr, BLOCK: tl.constexpr,
    OUT_STRIDE: tl.constexpr = 1,
):
    """y = alpha * sum(partials) + beta * y; complex arrays are (re, im) views."""
    out = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = out < n_out
    width = 2 if COMPLEX else 1
    acc_re = tl.zeros((BLOCK,), dtype=ACC)
    acc_im = tl.zeros((BLOCK,), dtype=ACC)
    for s in range(n_split):
        base = part_ptr + s * width * n_out + width * out
        acc_re += tl.load(base, mask=mask, other=0.0).to(ACC)
        if COMPLEX:
            acc_im += tl.load(base + 1, mask=mask, other=0.0).to(ACC)
    res_re = acc_re * alpha_re - acc_im * alpha_im
    res_im = acc_re * alpha_im + acc_im * alpha_re
    y_ptr += width * out * OUT_STRIDE
    if HAS_BETA:
        y_re = tl.load(y_ptr, mask=mask, other=0.0).to(ACC)
        res_re += y_re * beta_re
        res_im += y_re * beta_im
        if COMPLEX:
            y_im = tl.load(y_ptr + 1, mask=mask, other=0.0).to(ACC)
            res_re -= y_im * beta_im
            res_im += y_im * beta_re
    tl.store(y_ptr, res_re.to(y_ptr.dtype.element_ty), mask=mask)
    if COMPLEX:
        tl.store(y_ptr + 1, res_im.to(y_ptr.dtype.element_ty), mask=mask)


def _cdiv(a, b):
    # triton.cdiv is a ConstexprFunction since Triton 3.6: ~1 us per host call,
    # and this path makes five of them per gemvi.
    return -(-a // b)


_SM_COUNT = {}


def _sm_count(device):
    key = (device.type, device.index)
    if key not in _SM_COUNT:
        try:
            props = _ACCEL.get_device_properties(device)
            _SM_COUNT[key] = int(getattr(props, "multi_processor_count", 0)) or 64
        except Exception:
            _SM_COUNT[key] = 64
    return _SM_COUNT[key]


# Below this many bytes of A to read the call is host-bound (a few microseconds of
# GPU work): a second launch for the reduction would cost more than it saves.
_SPLIT_MIN_BYTES = 16 << 20


def _split_count(n_out, nnz, element_size, device):
    """How many runs to cut x's entries into so the grid fills the device.

    One program per BLOCK_OUT outputs leaves most SMs idle once n_out is a few
    thousand. Measured on an RTX 5090 (170 SMs), float32, column-major A:
    4096 x 65536 with 4096 entries took 97 us unsplit, 22 us in 5 runs and 14 us
    in 10-20; 16384 x 8192 with 2048 entries 91 us unsplit, 75 us in 5 runs. So
    aim for ~8 programs per SM, keep each run several BLOCK_K steps long, and
    do not split a call too small to be anything but host-bound.
    """
    if n_out * nnz * element_size <= _SPLIT_MIN_BYTES:
        return 1
    out_blocks = _cdiv(n_out, _BLOCK_OUT)
    target = 8 * _sm_count(device)
    if out_blocks >= target:
        return 1
    return max(1, min(target // out_blocks, nnz // (4 * _BLOCK_K)))


def _launch(kernel, grid, tensors, scalars, constants):
    if _CUDA_DIRECT_LAUNCH:
        return _launch_direct(kernel, grid, tensors, scalars, constants, num_warps=4, cuda=True)
    else:
        kernel[grid](*tensors, *scalars, *constants, num_warps=4)


def _try_ascend_gemvi_complex(matrix, values, indices, target, n_out, n_in, stride_out, stride_k,
                             alpha, beta, conj_out):
    nnz = values.numel()
    if (not (256 <= n_out and 16 <= nnz <= 4096)
            or 2 * ((n_out - 1) * stride_out + (n_in - 1) * stride_k + 1) >= 2**31
            or any(tensor.is_neg() for tensor in (matrix, values, target, indices))):
        return False
    columns = (_GEMVI_TLE and stride_out == 1 and stride_k >= n_out
               and stride_k % 4 == 0 and matrix.storage_offset() % 4 == 0)
    rows = stride_k == 1 and stride_out >= n_in and n_in <= 65536 and n_in <= nnz * 32 and nnz <= 2048
    if not (rows or columns):
        return False
    if columns:
        block_out, block_k = 1024, 64
        splits = _cdiv(nnz, block_k)
        out_tiles = _cdiv(n_out, block_out)
        if out_tiles * splits > 65535 or n_out * splits > 8 * 1024 * 1024:
            return False
    else:
        window = min(8192, triton.next_power_of_2(n_in))
        splits = _cdiv(n_in, window)
        if n_out * splits > 262144:
            return False
    dtype, device = torch.float32, matrix.device
    matrix_view = torch.view_as_real(matrix.conj() if matrix.is_conj() else matrix)
    values_view = torch.view_as_real(values.conj() if values.is_conj() else values)
    value_stride = values.stride(0)
    conj_a, conj_x = matrix.is_conj() != conj_out, values.is_conj() != conj_out
    partial = torch.empty((splits, n_out, 2), dtype=dtype, device=device)
    if columns:
        _ascend_gemvi_complex_columns[(out_tiles, splits)](
            matrix_view, values_view, indices, partial, n_out, nnz, stride_k,
            value_stride, conj_a, conj_x, block_out, block_k, multibuffer=False,
        )
    else:
        capacity = triton.next_power_of_2(nnz)
        packed_indices = torch.empty((splits, capacity), dtype=torch.int32, device=device)
        packed_values = torch.empty((splits, capacity, 2), dtype=dtype, device=device)
        _ascend_gemvi_complex_bucket[(splits,)](
            values_view, indices, packed_values, packed_indices, nnz,
            window, capacity, value_stride, multibuffer=False,
        )
        rows_per_launch = 65535 // splits
        for row_base in range(0, n_out, rows_per_launch):
            grid = (min(rows_per_launch, n_out - row_base), splits)
            _ascend_gemvi_complex_rows[grid](
                matrix_view, packed_values, packed_indices, partial, n_out, n_in,
                stride_out, row_base, window, capacity, conj_a, conj_x, multibuffer=False,
            )
    _gemvi_reduce_kernel[(_cdiv(n_out, 256),)](
        torch.view_as_real(target), partial, n_out, splits, alpha.real, alpha.imag, beta.real,
        beta.imag, beta != 0, True, tl.float32, 256, target.stride(0), num_warps=4,
    )
    return True


def _try_ascend_gemvi_real_rows(matrix, values, indices, target, n_out, n_in,
                                stride_out, stride_k, alpha, beta):
    nnz = values.numel()
    out_stride = target.stride(0)
    if (matrix.dtype != torch.float32 or indices.dtype != torch.int32
            or values.stride(0) != 1 or indices.stride(0) != 1
            or stride_k != 1 or stride_out < n_in
            or n_out < 256 or not 128 <= nnz <= 4096
            or n_in > 65536 or n_in > nnz * 64
            or (n_out - 1) * stride_out + (n_in - 1) >= 2**31
            or (n_out - 1) * out_stride >= 2**31):
        return False
    window = min(8192, triton.next_power_of_2(n_in))
    splits = _cdiv(n_in, window)
    if n_out * splits > 8 * 1024 * 1024:
        return False
    capacity = triton.next_power_of_2(nnz)
    packed_values = torch.empty((splits, capacity), dtype=torch.float32, device=matrix.device)
    packed_indices = torch.empty((splits, capacity), dtype=torch.int32, device=matrix.device)
    _ascend_gemvi_real_bucket[(splits,)](
        values, indices, packed_values, packed_indices, nnz, window, capacity,
        multibuffer=False,
    )
    partial = (torch.empty((splits, n_out), dtype=torch.float32, device=matrix.device)
               if splits > 1 else target)
    alpha_re, beta_re = complex(alpha).real, complex(beta).real
    has_beta = beta != 0
    rows_per_launch = 65535 // splits
    for row_base in range(0, n_out, rows_per_launch):
        grid = (min(rows_per_launch, n_out - row_base), splits)
        _ascend_gemvi_real_rows[grid](
            matrix, packed_values, packed_indices, partial, n_out, n_in, stride_out,
            window, capacity, splits, row_base, alpha_re, beta_re, has_beta,
            out_stride, multibuffer=False,
        )
    if splits > 1:
        _gemvi_reduce_kernel[(_cdiv(n_out, 256),)](
            target, partial, n_out, splits, alpha_re, 0.0, beta_re, 0.0,
            has_beta, False, tl.float32, 256, out_stride, num_warps=4,
        )
    return True


def _run_ascend_gemvi_tile(matrix, values, indices, target, n_out, stride_out, stride_k,
                          alpha, beta, conj_out):
    nnz = values.numel()
    complex_values = matrix.is_complex()
    if not complex_values and stride_k == 1 and nnz <= 4096:
        outer_tile = 4 if nnz <= 2048 else 2
        inner_tile = triton.next_power_of_2(max(1, nnz))
    else:
        outer_tile, inner_tile = (64, 16) if stride_out == 1 else (16, 32)
    n_split = _cdiv(nnz, inner_tile)
    width = 2 if complex_values else 1
    out_stride = target.stride(0)
    if n_split > 1:
        partial = torch.empty(n_split * n_out * width, dtype=torch.float32, device=matrix.device)
        first_out, first_alpha, first_beta, first_stride = partial, 1 + 0j, 0j, 1
    else:
        first_out = torch.view_as_real(target) if complex_values else target
        first_alpha, first_beta, first_stride = alpha, beta, out_stride
    if complex_values:
        matrix_view = torch.view_as_real(matrix.conj() if matrix.is_conj() else matrix)
        values_view = torch.view_as_real(values.conj() if values.is_conj() else values)
    else:
        matrix_view, values_view = matrix, values
    index64 = width * sum((size - 1) * stride for size, stride in zip(matrix.shape, matrix.stride())) >= 2**31
    _ascend_gemvi_tile[(_cdiv(n_out, outer_tile), n_split)](
        first_out, matrix_view, values_view, indices, n_out, nnz, stride_out, stride_k,
        first_alpha.real, first_alpha.imag, first_beta.real, first_beta.imag,
        first_beta != 0, complex_values, matrix.is_conj() != conj_out,
        values.is_conj() != conj_out, values.stride(0), first_stride, index64,
        stride_out == 1, outer_tile, inner_tile, multibuffer=False,
    )
    if n_split > 1:
        target_view = torch.view_as_real(target) if complex_values else target
        _gemvi_reduce_kernel[(_cdiv(n_out, 256),)](
            target_view, partial, n_out, n_split, alpha.real, alpha.imag, beta.real, beta.imag,
            beta != 0, complex_values, tl.float32, 256, out_stride, num_warps=4,
        )


def _run_ascend_gemvi_dense(matrix, values, indices, target, n_out, n_in, stride_out, alpha, beta):
    coefficients = torch.empty(n_in, dtype=matrix.dtype, device=matrix.device)
    present = torch.empty(n_in, dtype=torch.int32, device=matrix.device)
    _ascend_gemvi_init[(_cdiv(n_in, 1024),)](coefficients, present, n_in, 1024)
    _ascend_gemvi_expand[(_cdiv(values.numel(), 256),)](
        values, indices, coefficients, present, values.numel(), 256, multibuffer=False,
    )
    block_out, block_k = 8, 1024
    splits = _cdiv(n_in, block_k)
    partial = torch.empty(splits * n_out, dtype=matrix.dtype, device=matrix.device) if splits > 1 else target
    _ascend_gemvi_dense_tile[(_cdiv(n_out, block_out), splits)](
        partial, matrix, coefficients, present, n_out, n_in, stride_out, alpha, beta,
        beta != 0, splits > 1, block_out, block_k, multibuffer=False,
    )
    if splits > 1:
        _gemvi_reduce_kernel[(_cdiv(n_out, 256),)](
            target, partial, n_out, splits, alpha, 0.0, beta, 0.0,
            beta != 0, False, tl.float32, 256, num_warps=4,
        )


def _validate_gemvi(A, values, indices, y, op, beta, check_range):
    for tensor, label in ((A, "A"), (values, "values"), (indices, "indices")):
        if not torch.is_tensor(tensor):
            raise TypeError(f"{label} must be a torch.Tensor")
        if not _is_accel_tensor(tensor):
            raise ValueError(f"{label} must be an accelerator tensor")
    if A.ndim != 2:
        raise ValueError("A must be a 2D tensor")
    if values.ndim != 1 or indices.ndim != 1 or values.numel() != indices.numel():
        raise ValueError("values and indices must be 1D tensors of the same length")
    if A.dtype not in GEMVI_VALUE_DTYPES:
        raise TypeError(f"A dtype must be one of {GEMVI_VALUE_DTYPES}")
    if values.dtype != A.dtype:
        raise TypeError("values dtype must match A dtype")
    if indices.dtype not in (torch.int32, torch.int64):
        raise TypeError("indices dtype must be torch.int32 or torch.int64")
    if values.device != A.device or indices.device != A.device:
        raise ValueError("A, values and indices must be on the same device")
    m, n = int(A.shape[0]), int(A.shape[1])
    n_out, n_in = (m, n) if op == "non" else (n, m)
    if y is None:
        if beta != 0:
            raise ValueError("y is required when beta is non-zero")
    else:
        if not torch.is_tensor(y) or y.ndim != 1 or y.numel() != n_out:
            raise ValueError(f"y must be a 1D tensor of length {n_out}")
        if y.dtype != A.dtype or y.device != A.device:
            raise ValueError("y must match A's dtype and device")
    if (check_range and indices.numel() and A.device.type == "npu" and _is_ascend_runtime()
            and A.dtype in (torch.float32, torch.complex64) and n_in <= _INDEX_LIMIT_INT32
            and indices.numel() * max(1, indices.stride(0)) < 2**31):
        from ._ascend_index_copy import _without_negative_view, validate_range

        validate_range(_without_negative_view(indices), n_in, negate=indices.is_neg())
    elif check_range and indices.numel():
        bounds = torch.stack((indices.min(), indices.max())).to(torch.int64).cpu()
        if int(bounds[0]) < 0 or int(bounds[1]) >= n_in:
            raise IndexError(f"indices must lie in [0, {n_in})")
    if n_in > _INDEX_LIMIT_INT32 and indices.dtype == torch.int32:
        raise ValueError("int32 indices cannot address this A")
    return n_out


def _torch_gemvi_contract(matrix, values):
    if matrix.dtype != torch.float64:
        return matrix @ values
    block_rows = max(1, (1 << 20) // max(1, values.numel()))
    if not matrix.shape[0]:
        return torch.empty(0, dtype=matrix.dtype, device=matrix.device)
    return torch.cat([
        (matrix[start:start + block_rows] * values).sum(dim=1)
        for start in range(0, matrix.shape[0], block_rows)
    ])


def _torch_gemvi(A, values, indices, y, op, alpha, beta):
    idx = indices.to(torch.int64)
    if A.is_complex():
        matrix = torch.view_as_real(A.resolve_conj())
        matrix = matrix.index_select(1 if op == "non" else 0, idx)
        if op == "trans":
            matrix = matrix.transpose(0, 1)
        vector = torch.view_as_real(values.resolve_conj())
        real = (_torch_gemvi_contract(matrix[..., 0], vector[:, 0])
                - _torch_gemvi_contract(matrix[..., 1], vector[:, 1]))
        imag = (_torch_gemvi_contract(matrix[..., 0], vector[:, 1])
                + _torch_gemvi_contract(matrix[..., 1], vector[:, 0]))
        alpha, beta = complex(alpha), complex(beta)
        out_real = real * alpha.real - imag * alpha.imag
        out_imag = real * alpha.imag + imag * alpha.real
        if y is not None and beta != 0:
            target = torch.view_as_real(y.resolve_conj())
            out_real = out_real + target[:, 0] * beta.real - target[:, 1] * beta.imag
            out_imag = out_imag + target[:, 0] * beta.imag + target[:, 1] * beta.real
        return torch.view_as_complex(torch.stack((out_real, out_imag), dim=-1))
    matrix = A.index_select(1 if op == "non" else 0, idx)
    if A.dtype == torch.float32:
        result = matrix @ values if op == "non" else values @ matrix
    else:
        result = _torch_gemvi_contract(matrix if op == "non" else matrix.t(), values)
    result = result * alpha
    if y is not None and beta != 0:
        result = result + y * beta
    return result


def flagsparse_gemvi(
    A,
    values,
    indices,
    y=None,
    *,
    op="non",
    alpha=1.0,
    beta=0.0,
    validate=True,
    return_time=False,
):
    """``y = alpha * op(A) @ x + beta * y`` for dense ``A``, sparse ``x`` (cusparse<t>gemvi).

    ``op="non"``: ``A`` is m x n, ``x`` indexes n columns, ``y`` has m entries;
    ``op="trans"``: ``x`` indexes m rows, ``y`` has n entries. float32, float64,
    complex64 and complex128, accumulated in the value type. ``y`` is updated in
    place and returned when given; it is required when ``beta != 0``.
    ``validate=False`` skips the index range check (a host sync).
    """
    global _CUDA_GEMVI_HOT
    op = _normalize_gemvi_op(op)
    if (_CUDA_DIRECT_LAUNCH and not validate and not return_time
            and _try_cuda_gemvi(A, values, indices, y, op, alpha, beta)):
        return y
    n_out = _validate_gemvi(A, values, indices, y, op, beta, validate)
    t0 = None
    if return_time:
        _ACCEL.synchronize()
        t0 = time.perf_counter()
    ascend = _is_ascend_runtime()
    conj_out = ascend and y is not None and y.is_conj()
    if ascend and (A.device.type != "npu" or A.dtype in (torch.float64, torch.complex128)):
        result = _torch_gemvi(A, values, indices, y, op, alpha, beta)
        if y is not None:
            y.copy_(result)
            result = y
    else:
        store_y = y.conj() if conj_out else y
        negative_indices = False
        if ascend:
            from ._ascend_index_copy import _copy_vector, _shares_storage, _without_negative_view

            negative_out = store_y is not None and store_y.is_neg()
            if A.is_neg() ^ values.is_neg() ^ negative_out:
                alpha = -alpha
            negative_indices = indices.is_neg()
            A, values, indices, store_y = (
                _without_negative_view(tensor) for tensor in (A, values, indices, store_y)
            )
            if store_y is not None and n_out > 1 and store_y.stride(0) == 0:
                raise RuntimeError("GEMVI output has overlapping elements")
            direct_out = store_y is not None and not any(
                _shares_storage(store_y, operand) for operand in (A, values, indices)
            )
        else:
            direct_out = y is not None and y.is_contiguous()
        target = store_y if direct_out else torch.empty(
            n_out, dtype=A.dtype, device=A.device
        )
        if store_y is not None and not direct_out and beta != 0:
            if ascend:
                _copy_vector(store_y, target)
            else:
                target.copy_(store_y)
        nnz = int(values.numel())
        idx = indices.to(torch.int32) if not ascend and indices.dtype == torch.int64 else indices
        if not ascend:
            idx = idx.contiguous()
        x = values if ascend else values.contiguous()
        regular_indices = not negative_indices and idx.stride(0) == 1
        s0, s1 = A.stride()
        stride_out, stride_k = (s0, s1) if op == "non" else (s1, s0)
        has_beta = beta != 0
        n_in = A.shape[1] if op == "non" else A.shape[0]
        if (ascend and op == "non" and regular_indices and x.stride(0) == target.stride(0) == 1
                and A.dtype == torch.float32 and stride_k == 1 and stride_out >= n_in
                and nnz >= 256 and n_in <= nnz * 64 and n_out >= 256
                and _cdiv(n_out, 8) * _cdiv(n_in, 1024) <= 65535
                and (n_out - 1) * stride_out + n_in < 2**31):
            _run_ascend_gemvi_dense(A, x, idx, target, n_out, n_in, stride_out,
                                   float(complex(alpha).real), float(complex(beta).real))
        elif (ascend and regular_indices and A.dtype == torch.complex64 and _try_ascend_gemvi_complex(
                A, x, idx, target, n_out, n_in, stride_out, stride_k,
                complex(alpha).conjugate() if conj_out else complex(alpha),
                complex(beta).conjugate() if conj_out else complex(beta), conj_out)):
            pass
        elif (ascend and regular_indices and not negative_indices
                and _try_ascend_gemvi_real_rows(
                    A, x, idx, target, n_out, n_in, stride_out, stride_k, alpha, beta)):
            pass
        elif (ascend and regular_indices and n_out >= 256 and 1 <= nnz <= 4096
                and (A.is_complex() or stride_out != 1)
                and (
                    _cdiv(n_out, 4 if nnz <= 2048 else 2) <= 65535
                    if not A.is_complex() and stride_k == 1
                    else _cdiv(n_out, 16) * _cdiv(nnz, 16) <= 65535
                )):
            a_c, b_c = complex(alpha), complex(beta)
            if conj_out:
                a_c, b_c = a_c.conjugate(), b_c.conjugate()
            _run_ascend_gemvi_tile(A, x, idx, target, n_out, stride_out, stride_k, a_c, b_c, conj_out)
        elif n_out:
            complex_ = A.is_complex()
            if complex_:
                acc = tl.float64 if A.dtype == torch.complex128 else tl.float32
                part_dtype = torch.float64 if A.dtype == torch.complex128 else torch.float32
            else:
                acc = tl.float64 if A.dtype == torch.float64 else tl.float32
                part_dtype = torch.float64 if A.dtype == torch.float64 else torch.float32
            a_c, b_c = complex(alpha), complex(beta)
            if conj_out:
                a_c, b_c = a_c.conjugate(), b_c.conjugate()
            n_split = _split_count(n_out, nnz, A.element_size(), A.device)
            k_chunk = _cdiv(max(1, nnz), n_split)
            k_chunk = _cdiv(k_chunk, _BLOCK_K) * _BLOCK_K
            n_split = _cdiv(max(1, nnz), k_chunk)
            width = 2 if complex_ else 1
            if n_split > 1:
                part = torch.empty(n_split * n_out * width, dtype=part_dtype, device=A.device)
                first_out, first_alpha, first_beta, first_has_beta = part, 1.0, 0.0, False
                part_stride = n_out * width
            else:
                first_out = torch.view_as_real(target) if complex_ else target
                first_alpha, first_beta, first_has_beta = a_c, b_c, has_beta
                part_stride = 0
            if complex_:
                kernel = _gemvi_complex_kernel
                fa, fb = complex(first_alpha), complex(first_beta)
                a_view = A.conj() if ascend and A.is_conj() else A
                x_view = x.conj() if ascend and x.is_conj() else x
                tensors = (first_out, torch.view_as_real(a_view), torch.view_as_real(x_view), idx)
                scalars = (n_out, nnz, 2 * stride_out, 2 * stride_k,
                           fa.real, fa.imag, fb.real, fb.imag, k_chunk, part_stride)
            else:
                kernel = _gemvi_real_kernel
                tensors = (first_out, A, x, idx)
                scalars = (n_out, nnz, stride_out, stride_k,
                           float(complex(first_alpha).real), float(complex(first_beta).real),
                           k_chunk, part_stride)
            constants = (first_has_beta, acc, _BLOCK_OUT, _BLOCK_K)
            if complex_ and ascend:
                constants += (A.is_conj() != conj_out, x.is_conj() != conj_out,
                              x_view.stride(0), 1 if n_split > 1 else target.stride(0),
                              idx.stride(0), negative_indices)
            elif not complex_:
                # OUT_INNER: unit stride along the outputs, i.e. column-major A with
                # op='non' or row-major A with op='trans'.
                constants += (stride_out == 1,)
                if ascend:
                    constants += (x.stride(0), 1 if n_split > 1 else target.stride(0),
                                  idx.stride(0), negative_indices)
            grid = (_cdiv(n_out, _BLOCK_OUT), n_split)
            bound = _launch(kernel, grid, tensors, scalars, constants)
            if (_CUDA_DIRECT_LAUNCH and n_split == 1 and target is y
                    and A.dtype == torch.float32 and indices.dtype == torch.int32
                    and values.is_contiguous() and not values.is_neg() and not A.is_neg()
                    and not y.is_neg() and bound is not None
                    and not torch.cuda.is_current_stream_capturing()):
                sources = (A, values, indices, y)
                _CUDA_GEMVI_HOT = SimpleNamespace(
                    sources=sources, signature=_cuda_gemvi_signature(sources),
                    options=(op, complex(alpha), complex(beta)), bound=bound,
                    tensors=tensors, scalars=scalars, constants=constants,
                    addresses=tuple(t.data_ptr() for t in tensors),
                    reduce=None, stream=None,
                )
            if n_split > 1:
                y_view = torch.view_as_real(target) if complex_ else target
                reduce_tensors = (y_view, part)
                reduce_scalars = (n_out, n_split, a_c.real, a_c.imag, b_c.real, b_c.imag)
                reduce_constants = (has_beta, complex_, acc, 256)
                if ascend:
                    reduce_constants += (target.stride(0),)
                reduce_bound = _launch(
                    _gemvi_reduce_kernel, (_cdiv(n_out, 256),), reduce_tensors,
                    reduce_scalars, reduce_constants,
                )
                if (_CUDA_DIRECT_LAUNCH and target is y and A.dtype == torch.float32
                        and indices.dtype == torch.int32 and values.is_contiguous()
                        and not any(t.is_neg() for t in (A, values, y))
                        and bound is not None and reduce_bound is not None
                        and not torch.cuda.is_current_stream_capturing()):
                    sources = (A, values, indices, y)
                    _CUDA_GEMVI_HOT = SimpleNamespace(
                        sources=sources, signature=_cuda_gemvi_signature(sources),
                        options=(op, complex(alpha), complex(beta)), bound=bound,
                        tensors=tensors, scalars=scalars, constants=constants,
                        addresses=tuple(t.data_ptr() for t in tensors),
                        reduce=(reduce_bound, reduce_tensors, reduce_scalars, reduce_constants,
                                tuple(t.data_ptr() for t in reduce_tensors)),
                        stream=_ACCEL.current_stream(A.device).cuda_stream,
                    )
        if y is not None:
            if not direct_out:
                if ascend:
                    _copy_vector(target, store_y)
                else:
                    store_y.copy_(target)
            if ascend and n_out:
                torch.autograd.graph.increment_version(y)
            target = y
        result = target
    if return_time:
        _ACCEL.synchronize()
        return result, (time.perf_counter() - t0) * 1000.0
    return result
