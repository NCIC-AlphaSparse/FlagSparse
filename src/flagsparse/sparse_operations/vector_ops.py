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

"""Sparse-vector level-1 operators: Axpby and SpVV (cusparseAxpby / cusparseSpVV).

A sparse vector is ``(values, indices)`` over a dense vector of length ``y.numel()``;
indices are unique, as cuSPARSE requires.

Type rules follow cuSPARSE: half types compute in float32 and SpVV returns the
compute type (``f16/bf16 -> f32``, ``i8 -> i32``, otherwise the value type).

Backend notes:
- Complex values go through ``view_as_real`` and explicit real/imag arithmetic.
  Moore Threads has no complex ``sum`` or advanced-indexing kernel, so nothing here
  asks the runtime for either.
- SpVV reduces per-block partials in the real compute dtype, then sums that short
  buffer. No atomics, so it needs neither fp16 nor complex atomic support.
- Ascend uses the row-wise Triton kernels below for supported native dtypes;
  FP64 still falls back to torch_npu because the current compiler rejects its
  FP64 vector operations.
"""

from ._common import *

import time

import triton
import triton.language as tl

try:
    from triton.experimental import tle
except ImportError:
    tle = None


from ._rocm_sparse_cache import TensorPlanCache

AXPBY_VALUE_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
    torch.complex64,
    torch.complex128,
)
SPVV_VALUE_DTYPES = AXPBY_VALUE_DTYPES + (torch.int8,)
_VECTOR_BLOCK = 1024
_SPVV_TLE_INPUT = 16384
_SPVV_TLE_SINGLE_INPUT = 8192
_SPVV_TLE_STREAM_BLOCK = 2048
_SPVV_TLE_REAL_DTYPES = (torch.float16, torch.float32, torch.int8)
_SPVV_TLE_DSA = getattr(tle, "dsa", None)
_SPVV_TLE_AVAILABLE = (
    getattr(_SPVV_TLE_DSA, "pipeline", None) is not None
    and getattr(getattr(_SPVV_TLE_DSA, "ascend", None), "UB", None) is not None
)
_AXPBY_BLOCK = 256
_AXPBY_FUSED_BLOCK = 1024
_MUSA_AXPBY_INDEX_CACHE = TensorPlanCache()
_ILUVATAR_AXPBY_INDEX_CACHE = TensorPlanCache()
# Bound only after the CUDA route has validated and launched real operands.
_CUDA_AXPBY_TRY = None


class PreparedAxpby:
    """Prepared Ascend Axpby operands for repeated in-place updates."""

    __slots__ = (
        "values",
        "indices",
        "compute_values",
        "inverse",
        "workspace",
        "n",
        "compute_dtype",
        "value_dtype",
        "device",
        "alpha",
        "beta",
    )

    def __init__(self, values, indices, y, alpha, beta, inverse=None):
        self.values = values
        self.indices = indices
        self.inverse = inverse
        self.compute_dtype = _vector_compute_dtype(values.dtype)
        self.compute_values = (
            values.to(self.compute_dtype)
            if self.compute_dtype != values.dtype
            else values
        )
        self.workspace = torch.empty(y.shape, dtype=self.compute_dtype, device=y.device) if (
            self.compute_dtype in (torch.float64, torch.complex128)
            and (self.compute_dtype != values.dtype or _is_complex_dtype(values.dtype))
        ) else None
        self.n = int(y.numel())
        self.value_dtype = values.dtype
        self.device = values.device
        self.alpha = alpha
        self.beta = beta


class PreparedSpvv:
    """Prepared Ascend SpVV operands for repeated sparse dot products."""

    __slots__ = (
        "values",
        "indices",
        "compute_values",
        "value_dtype",
        "compute_dtype",
        "device",
        "nnz",
        "op",
        "sorted_operands",
        "dense_windows",
    )

    def __init__(self, values, indices, op, out_dtype=None):
        self.values = values
        self.indices = indices
        self.value_dtype = values.dtype
        self.compute_dtype = _spvv_compute_dtype(values.dtype, out_dtype)
        self.compute_values = values.to(self.compute_dtype) if self.compute_dtype != values.dtype else values
        self.device = values.device
        self.nnz = int(values.numel())
        self.op = op
        self.sorted_operands = None
        self.dense_windows = None


def prepare_axpby(values, indices, y, alpha=1.0, beta=1.0, *, validate=True):
    """Prepare Ascend Axpby metadata and reusable compute buffers."""
    if not _is_ascend_runtime():
        raise ValueError("prepared Axpby is currently supported on Ascend only")
    kernel_idx = _validate_sparse_vector(
        values, indices, y, AXPBY_VALUE_DTYPES, "axpby", check_range=validate
    )
    if not y.is_contiguous():
        raise ValueError("axpby: y must be contiguous (it is updated in place)")
    prepared_indices = (
        kernel_idx.to(torch.int64)
        if values.dtype in (torch.float64, torch.complex128)
        else kernel_idx
    )
    inverse = None
    if values.dtype not in (torch.float64, torch.complex128):
        inverse = torch.empty(y.numel(), dtype=torch.int32, device=y.device)
        if y.numel():
            _axpby_inverse_init[(triton.cdiv(y.numel(), 2048),)](
                inverse, y.numel(), BLOCK=2048
            )
        if prepared_indices.numel():
            _axpby_inverse_scatter[(triton.cdiv(prepared_indices.numel(), 1024),)](
                prepared_indices, inverse, prepared_indices.numel(), BLOCK=1024
            )
    return PreparedAxpby(
        values.contiguous(),
        prepared_indices.contiguous(),
        y,
        alpha,
        beta,
        inverse,
    )


def prepare_spvv(values, indices, y, op="non", *, validate=True, out_dtype=None):
    """Prepare Ascend SpVV metadata and reusable compute operands."""
    if not _is_ascend_runtime():
        raise ValueError("prepared SpVV is currently supported on Ascend only")
    op = _normalize_vector_op(op)
    kernel_idx = _validate_sparse_vector(
        values, indices, y, SPVV_VALUE_DTYPES, "spvv", check_range=validate
    )
    prepared_indices = (
        kernel_idx.to(torch.int64)
        if values.dtype in (torch.float64, torch.complex128)
        else kernel_idx
    )
    plan = PreparedSpvv(values.contiguous(), prepared_indices.contiguous(), op, out_dtype)
    if (
        _SPVV_TLE_AVAILABLE
        and (
            (values.dtype in _SPVV_TLE_REAL_DTYPES and 4096 < plan.nnz <= 65536)
            or (values.dtype == torch.bfloat16 and 32768 <= plan.nnz <= 65536)
        )
        and y.numel() <= min(plan.nnz * 32, 1 << 20)
        and not plan.indices.is_inference() and not plan.compute_values.is_inference()
        and not plan.indices.is_neg() and not plan.compute_values.is_neg()
    ):
        sorted_indices, order = torch.sort(plan.indices)
        sorted_values = plan.compute_values.index_select(0, order)
        plan.sorted_operands = (
            plan.indices._version, plan.compute_values._version, y.numel(),
            sorted_indices, sorted_values,
        )
        if values.dtype == torch.float32 and plan.nnz >= 8192 and y.numel() >= _SPVV_TLE_INPUT:
            num_windows = triton.cdiv(y.numel(), _SPVV_TLE_INPUT)
            edges = torch.arange(num_windows + 1, dtype=sorted_indices.dtype, device=y.device)
            bounds = torch.searchsorted(sorted_indices, edges * _SPVV_TLE_INPUT, out_int32=True)
            width = int(bounds.diff().max().item())
            if 0 < width <= _SPVV_TLE_STREAM_BLOCK:
                plan.dense_windows = bounds, triton.next_power_of_2(width)
    return plan


def _run_prepared_axpby(prepared, y, alpha=None, beta=None):
    if y.device != prepared.device or y.dtype != prepared.value_dtype:
        raise ValueError("y must match the prepared Axpby operands")
    if y.ndim != 1 or y.numel() != prepared.n or not y.is_contiguous():
        raise ValueError("y must be a contiguous vector matching the prepared Axpby plan")
    values = prepared.compute_values
    compute = prepared.compute_dtype
    alpha = prepared.alpha if alpha is None else alpha
    beta = prepared.beta if beta is None else beta
    if compute in (torch.float64, torch.complex128):
        if prepared.workspace is None:
            y.mul_(beta)
            if values.numel():
                y.index_add_(0, prepared.indices, values * alpha)
            return y
        workspace = prepared.workspace
        workspace.copy_(y)
        workspace.mul_(beta)
        update = values * alpha
        if _is_complex_dtype(compute):
            torch.view_as_real(workspace).index_add_(0, prepared.indices, torch.view_as_real(update))
        else:
            workspace.index_add_(0, prepared.indices, update)
        y.copy_(workspace)
        return y
    if prepared.n == 0:
        return y
    is_complex = _is_complex_dtype(y.dtype)
    alpha_re, alpha_im = _split_scalar(alpha, is_complex)
    beta_re, beta_im = _split_scalar(beta, is_complex)
    if prepared.inverse is not None:
        if is_complex:
            _axpby_prepared_complex[(triton.cdiv(prepared.n, _AXPBY_FUSED_BLOCK),)](
                torch.view_as_real(y).reshape(-1),
                torch.view_as_real(values).reshape(-1), prepared.inverse, prepared.n,
                alpha_re, alpha_im, beta_re, beta_im, BLOCK=_AXPBY_FUSED_BLOCK,
            )
        else:
            _axpby_prepared_real[(triton.cdiv(prepared.n, _AXPBY_FUSED_BLOCK),)](
                y, values, prepared.inverse, prepared.n, alpha_re, beta_re,
                ACC=tl.float32, BLOCK=_AXPBY_FUSED_BLOCK,
            )
        return y
    _triton_axpby(values, prepared.indices, y, alpha_re, alpha_im, beta_re, beta_im,
                  workspace=prepared.workspace)
    return y


def _vector_compute_dtype(value_dtype):
    if value_dtype in (torch.float16, torch.bfloat16):
        return torch.float32
    if value_dtype == torch.int8:
        return torch.int32
    return value_dtype


def _spvv_compute_dtype(value_dtype, out_dtype=None):
    """SpVV's result type: the default compute type, or int8's float32 alternative.

    cuSPARSE SpVV pairs int8 inputs with an int32 or a float32 result; every other
    input type has exactly one, so asking for it explicitly is allowed and anything
    else is rejected rather than silently cast.
    """
    default = _vector_compute_dtype(value_dtype)
    if out_dtype is None or out_dtype == default:
        return default
    if value_dtype == torch.int8 and out_dtype == torch.float32:
        return torch.float32
    raise TypeError(f"{value_dtype} SpVV has no {out_dtype} result")


def _real_dtype(dtype):
    return _component_dtype_for_complex(dtype) if _is_complex_dtype(dtype) else dtype


def _normalize_vector_op(op):
    token = "non" if op is None else str(op).strip().lower()
    aliases = {"n": "non", "non_trans": "non", "c": "conj", "conj_trans": "conj"}
    token = aliases.get(token, token)
    if token not in ("non", "conj"):
        raise ValueError("op must be 'non' or 'conj'")
    return token


def _validate_sparse_vector(values, indices, y, supported, name, check_range=True):
    for tensor, label in ((values, "values"), (indices, "indices"), (y, "y")):
        if not torch.is_tensor(tensor):
            raise TypeError(f"{label} must be a torch.Tensor")
        if tensor.ndim != 1:
            raise ValueError(f"{label} must be a 1D tensor")
    if not (_is_accel_tensor(values) and _is_accel_tensor(indices) and _is_accel_tensor(y)):
        raise ValueError(f"{name}: values, indices and y must be accelerator tensors")
    if len({values.device, indices.device, y.device}) != 1:
        raise ValueError(f"{name}: values, indices and y must be on one device")
    if values.numel() != indices.numel():
        raise ValueError(f"{name}: values and indices must have the same length")
    if values.dtype not in supported:
        names = ", ".join(str(d).replace("torch.", "") for d in supported)
        raise TypeError(f"{name} supports value dtypes: {names}")
    if y.dtype != values.dtype:
        raise TypeError(f"{name}: y dtype must match values dtype")
    if indices.dtype not in SUPPORTED_INDEX_DTYPES:
        raise TypeError("indices dtype must be torch.int32 or torch.int64")
    if check_range and indices.numel() > 0:
        # One host sync for both bounds (min().item() + max().item() was two, ~50 us).
        lo, hi = (int(v) for v in torch.stack(torch.aminmax(indices)).tolist())
        if lo < 0 or hi >= y.numel():
            raise IndexError(f"{name}: indices out of range for y of length {y.numel()}")
    return indices.to(torch.int32) if indices.dtype == torch.int64 else indices


def _split_scalar(value, complex_dtype):
    value = complex(value)
    if not complex_dtype and value.imag != 0:
        raise TypeError("a complex scalar needs complex values")
    return value.real, value.imag


# ---------------------------------------------------------------------------
# Axpby: y = alpha * x + beta * y
# ---------------------------------------------------------------------------


@triton.jit
def _scale_real_kernel(y_ptr, n, beta, COMPUTE: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    y = tl.load(y_ptr + offs, mask=mask, other=0.0).to(COMPUTE)
    tl.store(y_ptr + offs, (y * beta).to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _scale_complex_kernel(y_ri_ptr, n, beta_re, beta_im, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    yr = tl.load(y_ri_ptr + 2 * offs, mask=mask, other=0.0)
    yi = tl.load(y_ri_ptr + 2 * offs + 1, mask=mask, other=0.0)
    tl.store(y_ri_ptr + 2 * offs, yr * beta_re - yi * beta_im, mask=mask)
    tl.store(y_ri_ptr + 2 * offs + 1, yr * beta_im + yi * beta_re, mask=mask)


@triton.jit
def _axpby_inverse_init(inverse, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(inverse + offs, -1, offs < n)


@triton.jit
def _axpby_inverse_scatter(indices, inverse, nnz, BLOCK: tl.constexpr):
    entry = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    index = tl.load(indices + entry, entry < nnz, 0)
    tl.store(inverse + index, entry, entry < nnz)


@triton.jit
def _axpby_prepared_real(y_ptr, x_ptr, inverse, n, alpha, beta, ACC: tl.constexpr,
                         BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    position = tl.load(inverse + offs, mask, -1)
    valid = mask & (position >= 0)
    safe_position = tl.where(valid, position, 0)
    update = tl.load(x_ptr + safe_position, valid, 0).to(ACC)
    current = tl.load(y_ptr + offs, mask, 0).to(ACC)
    tl.store(y_ptr + offs, (alpha * update + beta * current).to(y_ptr.dtype.element_ty), mask)


@triton.jit
def _axpby_prepared_complex(y_ri_ptr, x_ri_ptr, inverse, n, alpha_re, alpha_im,
                            beta_re, beta_im, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    safe_offs = tl.where(mask, offs, 0)
    position = tl.load(inverse + safe_offs, mask, -1)
    valid = mask & (position >= 0)
    safe_position = tl.where(valid, position, 0)
    xr = tl.load(x_ri_ptr + 2 * safe_position, valid, 0.0)
    xi = tl.load(x_ri_ptr + 2 * safe_position + 1, valid, 0.0)
    yr = tl.load(y_ri_ptr + 2 * safe_offs, mask, 0.0)
    yi = tl.load(y_ri_ptr + 2 * safe_offs + 1, mask, 0.0)
    result_re = alpha_re * xr - alpha_im * xi + beta_re * yr - beta_im * yi
    result_im = alpha_re * xi + alpha_im * xr + beta_re * yi + beta_im * yr
    tl.store(y_ri_ptr + 2 * safe_offs, result_re, mask)
    tl.store(y_ri_ptr + 2 * safe_offs + 1, result_im, mask)


@triton.jit
def _axpy_real_kernel(
    y_ptr, x_ptr, idx_ptr, nnz, alpha, COMPUTE: tl.constexpr, BLOCK: tl.constexpr
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < nnz
    idx = tl.load(idx_ptr + offs, mask=mask, other=0)
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(COMPUTE)
    y = tl.load(y_ptr + idx, mask=mask, other=0.0).to(COMPUTE)
    tl.store(y_ptr + idx, (y + alpha * x).to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _axpy_complex_kernel(
    y_ri_ptr, x_ri_ptr, idx_ptr, nnz, alpha_re, alpha_im, BLOCK: tl.constexpr
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < nnz
    idx = tl.load(idx_ptr + offs, mask=mask, other=0)
    xr = tl.load(x_ri_ptr + 2 * offs, mask=mask, other=0.0)
    xi = tl.load(x_ri_ptr + 2 * offs + 1, mask=mask, other=0.0)
    yr = tl.load(y_ri_ptr + 2 * idx, mask=mask, other=0.0)
    yi = tl.load(y_ri_ptr + 2 * idx + 1, mask=mask, other=0.0)
    tl.store(y_ri_ptr + 2 * idx, yr + alpha_re * xr - alpha_im * xi, mask=mask)
    tl.store(y_ri_ptr + 2 * idx + 1, yi + alpha_re * xi + alpha_im * xr, mask=mask)


def _triton_axpby(values, indices, y, alpha_re, alpha_im, beta_re, beta_im, *, workspace=None):
    n, nnz = y.numel(), values.numel()
    compute = _vector_compute_dtype(y.dtype)
    target = y
    if compute != y.dtype:
        target = workspace if workspace is not None else torch.empty_like(y, dtype=compute)
        target.copy_(y)
    is_complex = _is_complex_dtype(y.dtype)
    if is_complex:
        target_ri = torch.view_as_real(target).reshape(-1)
        if (beta_re, beta_im) != (1.0, 0.0) and n:
            _scale_complex_kernel[(triton.cdiv(n, _AXPBY_BLOCK),)](
                target_ri, n, beta_re, beta_im, BLOCK=_AXPBY_BLOCK
            )
        if nnz:
            _axpy_complex_kernel[(triton.cdiv(nnz, _AXPBY_BLOCK),)](
                target_ri, torch.view_as_real(values).reshape(-1), indices, nnz,
                alpha_re, alpha_im, BLOCK=_AXPBY_BLOCK
            )
    else:
        if beta_re != 1.0 and n:
            _scale_real_kernel[(triton.cdiv(n, _AXPBY_BLOCK),)](
                target, n, beta_re, COMPUTE=tl.float64 if compute == torch.float64 else tl.float32,
                BLOCK=_AXPBY_BLOCK
            )
        if nnz:
            _axpy_real_kernel[(triton.cdiv(nnz, _AXPBY_BLOCK),)](
                target, values, indices, nnz, alpha_re,
                COMPUTE=tl.float64 if compute == torch.float64 else tl.float32,
                BLOCK=_AXPBY_BLOCK
            )
    if target is not y:
        y.copy_(target)


@triton.jit
def _musa_axpby_inverse_kernel(inverse, indices, nnz, n, BLOCK: tl.constexpr):
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = tl.load(indices + pos, pos < nnz, -1)
    tl.store(inverse + row, pos, (pos < nnz) & (row >= 0) & (row < n))


@triton.jit
def _musa_axpby_kernel(y, values, inverse, n, alpha, beta, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    pos = tl.load(inverse + row, row < n, -1)
    value = tl.load(values + pos, (row < n) & (pos >= 0), 0).to(tl.float32)
    previous = tl.load(y + row, row < n, 0).to(tl.float32)
    tl.store(y + row, beta * previous + alpha * value, row < n)


def _musa_axpby(values, indices, y, alpha, beta):
    n = y.numel()
    if not n:
        return
    inverse = _MUSA_AXPBY_INDEX_CACHE.get((indices,), (n,))
    if inverse is None:
        inverse = torch.full((n,), -1, dtype=torch.int32, device=y.device)
        nnz = indices.numel()
        if nnz:
            _musa_axpby_inverse_kernel[((nnz + 1023) // 1024,)](
                inverse, indices.contiguous(), nnz, n, BLOCK=1024,
                num_warps=4,
            )
        _MUSA_AXPBY_INDEX_CACHE.put((indices,), (n,), inverse)
    _musa_axpby_kernel[((n + 2047) // 2048,)](
        y, values, inverse, n, alpha, beta, BLOCK=2048, num_warps=4,
    )


def _iluvatar_axpby(values, indices, y, alpha, beta):
    """BI-V fused Axpby using a cached sparse-index inverse map."""
    n = y.numel()
    if not n:
        return
    inverse = _ILUVATAR_AXPBY_INDEX_CACHE.get((indices,), (n,))
    if inverse is None:
        inverse = torch.full((n,), -1, dtype=torch.int32, device=y.device)
        nnz = indices.numel()
        if nnz:
            _musa_axpby_inverse_kernel[((nnz + 1023) // 1024,)](
                inverse, indices.contiguous(), nnz, n, BLOCK=1024,
                num_warps=4,
            )
        _ILUVATAR_AXPBY_INDEX_CACHE.put((indices,), (n,), inverse)
    _musa_axpby_kernel[((n + 2047) // 2048,)](
        y, values, inverse, n, alpha, beta, BLOCK=2048, num_warps=4,
    )


def _torch_axpby(values, indices, y, alpha, beta):
    """Ascend path, also the reference shape of the Triton path."""
    compute = _vector_compute_dtype(y.dtype)
    idx = indices.to(torch.int64)
    if _is_ascend_runtime() and compute == y.dtype and not _is_complex_dtype(y.dtype):
        y.mul_(beta)
        if values.numel():
            y.index_add_(0, idx, values * alpha)
        return y
    acc = y.to(compute) if compute != y.dtype else y.clone()
    acc.mul_(beta)
    update = values.to(compute) * alpha
    if _is_complex_dtype(compute):
        # index_add_ on complex has no NPU/MUSA kernel; add the two real planes.
        torch.view_as_real(acc).index_add_(0, idx, torch.view_as_real(update))
    else:
        acc.index_add_(0, idx, update)
    y.copy_(acc)
    return y


def flagsparse_axpby(
    values=None,
    indices=None,
    y=None,
    alpha=None,
    beta=None,
    return_time=False,
    *,
    validate=True,
    prepared=None,
):
    """In-place ``y = alpha * x + beta * y`` for sparse ``x = (values, indices)``.

    Mirrors ``cusparseAxpby``; half types are computed in float32. Returns ``y``
    (and the elapsed milliseconds when ``return_time``). ``validate=False`` skips the
    index range check, a host sync that cuSPARSE does not perform either.
    """
    if (_is_rocm_runtime() and prepared is None and not validate and not return_time
            and isinstance(alpha, (float, int, complex)) and isinstance(beta, (float, int, complex))):
        from ._vector_rocm import try_bound

        result = try_bound("axpby", values, indices, y, (alpha, beta))
        if result is not None:
            return result
    global _CUDA_AXPBY_TRY
    if (_CUDA_AXPBY_TRY is not None and prepared is None
            and not validate and not return_time):
        if _CUDA_AXPBY_TRY(values, indices, y, alpha, beta):
            return y
    if prepared is not None:
        if not _is_ascend_runtime():
            raise ValueError("prepared Axpby is currently supported on Ascend only")
        if not isinstance(prepared, PreparedAxpby):
            raise TypeError("prepared must be a PreparedAxpby")
        if values is not None or indices is not None:
            raise ValueError("pass either prepared or values/indices, not both")
        if y is None:
            raise ValueError("y is required when using a prepared Axpby plan")
        if return_time:
            _ACCEL.synchronize()
            t0 = time.perf_counter()
        result = _run_prepared_axpby(prepared, y, alpha=alpha, beta=beta)
        if return_time:
            _ACCEL.synchronize()
            return result, (time.perf_counter() - t0) * 1000.0
        return result
    if any(v is None for v in (values, indices, y)):
        raise ValueError("values, indices and y are required when prepared is not provided")
    alpha = 1.0 if alpha is None else alpha
    beta = 1.0 if beta is None else beta
    kernel_idx = _validate_sparse_vector(
        values, indices, y, AXPBY_VALUE_DTYPES, "axpby", check_range=validate
    )
    if not y.is_contiguous():
        raise ValueError("axpby: y must be contiguous (it is updated in place)")
    is_complex = _is_complex_dtype(y.dtype)
    a_re, a_im = _split_scalar(alpha, is_complex)
    b_re, b_im = _split_scalar(beta, is_complex)
    values = values.contiguous()
    t0 = None
    if return_time:
        _ACCEL.synchronize()
        t0 = time.perf_counter()
    if (
        _backend_name() == "cuda" and y.device.type == "cuda"
        and y.dtype in (torch.float16, torch.float32, torch.complex64)
        and y.numel() <= 4 * 1024 * 1024
        # Preserve the existing update order for overlapping x/y storage.
        and (values.data_ptr() + values.numel() * values.element_size() <= y.data_ptr()
             or y.data_ptr() + y.numel() * y.element_size() <= values.data_ptr())
    ):
        from ._vector_cuda import axpby, try_axpby
        axpby(values, kernel_idx, y, a_re, a_im, b_re, b_im)
        _CUDA_AXPBY_TRY = try_axpby
    elif (_is_rocm_runtime() and y.dtype in (torch.float16, torch.float32, torch.complex64)
          and y.numel() <= 4 * 1024 * 1024
          and not (y.is_conj() or y.is_neg() or values.is_conj() or values.is_neg())
          and not torch._C._overlaps(values, y)):
        from ._vector_rocm import axpby

        axpby(values, kernel_idx, y, a_re, a_im, b_re, b_im)
    elif (
        _is_maca_runtime() and y.dtype in (torch.float16, torch.float32, torch.complex64)
        and y.numel() <= 4 * 1024 * 1024
        and not torch._C._overlaps(values, y)
    ):
        from ._vector_maca import axpby_complex, axpby_real
        if is_complex:
            axpby_complex(values, indices, y, a_re, a_im, b_re, b_im)
        else:
            axpby_real(values, indices, y, a_re, b_re)
    elif (
        _is_mthreads_runtime() and y.dtype in (torch.float16, torch.bfloat16)
        and y.numel() <= 4 * 1024 * 1024
    ):
        # Cache index ownership only; every call reads the current values/y.
        _musa_axpby(values, indices, y, a_re, b_re)
    elif _is_iluvatar_runtime() and y.dtype in (torch.float16, torch.float32):
        _iluvatar_axpby(values, kernel_idx, y, a_re, b_re)
    elif _is_rocm_runtime() and y.dtype in (torch.float16, torch.bfloat16):
        # Native half indexed add avoids a second launch on gfx936. Indices
        # are unique, as required by the sparse-vector API.
        y.mul_(b_re)
        if values.numel():
            y.index_add_(0, kernel_idx.to(torch.int64), values * a_re)
    elif _is_ascend_runtime():
        if y.dtype in (torch.float64, torch.complex128):
            _torch_axpby(values, kernel_idx, y, complex(a_re, a_im) if is_complex else a_re,
                         complex(b_re, b_im) if is_complex else b_re)
        else:
            _triton_axpby(values, kernel_idx, y, a_re, a_im, b_re, b_im)
    else:
        n, nnz = y.numel(), values.numel()
        if is_complex:
            y_ri = torch.view_as_real(y).reshape(-1)
            if (b_re, b_im) != (1.0, 0.0) and n:
                _scale_complex_kernel[(triton.cdiv(n, _AXPBY_BLOCK),)](
                    y_ri, n, b_re, b_im, BLOCK=_AXPBY_BLOCK
                )
            if nnz:
                x_ri = torch.view_as_real(values).reshape(-1)
                _axpy_complex_kernel[(triton.cdiv(nnz, _AXPBY_BLOCK),)](
                    y_ri, x_ri, kernel_idx, nnz, a_re, a_im, BLOCK=_AXPBY_BLOCK
                )
        else:
            compute = tl.float64 if y.dtype == torch.float64 else tl.float32
            if b_re != 1.0 and n:
                _scale_real_kernel[(triton.cdiv(n, _AXPBY_BLOCK),)](
                    y, n, b_re, COMPUTE=compute, BLOCK=_AXPBY_BLOCK
                )
            if nnz:
                _axpy_real_kernel[(triton.cdiv(nnz, _AXPBY_BLOCK),)](
                    y, values, kernel_idx, nnz, a_re, COMPUTE=compute, BLOCK=_AXPBY_BLOCK
                )
    if return_time:
        _ACCEL.synchronize()
        return y, (time.perf_counter() - t0) * 1000.0
    return y


# ---------------------------------------------------------------------------
# SpVV: result = sum op(x)[k] * y[idx[k]]
# ---------------------------------------------------------------------------


@triton.jit
def _spvv_real_kernel(
    part_ptr, x_ptr, y_ptr, idx_ptr, nnz, ACC: tl.constexpr, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < nnz
    idx = tl.load(idx_ptr + offs, mask=mask, other=0)
    x = tl.load(x_ptr + offs, mask=mask, other=0).to(ACC)
    y = tl.load(y_ptr + idx, mask=mask, other=0).to(ACC)
    tl.store(part_ptr + pid, tl.sum(x * y, axis=0))


@triton.jit
def _spvv_tle_real_kernel(
    part_ptr, x_ptr, y_ptr, idx_ptr, nnz, limit, ACC: tl.constexpr,
    INPUT: tl.constexpr, BLOCK: tl.constexpr,
):
    """Read each needed dense window into UB and gather in the source dtype."""
    pid = tl.program_id(0)
    lanes = pid * BLOCK + tl.arange(0, BLOCK)
    valid = lanes < nnz
    idx = tl.load(idx_ptr + lanes, valid, 0).to(tl.int32)
    x = tl.load(x_ptr + lanes, valid, 0).to(ACC)
    first = tl.min(tl.where(valid, idx, limit), 0) // INPUT
    last = tl.max(tl.where(valid, idx, 0), 0) // INPUT + 1
    offsets = tl.arange(0, INPUT)
    buffer = tle.dsa.alloc([INPUT], y_ptr.dtype.element_ty, tle.dsa.ascend.UB)
    acc = tl.zeros((BLOCK,), dtype=ACC)
    for tile in tle.dsa.pipeline(first, last, num_stages=2):
        start = tile * INPUT
        local = idx - start
        take = valid & (local >= 0) & (local < INPUT)
        tle.dsa.copy(y_ptr + start + offsets, buffer, [tl.minimum(limit - start, INPUT)])
        dense = tle.dsa.to_tensor(buffer)
        gathered = tl.gather(dense, tl.where(take, local, 0), 0).to(ACC)
        acc += tl.where(take, x * gathered, 0)
    tl.store(part_ptr + pid, tl.sum(acc, 0))


@triton.jit
def _spvv_tle_stream_kernel(
    result_ptr, x_ptr, y_ptr, idx_ptr, nnz, limit, ACC: tl.constexpr,
    INPUT: tl.constexpr, BLOCK: tl.constexpr,
):
    """Stream sorted chunks through one vector core and store the scalar directly."""
    offsets = tl.arange(0, INPUT)
    lanes = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=ACC)
    buffer = tle.dsa.alloc([INPUT], y_ptr.dtype.element_ty, tle.dsa.ascend.UB)
    for chunk in range(tl.cdiv(nnz, BLOCK)):
        positions = chunk * BLOCK + lanes
        valid = positions < nnz
        idx = tl.load(idx_ptr + positions, valid, 0).to(tl.int32)
        values = tl.load(x_ptr + positions, valid, 0).to(ACC)
        first = tl.min(tl.where(valid, idx, limit), 0) // INPUT
        last = tl.max(tl.where(valid, idx, 0), 0) // INPUT + 1
        for tile in tle.dsa.pipeline(first, last, num_stages=2):
            start = tile * INPUT
            local = idx - start
            take = valid & (local >= 0) & (local < INPUT)
            tle.dsa.copy(y_ptr + start + offsets, buffer, [tl.minimum(limit - start, INPUT)])
            gathered = tl.gather(tle.dsa.to_tensor(buffer), tl.where(take, local, 0), 0).to(ACC)
            acc += tl.where(take, values * gathered, 0)
    tl.store(result_ptr, tl.sum(acc, 0))


@triton.jit
def _spvv_tle_window_kernel(
    output, values, dense, indices, bounds, limit, WINDOW: tl.constexpr, BLOCK: tl.constexpr,
):
    offsets = tl.arange(0, WINDOW)
    lanes = tl.arange(0, BLOCK)
    buffer = tle.dsa.alloc([WINDOW], tl.float32, tle.dsa.ascend.UB)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for tile in tle.dsa.pipeline(0, tl.cdiv(limit, WINDOW), num_stages=2):
        start = tile * WINDOW
        positions = tl.load(bounds + tile) + lanes
        valid = positions < tl.load(bounds + tile + 1)
        index = tl.load(indices + positions, valid, start) - start
        coeff = tl.load(values + positions, valid, 0)
        tle.dsa.copy(dense + start + offsets, buffer, [tl.minimum(limit - start, WINDOW)])
        rhs = tl.gather(tle.dsa.to_tensor(buffer), index, 0)
        acc += tl.where(valid, coeff * rhs, 0.)
    tl.store(output, tl.sum(acc, 0))


@triton.jit
def _spvv_complex_kernel(
    part_re_ptr, part_im_ptr, x_ri_ptr, y_ri_ptr, idx_ptr, nnz,
    CONJ: tl.constexpr, BLOCK: tl.constexpr, PACKED: tl.constexpr = False,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < nnz
    idx = tl.load(idx_ptr + offs, mask=mask, other=0)
    xr = tl.load(x_ri_ptr + 2 * offs, mask=mask, other=0.0)
    xi = tl.load(x_ri_ptr + 2 * offs + 1, mask=mask, other=0.0)
    if CONJ:
        xi = -xi
    yr = tl.load(y_ri_ptr + 2 * idx, mask=mask, other=0.0)
    yi = tl.load(y_ri_ptr + 2 * idx + 1, mask=mask, other=0.0)
    pos = 2 * pid if PACKED else pid
    tl.store(part_re_ptr + pos, tl.sum(xr * yr - xi * yi, axis=0))
    tl.store(part_im_ptr + pos + (1 if PACKED else 0), tl.sum(xr * yi + xi * yr, axis=0))


@triton.jit
def _spvv_complex_finalize(P, Y, N, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    real = tl.load(P + 2 * offsets, offsets < N, other=0.)
    imag = tl.load(P + 2 * offsets + 1, offsets < N, other=0.)
    tl.store(Y, tl.sum(real, 0))
    tl.store(Y + 1, tl.sum(imag, 0))


@triton.jit
def _spvv_reduce_real(P, Y, N, BLOCK: tl.constexpr, FINAL: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(P + offsets, offsets < N, other=0)
    total = tl.sum(values, 0)
    if FINAL:
        tl.store(Y, total)
    else:
        tl.store(Y + tl.program_id(0), total)


@triton.jit
def _spvv_reduce_complex(P, Y, N, BLOCK: tl.constexpr, FINAL: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    real = tl.load(P + 2 * offsets, offsets < N, other=0.)
    imag = tl.load(P + 2 * offsets + 1, offsets < N, other=0.)
    real_total = tl.sum(real, 0)
    imag_total = tl.sum(imag, 0)
    if FINAL:
        tl.store(Y, real_total)
        tl.store(Y + 1, imag_total)
    else:
        tl.store(Y + 2 * tl.program_id(0), real_total)
        tl.store(Y + 2 * tl.program_id(0) + 1, imag_total)


def _triton_spvv(values, indices, y, op, compute, sorted_indices=False):
    nnz = values.numel()
    n_parts = max(1, triton.cdiv(nnz, _VECTOR_BLOCK))
    result = torch.empty((), dtype=compute, device=y.device)
    if _is_ascend_runtime():
        from ._ascend_index_copy import _run_kernel

        def launch(kernel, blocks, tensors, scalars, constants):
            _run_kernel(kernel, blocks, tensors, scalars, constants)
    else:
        def launch(kernel, blocks, tensors, scalars, constants):
            kernel[(blocks,)](*tensors, *scalars, *constants)

    complex_compute = _is_complex_dtype(compute)
    if complex_compute:
        result_pair = torch.view_as_real(result)
        if n_parts == 1:
            partial = result_pair
        else:
            partial = torch.empty((n_parts, 2), dtype=_real_dtype(compute), device=y.device)
        launch(
            _spvv_complex_kernel,
            n_parts,
            (partial, partial, torch.view_as_real(values).reshape(-1),
             torch.view_as_real(y).reshape(-1), indices),
            (nnz,),
            (op == "conj", _VECTOR_BLOCK, True),
        )
        if n_parts > 1:
            current, count = partial, n_parts
            while count > _VECTOR_BLOCK:
                next_count = triton.cdiv(count, _VECTOR_BLOCK)
                reduced = torch.empty((next_count, 2), dtype=_real_dtype(compute), device=y.device)
                launch(
                    _spvv_reduce_complex, next_count, (current, reduced), (count,),
                    (_VECTOR_BLOCK, False),
                )
                current, count = reduced, next_count
            launch(
                _spvv_reduce_complex, 1, (current, result_pair), (count,),
                (triton.next_power_of_2(count), True),
            )
    else:
        if n_parts == 1:
            partial = result
        else:
            partial = torch.empty((n_parts,), dtype=compute, device=y.device)
        acc = {torch.int32: tl.int32, torch.float64: tl.float64}.get(compute, tl.float32)
        if sorted_indices:
            launch(
                _spvv_tle_real_kernel, n_parts, (partial, values, y, indices),
                (nnz, y.numel()), (acc, _SPVV_TLE_INPUT, _VECTOR_BLOCK),
            )
        else:
            launch(
                _spvv_real_kernel, n_parts, (partial, values, y, indices), (nnz,),
                (acc, _VECTOR_BLOCK),
            )
        if n_parts > 1:
            current, count = partial, n_parts
            while count > _VECTOR_BLOCK:
                next_count = triton.cdiv(count, _VECTOR_BLOCK)
                reduced = torch.empty((next_count,), dtype=compute, device=y.device)
                launch(
                    _spvv_reduce_real, next_count, (current, reduced), (count,),
                    (_VECTOR_BLOCK, False),
                )
                current, count = reduced, next_count
            launch(
                _spvv_reduce_real, 1, (current, result), (count,),
                (triton.next_power_of_2(count), True),
            )
    return result


def _torch_spvv(values, indices, y, op, compute=None):
    compute = compute or _vector_compute_dtype(values.dtype)
    idx = indices.to(torch.int64)
    if _is_complex_dtype(compute):
        if _is_ascend_runtime():
            gathered = y.index_select(0, idx)
            lhs = values.conj() if op == "conj" else values
            return (lhs * gathered).sum()
        # Real-plane gathers and sums: no complex index/sum kernel needed.
        x_ri = torch.view_as_real(values)
        y_ri = torch.view_as_real(y).index_select(0, idx)
        xr, xi = x_ri[:, 0], x_ri[:, 1]
        if op == "conj":
            xi = -xi
        yr, yi = y_ri[:, 0], y_ri[:, 1]
        return torch.complex((xr * yr - xi * yi).sum(), (xr * yi + xi * yr).sum())
    gathered = y.index_select(0, idx).to(compute)
    lhs = values.to(compute)
    if _is_ascend_runtime() and compute == torch.float32:
        return torch.dot(lhs, gathered)
    return (lhs * gathered).sum(dtype=compute)


def _spvv_use_single_tle_tile(values, indices, dense):
    """Keep the complete dot on one vector core when the dense span is short."""
    nnz = values.numel()
    return (
        _SPVV_TLE_AVAILABLE and dense.dtype in _SPVV_TLE_REAL_DTYPES
        and _VECTOR_BLOCK <= nnz <= 4096 and 0 < dense.numel() <= nnz * 32
        and not (values.is_neg() or indices.is_neg() or dense.is_neg())
        and dense.data_ptr() % 32 == 0
    )


def _spvv_tle_scalar(kernel, values, indices, dense, nnz, compute, window, block):
    from ._ascend_index_copy import _run_kernel

    result = torch.empty((), dtype=compute, device=dense.device)
    acc = tl.int32 if compute == torch.int32 else tl.float32
    _run_kernel(kernel, 1, (result, values, dense, indices), (nnz, dense.numel()), (acc, window, block))
    return result


def _run_prepared_spvv(prepared, y):
    if y.device != prepared.device or y.dtype != prepared.value_dtype:
        raise ValueError("y must match the prepared SpVV operands")
    if y.ndim != 1:
        raise ValueError("y must be a 1D vector")
    values = prepared.compute_values
    if prepared.compute_dtype not in (torch.float64, torch.complex128):
        dense = y.contiguous()
        if _spvv_use_single_tle_tile(values, prepared.indices, dense):
            return _spvv_tle_scalar(
                _spvv_tle_real_kernel, values, prepared.indices, dense, prepared.nnz,
                prepared.compute_dtype, _SPVV_TLE_SINGLE_INPUT, triton.next_power_of_2(prepared.nnz),
            )
        if prepared.sorted_operands is not None:
            index_version, value_version, size, sorted_indices, sorted_values = prepared.sorted_operands
            if (y.numel() == size and not y.is_neg() and dense.data_ptr() % 32 == 0
                    and prepared.indices._version == index_version and values._version == value_version):
                if prepared.dense_windows is not None:
                    from ._ascend_index_copy import _run_kernel

                    bounds, block = prepared.dense_windows
                    output = torch.empty((), dtype=torch.float32, device=dense.device)
                    _run_kernel(
                        _spvv_tle_window_kernel, 1, (output, sorted_values, dense, sorted_indices, bounds),
                        (size,), (_SPVV_TLE_INPUT, block),
                    )
                    return output
                if dense.dtype in _SPVV_TLE_REAL_DTYPES:
                    return _spvv_tle_scalar(
                        _spvv_tle_stream_kernel, sorted_values, sorted_indices, dense, prepared.nnz,
                        prepared.compute_dtype, _SPVV_TLE_INPUT, _SPVV_TLE_STREAM_BLOCK,
                    )
                return _triton_spvv(
                    sorted_values, sorted_indices, dense, prepared.op, prepared.compute_dtype, sorted_indices=True,
                )
        return _triton_spvv(values, prepared.indices, dense, prepared.op, prepared.compute_dtype)
    gathered = y.index_select(0, prepared.indices)
    lhs = values.conj() if prepared.op == "conj" and values.is_complex() else values
    return (lhs * gathered.to(prepared.compute_dtype)).sum(dtype=prepared.compute_dtype)


def flagsparse_spvv(
    values=None,
    indices=None,
    y=None,
    op="non",
    return_time=False,
    *,
    validate=True,
    prepared=None,
    out_dtype=None,
):
    """Sparse-dense dot product ``sum(op(x)[k] * y[indices[k]])`` (``cusparseSpVV``).

    ``op`` is ``"non"`` or ``"conj"``. Returns a 0-d tensor of the compute dtype:
    float32 for float16/bfloat16, int32 for int8, otherwise the value dtype.
    ``out_dtype=torch.float32`` selects int8's other cuSPARSE result type; a
    prepared plan carries the one it was prepared with.
    ``validate=False`` skips the index range check (a host sync).
    """
    if _is_rocm_runtime() and prepared is None and not validate and not return_time:
        from ._vector_rocm import try_bound

        result = try_bound("spvv", values, indices, y, (op, out_dtype))
        if result is not None:
            return result
    if (prepared is None and not validate and not return_time
            and _backend_name() == "cuda"):
        from ._vector_cuda import try_spvv

        result = try_spvv(values, indices, y, op, out_dtype)
        if result is not None:
            return result
    if prepared is not None:
        if not _is_ascend_runtime():
            raise ValueError("prepared SpVV is currently supported on Ascend only")
        if not isinstance(prepared, PreparedSpvv):
            raise TypeError("prepared must be a PreparedSpvv")
        if out_dtype is not None and out_dtype != prepared.compute_dtype:
            raise ValueError("out_dtype must match the prepared SpVV plan")
        if values is not None or indices is not None:
            raise ValueError("pass either prepared or values/indices, not both")
        if y is None:
            raise ValueError("y is required when using a prepared SpVV plan")
        if return_time:
            _ACCEL.synchronize()
            t0 = time.perf_counter()
        result = _run_prepared_spvv(prepared, y)
        if return_time:
            _ACCEL.synchronize()
            return result, (time.perf_counter() - t0) * 1000.0
        return result
    if any(v is None for v in (values, indices, y)):
        raise ValueError("values, indices and y are required when prepared is not provided")
    op = _normalize_vector_op(op)
    kernel_idx = _validate_sparse_vector(
        values, indices, y, SPVV_VALUE_DTYPES, "spvv", check_range=validate
    )
    values = values.contiguous()
    y = y.contiguous()
    compute = _spvv_compute_dtype(values.dtype, out_dtype)
    t0 = None
    if return_time:
        _ACCEL.synchronize()
        t0 = time.perf_counter()
    # CUDA reads live operands and reduces deterministically into a fresh scalar.
    if _backend_name() == "cuda" and values.device.type == "cuda":
        from ._vector_cuda import spvv

        result = spvv(values, kernel_idx, y, op == "conj", compute)
    # MUSA half dots use one/two deterministic Triton reductions with FP32 output.
    elif _is_mthreads_runtime() and values.dtype == torch.float16:
        from ._vector_musa import spvv_half

        result = spvv_half(values, kernel_idx, y)
    elif _is_mthreads_runtime() and values.dtype == torch.int8:
        from ._vector_musa import spvv_int8

        result = spvv_int8(values, kernel_idx, y, compute)
    elif (
        _is_maca_runtime()
        and values.numel() <= 65536
        and (
            values.dtype in (torch.float32, torch.complex64)
            or (
                values.numel() > 4096
                and values.dtype in (torch.float16, torch.int8)
                and compute == torch.float32
            )
        )
    ):
        # MACA's gather plus native vector dot avoids the slow multi-program
        # Triton reduction path for these launch-bound sparse-vector sizes.
        gathered = y.index_select(0, kernel_idx).to(compute)
        lhs = values.to(compute)
        if _is_complex_dtype(compute):
            result = torch.vdot(lhs, gathered) if op == "conj" else torch.dot(lhs, gathered)
        else:
            result = torch.dot(lhs, gathered)
    elif (
        _is_maca_runtime()
        and values.numel() <= 4096
        and values.dtype in (torch.float16, torch.int8)
        and compute == torch.float32
    ):
        from ._vector_maca import spvv_small

        result = spvv_small(values, kernel_idx, y)
    elif (_is_rocm_runtime() and values.numel() <= 65536
          and values.dtype in (torch.float16, torch.int8, torch.float32, torch.complex64)):
        from ._vector_rocm import spvv

        result = spvv(values, kernel_idx, y, op == "conj", compute, out_dtype)
    elif _is_rocm_runtime() and values.dtype in (torch.float16, torch.complex64, torch.int8):
        # Match the native ROCm baseline for launch-bound reductions; complex
        # real-plane fallbacks would need two additional reduction launches.
        idx = kernel_idx.to(torch.int64)
        rhs = y.index_select(0, idx).to(compute)
        lhs = values.to(compute)
        if values.dtype == torch.complex64:
            # vdot fuses the complex multiply and reduction into one device
            # reduction; unlike ``(conj(x) * y).sum()`` it avoids a temporary.
            result = torch.vdot(lhs, rhs) if op == "conj" else torch.dot(lhs, rhs)
        elif values.dtype == torch.int8:
            result = (lhs * rhs).sum(dtype=compute)
        else:
            result = torch.dot(lhs, rhs)
    elif _is_ascend_runtime():
        result = (_torch_spvv(values, kernel_idx, y, op, compute)
                  if compute in (torch.float64, torch.complex128)
                  else _triton_spvv(values, kernel_idx, y, op, compute))
    else:
        nnz = values.numel()
        n_parts = max(1, triton.cdiv(nnz, _VECTOR_BLOCK))
        real = _real_dtype(compute)
        # MACA benefits from the same packed real/imaginary partial layout as
        # CUDA: one reduction kernel replaces two independent ``Tensor.sum``
        # launches and avoids a temporary complex construction.  Keep this
        # opt-in backend-specific because other Triton targets have different
        # complex lowering behavior.
        if (
            _is_complex_dtype(compute)
            and (
                _backend_name() == "cuda"
                or _is_maca_runtime()
                or _is_iluvatar_runtime()
            )
            and n_parts <= 1024
        ):
            result = torch.empty((), dtype=compute, device=y.device)
            target = torch.view_as_real(result)
            if not nnz:
                result.zero_()
            else:
                part = target if n_parts == 1 else torch.empty((n_parts, 2), dtype=real, device=y.device)
                _spvv_complex_kernel[(n_parts,)](
                    part, part, torch.view_as_real(values), torch.view_as_real(y),
                    kernel_idx, nnz, CONJ=(op == "conj"), BLOCK=_VECTOR_BLOCK, PACKED=True)
                if n_parts > 1:
                    _spvv_complex_finalize[(1,)](part, target, n_parts,
                                                BLOCK=triton.next_power_of_2(n_parts))
        elif _is_complex_dtype(compute):
            # Each program writes its own slot; only the nnz == 0 case needs zeros.
            alloc = torch.empty if nnz else torch.zeros
            part_re = alloc(n_parts, dtype=real, device=y.device)
            part_im = alloc(n_parts, dtype=real, device=y.device)
            if nnz:
                _spvv_complex_kernel[(n_parts,)](
                    part_re, part_im,
                    torch.view_as_real(values).reshape(-1),
                    torch.view_as_real(y).reshape(-1),
                    kernel_idx, nnz, CONJ=(op == "conj"), BLOCK=_VECTOR_BLOCK,
                )
            result = torch.complex(part_re.sum(), part_im.sum())
        else:
            # ``op="conj"`` on real data is the identity, as in cuSPARSE.
            part = (torch.empty if nnz else torch.zeros)(n_parts, dtype=compute, device=y.device)
            if nnz:
                acc = {torch.int32: tl.int32, torch.float64: tl.float64}.get(compute, tl.float32)
                _spvv_real_kernel[(n_parts,)](
                    part, values, y, kernel_idx, nnz, ACC=acc, BLOCK=_VECTOR_BLOCK
                )
            result = part.sum(dtype=compute)
    if return_time:
        _ACCEL.synchronize()
        return result, (time.perf_counter() - t0) * 1000.0
    return result
