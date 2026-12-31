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

"""CSR SpMV: fixed native algorithms and per-invocation GPU execution plans."""

from ._common import *

import os
import triton
import triton.language as tl
from copy import copy, deepcopy
from contextlib import nullcontext
from dataclasses import asdict
from . import _common as _common_mod
from . import _spmv_csr_config as _csr_config
from . import mixed_spmx as _mixed_spmx

_csr_config.set_known_backends(spec.name for spec in _common_mod.backend_specs())

SPMV_CSR_NEW_ALGORITHMS = (
    "row_tile",
    "row_vector",
    "row_split_reduce",
    "row_adaptive_split",
)
SPMV_CSR_SUPPORTED_ALGORITHMS = _csr_config.ALGORITHMS
SPMV_CSR_NEW_VALUE_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
    torch.complex64,
    torch.complex128,
)
SPMV_CSR_NEW_OPS = ("non", "trans", "conj")

SUPPORTED_SPMV_VALUE_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
    torch.complex64,
    torch.complex128,
)


def _ascend_csr_row_ids(indptr, n_rows, *, cache=True):
    return _csr_row_ids_torch(indptr, n_rows, cache=cache)


def _ascend_csr_version(tensor):
    try:
        return tensor._version
    except RuntimeError:
        return None


def _refresh_ascend_csr_state(prepared):
    versions = tuple(_ascend_csr_version(tensor) for tensor in (
        prepared.data, prepared.kernel_indices, prepared.kernel_indptr
    ))
    state = prepared.ascend_state
    if state is not None and state["versions"] == versions:
        return state
    if state is None or state["versions"][1:] != versions[1:]:
        row_lengths = prepared.kernel_indptr[1:] - prepared.kernel_indptr[:-1]
        max_row_nnz = int(row_lengths.max().item()) if prepared.n_rows else 0
        prepared.row_lengths = row_lengths
        prepared.max_row_nnz = max_row_nnz
        state = {
            "rows": _ascend_csr_row_ids(prepared.kernel_indptr, prepared.n_rows, cache=False),
            "cols": prepared.kernel_indices.to(torch.int64).contiguous(),
            "rhs": None,
            "max_row_nnz": max_row_nnz,
        }
        prepared.ascend_state = state
    compute = torch.float32 if prepared.data.dtype in (torch.float16, torch.bfloat16) else prepared.data.dtype
    state["values"] = prepared.data.to(compute).contiguous()
    state["versions"] = versions
    return state


def _triton_ascend_spmv_csr_short(prepared, x, out=None):
    from ._spmv_csr_ascend_tle import run_short_fp32

    return run_short_fp32(prepared, x, out=out)


SPMV_OP_NON = 0
SPMV_OP_TRANS = 1
SPMV_OP_CONJ_TRANS = 2
SPMV_OP_NAMES = {
    SPMV_OP_NON: "non",
    SPMV_OP_TRANS: "trans",
    SPMV_OP_CONJ_TRANS: "conj",
}
_SPMV_OP_NAME_TO_CODE = {name: code for code, name in SPMV_OP_NAMES.items()}


def _normalize_spmv_op(op=None, transpose=False):
    if op is None:
        return SPMV_OP_TRANS if bool(transpose) else SPMV_OP_NON
    if isinstance(op, str):
        token = op.strip().lower()
        if token not in _SPMV_OP_NAME_TO_CODE:
            raise ValueError("op must be one of: 0=non, 1=trans, 2=conj")
        return _SPMV_OP_NAME_TO_CODE[token]
    try:
        op_code = int(op)
    except (TypeError, ValueError) as exc:
        raise ValueError("op must be one of: 0=non, 1=trans, 2=conj") from exc
    if op_code not in SPMV_OP_NAMES:
        raise ValueError("op must be one of: 0=non, 1=trans, 2=conj")
    return op_code


def _spmv_op_to_name(op):
    op_code = _normalize_spmv_op(op)
    return SPMV_OP_NAMES[op_code]


def _spmv_op_transposes(op):
    return _normalize_spmv_op(op) in (SPMV_OP_TRANS, SPMV_OP_CONJ_TRANS)


class PreparedCsrSpmv:
    """Cached CSR metadata for repeated SpMV calls on the same sparse matrix."""

    __slots__ = (
        "data",
        "kernel_indices",
        "kernel_indptr",
        "shape",
        "n_rows",
        "n_cols",
        "block_nnz",
        "max_segments",
        "opt_max_segments",
        "row_lengths",
        "max_row_nnz",
        "opt_buckets",
        "supports_opt",
        "transpose",
        "transpose_plan",
        "non_gather_plan",
        "iluvatar_c32_nnz_plan",
        "iluvatar_f32_row_tile",
        "op",
        "index_fallback_policy",
        "index_fallback_applied",
        "index_fallback_reason",
        "_baseline_compute_dtype",
        "_baseline_data",
        "alg_requested",
        "alg",
        "config",
        "config_source",
        "backend_caps",
        "config_rejections",
        "ascend_state",
    ) + (("rocm_nnz_plan",) if _is_rocm_runtime() else ())

    def __init__(
        self,
        data,
        kernel_indices,
        kernel_indptr,
        shape,
        n_rows,
        n_cols,
        block_nnz,
        max_segments,
        max_row_nnz,
        opt_buckets=None,
        opt_max_segments=None,
        row_lengths=None,
        transpose=False,
        op=None,
        index_fallback_policy="auto",
        index_fallback_applied=False,
        index_fallback_reason=None,
    ):
        self.data = data
        self.kernel_indices = kernel_indices
        self.kernel_indptr = kernel_indptr
        self.shape = (int(shape[0]), int(shape[1]))
        self.n_rows = n_rows
        self.n_cols = n_cols
        self.block_nnz = block_nnz
        self.max_segments = max_segments
        self.opt_max_segments = opt_max_segments
        if row_lengths is None:
            row_lengths = kernel_indptr[1:] - kernel_indptr[:-1]
        self.row_lengths = row_lengths
        self.max_row_nnz = max_row_nnz
        self.opt_buckets = [] if opt_buckets is None else opt_buckets
        self.supports_opt = kernel_indices.dtype == torch.int32
        self.op = _normalize_spmv_op(op, transpose=transpose)
        self.transpose = _spmv_op_transposes(self.op)
        self.transpose_plan = None
        self.non_gather_plan = None
        self.iluvatar_c32_nnz_plan = None
        self.iluvatar_f32_row_tile = None
        self.index_fallback_policy = str(index_fallback_policy).lower()
        self.index_fallback_applied = bool(index_fallback_applied)
        self.index_fallback_reason = index_fallback_reason
        self._baseline_compute_dtype = _spmv_baseline_compute_dtype(data.dtype)
        self._baseline_data = None
        self.alg_requested = "auto"
        self.alg = None
        self.config = {}
        self.config_source = "legacy"
        self.backend_caps = None
        self.config_rejections = []
        self.ascend_state = None
        if _is_ascend_runtime():
            _refresh_ascend_csr_state(self)
        if _is_rocm_runtime():
            self.rocm_nnz_plan = None


def _spmv_baseline_compute_dtype(value_dtype):
    """Select the legacy row-parallel accumulation dtype.

    CoreX 4.4 silently zeroes device-side fp32-to-fp64 conversions. Keeping an
    fp32 input native avoids poisoning the legacy rowpar route on Iluvatar;
    every other runtime retains the higher-precision historical baseline.
    """
    if value_dtype in (torch.float16, torch.bfloat16):
        return torch.float32
    if value_dtype == torch.float32:
        return torch.float32 if _is_iluvatar_runtime() else torch.float64
    return value_dtype


# Performance-first CSR-Vector buckets.  num_warps*32 >= block_size.
# First bucket uses batch_rows>1: one program processes several short rows
# (fewer blocks → better occupancy on graphs with millions of low-degree rows).
_SPMV_OPT_BUCKET_CONFIGS = (
    {
        "max_row_nnz": 64,
        "block_size": 32,
        "num_warps": 1,
        "num_stages": 2,
        "batch_rows": 16,
    },
    {"max_row_nnz": 512, "block_size": 256, "num_warps": 8, "num_stages": 2},
    {"max_row_nnz": 4096, "block_size": 512, "num_warps": 16, "num_stages": 2},
    {"max_row_nnz": None, "block_size": 1024, "num_warps": 32, "num_stages": 3},
)
# fp64: extra row-length tiers + smaller tiles vs f32; batch_rows=4 for short-row kernel.
_SPMV_OPT_BUCKET_CONFIGS_FP64 = (
    {
        "max_row_nnz": 64,
        "block_size": 32,
        "num_warps": 1,
        "num_stages": 2,
        "batch_rows": 4,
    },
    {"max_row_nnz": 256, "block_size": 64, "num_warps": 2, "num_stages": 2},
    {"max_row_nnz": 2048, "block_size": 128, "num_warps": 4, "num_stages": 2},
    {"max_row_nnz": 8192, "block_size": 256, "num_warps": 8, "num_stages": 2},
    {"max_row_nnz": None, "block_size": 512, "num_warps": 16, "num_stages": 1},
)
# DCU/ROCm bucket tiers: smaller tiles and a num_warps ceiling of 8.
_SPMV_OPT_BUCKET_CONFIGS_HIP = (
    {
        "max_row_nnz": 64,
        "block_size": 32,
        "num_warps": 1,
        "num_stages": 2,
        "batch_rows": 16,
    },
    {"max_row_nnz": 512, "block_size": 256, "num_warps": 8, "num_stages": 2},
    {"max_row_nnz": 4096, "block_size": 512, "num_warps": 8, "num_stages": 1},
    {"max_row_nnz": None, "block_size": 512, "num_warps": 8, "num_stages": 1},
)
_SPMV_OPT_BUCKET_CONFIGS_HIP_FP64 = (
    {
        "max_row_nnz": 64,
        "block_size": 32,
        "num_warps": 1,
        "num_stages": 2,
        "batch_rows": 4,
    },
    {"max_row_nnz": 256, "block_size": 64, "num_warps": 2, "num_stages": 2},
    {"max_row_nnz": 2048, "block_size": 256, "num_warps": 4, "num_stages": 2},
    {"max_row_nnz": 8192, "block_size": 512, "num_warps": 8, "num_stages": 1},
    {"max_row_nnz": None, "block_size": 512, "num_warps": 8, "num_stages": 1},
)


_SPMV_OPT_ACC_MODES = ("fast", "mixed", "accurate")


@triton.jit
def _spmv_seg_add(row_a, val_a, row_b, val_b):
    """Associative combine for a segmented (per-row) inclusive sum."""
    return row_b, val_b + tl.where(row_a == row_b, val_a, val_b - val_b)


def _normalize_spmv_opt_device_props(device):
    props = _ACCEL.get_device_properties(device)
    device_name = str(getattr(props, "name", "cuda"))
    name_lower = device_name.lower()
    # Package-wide probe first (so FLAGSPARSE_BACKEND reaches here), then the
    # device-name fallback for ROCm builds that do not set torch.version.hip.
    is_hip = _is_rocm_runtime() or any(
        token in name_lower for token in ("dcu", "hygon", "rocm", "amd")
    )
    warp_size = int(getattr(props, "warp_size", 64 if is_hip else 32) or 32)
    max_threads_per_block = int(getattr(props, "max_threads_per_block", 1024) or 1024)
    max_threads_per_mp = int(
        getattr(props, "max_threads_per_multi_processor", max_threads_per_block)
        or max_threads_per_block
    )
    return {
        # Only "hip" changes bucket tiers today; the other names are reported
        # faithfully so a future backend can branch without another rename.
        "backend": (
            "hip"
            if is_hip
            else (
                "metax"
                if _is_maca_runtime()
                else "iluvatar"
                if _is_iluvatar_runtime()
                else (
                    "mthreads"
                    if _is_mthreads_runtime()
                    else ("ascend" if _is_ascend_runtime() else "cuda")
                )
            )
        ),
        "device_name": device_name,
        "warp_size": max(1, warp_size),
        "max_threads_per_block": max(32, max_threads_per_block),
        "max_threads_per_mp": max(32, max_threads_per_mp),
    }


def _spmv_opt_bucket_configs(dtype, device_props):
    if device_props["backend"] == "hip":
        return (
            _SPMV_OPT_BUCKET_CONFIGS_HIP_FP64
            if dtype == torch.float64
            else _SPMV_OPT_BUCKET_CONFIGS_HIP
        )
    return (
        _SPMV_OPT_BUCKET_CONFIGS_FP64
        if dtype == torch.float64
        else _SPMV_OPT_BUCKET_CONFIGS
    )


def _clip_spmv_opt_launch_spec(spec, device_props):
    spec = dict(spec)
    warp_size = max(1, int(device_props["warp_size"]))
    max_warps_by_block = max(1, int(device_props["max_threads_per_block"]) // warp_size)
    max_warps_by_mp = max(1, int(device_props["max_threads_per_mp"]) // warp_size)
    max_supported = min(max_warps_by_block, max_warps_by_mp)
    if device_props["backend"] == "hip":
        max_supported = min(max_supported, 8)
        spec["block_size"] = min(int(spec["block_size"]), 512)
    if (
        device_props["backend"] == "metax"
        and "c550" in device_props.get("device_name", "").lower()
    ):
        # Triton uses 64-lane waves and caps a C550 workgroup at 512 threads.
        max_supported = min(max_supported, 8)
    spec["num_warps"] = max(1, min(int(spec["num_warps"]), max_supported))
    spec["num_stages"] = max(1, int(spec["num_stages"]))
    return spec


# ── DCU/ROCm row-parallel SpMV ──────────────────────────────────────
# One program per row with an in-row segment loop. This is the DCU branch's
# kernel; CUDA keeps the nnz-partitioned segbin path below. Selected by
# _spmv_csr_default_backend().


@triton.jit
def _spmv_csr_real_kernel(
    data_ptr,
    indices_ptr,
    indptr_ptr,
    x_ptr,
    y_ptr,
    alpha,
    beta,
    n_rows,
    BLOCK_NNZ: tl.constexpr,
    MAX_SEGMENTS: tl.constexpr,
    HAS_BETA: tl.constexpr,
    XPU_COMPAT: tl.constexpr,
):
    """y = alpha * A @ x + beta * y.

    ``alpha``/``beta`` exist so the C API can express cuSPARSE's SpMV in one
    launch; this module's own callers pass 1 and 0, for which the generated code
    is the plain ``y = A @ x`` it has always been.  Keeping them here rather than
    in a second copy of the kernel is deliberate -- the C++ dispatch layer
    re-exports THIS function, so there is exactly one kernel to tune or fix.

    ``HAS_BETA`` is constexpr because cuSPARSE defines beta == 0 as "ignore y":
    reading an uninitialised output would turn into NaN through 0 * NaN.
    """
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    start = tl.load(indptr_ptr + row).to(tl.int64)
    end = tl.load(indptr_ptr + row + 1).to(tl.int64)
    acc = tl.load(data_ptr + start, mask=start < end, other=0.0) * 0
    for seg in range(MAX_SEGMENTS):
        idx = start + seg * BLOCK_NNZ
        offsets = idx + tl.arange(0, BLOCK_NNZ)
        mask = offsets < end
        a = tl.load(data_ptr + offsets, mask=mask, other=0.0)
        col = tl.load(indices_ptr + offsets, mask=mask, other=0).to(tl.int64)
        x_vals = tl.load(x_ptr + col, mask=mask, other=0.0)
        if XPU_COMPAT:
            # Masked loads already contribute zero. XPU's UnrollControl pass
            # rejects the scalar/tensor type join emitted by tl.where here.
            part = a * x_vals
        else:
            part = tl.where(mask, a * x_vals, 0.0)
        acc = acc + tl.sum(part)
    out = alpha * acc
    if HAS_BETA:
        out = out + beta * tl.load(y_ptr + row)
    tl.store(y_ptr + row, out)


@triton.jit
def _spmv_csr_complex_kernel(
    data_ri_ptr,
    indices_ptr,
    indptr_ptr,
    x_ri_ptr,
    y_ri_ptr,
    alpha_re,
    alpha_im,
    beta_re,
    beta_im,
    n_rows,
    BLOCK_NNZ: tl.constexpr,
    MAX_SEGMENTS: tl.constexpr,
    HAS_BETA: tl.constexpr,
    XPU_COMPAT: tl.constexpr,
):
    """y = alpha * A @ x + beta * y, with complex alpha/beta.

    Complex counterpart of _spmv_csr_real_kernel and added for the same reason:
    the C API expresses cuSPARSE's SpMV in one launch. This module's callers pass
    alpha = 1 + 0j and beta = 0, which folds back to the plain product.

    Triton has no complex type, so the scalars arrive split into real and
    imaginary components of the interleaved buffers' element dtype -- the same
    representation the operands themselves use.
    """
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    start = tl.load(indptr_ptr + row).to(tl.int64)
    end = tl.load(indptr_ptr + row + 1).to(tl.int64)
    acc_re = tl.load(data_ri_ptr + start * 2, mask=start < end, other=0.0) * 0
    acc_im = tl.load(data_ri_ptr + start * 2 + 1, mask=start < end, other=0.0) * 0
    for seg in range(MAX_SEGMENTS):
        idx = start + seg * BLOCK_NNZ
        offsets = idx + tl.arange(0, BLOCK_NNZ)
        mask = offsets < end
        a_re = tl.load(data_ri_ptr + offsets * 2, mask=mask, other=0.0)
        a_im = tl.load(data_ri_ptr + offsets * 2 + 1, mask=mask, other=0.0)
        col = tl.load(indices_ptr + offsets, mask=mask, other=0).to(tl.int64)
        x_re = tl.load(x_ri_ptr + col * 2, mask=mask, other=0.0)
        x_im = tl.load(x_ri_ptr + col * 2 + 1, mask=mask, other=0.0)
        if XPU_COMPAT:
            # The masked loads above already zero inactive lanes. Avoid the
            # select emitted by tl.where, which XPU cannot legalize here.
            prod_re = a_re * x_re - a_im * x_im
            prod_im = a_re * x_im + a_im * x_re
        else:
            prod_re = tl.where(mask, a_re * x_re - a_im * x_im, 0.0)
            prod_im = tl.where(mask, a_re * x_im + a_im * x_re, 0.0)
        acc_re = acc_re + tl.sum(prod_re)
        acc_im = acc_im + tl.sum(prod_im)
    out_re = alpha_re * acc_re - alpha_im * acc_im
    out_im = alpha_re * acc_im + alpha_im * acc_re
    if HAS_BETA:
        prev_re = tl.load(y_ri_ptr + row * 2)
        prev_im = tl.load(y_ri_ptr + row * 2 + 1)
        out_re = out_re + beta_re * prev_re - beta_im * prev_im
        out_im = out_im + beta_re * prev_im + beta_im * prev_re
    tl.store(y_ri_ptr + row * 2, out_re)
    tl.store(y_ri_ptr + row * 2 + 1, out_im)


@triton.jit
def _spmv_csr_complex_row_tile_kernel(
    data_ri_ptr,
    indices_ptr,
    indptr_ptr,
    x_ri_ptr,
    y_ri_ptr,
    n_rows,
    ROWS: tl.constexpr,
    BLOCK_NNZ: tl.constexpr,
):
    """Compute several CSR rows per program using interleaved complex values."""
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    row_mask = rows < n_rows
    starts = tl.load(indptr_ptr + rows, mask=row_mask, other=0).to(tl.int64)
    ends = tl.load(indptr_ptr + rows + 1, mask=row_mask, other=0).to(tl.int64)
    max_length = tl.max(ends - starts, axis=0)
    lanes = tl.arange(0, BLOCK_NNZ)
    acc_re = tl.zeros((ROWS, BLOCK_NNZ), dtype=tl.float32)
    acc_im = tl.zeros((ROWS, BLOCK_NNZ), dtype=tl.float32)
    for offset in range(0, max_length, BLOCK_NNZ):
        positions = starts[:, None] + offset + lanes[None, :]
        valid = row_mask[:, None] & (positions < ends[:, None])
        columns = tl.load(
            indices_ptr + positions, mask=valid, other=0, cache_modifier=".cg"
        ).to(tl.int64)
        value_re = tl.load(
            data_ri_ptr + positions * 2,
            mask=valid,
            other=0.0,
            cache_modifier=".cg",
        ).to(tl.float32)
        value_im = tl.load(
            data_ri_ptr + positions * 2 + 1,
            mask=valid,
            other=0.0,
            cache_modifier=".cg",
        ).to(tl.float32)
        vector_re = tl.load(
            x_ri_ptr + columns * 2,
            mask=valid,
            other=0.0,
            cache_modifier=".ca",
        ).to(tl.float32)
        vector_im = tl.load(
            x_ri_ptr + columns * 2 + 1,
            mask=valid,
            other=0.0,
            cache_modifier=".ca",
        ).to(tl.float32)
        acc_re += value_re * vector_re - value_im * vector_im
        acc_im += value_re * vector_im + value_im * vector_re
    result_re = tl.sum(acc_re, axis=1)
    result_im = tl.sum(acc_im, axis=1)
    tl.store(y_ri_ptr + rows * 2, result_re, mask=row_mask)
    tl.store(y_ri_ptr + rows * 2 + 1, result_im, mask=row_mask)


# ── Optimised SpMV (CSR-Vector, perf-oriented, no CuPy) ─────────────


@triton.jit
def _spmv_csr_segbin_kernel(
    data_ptr,
    indices_ptr,
    indptr_ptr,
    x_ptr,
    y_ptr,
    nnz,
    n_rows,
    STEPS: tl.constexpr,
    ACC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Preprocessing-free, load-balanced CSR SpMV.

    Each program owns a fixed BLOCK-sized run of nonzeros (balanced regardless of
    the row-length distribution). The row of each nonzero is found in-kernel by an
    upper-bound binary search on indptr (no per-nonzero row-id array). A segmented
    inclusive scan sums products belonging to the same row within the tile, so
    each row-run contributes with a single atomic add — bounding atomic contention
    even for very dense rows. y must be pre-zeroed and typed as the accumulator."""
    pid = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, BLOCK)
    offs = pid * BLOCK + lane
    mask = offs < nnz
    # row = max r such that indptr[r] <= offs (upper-bound binary search).
    lo = tl.zeros((BLOCK,), dtype=tl.int64)
    hi = tl.full((BLOCK,), n_rows, dtype=tl.int64)
    for _ in tl.static_range(STEPS):
        mid = (lo + hi + 1) // 2
        v = tl.load(indptr_ptr + mid, mask=mask, other=0)
        take = v <= offs
        lo = tl.where(take, mid, lo)
        hi = tl.where(take, hi, mid - 1)
    row = lo
    a = tl.load(data_ptr + offs, mask=mask, other=0.0)
    col = tl.load(indices_ptr + offs, mask=mask, other=0).to(tl.int64)
    xv = tl.load(x_ptr + col, mask=mask, other=0.0)
    prod = a.to(ACC) * xv.to(ACC)
    _, seg = tl.associative_scan((row, prod), axis=0, combine_fn=_spmv_seg_add)
    # Flush a row-run's partial sum at its last nonzero within this tile (either
    # the row genuinely ends here, or the tile ends; a row spanning tiles is
    # summed across tiles by the atomics).
    row_end = tl.load(indptr_ptr + row + 1, mask=mask, other=0) - 1
    is_bnd = mask & ((offs == row_end) | (lane == BLOCK - 1))
    tl.atomic_add(y_ptr + row, tl.where(is_bnd, seg, seg - seg), mask=is_bnd)


@triton.jit
def _spmv_seg_add_complex(row_a, re_a, im_a, row_b, re_b, im_b):
    """Associative combine for a segmented (per-row) inclusive complex sum."""
    same = row_a == row_b
    zero = re_b - re_b
    return row_b, re_b + tl.where(same, re_a, zero), im_b + tl.where(same, im_a, zero)


@triton.jit
def _spmv_csr_complex_segbin_kernel(
    data_ri_ptr,
    indices_ptr,
    indptr_ptr,
    x_ri_ptr,
    y_ri_ptr,
    nnz,
    n_rows,
    STEPS: tl.constexpr,
    ACC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Complex counterpart of _spmv_csr_segbin_kernel. Values are stored as
    interleaved real/imag pairs; each nonzero's row is found by binary search and
    a segmented inclusive scan over (row, re, im) bounds atomic contention on
    dense rows. y (interleaved) must be pre-zeroed and typed as the accumulator."""
    pid = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, BLOCK)
    offs = pid * BLOCK + lane
    mask = offs < nnz
    lo = tl.zeros((BLOCK,), dtype=tl.int64)
    hi = tl.full((BLOCK,), n_rows, dtype=tl.int64)
    for _ in tl.static_range(STEPS):
        mid = (lo + hi + 1) // 2
        v = tl.load(indptr_ptr + mid, mask=mask, other=0)
        take = v <= offs
        lo = tl.where(take, mid, lo)
        hi = tl.where(take, hi, mid - 1)
    row = lo
    a_re = tl.load(data_ri_ptr + offs * 2, mask=mask, other=0.0).to(ACC)
    a_im = tl.load(data_ri_ptr + offs * 2 + 1, mask=mask, other=0.0).to(ACC)
    col = tl.load(indices_ptr + offs, mask=mask, other=0).to(tl.int64)
    x_re = tl.load(x_ri_ptr + col * 2, mask=mask, other=0.0).to(ACC)
    x_im = tl.load(x_ri_ptr + col * 2 + 1, mask=mask, other=0.0).to(ACC)
    p_re = a_re * x_re - a_im * x_im
    p_im = a_re * x_im + a_im * x_re
    _, s_re, s_im = tl.associative_scan(
        (row, p_re, p_im), axis=0, combine_fn=_spmv_seg_add_complex
    )
    row_end = tl.load(indptr_ptr + row + 1, mask=mask, other=0) - 1
    is_bnd = mask & ((offs == row_end) | (lane == BLOCK - 1))
    zero = s_re - s_re
    tl.atomic_add(y_ri_ptr + row * 2, tl.where(is_bnd, s_re, zero), mask=is_bnd)
    tl.atomic_add(y_ri_ptr + row * 2 + 1, tl.where(is_bnd, s_im, zero), mask=is_bnd)


# ── Optimised SpMV (CSR-Vector, perf-oriented, no CuPy) ─────────────
# fp32 / fp64 native lane accum.  Batched kernel for many short rows per program.


@triton.jit
def _spmv_csr_batched_short_f32(
    data_ptr,
    indices_ptr,
    indptr_ptr,
    x_ptr,
    y_ptr,
    rows_ptr,
    n_bucket_rows,
    BATCH: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    MAX_SEGS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, BLOCK_SIZE)
    for b in range(BATCH):
        ridx = pid * BATCH + b
        active = ridx < n_bucket_rows
        row = tl.load(rows_ptr + ridx, mask=active, other=0)
        start = tl.load(indptr_ptr + row, mask=active, other=0).to(tl.int64)
        end = tl.load(indptr_ptr + row + 1, mask=active, other=0).to(tl.int64)
        acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        for seg in range(MAX_SEGS):
            offs = start + seg * BLOCK_SIZE + lane
            mask = offs < end
            a = tl.load(data_ptr + offs, mask=mask, other=0.0)
            col = tl.load(indices_ptr + offs, mask=mask, other=0).to(tl.int64)
            xv = tl.load(x_ptr + col, mask=mask, other=0.0)
            acc += tl.where(mask, a * xv, 0.0)
        tl.store(y_ptr + row, tl.sum(acc), mask=active)


@triton.jit
def _spmv_csr_batched_short_f64(
    data_ptr,
    indices_ptr,
    indptr_ptr,
    x_ptr,
    y_ptr,
    rows_ptr,
    n_bucket_rows,
    BATCH: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    MAX_SEGS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, BLOCK_SIZE)
    for b in range(BATCH):
        ridx = pid * BATCH + b
        active = ridx < n_bucket_rows
        row = tl.load(rows_ptr + ridx, mask=active, other=0)
        start = tl.load(indptr_ptr + row, mask=active, other=0).to(tl.int64)
        end = tl.load(indptr_ptr + row + 1, mask=active, other=0).to(tl.int64)
        acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float64)
        for seg in range(MAX_SEGS):
            offs = start + seg * BLOCK_SIZE + lane
            mask = offs < end
            a = tl.load(data_ptr + offs, mask=mask, other=0.0)
            col = tl.load(indices_ptr + offs, mask=mask, other=0).to(tl.int64)
            xv = tl.load(x_ptr + col, mask=mask, other=0.0)
            acc += tl.where(mask, a * xv, 0.0)
        tl.store(y_ptr + row, tl.sum(acc), mask=active)


@triton.jit
def _spmv_csr_vector_rows_f32(
    data_ptr,
    indices_ptr,
    indptr_ptr,
    x_ptr,
    y_ptr,
    rows_ptr,
    n_bucket_rows,
    BLOCK_SIZE: tl.constexpr,
    MAX_SEGS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    if pid >= n_bucket_rows:
        return
    row = tl.load(rows_ptr + pid)
    start = tl.load(indptr_ptr + row).to(tl.int64)
    end = tl.load(indptr_ptr + row + 1).to(tl.int64)
    lane = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for seg in range(MAX_SEGS):
        offs = start + seg * BLOCK_SIZE + lane
        mask = offs < end
        a = tl.load(data_ptr + offs, mask=mask, other=0.0)
        col = tl.load(indices_ptr + offs, mask=mask, other=0).to(tl.int64)
        xv = tl.load(x_ptr + col, mask=mask, other=0.0)
        acc = tl.where(mask, acc + a * xv, acc)
    tl.store(y_ptr + row, tl.sum(acc))


@triton.jit
def _spmv_csr_vector_rows_f64(
    data_ptr,
    indices_ptr,
    indptr_ptr,
    x_ptr,
    y_ptr,
    rows_ptr,
    n_bucket_rows,
    BLOCK_SIZE: tl.constexpr,
    MAX_SEGS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    if pid >= n_bucket_rows:
        return
    row = tl.load(rows_ptr + pid)
    start = tl.load(indptr_ptr + row).to(tl.int64)
    end = tl.load(indptr_ptr + row + 1).to(tl.int64)
    lane = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float64)
    for seg in range(MAX_SEGS):
        offs = start + seg * BLOCK_SIZE + lane
        mask = offs < end
        a = tl.load(data_ptr + offs, mask=mask, other=0.0)
        col = tl.load(indices_ptr + offs, mask=mask, other=0).to(tl.int64)
        xv = tl.load(x_ptr + col, mask=mask, other=0.0)
        acc = tl.where(mask, acc + a * xv, acc)
    tl.store(y_ptr + row, tl.sum(acc))


def _build_spmv_opt_buckets(
    row_lengths,
    max_row_nnz,
    row_index_dtype,
    max_segments=None,
    fp64=False,
    device_props=None,
):
    buckets = []
    lower_bound = 0
    # Bucket tiers and launch shape follow the runtime: HIP gets smaller tiles and
    # a num_warps ceiling of 8. Falls back to the CUDA tiers when device_props is
    # not supplied.
    if device_props is None:
        configs = _SPMV_OPT_BUCKET_CONFIGS_FP64 if fp64 else _SPMV_OPT_BUCKET_CONFIGS
    else:
        configs = _spmv_opt_bucket_configs(
            torch.float64 if fp64 else torch.float32, device_props
        )
    for spec in configs:
        if device_props is not None:
            spec = _clip_spmv_opt_launch_spec(spec, device_props)
        upper_bound = spec["max_row_nnz"]
        if upper_bound is None:
            mask = row_lengths > lower_bound
            bucket_max_row_nnz = max_row_nnz
        elif lower_bound == 0:
            # Include nnz==0 rows in the first bucket (they still need y[i]=0).
            mask = row_lengths <= upper_bound
            bucket_max_row_nnz = upper_bound
        else:
            mask = (row_lengths > lower_bound) & (row_lengths <= upper_bound)
            bucket_max_row_nnz = upper_bound
        rows = torch.nonzero(mask, as_tuple=False).flatten()
        if rows.numel() == 0:
            if upper_bound is not None:
                lower_bound = upper_bound
            continue
        if max_segments is None:
            max_segs = max(
                (bucket_max_row_nnz + spec["block_size"] - 1) // spec["block_size"],
                1,
            )
        else:
            max_segs = max_segments
        buckets.append(
            {
                "rows": rows.to(row_index_dtype),
                "block_size": spec["block_size"],
                "max_segs": max_segs,
                "num_warps": spec["num_warps"],
                "num_stages": spec["num_stages"],
                "batch_rows": int(spec.get("batch_rows", 1)),
            }
        )
        if upper_bound is not None:
            lower_bound = upper_bound
    return buckets


def _build_spmv_opt_runtime_buckets(prepared):
    row_index_dtype = (
        torch.int32 if prepared.n_rows <= _INDEX_LIMIT_INT32 else torch.int64
    )
    return _build_spmv_opt_buckets(
        prepared.row_lengths,
        max_row_nnz=prepared.max_row_nnz,
        row_index_dtype=row_index_dtype,
        max_segments=prepared.opt_max_segments,
        fp64=prepared.data.dtype in (torch.float64, torch.complex128),
        device_props=_normalize_spmv_opt_device_props(prepared.data.device),
    )


def _triton_spmv_csr_impl_opt_prepared(prepared, x, opt_buckets=None, out=None):
    # First bucket includes nnz==0 rows; every row gets exactly one store.
    dtype = prepared.data.dtype
    y = (
        out
        if out is not None
        else torch.empty(prepared.n_rows, dtype=dtype, device=prepared.data.device)
    )
    if prepared.n_rows == 0:
        return y
    if opt_buckets is None:
        opt_buckets = prepared.opt_buckets
    if dtype not in (torch.float32, torch.float64):
        from ._spmv_csr_kernels import bucket_rows_kernel

        complex_input = _is_complex_dtype(dtype)
        view = lambda t: (
            torch.view_as_real(t.resolve_conj()).reshape(-1) if complex_input else t
        )
        acc = tl.float64 if dtype == torch.complex128 else tl.float32
        data_in, x_in, y_out = view(prepared.data), view(x), view(y)
        for bucket in opt_buckets:
            rows = bucket["rows"]
            batch = max(1, int(bucket.get("batch_rows", 1)))
            bucket_rows_kernel[(triton.cdiv(rows.numel(), batch),)](
                data_in,
                prepared.kernel_indices,
                prepared.kernel_indptr,
                x_in,
                y_out,
                rows,
                rows.numel(),
                BATCH=batch,
                B=bucket["block_size"],
                MAX_SEGS=bucket["max_segs"],
                COMPLEX=complex_input,
                ACC=acc,
                num_warps=bucket["num_warps"],
                num_stages=bucket["num_stages"],
                enable_fp_fusion=False,
            )
        return y
    vec_f32 = _spmv_csr_vector_rows_f32
    vec_f64 = _spmv_csr_vector_rows_f64
    bat_f32 = _spmv_csr_batched_short_f32
    bat_f64 = _spmv_csr_batched_short_f64
    for bucket in opt_buckets:
        rows = bucket["rows"]
        br = max(1, int(bucket.get("batch_rows", 1)))
        n_r = rows.numel()
        if br > 1:
            kernel = bat_f64 if dtype == torch.float64 else bat_f32
            grid = (triton.cdiv(n_r, br),)
            kernel[grid](
                prepared.data,
                prepared.kernel_indices,
                prepared.kernel_indptr,
                x,
                y,
                rows,
                n_bucket_rows=n_r,
                BATCH=br,
                BLOCK_SIZE=bucket["block_size"],
                MAX_SEGS=bucket["max_segs"],
                num_warps=bucket["num_warps"],
                num_stages=bucket["num_stages"],
            )
        else:
            kernel = vec_f64 if dtype == torch.float64 else vec_f32
            grid = (n_r,)
            kernel[grid](
                prepared.data,
                prepared.kernel_indices,
                prepared.kernel_indptr,
                x,
                y,
                rows,
                n_bucket_rows=n_r,
                BLOCK_SIZE=bucket["block_size"],
                MAX_SEGS=bucket["max_segs"],
                num_warps=bucket["num_warps"],
                num_stages=bucket["num_stages"],
            )
    return y


def _normalize_spmv_index_fallback_policy(index_fallback_policy):
    policy = str(index_fallback_policy).lower()
    if policy not in ("auto", "strict"):
        raise ValueError("index_fallback_policy must be 'auto' or 'strict'")
    return policy


def _spmv_dtype_error_message():
    return "data dtype must be one of: " + ", ".join(
        str(dtype).replace("torch.", "") for dtype in SUPPORTED_SPMV_VALUE_DTYPES
    )


def _transpose_csr_for_spmv(data, indices, indptr, shape, conjugate=False):
    n_rows, n_cols = int(shape[0]), int(shape[1])
    nnz = data.numel()
    device = data.device
    if nnz == 0:
        out_index_dtype = indices.dtype if n_rows <= _INDEX_LIMIT_INT32 else torch.int64
        out_indptr_dtype = indptr.dtype if nnz <= _INDEX_LIMIT_INT32 else torch.int64
        return (
            data,
            torch.empty(0, dtype=out_index_dtype, device=device),
            torch.zeros(n_cols + 1, dtype=out_indptr_dtype, device=device),
            (n_cols, n_rows),
        )

    row_counts = indptr[1:] - indptr[:-1]
    row_ids = torch.repeat_interleave(
        torch.arange(n_rows, dtype=torch.int64, device=device),
        row_counts.to(torch.int64),
    )
    col_ids = indices.to(torch.int64)
    order = torch.argsort(col_ids, stable=True)
    sorted_cols = col_ids[order]
    sorted_rows = row_ids[order]
    transposed_data = _gather_values(data, order).contiguous()
    if conjugate and _is_complex_dtype(data.dtype):
        transposed_data = transposed_data.conj().resolve_conj()

    if _is_mthreads_runtime():
        # MUSA bincount can lose updates for repeated sorted indices.
        boundaries = torch.arange(n_cols + 1, dtype=sorted_cols.dtype, device=device)
        transposed_indptr64 = torch.searchsorted(sorted_cols, boundaries)
    else:
        nnz_per_transposed_row = torch.bincount(sorted_cols, minlength=n_cols)
        transposed_indptr64 = torch.zeros(n_cols + 1, dtype=torch.int64, device=device)
        transposed_indptr64[1:] = torch.cumsum(nnz_per_transposed_row, dim=0)
    out_index_dtype = indices.dtype if n_rows <= _INDEX_LIMIT_INT32 else torch.int64
    out_indptr_dtype = indptr.dtype if nnz <= _INDEX_LIMIT_INT32 else torch.int64
    return (
        transposed_data,
        sorted_rows.to(out_index_dtype).contiguous(),
        transposed_indptr64.to(out_indptr_dtype).contiguous(),
        (n_cols, n_rows),
    )


def _prepare_spmv_csr_matrix(
    data, indices, indptr, shape, index_fallback_policy="auto"
):
    _normalize_spmv_index_fallback_policy(index_fallback_policy)
    if not all(torch.is_tensor(t) for t in (data, indices, indptr)):
        raise TypeError("data, indices, indptr must all be torch.Tensor")
    if data.ndim != 1 or indices.ndim != 1 or indptr.ndim != 1:
        raise ValueError("data, indices, indptr must be 1D tensors")
    n_rows, n_cols = int(shape[0]), int(shape[1])
    if indptr.numel() != n_rows + 1:
        raise ValueError(
            f"indptr length must be n_rows+1={n_rows + 1}, got {indptr.numel()}"
        )
    if data.numel() != indices.numel():
        raise ValueError("data and indices must have the same length (nnz)")
    if not all(_is_accel_tensor(t) for t in (data, indices, indptr)):
        raise ValueError("data, indices, indptr must be CUDA tensors")
    if not all(t.device == data.device for t in (indices, indptr)):
        raise ValueError("data, indices, indptr must be on the same CUDA device")
    if data.dtype not in SUPPORTED_SPMV_VALUE_DTYPES:
        raise TypeError(_spmv_dtype_error_message())
    if indices.dtype not in SUPPORTED_INDEX_DTYPES:
        raise TypeError("indices dtype must be torch.int32 or torch.int64")
    if indptr.dtype not in SUPPORTED_INDEX_DTYPES:
        raise TypeError("indptr dtype must be torch.int32 or torch.int64")

    data = data.contiguous()
    indices = indices.contiguous()
    indptr = indptr.contiguous()

    if indptr.numel() > 0:
        if int(indptr[0].item()) != 0:
            raise ValueError("indptr must start at zero")
        if int(indptr[-1].item()) != data.numel():
            raise ValueError("indptr[-1] must equal nnz")
        if indptr.numel() > 1 and torch.any(indptr[1:] < indptr[:-1]).item():
            raise ValueError("indptr must be non-decreasing")

    nnz = data.numel()
    if nnz > 0:
        min_index = int(indices.min().item())
        max_index = int(indices.max().item())
        if min_index < 0 or max_index >= n_cols:
            raise IndexError("indices out of range for n_cols")
    kernel_indices = indices
    kernel_indptr = indptr
    # No int64 -> int32 compaction here. A ROCm-only one (37e16a9) failed the DCU
    # accuracy tests and was removed on 2026-09-27; int64 input therefore keeps
    # int64 kernel indices, which also leaves supports_opt False for it.
    row_lengths = kernel_indptr[1:] - kernel_indptr[:-1]
    max_row_nnz = int(row_lengths.max().item()) if n_rows > 0 else 0
    return (
        data,
        kernel_indices,
        kernel_indptr,
        n_rows,
        n_cols,
        row_lengths,
        max_row_nnz,
    )


def _validate_spmv_x(x, prepared):
    if x is None or not torch.is_tensor(x):
        raise TypeError("x must be a torch.Tensor")
    if x.ndim != 1:
        raise ValueError("x must be a 1D tensor")
    if not _is_accel_tensor(x):
        raise ValueError("x must be a CUDA tensor")
    if x.dtype != prepared.data.dtype:
        raise TypeError("x dtype must match sparse matrix dtype")
    expected = prepared.n_rows if prepared.transpose else prepared.n_cols
    if x.numel() != expected:
        raise ValueError(f"x length must be {expected}, got {x.numel()}")
    if x.device != prepared.data.device:
        raise ValueError("x must be on the same device as sparse matrix data")
    return x


def _iluvatar_f32_row_tile_config(max_row_nnz):
    """Read the BI-V f32 row-tile route once per prepare: (R, V, warps, stages, steps) or None."""
    route = os.environ.get("FLAGSPARSE_ILUVATAR_SPMV_F32_ROUTE", "row_tile").strip().lower()
    if route not in ("row_tile", "rowtile"):
        return None

    def _positive_env(name, default):
        value = int(os.environ.get(name, str(default)))
        if value <= 0 or value & (value - 1):
            raise ValueError(f"{name} must be a positive power of two")
        return value

    rows = _positive_env("FLAGSPARSE_ILUVATAR_F32_ROWS", 16)
    lanes = _positive_env("FLAGSPARSE_ILUVATAR_F32_LANES", 8)
    warps = _positive_env("FLAGSPARSE_ILUVATAR_F32_WARPS", 1)
    stages = int(os.environ.get("FLAGSPARSE_ILUVATAR_F32_STAGES", "1"))
    if stages <= 0:
        raise ValueError("FLAGSPARSE_ILUVATAR_F32_STAGES must be positive")
    if lanes > 32:
        raise ValueError("FLAGSPARSE_ILUVATAR_F32_LANES must be <= 32")
    fixed_steps = 0
    if max_row_nnz <= lanes:
        fixed_steps = 1
    elif max_row_nnz <= 2 * lanes:
        fixed_steps = 2
    return rows, lanes, warps, stages, fixed_steps


def prepare_spmv_csr(
    data,
    indices,
    indptr,
    shape,
    block_nnz=256,
    max_segments=None,
    transpose=None,
    op=None,
    index_fallback_policy="auto",
    alg="auto",
    config=None,
):
    index_fallback_policy = _normalize_spmv_index_fallback_policy(index_fallback_policy)
    op_code = _normalize_spmv_op(op, transpose=transpose)
    requested_alg = _csr_config.normalize_alg(alg)
    if (
        op is not None
        and transpose is not None
        and bool(transpose) != _spmv_op_transposes(op_code)
    ):
        raise ValueError("transpose conflicts with op")
    transpose = _spmv_op_transposes(op_code)
    (
        data,
        kernel_indices,
        kernel_indptr,
        n_rows,
        n_cols,
        row_lengths,
        max_row_nnz,
    ) = _prepare_spmv_csr_matrix(
        data,
        indices,
        indptr,
        shape,
        index_fallback_policy=index_fallback_policy,
    )
    block_nnz_use = block_nnz
    if max_segments is None:
        max_segments_use = max((max_row_nnz + block_nnz_use - 1) // block_nnz_use, 1)
        while max_segments_use > 2048 and block_nnz_use < 65536:
            block_nnz_use *= 2
            max_segments_use = max(
                (max_row_nnz + block_nnz_use - 1) // block_nnz_use,
                1,
            )
    else:
        max_segments_use = max_segments
    prepared = PreparedCsrSpmv(
        data=data,
        kernel_indices=kernel_indices,
        kernel_indptr=kernel_indptr,
        shape=shape,
        n_rows=n_rows,
        n_cols=n_cols,
        block_nnz=block_nnz_use,
        max_segments=max_segments_use,
        opt_max_segments=max_segments,
        row_lengths=row_lengths,
        max_row_nnz=max_row_nnz,
        opt_buckets=None,
        transpose=transpose,
        op=op_code,
        index_fallback_policy=index_fallback_policy,
    )
    prepared = _configure_spmv_route(prepared, requested_alg, config)
    if (
        _is_iluvatar_runtime()
        and prepared.data.dtype == torch.float32
        and not prepared.transpose
        and prepared.alg_requested == "auto"
    ):
        prepared.iluvatar_f32_row_tile = _iluvatar_f32_row_tile_config(prepared.max_row_nnz)
    if _spmv_transpose_scatter_enabled(prepared):
        from . import _spmv_csr_transpose

        if data.dtype == torch.float16:
            _spmv_csr_transpose.prepare_maca_half(kernel_indices, kernel_indptr, shape)
        else:
            prepared.transpose_plan = _spmv_csr_transpose.prepare(
                kernel_indices, kernel_indptr, shape
            )
    # C550 uses row gathers for half values and for complex matrices with
    # enough entries per row to amortize the reduction. Very sparse complex
    # matrices retain segbin, which avoids long-row imbalance in this regime.
    elif (not transpose and requested_alg == "auto" and config is None
          and (data.dtype in (torch.float16, torch.complex64)
               or ((_is_mthreads_runtime() or _is_iluvatar_runtime()) and data.dtype == torch.bfloat16))
          and (_backend_name() == "cuda" or
               (_is_iluvatar_runtime() and data.dtype in (torch.float16, torch.bfloat16, torch.complex64)) or
               (_is_mthreads_runtime() and data.dtype in (torch.float16, torch.bfloat16)) or
               (_is_maca_runtime() and
                (data.dtype == torch.float16 or data.numel() > 4 * n_rows)))):
        from . import _spmv_csr_transpose
        plan = _spmv_csr_transpose.make_plan(
            kernel_indices, kernel_indptr, None, n_rows)
        if (
            _is_iluvatar_runtime()
            and data.dtype == torch.complex64
            and data.numel() / max(1, n_rows) <= 4.0
        ):
            plan = (
                plan[0],
                plan[1],
                plan[2],
                torch.arange(n_rows, device=kernel_indices.device, dtype=plan[3].dtype),
                *plan[4:],
            )
        if _is_iluvatar_runtime() and data.dtype == torch.complex64:
            cache = plan[6]
            try:
                split_version = data._version
            except RuntimeError:
                split_version = None
            cache.update(
                split_source=data,
                split_version=split_version,
                split_real=data.real.contiguous(),
                split_imag=data.imag.contiguous(),
            )
        prepared.non_gather_plan = plan
        if _is_iluvatar_runtime() and data.dtype == torch.complex64:
            nnz_route = os.environ.get(
                "FLAGSPARSE_SPMV_CSR_COMPLEX_NNZ", "auto"
            ).strip().lower()
            if nnz_route not in ("auto", "0", "1"):
                raise ValueError(
                    "FLAGSPARSE_SPMV_CSR_COMPLEX_NNZ must be auto, 0, or 1"
                )
            mean_nnz = data.numel() / max(1, n_rows)
            maximum = max_row_nnz
            use_nnz = nnz_route == "1" or (
                nnz_route == "auto" and mean_nnz <= 4.0 and maximum > 128
            )
            if use_nnz:
                row_ids = torch.repeat_interleave(
                    torch.arange(
                        n_rows, device=kernel_indptr.device, dtype=torch.int32
                    ),
                    row_lengths,
                    output_size=data.numel(),
                )
                empty = torch.nonzero(row_lengths == 0).flatten().to(torch.int32)
                prepared.iluvatar_c32_nnz_plan = (
                    row_ids.contiguous(),
                    empty.contiguous(),
                )
    return prepared


def _get_spmv_baseline_data(prepared):
    compute_dtype = prepared._baseline_compute_dtype
    if compute_dtype == prepared.data.dtype:
        return compute_dtype, prepared.data
    if (
        prepared._baseline_data is None
        or prepared._baseline_data.dtype != compute_dtype
    ):
        prepared._baseline_data = prepared.data.to(compute_dtype)
    return compute_dtype, prepared._baseline_data


# ── MetaX/MACA tuning profiles ──────────────────────────────────────
# Keyed by MetaX model (see _common._maca_device_model). C550 is FlagTree's
# reference metax part; its entry is seeded from the CUDA path and is the one
# place to change once C550 measurements say otherwise.
_MACA_SPMV_PROFILES = {
    "c550": {
        "csr_kernel": "segbin",  # ROCm: "rowpar"
    },
}
_MACA_SPMV_DEFAULT_PROFILE = "c550"


def _maca_spmv_knob(name):
    """Read one MetaX SpMV tuning knob for the current model."""
    model = _maca_device_model() or _MACA_SPMV_DEFAULT_PROFILE
    profile = _MACA_SPMV_PROFILES.get(
        model, _MACA_SPMV_PROFILES[_MACA_SPMV_DEFAULT_PROFILE]
    )
    return profile[name]


def _spmv_csr_default_backend():
    """Pick the default (non-opt) CSR SpMV kernel family for this runtime.

    DCU/ROCm uses the row-parallel kernel the DCU branch tuned for gfx936; CUDA
    keeps the nnz-partitioned segbin path. Override with
    FLAGSPARSE_SPMV_CSR_KERNEL=segbin|rowpar for A/B measurement.
    """
    override = os.environ.get("FLAGSPARSE_SPMV_CSR_KERNEL", "").strip().lower()
    if override in ("segbin", "rowpar"):
        return override
    if override:
        raise ValueError(
            "FLAGSPARSE_SPMV_CSR_KERNEL must be 'segbin' or 'rowpar', "
            f"got {override!r}"
        )
    if _is_rocm_runtime() or _is_xpu_runtime():
        # XPU lowering does not support segbin's associative scan encoding.
        return "rowpar"
    if _is_maca_runtime():
        # MetaX/MACA starts from the CUDA kernel; retune once C550 numbers exist.
        return _maca_spmv_knob("csr_kernel")
    if _is_mthreads_runtime() or _is_ascend_runtime():
        # Moore Threads and Ascend also start from the CUDA kernel.
        return "segbin"
    return "segbin"


def _xpu_rowpar_padded_inputs(prepared, data):
    """Build fixed-width CSR rows for XPU's unreliable masked tail loads."""
    row_width = prepared.block_nnz * prepared.max_segments
    if not prepared.n_rows:
        return data, prepared.kernel_indices, prepared.kernel_indptr

    device = data.device
    total = prepared.n_rows * row_width
    padded_data = torch.zeros(total, dtype=data.dtype, device=device)
    padded_indices = torch.zeros(
        total, dtype=prepared.kernel_indices.dtype, device=device
    )
    indptr_cpu = prepared.kernel_indptr.cpu().tolist()
    for row, (start, end) in enumerate(zip(indptr_cpu, indptr_cpu[1:])):
        width = end - start
        if width:
            dst = row * row_width
            padded_data[dst : dst + width].copy_(data[start:end])
            padded_indices[dst : dst + width].copy_(
                prepared.kernel_indices[start:end]
            )
    padded_indptr = torch.arange(
        prepared.n_rows + 1,
        dtype=prepared.kernel_indptr.dtype,
        device=device,
    ) * row_width
    return padded_data, padded_indices, padded_indptr


def _triton_spmv_csr_impl_rowpar(prepared, x, compute_dtype, out=None):
    """DCU/ROCm row-parallel SpMV: one program per row, in-row segment loop."""
    device = prepared.data.device
    dtype = prepared.data.dtype
    y = (
        out
        if out is not None
        else torch.empty(prepared.n_rows, dtype=dtype, device=device)
    )
    if not prepared.n_rows:
        return y
    _, data_in = _get_spmv_baseline_data(prepared)
    x_in = x if compute_dtype == x.dtype else x.to(compute_dtype)
    if _is_xpu_runtime():
        data_in, kernel_indices, kernel_indptr = _xpu_rowpar_padded_inputs(
            prepared, data_in
        )
    else:
        kernel_indices, kernel_indptr = (
            prepared.kernel_indices,
            prepared.kernel_indptr,
        )
    grid = (prepared.n_rows,)
    if not _is_complex_dtype(compute_dtype):
        y_out = y
        _spmv_csr_real_kernel[grid](
            data_in,
            kernel_indices,
            kernel_indptr,
            x_in,
            y_out,
            # This operator computes y = A @ x; alpha/beta exist for the C API's
            # cuSPARSE-compatible signature. HAS_BETA=False makes the beta term
            # vanish at compile time, so the generated kernel is unchanged.
            1,
            0,
            n_rows=prepared.n_rows,
            BLOCK_NNZ=prepared.block_nnz,
            MAX_SEGMENTS=prepared.max_segments,
            HAS_BETA=False,
            XPU_COMPAT=_is_xpu_runtime(),
        )
        return y
    if _is_xpu_runtime():
        # XPU's complex row-parallel kernel lowers but its paired tl.sum
        # reductions multiply every component by four. Its real counterpart
        # has correct reduction semantics, so express the complex product as
        # four real SpMVs: (Ar + iAi)(xr + ixi).
        data_components = torch.view_as_real(data_in)
        x_components = torch.view_as_real(x_in)
        data_re = data_components.select(-1, 0).contiguous()
        data_im = data_components.select(-1, 1).contiguous()
        x_re = x_components.select(-1, 0).contiguous()
        x_im = x_components.select(-1, 1).contiguous()
        terms = [
            torch.empty(prepared.n_rows, dtype=data_re.dtype, device=device)
            for _ in range(4)
        ]
        for values, vector, result in (
            (data_re, x_re, terms[0]),
            (data_im, x_im, terms[1]),
            (data_re, x_im, terms[2]),
            (data_im, x_re, terms[3]),
        ):
            _spmv_csr_real_kernel[grid](
                values,
                kernel_indices,
                kernel_indptr,
                vector,
                result,
                1,
                0,
                n_rows=prepared.n_rows,
                BLOCK_NNZ=prepared.block_nnz,
                MAX_SEGMENTS=prepared.max_segments,
                HAS_BETA=False,
                XPU_COMPAT=True,
            )
        result = torch.complex(terms[0] - terms[1], terms[2] + terms[3])
        if out is not None:
            out.copy_(result)
            return out
        return result
    data_ri = torch.view_as_real(data_in).reshape(-1)
    x_ri = torch.view_as_real(x_in).reshape(-1)
    y_ri = torch.view_as_real(y).reshape(-1)
    _spmv_csr_complex_kernel[grid](
        data_ri,
        kernel_indices,
        kernel_indptr,
        x_ri,
        y_ri,
        # y = A @ x here; alpha/beta exist for the C API's
        # cuSPARSE-compatible signature and fold away at 1 + 0j / 0.
        1,
        0,
        0,
        0,
        n_rows=prepared.n_rows,
        BLOCK_NNZ=prepared.block_nnz,
        MAX_SEGMENTS=prepared.max_segments,
        HAS_BETA=False,
        XPU_COMPAT=_is_xpu_runtime(),
    )
    return y


def _triton_spmv_csr_impl_prepared(prepared, x, out=None):
    device = prepared.data.device
    dtype = prepared.data.dtype
    if prepared.n_rows == 0:
        return out if out is not None else torch.empty(0, dtype=dtype, device=device)
    compute_dtype = prepared._baseline_compute_dtype
    if prepared.alg == "legacy_rowpar" or (
        prepared.alg is None and _spmv_csr_default_backend() == "rowpar"
    ):
        return _triton_spmv_csr_impl_rowpar(prepared, x, compute_dtype, out=out)
    row_tile = prepared.iluvatar_f32_row_tile
    if row_tile is not None and prepared.alg_requested == "auto":
        from ._spmv_csr_kernels import row_tile_real_kernel

        rows, lanes, warps, stages, fixed_steps = row_tile
        y_out = (
            out
            if out is not None and out.dtype == torch.float32
            else torch.empty(prepared.n_rows, dtype=torch.float32, device=device)
        )
        row_tile_real_kernel[(triton.cdiv(prepared.n_rows, rows),)](
            prepared.data,
            prepared.kernel_indices,
            prepared.kernel_indptr,
            x,
            y_out,
            prepared.kernel_indptr,
            prepared.n_rows,
            INDEXED=False,
            R=rows,
            V=lanes,
            STAGES=stages,
            ACC=tl.float32,
            POSITION_64=prepared.kernel_indptr.dtype != torch.int32,
            FIXED_STEPS=fixed_steps,
            num_warps=warps,
            enable_fp_fusion=True,
        )
        if out is not None and y_out is not out:
            out.copy_(y_out)
            return out
        return y_out
    # Fast path: preprocessing-free, load-balanced segmented nnz-split. Real dtype
    # only; native fp32/fp64 accumulation (fp16/bf16 accumulate in fp32). No
    # per-nonzero row-id or long-row metadata is needed — the row is found by an
    # in-kernel binary search on indptr, so this is fair to compare cold against
    # cuSPARSE (which also needs no separable analysis).
    if not _is_complex_dtype(compute_dtype):
        # fp32 accumulates natively (bandwidth-optimal, cuSPARSE-like); fp64
        # accumulates in fp64; fp16/bf16 accumulate in fp32. Native fp32
        # summation is order-dependent, so results carry standard fp32 SpMV error
        # (not the fp64-then-cast accuracy of the former baseline).
        acc_dtype = dtype if dtype in (torch.float32, torch.float64) else torch.float32
        nnz = int(prepared.data.numel())
        y_out = (
            out.zero_()
            if out is not None and out.dtype == acc_dtype
            else torch.zeros(prepared.n_rows, dtype=acc_dtype, device=device)
        )
        if nnz > 0:
            acc_tl = tl.float64 if acc_dtype == torch.float64 else tl.float32
            steps = max(1, (prepared.n_rows + 1).bit_length())
            BLOCK = 256
            grid = ((nnz + BLOCK - 1) // BLOCK,)
            _spmv_csr_segbin_kernel[grid](
                prepared.data,
                prepared.kernel_indices,
                prepared.kernel_indptr,
                x,
                y_out,
                nnz,
                prepared.n_rows,
                STEPS=steps,
                ACC=acc_tl,
                BLOCK=BLOCK,
            )
        if out is not None:
            if y_out is not out:
                out.copy_(y_out)
            return out
        return y_out if acc_dtype == dtype else y_out.to(dtype)
    # Complex path: use a row-tiled launch for regular short/medium rows on
    # Iluvatar.  The feature gate is deliberately structural: highly skewed
    # matrices retain segbin because one long row would otherwise make every
    # row in its tile execute the long-row loop.
    # real/imag values, accumulating in native component precision (fp32 for
    # complex64, fp64 for complex128). complex64 therefore carries standard fp32
    # SpMV error, like the real fp32 path.
    data_ri = torch.view_as_real(prepared.data).reshape(-1)
    x_ri = torch.view_as_real(x.contiguous()).reshape(-1)
    comp_dtype = data_ri.dtype
    nnz = int(prepared.data.numel())
    if (
        _is_iluvatar_runtime()
        and comp_dtype == torch.float32
        and not prepared.transpose
        and nnz > 0
    ):
        mean_row_nnz = nnz / max(1, prepared.n_rows)
        max_row_nnz = max(1, int(prepared.max_row_nnz))
        route_override = os.environ.get("FLAGSPARSE_SPMV_CSR_COMPLEX_ROUTE", "auto")
        use_row_tile = route_override == "row_tile" or (
            route_override == "auto"
            and mean_row_nnz <= 32.0
            and max_row_nnz <= 512
        )
        if route_override not in ("auto", "row_tile", "segbin"):
            raise ValueError(
                "FLAGSPARSE_SPMV_CSR_COMPLEX_ROUTE must be 'auto', 'row_tile', or 'segbin'"
            )
        if use_row_tile:
            if mean_row_nnz <= 4.0:
                rows_per, block_nnz = 32, 4
            elif mean_row_nnz <= 8.0:
                rows_per, block_nnz = 8, 8
            elif mean_row_nnz <= 16.0:
                rows_per, block_nnz = 8, 16
            else:
                rows_per, block_nnz = 4, 16
            grid = (triton.cdiv(prepared.n_rows, rows_per),)
            y_ri = (
                torch.view_as_real(out).reshape(-1).zero_()
                if out is not None
                else torch.zeros(
                    prepared.n_rows * 2, dtype=comp_dtype, device=device
                )
            )
            _spmv_csr_complex_row_tile_kernel[grid](
                data_ri,
                prepared.kernel_indices,
                prepared.kernel_indptr,
                x_ri,
                y_ri,
                prepared.n_rows,
                ROWS=rows_per,
                BLOCK_NNZ=block_nnz,
                num_warps=1,
                num_stages=2,
            )
            return out if out is not None else torch.view_as_complex(
                y_ri.reshape(prepared.n_rows, 2)
            )
    y_ri = (
        torch.view_as_real(out).reshape(-1).zero_()
        if out is not None
        else torch.zeros(prepared.n_rows * 2, dtype=comp_dtype, device=device)
    )
    if nnz > 0:
        acc_tl = tl.float64 if comp_dtype == torch.float64 else tl.float32
        steps = max(1, (prepared.n_rows + 1).bit_length())
        BLOCK = 256
        grid = ((nnz + BLOCK - 1) // BLOCK,)
        _spmv_csr_complex_segbin_kernel[grid](
            data_ri,
            prepared.kernel_indices,
            prepared.kernel_indptr,
            x_ri,
            y_ri,
            nnz,
            prepared.n_rows,
            STEPS=steps,
            ACC=acc_tl,
            BLOCK=BLOCK,
        )
    return (
        out
        if out is not None
        else torch.view_as_complex(y_ri.reshape(prepared.n_rows, 2))
    )


def _spmv_uses_int64_indices(prepared):
    return (
        prepared.kernel_indices.dtype == torch.int64
        or prepared.kernel_indptr.dtype == torch.int64
    )


def _spmv_int32_fallback_blocker(prepared):
    if (
        prepared.kernel_indices.dtype == torch.int64
        and prepared.kernel_indices.numel() > 0
    ):
        min_index = int(prepared.kernel_indices.min().item())
        max_index = int(prepared.kernel_indices.max().item())
        if min_index < 0 or max_index > _INDEX_LIMIT_INT32:
            return (
                f"column index range [{min_index}, {max_index}] cannot fit int32 "
                f"for shape={prepared.shape}"
            )
    if (
        prepared.kernel_indptr.dtype == torch.int64
        and prepared.kernel_indptr.numel() > 0
    ):
        max_offset = int(prepared.kernel_indptr[-1].item())
        if max_offset > _INDEX_LIMIT_INT32:
            return f"CSR nnz offset {max_offset} cannot fit int32 for shape={prepared.shape}"
    if prepared.n_rows > _INDEX_LIMIT_INT32:
        return f"row count {prepared.n_rows} cannot fit int32 row metadata"
    return None


def _spmv_prepared_with_int32_indices(prepared, reason):
    blocker = _spmv_int32_fallback_blocker(prepared)
    if blocker is not None:
        raise RuntimeError(
            f"native int64 CSR SpMV failed and int32 fallback is unsafe: {blocker}"
        )
    kernel_indices = prepared.kernel_indices.to(torch.int32)
    kernel_indptr = prepared.kernel_indptr.to(torch.int32)
    row_lengths = kernel_indptr[1:] - kernel_indptr[:-1]
    max_row_nnz = int(row_lengths.max().item()) if prepared.n_rows > 0 else 0
    result = PreparedCsrSpmv(
        data=prepared.data,
        kernel_indices=kernel_indices,
        kernel_indptr=kernel_indptr,
        shape=prepared.shape,
        n_rows=prepared.n_rows,
        n_cols=prepared.n_cols,
        block_nnz=prepared.block_nnz,
        max_segments=prepared.max_segments,
        opt_max_segments=prepared.opt_max_segments,
        row_lengths=row_lengths,
        max_row_nnz=max_row_nnz,
        opt_buckets=None,
        transpose=prepared.transpose,
        op=prepared.op,
        index_fallback_policy=prepared.index_fallback_policy,
        index_fallback_applied=True,
        index_fallback_reason=str(reason),
    )
    result.alg_requested = prepared.alg_requested
    result.alg = prepared.alg
    result.config = deepcopy(prepared.config)
    result.config_source = prepared.config_source
    result.backend_caps = prepared.backend_caps
    result.config_rejections = deepcopy(prepared.config_rejections)
    if prepared.transpose_plan is not None:
        from . import _spmv_csr_transpose
        result.transpose_plan = _spmv_csr_transpose.prepare(kernel_indices, kernel_indptr, prepared.shape)
    if prepared.non_gather_plan is not None:
        from . import _spmv_csr_transpose
        result.non_gather_plan = _spmv_csr_transpose.make_plan(kernel_indices, kernel_indptr, None, prepared.n_rows)
    if _is_rocm_runtime():
        result.rocm_nnz_plan = prepared.rocm_nnz_plan
    result.iluvatar_c32_nnz_plan = prepared.iluvatar_c32_nnz_plan
    result.iluvatar_f32_row_tile = prepared.iluvatar_f32_row_tile
    return result


def _run_spmv_prepared(prepared, x, use_opt=False, opt_buckets=None):
    if use_opt and prepared.supports_opt:
        return _triton_spmv_csr_impl_opt_prepared(prepared, x, opt_buckets=opt_buckets)
    return _triton_spmv_csr_impl_prepared(prepared, x)


def _run_spmv_prepared_with_fallback(prepared, x, use_opt=False, opt_buckets=None):
    try:
        return _run_spmv_prepared(prepared, x, use_opt=use_opt, opt_buckets=opt_buckets)
    except Exception as exc:
        if (
            not _csr_config.is_index_compatibility_error(exc)
            or prepared.index_fallback_policy != "auto"
            or not _spmv_uses_int64_indices(prepared)
        ):
            raise
        fallback_prepared = _spmv_prepared_with_int32_indices(prepared, exc)
        fallback_buckets = None
        if use_opt and fallback_prepared.supports_opt:
            fallback_buckets = _build_spmv_opt_runtime_buckets(fallback_prepared)
        return _run_spmv_prepared(
            fallback_prepared,
            x,
            use_opt=use_opt,
            opt_buckets=fallback_buckets,
        )


def _spmv_device_context(device):
    device_context = getattr(_ACCEL, "device", None)
    return device_context(device) if callable(device_context) else nullcontext()


def _spmv_backend_caps(device):
    backend = _backend_name()
    arch, target_name, width = "unknown", "unknown", 0
    max_threads = 0
    try:
        with _spmv_device_context(device):
            target = triton.runtime.driver.active.get_current_target()
            target_name = str(target.backend)
            arch = str(target.arch)
            width = int(target.warp_size)
            props = _ACCEL.get_device_properties(device)
            max_threads = int(getattr(props, "max_threads_per_block", 1024))
    except (AttributeError, RuntimeError, ImportError):
        pass
    verified = (backend == "cuda" and target_name == "cuda" and arch.isdigit()) or (
        backend == "rocm" and target_name == "hip" and arch.startswith("gfx")
    )
    return _csr_config.BackendCaps(
        backend, arch, target_name, width, max_threads, verified, verified, verified
    )


def list_spmv_csr_algorithms(op=None, dtype=None, backend=None):
    op_name = None if op is None else _spmv_op_to_name(op)
    return _csr_config.list_algorithms(op_name, dtype, backend)


def get_spmv_csr_algorithm_spec(alg):
    return _csr_config.algorithm_spec(alg)


def _configure_spmv_route(prepared, alg, config=None):
    if config is not None:
        # An explicit tuning request must not be bypassed by the default gather.
        prepared.non_gather_plan = None
    requested = _csr_config.normalize_alg(alg)
    resolved = requested
    if resolved == "auto":
        # On gfx936 the row-tile kernel is the fastest validated no-preprocess
        # route across the delivery matrix sweep. Keep legacy selection for the
        # other backends, whose row-tile profiles have not been measured here.
        resolved = (
            "row_tile"
            if _is_rocm_runtime()
            else "legacy_" + _spmv_csr_default_backend()
        )
    caps = _spmv_backend_caps(prepared.data.device)
    _csr_config.validate_support(
        resolved,
        _spmv_op_to_name(prepared.op),
        prepared.data.dtype,
        prepared.kernel_indices.dtype,
        prepared.kernel_indptr.dtype,
        caps,
    )
    actual, source, rejections = _csr_config.resolve_config(
        resolved, caps, config, return_rejections=True
    )
    if (
        resolved == "row_tile"
        and caps.backend == "rocm"
        and config is None
        and prepared.n_rows > 0
    ):
        # One extra load stage consistently hides the indirect x-vector
        # latency on gfx936's FP32/FP64 row-tile profiles.  Keep reduced
        # precision inputs on their established reduction schedule.
        if prepared.data.dtype in (torch.float32, torch.float64):
            actual["row_tile"]["loop_num_stages"] = 2
            source += ":stage2"
        avg_nnz_per_row = prepared.data.numel() / prepared.n_rows
        maximum = prepared.max_row_nnz
        if prepared.data.dtype == torch.float32:
            if avg_nnz_per_row <= 4.0 and maximum <= 16:
                actual["row_tile"].update(
                    rows_per_program=128, lanes_per_row=4, num_warps=2
                )
                source += ":uniform-short-128x4w2"
            elif 8.0 <= avg_nnz_per_row <= 11.0 and maximum <= 24:
                actual["row_tile"].update(rows_per_program=64, lanes_per_row=16)
                source += ":regular-fp32-64x16"
            elif avg_nnz_per_row >= 20.0:
                actual["row_tile"].update(
                    rows_per_program=32, lanes_per_row=16, loop_num_stages=3
                )
                source += ":dense-fp32-32x16s3"
            elif 15.0 <= avg_nnz_per_row <= 17.0 and maximum <= 36:
                # Moderately long, tightly bounded rows benefit from fewer
                # rows per program and a third load stage; this avoids the
                # idle tail imposed by the 64x16 tile.
                actual["row_tile"].update(
                    rows_per_program=32, lanes_per_row=8, loop_num_stages=3
                )
                source += ":compact-medium-fp32-32x8s3"
            elif avg_nnz_per_row >= 11.0 and maximum <= 40:
                actual["row_tile"].update(rows_per_program=64, lanes_per_row=16)
                source += ":regular-medium-fp32-64x16"
            elif avg_nnz_per_row >= 11.0:
                actual["row_tile"].update(
                    rows_per_program=32, lanes_per_row=8, loop_num_stages=3
                )
                source += ":irregular-medium-fp32-32x8s3"
        elif prepared.data.dtype == torch.float64:
            if avg_nnz_per_row <= 4.0 and maximum <= 16:
                actual["row_tile"].update(rows_per_program=64, lanes_per_row=4)
                source += ":uniform-short-fp64-64x4"
            elif avg_nnz_per_row <= 4.0:
                actual["row_tile"].update(rows_per_program=32, lanes_per_row=4)
                source += ":irregular-short-fp64-32x4"
            elif avg_nnz_per_row <= 7.0 and maximum <= 16:
                actual["row_tile"].update(
                    rows_per_program=128, lanes_per_row=8, num_warps=4
                )
                source += ":regular-fp64-128x8"
            elif avg_nnz_per_row < 9.0 and maximum <= 16:
                actual["row_tile"].update(
                    rows_per_program=64, lanes_per_row=16, num_warps=4
                )
                source += ":regular-fp64-64x16"
            elif maximum <= 32 and avg_nnz_per_row < 12.0:
                actual["row_tile"].update(
                    rows_per_program=64, lanes_per_row=16, num_warps=4, loop_num_stages=3
                )
                source += ":medium-fp64-64x16s3"
            elif avg_nnz_per_row >= 20.0:
                actual["row_tile"].update(
                    rows_per_program=32,
                    lanes_per_row=16,
                    num_warps=4 if maximum <= 32 else 2,
                    loop_num_stages=3,
                )
                source += ":dense-fp64-small-tile"
            elif avg_nnz_per_row < 15.0 and maximum <= 40:
                actual["row_tile"].update(
                    rows_per_program=64, lanes_per_row=16, num_warps=4, loop_num_stages=3
                )
                source += ":regular-medium-fp64-64x16s3"
            elif avg_nnz_per_row >= 12.0:
                actual["row_tile"].update(
                    rows_per_program=32, lanes_per_row=8, loop_num_stages=3
                )
                source += ":irregular-medium-fp64-32x8s3"
            elif avg_nnz_per_row >= 9.0:
                actual["row_tile"].update(rows_per_program=32, lanes_per_row=16)
                source += ":rowlen-fp64-32x16"
        elif avg_nnz_per_row <= 4.0 and maximum <= 16:
            actual["row_tile"].update(rows_per_program=128, lanes_per_row=4)
            source += ":uniform-short-128x4"
        elif avg_nnz_per_row >= 9.0:
            actual["row_tile"].update(rows_per_program=32, lanes_per_row=16)
            source += ":rowlen-32x16"
    prepared.alg_requested, prepared.alg = requested, resolved
    prepared.config, prepared.config_source, prepared.backend_caps = (
        actual,
        source,
        caps,
    )
    prepared.config_rejections = rejections
    if _is_rocm_runtime():
        prepared.rocm_nnz_plan = None
    if (
        resolved == "row_tile"
        and config is None
        and caps.backend == "rocm"
        and caps.arch == "gfx936"
        and not prepared.transpose
        and prepared.data.dtype in (torch.float32, torch.float64)
        and prepared.n_rows > 0
        and prepared.n_rows <= _INDEX_LIMIT_INT32
        and 1_000_000 <= prepared.data.numel() <= _INDEX_LIMIT_INT32 - 512
        and prepared.data.numel() / prepared.n_rows <= 4.0
        and 64 < prepared.max_row_nnz <= 256
    ):
        from . import _spmv_csr_nnz

        # Bound prefix recomputation to one block. The prepared row map is
        # worthwhile for large, irregular short-row matrices measured on
        # gfx936; explicit configurations and other devices retain row_tile.
        prepared.rocm_nnz_plan = _spmv_csr_nnz.prepare(prepared)
        prepared.config_source += ":prepared-nnz-balanced"
    return prepared


def _spmv_check_output(out, prepared, x):
    if out is None:
        return
    if not torch.is_tensor(out) or not _is_accel_tensor(out):
        raise ValueError("out must be an accelerator tensor")
    if (
        out.device != prepared.data.device
        or out.dtype != prepared.data.dtype
        or out.shape != (prepared.n_cols if prepared.transpose else prepared.n_rows,)
    ):
        raise ValueError("out shape/dtype/device must match the CSR SpMV result")
    if not out.is_contiguous():
        raise ValueError("out must be contiguous")
    if out.is_conj() or out.is_neg():
        raise ValueError("out must not be a lazy conjugate or negative view")
    if out.numel():
        storage = out.untyped_storage().data_ptr()
        for value in (
            prepared.data,
            prepared.kernel_indices,
            prepared.kernel_indptr,
            x,
        ):
            if value.numel() and storage == value.untyped_storage().data_ptr():
                raise ValueError("out must not overlap input storage")


def _spmv_phase(fn, timing):
    if not timing:
        return fn(), None
    start, end = _ACCEL.Event(enable_timing=True), _ACCEL.Event(enable_timing=True)
    start.record()
    result = fn()
    end.record()
    end.synchronize()
    return result, start.elapsed_time(end)


def _spmv_execution_matrix(prepared):
    """Build an invocation-local CSR(A.T/H); never mutate or cache on prepared."""
    if not prepared.transpose:
        return prepared
    data, indices, indptr, shape = _transpose_csr_for_spmv(
        prepared.data,
        prepared.kernel_indices,
        prepared.kernel_indptr,
        prepared.shape,
        conjugate=prepared.op == SPMV_OP_CONJ_TRANS,
    )
    execution = copy(prepared)
    execution.data = data
    execution.kernel_indices, execution.kernel_indptr = indices, indptr
    execution.shape = shape
    execution.n_rows, execution.n_cols = shape
    execution.row_lengths = indptr[1:] - indptr[:-1]
    execution.max_row_nnz = int(execution.row_lengths.max().item()) if shape[0] else 0
    execution.transpose, execution.op = False, SPMV_OP_NON
    execution._baseline_data = None
    execution.opt_buckets = []
    execution.supports_opt = indices.dtype == torch.int32
    if prepared.opt_max_segments is None:
        execution.max_segments = max(
            triton.cdiv(execution.max_row_nnz, execution.block_nnz), 1
        )
        while execution.max_segments > 2048 and execution.block_nnz < 65536:
            execution.block_nnz *= 2
            execution.max_segments = max(
                triton.cdiv(execution.max_row_nnz, execution.block_nnz), 1
            )
    _csr_config.validate_support(
        execution.alg,
        _spmv_op_to_name(prepared.op),
        data.dtype,
        indices.dtype,
        indptr.dtype,
        prepared.backend_caps,
    )
    return execution


def _execute_spmv_route(prepared, x, out=None, timing=False):
    complex_nnz_plan = getattr(prepared, "iluvatar_c32_nnz_plan", None)
    complex_route = os.environ.get("FLAGSPARSE_SPMV_CSR_COMPLEX_ROUTE", "auto")
    if (
        complex_nnz_plan is not None
        and prepared.alg_requested == "auto"
        and complex_route == "auto"
    ):
        from ._spmv_csr_nnz import _complex_nnz_kernel

        row_ids, empty = complex_nnz_plan
        result = out if out is not None and out.is_contiguous() else torch.empty(
            prepared.n_rows, dtype=prepared.data.dtype, device=prepared.data.device
        )
        data_ri = torch.view_as_real(prepared.data).reshape(-1)
        x_ri = torch.view_as_real(x.contiguous())
        y_ri = torch.view_as_real(result).reshape(-1)
        block = max(
            32,
            int(os.environ.get("FLAGSPARSE_SPMV_CSR_COMPLEX_NNZ_BLOCK", "128")),
        )
        warps = max(
            1,
            min(
                8,
                int(os.environ.get("FLAGSPARSE_SPMV_CSR_COMPLEX_NNZ_WARPS", "1")),
            ),
        )
        nnz = prepared.data.numel()
        grid = (triton.cdiv(max(nnz, empty.numel()), block),)

        def run_kernel():
            _complex_nnz_kernel[grid](
                data_ri,
                prepared.kernel_indices,
                prepared.kernel_indptr,
                row_ids,
                x_ri,
                y_ri,
                empty,
                empty.numel(),
                nnz,
                block,
                num_warps=warps,
            )
            return result

        result, compute_ms = _spmv_phase(run_kernel, timing)
        if result is not out and out is not None:
            out.copy_(result)
            result = out
        return result, {
            "process_cpu_ms": 0.0,
            "process_gpu_ms": 0.0 if timing else None,
            "compute_ms": compute_ms,
            "execution_indices_dtype": str(prepared.kernel_indices.dtype).removeprefix("torch."),
            "execution_indptr_dtype": str(prepared.kernel_indptr.dtype).removeprefix("torch."),
        }
    if (
        prepared.non_gather_plan is not None
        and prepared.alg_requested == "auto"
        and not (
            _is_iluvatar_runtime()
            and prepared.data.dtype == torch.complex64
            and os.environ.get("FLAGSPARSE_SPMV_CSR_COMPLEX_ROUTE") == "row_tile"
        )
    ):
        from . import _spmv_csr_transpose
        y, compute_ms = _spmv_phase(
            lambda: _spmv_csr_transpose.gather(prepared.data, x, prepared.non_gather_plan,
                                              prepared.n_rows, out=out), timing)
        return y, {
            "process_cpu_ms": 0.0, "process_gpu_ms": 0.0 if timing else None,
            "compute_ms": compute_ms,
            "execution_indices_dtype": str(prepared.kernel_indices.dtype).removeprefix("torch."),
            "execution_indptr_dtype": str(prepared.kernel_indptr.dtype).removeprefix("torch."),
        }
    if _spmv_transpose_scatter_enabled(prepared):
        from . import _spmv_csr_transpose

        y, compute_ms = _spmv_phase(
            lambda: _spmv_csr_transpose.compute(prepared, x, out), timing
        )
        return y, {
            "process_cpu_ms": 0.0,
            "process_gpu_ms": 0.0 if timing else None,
            "compute_ms": compute_ms,
            "execution_indices_dtype": str(prepared.kernel_indices.dtype).removeprefix("torch."),
            "execution_indptr_dtype": str(prepared.kernel_indptr.dtype).removeprefix("torch."),
        }
    alg = prepared.alg
    needs_process = prepared.transpose or alg in (
        "row_split_reduce",
        "row_adaptive_split",
        "legacy_bucket_vector",
    )

    def process():
        execution = _spmv_execution_matrix(prepared)
        plan = buckets = None
        if execution.n_rows and alg in ("row_split_reduce", "row_adaptive_split"):
            from . import _spmv_csr_kernels as kernels

            plan = kernels.build_plan(
                execution, execution.config, alg == "row_adaptive_split"
            )
        elif alg == "legacy_bucket_vector":
            buckets = _build_spmv_opt_runtime_buckets(execution)
        return execution, plan, buckets

    if needs_process:
        (execution, plan, buckets), process_ms = _spmv_phase(process, timing)
    else:
        execution, plan, buckets = prepared, None, None
        process_ms = 0.0 if timing else None

    def compute():
        vector = x.resolve_conj().contiguous()
        matrix = execution
        if matrix.data.is_conj():
            matrix = copy(matrix)
            matrix.data = matrix.data.resolve_conj()
            matrix._baseline_data = None
        if alg in SPMV_CSR_NEW_ALGORITHMS:
            from . import _spmv_csr_kernels as kernels

            y = (
                out
                if out is not None
                else torch.empty(
                    matrix.n_rows, dtype=matrix.data.dtype, device=matrix.data.device
                )
            )
            return kernels.compute(matrix, vector, y, alg, matrix.config, plan)
        if alg == "legacy_bucket_vector":
            return _triton_spmv_csr_impl_opt_prepared(
                matrix, vector, opt_buckets=buckets, out=out
            )
        if alg == "legacy_rowpar":
            return _triton_spmv_csr_impl_rowpar(
                matrix, vector, matrix._baseline_compute_dtype, out=out
            )
        return _triton_spmv_csr_impl_prepared(matrix, vector, out=out)

    y, compute_ms = _spmv_phase(compute, timing)
    return y, {
        "process_cpu_ms": 0.0,
        "process_gpu_ms": process_ms,
        "compute_ms": compute_ms,
        "execution_indices_dtype": str(execution.kernel_indices.dtype).removeprefix(
            "torch."
        ),
        "execution_indptr_dtype": str(execution.kernel_indptr.dtype).removeprefix(
            "torch."
        ),
    }


def _spmv_transpose_scatter_enabled(prepared):
    # Explicit algorithm requests retain their reduction and tuning contracts.
    return (
        prepared.transpose
        and prepared.alg_requested == "auto"
        and (
            prepared.data.dtype in (torch.float32, torch.complex64)
            or (
                _is_maca_runtime()
                and prepared.data.dtype == torch.float16
                and prepared.config_source != "explicit"
            )
        )
    )


def _execute_spmv_route_with_fallback(prepared, x, out=None, timing=False):
    try:
        y, meta = _execute_spmv_route(prepared, x, out, timing)
        return y, meta, prepared
    except Exception as exc:
        if (
            prepared.index_fallback_policy != "auto"
            or not _spmv_uses_int64_indices(prepared)
            or not _csr_config.is_index_compatibility_error(exc)
        ):
            raise
        fallback = _spmv_prepared_with_int32_indices(prepared, exc)
        y, meta = _execute_spmv_route(fallback, x, out, timing)
        return y, meta, fallback


def flagsparse_spmv_csr_run(
    prepared,
    x,
    *,
    alg=None,
    config=None,
    op=None,
    out=None,
    timing=False,
    return_time=False,
    return_meta=False,
):
    """Run a fixed CSR route; per-call process is included in the full event time.

    timing adds diagnostics from a separate run. It never changes ms = cpu + gpu.
    No segmented execution plan is retained between calls.
    """
    if not isinstance(prepared, PreparedCsrSpmv):
        raise TypeError("prepared must be PreparedCsrSpmv")
    with _spmv_device_context(prepared.data.device):
        if prepared.alg is None:
            prepared = _configure_spmv_route(copy(prepared), "auto")
        if op is not None and _normalize_spmv_op(op) != prepared.op:
            raise ValueError("op does not match prepared.op")
        if alg is not None or config is not None:
            _csr_config.assert_route_match(
                prepared.alg, prepared.config, alg, config, prepared.backend_caps
            )
        # Check overlap before contiguous materialization can hide an aliased x view.
        checked_x = _validate_spmv_x(x, prepared)
        _spmv_check_output(out, prepared, x)
        x = checked_x
        if not (return_time or return_meta or timing):
            if (_is_rocm_runtime() and prepared.data.dtype in (torch.float32, torch.complex64)
                    and prepared.kernel_indices.dtype == torch.int32
                    and prepared.kernel_indptr.dtype == torch.int32
                    and _spmv_transpose_scatter_enabled(prepared)):
                from . import _spmv_csr_transpose

                return _spmv_csr_transpose.compute(prepared, x, out)
            if (prepared.alg_requested == "auto" and prepared.backend_caps is not None
                    and prepared.backend_caps.backend == "cuda"
                    and getattr(prepared.data.device, "type", None) == "cuda"
                    and prepared.kernel_indices.dtype == torch.int32
                    and prepared.kernel_indptr.dtype == torch.int32
                    and prepared.config_source != "explicit"
                    and not os.environ.get("FLAGSPARSE_SPMV_CSR_KERNEL")
                    and not prepared.transpose):
                from ._cuda_sparse import csr_spmv

                return csr_spmv(prepared.data, prepared.kernel_indices,
                                prepared.kernel_indptr, x, prepared.n_rows, out=out,
                                checked_out=True)
            if (prepared.non_gather_plan is not None
                    and prepared.alg_requested == "auto"
                    and _is_mthreads_runtime()
                    and prepared.data.dtype in (torch.float16, torch.bfloat16)
                    and prepared.kernel_indices.dtype == torch.int32
                    and prepared.kernel_indptr.dtype == torch.int32
                    and not prepared.transpose):
                # This prepared route is already fixed. Avoid constructing
                # diagnostic phase dictionaries for an untimed gather call.
                return _mixed_spmx._musa_csr_spmv(
                    prepared.data.contiguous(), prepared.non_gather_plan[0],
                    prepared.non_gather_plan[1], x.contiguous(), prepared.n_rows,
                    prepared.data.dtype, torch.float32, out,
                )
            return _execute_spmv_route_with_fallback(prepared, x, out)[0]
        _ACCEL.synchronize()
        result, gpu_ms = _spmv_phase(
            lambda: _execute_spmv_route_with_fallback(prepared, x, out), True
        )
        y, phases, actual = result
        if timing:
            _, phases, _ = _execute_spmv_route_with_fallback(
                actual, x, out, timing=True
            )
        spec = get_spmv_csr_algorithm_spec(actual.alg)
        compute_dtype = _csr_config.compute_dtype(actual.alg, actual.data.dtype)
        scatter = _spmv_transpose_scatter_enabled(actual)
        nnz_balanced = (
            getattr(actual, "iluvatar_c32_nnz_plan", None) is not None
            and actual.alg_requested == "auto"
            and os.environ.get("FLAGSPARSE_SPMV_CSR_COMPLEX_ROUTE", "auto") == "auto"
        )
        non_gather = (
            actual.non_gather_plan is not None
            and actual.alg_requested == "auto"
            and not nnz_balanced
        )
        if scatter:
            compute_dtype = (
                "float32" if actual.data.dtype == torch.float16
                else str(actual.data.dtype).removeprefix("torch.")
            )
        if non_gather:
            compute_dtype = "complex64" if actual.data.is_complex() else "float32"
        if nnz_balanced:
            compute_dtype = "complex64"
        if _is_rocm_runtime() and actual.rocm_nnz_plan is not None:
            compute_dtype = str(actual.data.dtype).removeprefix("torch.")
        ms = phases["process_cpu_ms"] + gpu_ms
        meta = {
            "alg_requested": prepared.alg_requested,
            "alg_resolved": actual.alg,
            "alg": actual.alg,
            "implementation": "transpose_gather" if scatter else "nnz_balanced" if nnz_balanced else "batched_gather" if non_gather else actual.alg,
            "implementation_version": "1" if scatter or non_gather or nnz_balanced else spec["implementation_version"],
            "config": deepcopy(actual.config),
            "config_source": actual.config_source,
            "config_rejections": deepcopy(actual.config_rejections),
            **asdict(actual.backend_caps),
            "indices_dtype": phases["execution_indices_dtype"],
            "indptr_dtype": phases["execution_indptr_dtype"],
            "input_indices_dtype": str(prepared.kernel_indices.dtype).removeprefix(
                "torch."
            ),
            "input_indptr_dtype": str(prepared.kernel_indptr.dtype).removeprefix(
                "torch."
            ),
            "compute_dtype": compute_dtype,
            "component_dtype": {"complex64": "float32", "complex128": "float64"}.get(
                compute_dtype, compute_dtype
            ),
            "transpose_strategy": (
                "prepared_structure_gather" if _spmv_transpose_scatter_enabled(actual)
                else "per_run_csr_rebuild" if prepared.transpose else "none"
            ),
            "output_dtype": str(actual.data.dtype).removeprefix("torch."),
            "index_fallback_applied": actual.index_fallback_applied,
            "index_fallback_reason": actual.index_fallback_reason,
            "ms": ms,
            "gpu_ms": gpu_ms,
            "op_gpu_ms": gpu_ms,
            "op_total_ms": ms,
            "process_cpu_ms": phases["process_cpu_ms"],
        }
        if timing:
            meta.update(
                process_gpu_ms=phases["process_gpu_ms"], compute_ms=phases["compute_ms"]
            )
        if _is_rocm_runtime() and actual.rocm_nnz_plan is not None:
            meta.update(
                execution_kernel="rocm_nnz_balanced",
                nnz_prepare_ms=actual.rocm_nnz_plan["prepare_ms"],
                nnz_metadata_bytes=actual.rocm_nnz_plan["metadata_bytes"],
            )
        if nnz_balanced:
            meta["execution_kernel"] = "iluvatar_c32_nnz_balanced"
        if (
            getattr(actual, "iluvatar_f32_row_tile", None) is not None
            and actual.alg_requested == "auto"
        ):
            meta["execution_kernel"] = "iluvatar_f32_row_tile"
            meta["implementation"] = "iluvatar_f32_row_tile"
        if return_meta:
            return (y, ms, meta) if return_time else (y, meta)
        return (y, ms) if return_time else y


def flagsparse_spmv_csr(
    data=None,
    indices=None,
    indptr=None,
    x=None,
    shape=None,
    block_nnz=256,
    max_segments=None,
    out=None,
    return_time=False,
    return_meta=False,
    use_opt=None,
    prepared=None,
    transpose=None,
    op=None,
    index_fallback_policy="auto",
    *,
    alg=None,
    config=None,
    timing=False,
    out_dtype=None,
):
    """Native CSR SpMV; auto preserves the existing backend default algorithm.

    ``out_dtype`` (or ``out.dtype``) selects the cuSPARSE mixed outputs: float16 /
    bfloat16 -> float32, int8 -> int32 or float32. A real matrix times a complex
    ``x`` writes the complex type. Those combinations run in ``mixed_spmx``.
    """
    if (isinstance(prepared, PreparedCsrSpmv)
            and prepared.alg_requested == "auto" and prepared.backend_caps is not None
            and prepared.backend_caps.backend == "cuda"
            and getattr(prepared.data.device, "type", None) == "cuda"
            and prepared.kernel_indices.dtype == torch.int32
            and prepared.kernel_indptr.dtype == torch.int32
            and not prepared.transpose
            and prepared.config_source != "explicit"
            and not os.environ.get("FLAGSPARSE_SPMV_CSR_KERNEL")
            and all(value is None for value in (
                data, indices, indptr, shape, alg, config, use_opt, op, transpose,
            )) and out_dtype is None
            and not (return_time or return_meta)):
        from ._cuda_sparse import csr_spmv

        checked_x = _validate_spmv_x(x, prepared)
        _spmv_check_output(out, prepared, x)
        return csr_spmv(prepared.data, prepared.kernel_indices,
                        prepared.kernel_indptr, checked_x, prepared.n_rows, out=out,
                        checked_out=True)
    if (isinstance(prepared, PreparedCsrSpmv)
            and prepared.alg_requested == "auto" and prepared.non_gather_plan is not None
            and prepared.data.dtype in (torch.float16, torch.bfloat16)
            and _is_mthreads_runtime()
            and all(value is None for value in (
                data, indices, indptr, shape, alg, config, use_opt, op, transpose,
            )) and out_dtype is None):
        # The fixed prepared route validates x/out in run(). No route options
        # were supplied, so resolving the default algorithm again is redundant.
        return flagsparse_spmv_csr_run(
            prepared, x, out=out, timing=timing,
            return_time=return_time, return_meta=return_meta,
        )
    if (isinstance(prepared, PreparedCsrSpmv) and _is_rocm_runtime()
            and prepared.data.device.type == "cuda"
            and prepared.alg_requested == "auto" and prepared.transpose
            and prepared.data.dtype in (torch.float32, torch.complex64)
            and all(value is None for value in (
                data, indices, indptr, shape, alg, config, use_opt, op, transpose,
            )) and out_dtype is None):
        return flagsparse_spmv_csr_run(
            prepared, x, out=out, timing=timing,
            return_time=return_time, return_meta=return_meta,
        )
    if isinstance(prepared, _mixed_spmx.PreparedCsrMixedSpmv):
        if any(value is not None for value in (data, indices, indptr, shape)):
            raise ValueError("prepared mixed CSR calls must not also pass raw CSR arguments")
        if any(value is not None for value in (alg, config, use_opt, op, transpose)):
            raise ValueError("algorithm options do not apply to a prepared mixed CSR plan")
        result = _mixed_spmx.spmv_csr_mixed_prepared(
            prepared, x=x,
            out=out, return_time=bool(return_time or return_meta),
        )
        if not (return_time or return_meta):
            return result
        y, elapsed = result
        if return_meta:
            meta = {"route": "mixed_prepared", "compute_ms": elapsed, "op_total_ms": elapsed}
            return (y, elapsed, meta) if return_time else (y, meta)
        return y, elapsed
    if (
        prepared is None
        and torch.is_tensor(data)
        and _mixed_spmx.spmv_needs_mixed(
            data.dtype, x.dtype if torch.is_tensor(x) else None, out, out_dtype,
            op=op, transpose=bool(transpose),
            explicit_route=alg is not None or config is not None or use_opt is not None,
        )
    ):
        if alg is not None or config is not None or use_opt is not None:
            raise ValueError("alg/config/use_opt do not apply to mixed-precision SpMV")
        y = _mixed_spmx.spmv_csr_mixed(
            data, indices, indptr, x, shape, op=op, transpose=transpose,
            out=out, out_dtype=out_dtype, return_time=bool(return_time or return_meta),
        )
        if not (return_time or return_meta):
            return y
        y, elapsed = y
        if return_meta:
            meta = {"route": "mixed", "compute_ms": elapsed, "op_total_ms": elapsed}
            return (y, elapsed, meta) if return_time else (y, meta)
        return y, elapsed
    requested = _csr_config.normalize_alg(alg)
    if use_opt is not None:
        compatibility_alg = (
            "legacy_bucket_vector"
            if use_opt
            else "legacy_" + _spmv_csr_default_backend()
        )
        if alg is not None and requested not in ("auto", compatibility_alg):
            raise ValueError("use_opt conflicts with alg")
        requested = compatibility_alg
    op_code = _normalize_spmv_op(op, transpose=bool(transpose))
    if (
        op is not None
        and transpose is not None
        and bool(transpose) != _spmv_op_transposes(op_code)
    ):
        raise ValueError("transpose conflicts with op")

    # The Ascend segmented-scan lowering is unavailable; short f32 rows use a
    # TLE-DSA row-tiled kernel, while other cases retain the torch_npu fallback.
    if _is_ascend_runtime():
        if requested in SPMV_CSR_NEW_ALGORITHMS:
            raise NotImplementedError(f"CSR SpMV {requested} has no Ascend profile")
        if prepared is not None:
            if any(arg is not None for arg in (data, indices, indptr, shape)):
                raise ValueError(
                    "prepared CSR calls must not also pass raw CSR arguments"
                )
            if op is not None and op_code != prepared.op:
                raise ValueError("op does not match prepared.op")
            if transpose is not None and bool(transpose) != prepared.transpose:
                raise ValueError("transpose does not match prepared.transpose")
            op_code = prepared.op
            data = prepared.data
            indices = prepared.kernel_indices
            indptr = prepared.kernel_indptr
            shape = prepared.shape
            n_rows, n_cols = prepared.n_rows, prepared.n_cols
            x = _validate_spmv_x(x, prepared)
        else:
            if any(arg is None for arg in (data, indices, indptr, shape, x)):
                raise ValueError("data, indices, indptr, x, and shape are required")
            if data.ndim != 1 or indices.ndim != 1 or indptr.ndim != 1 or x.ndim != 1:
                raise ValueError("data, indices, indptr, and x must be 1D tensors")
            n_rows, n_cols = int(shape[0]), int(shape[1])
            if data.numel() != indices.numel() or indptr.numel() != n_rows + 1:
                raise ValueError("invalid CSR dimensions")
            if x.numel() != (n_rows if _spmv_op_transposes(op_code) else n_cols):
                raise ValueError("x shape does not match CSR operation")
        from . import _ascend_spmx

        state = _refresh_ascend_csr_state(prepared) if prepared is not None else None
        use_tle_short = (
            prepared is not None
            and data.dtype == torch.float32
            and op_code == SPMV_OP_NON
            and indices.dtype == torch.int32
            and data.numel() > 0
            and data.numel() < 2**31
            and x.stride(0) == 1 and not x.is_neg() and not data.is_neg()
            and (out is None or (out.stride(0) == 1 and not out.is_neg()))
            and _ascend_spmx.fits_narrow(data, x, n_rows, indices, indptr)
            and state["max_row_nnz"] <= 256
        )
        if use_tle_short:
            _spmv_check_output(out, prepared, x)
            timed = bool(return_time or return_meta)
            if timed:
                _ACCEL.synchronize()
            t0 = time.perf_counter()
            y = _triton_ascend_spmv_csr_short(prepared, x, out=out)
            if timed:
                _ACCEL.synchronize()
                elapsed = (time.perf_counter() - t0) * 1000.0
            else:
                elapsed = None
            if return_meta:
                meta = {
                    "route": "ascend_tle_short_fp32",
                    "symbolic_ms": 0.0 if timed else None,
                    "compute_ms": elapsed,
                    "op_total_ms": elapsed,
                }
                return (y, elapsed, meta) if return_time else (y, meta)
            return (y, elapsed) if return_time else y
        transposed = _spmv_op_transposes(op_code)
        n_out = n_cols if transposed else n_rows
        use_complex_rows = (
            not transposed and data.dtype == torch.complex64
            and _ascend_spmx.can_run(data, x, n_out)
            and _ascend_spmx.fits_narrow(data, x, n_out, indices, indptr)
        )
        use_mixed_rows = False
        if (
            data.dtype in (torch.float16, torch.bfloat16, torch.int8)
            and (data.dtype == x.dtype or x.dtype == torch.float32)
        ) or data.dtype == x.dtype == torch.float32:
            from . import _ascend_mixed

            acc_dtype = torch.int32 if data.dtype == torch.int8 else torch.float32
            use_mixed_rows = _ascend_mixed.can_run(data, x, n_out, acc_dtype, indices, indptr)
        use_mixed_scatter = (not use_mixed_rows and data.dtype == x.dtype
                             and data.dtype in (torch.float16, torch.bfloat16)
                             and _ascend_mixed.can_run(data, x, n_out, torch.float32, indices, indptr,
                                                       allow_negative=True, allow_wide=True))
        if use_mixed_rows or use_mixed_scatter or _ascend_spmx.can_run(data, x, n_out, allow_negative=True):
            timed = bool(return_time or return_meta)
            if timed:
                _ACCEL.synchronize()
                start = time.perf_counter()
            if use_complex_rows:
                from . import _ascend_spmm_rows

                y = _ascend_spmm_rows.run_rows(
                    data, indices, indptr, x.unsqueeze(1), n_out,
                ).squeeze(1)
                if out is not None:
                    out.copy_(y)
                    y = out
            elif use_mixed_rows:
                result_dtype = torch.int32 if data.dtype == torch.int8 else data.dtype
                acc_dtype = torch.int32 if data.dtype == torch.int8 else torch.float32
                y = _ascend_mixed.compressed(
                    data, indices, indptr, x, (n_rows, n_cols), transpose=transposed,
                    acc_dtype=acc_dtype, result_dtype=result_dtype, fast_spmv=True,
                )
                y = _mixed_spmx._finish(y, out, None, False)
            else:
                y = _ascend_spmx.run(
                    data, indptr, indices, x, n_out, major_size=n_rows,
                    major_ids=state["rows"] if state is not None else None,
                    swap=transposed, conjugate=op_code == SPMV_OP_CONJ_TRANS, out=out,
                )
            if timed:
                _ACCEL.synchronize()
            elapsed = (time.perf_counter() - start) * 1000.0 if timed else None
            if return_meta:
                route = "ascend_mixed_rows" if use_mixed_rows else "ascend_triton_scatter"
                meta = {"route": "ascend_complex_rows" if use_complex_rows else route,
                        "symbolic_ms": 0.0,
                        "compute_ms": elapsed, "op_total_ms": elapsed}
                return (y, elapsed, meta) if return_time else (y, meta)
            return (y, elapsed) if return_time else y
        row_ids = state["rows"] if state is not None else _ascend_csr_row_ids(indptr, n_rows)
        cols = state["cols"] if state is not None else indices.to(torch.int64).contiguous()

        def gather(source, order):
            compute_dtype = (
                torch.float32
                if source.dtype in (torch.float16, torch.bfloat16)
                else source.dtype
            )
            if source.dtype != compute_dtype:
                version = _ascend_csr_version(source)
                rhs = state["rhs"] if state is not None else None
                if rhs is None or rhs[0] is not source or rhs[2] != version or version is None:
                    rhs = (source, source.to(compute_dtype).contiguous(), version)
                    if state is not None:
                        state["rhs"] = rhs
                source = rhs[1]
            if _is_complex_dtype(source.dtype):
                return torch.view_as_complex(
                    torch.view_as_real(source).index_select(0, order)
                )
            if source.dtype == torch.float64:
                return source[order]
            return source.index_select(0, order)

        timed = bool(return_time or return_meta)
        if timed:
            _ACCEL.synchronize()
        t0 = time.perf_counter()
        if _spmv_op_transposes(op_code):
            compute_dtype = torch.float32 if data.dtype in (torch.float16, torch.bfloat16) else data.dtype
            y = torch.zeros((n_cols,), device=data.device, dtype=compute_dtype)
            # op(A) = A^H (conjugate transpose) needs the values conjugated too, not
            # just the row/col roles swapped -- op(A) = A^T (plain transpose) does not.
            vals = state["values"] if state is not None else data
            vals = vals.conj() if op_code == SPMV_OP_CONJ_TRANS else vals
            if vals.dtype != compute_dtype:
                vals = vals.to(compute_dtype).contiguous()
            _index_add_values(y, 0, cols, vals * gather(x, row_ids))
        else:
            compute_dtype = torch.float32 if data.dtype in (torch.float16, torch.bfloat16) else data.dtype
            y = torch.zeros((n_rows,), device=data.device, dtype=compute_dtype)
            values = state["values"] if state is not None else data
            if values.dtype != compute_dtype:
                values = values.to(compute_dtype).contiguous()
            _index_add_values(
                y, 0, row_ids,
                values * gather(x, cols),
            )
        if y.dtype != data.dtype:
            y = y.to(data.dtype)
        if out is not None:
            out.copy_(y)
            y = out
        if timed:
            _ACCEL.synchronize()
            elapsed = (time.perf_counter() - t0) * 1000.0
        else:
            elapsed = None
        if return_meta:
            meta = {
                "symbolic_ms": 0.0 if timed else None,
                "compute_ms": elapsed,
                "op_total_ms": elapsed,
            }
            return (y, elapsed, meta) if return_time else (y, meta)
        return (y, elapsed) if return_time else y
    if prepared is None:
        if any(value is None for value in (data, indices, indptr, shape)):
            raise ValueError(
                "data, indices, indptr, shape are required without prepared"
            )
        prepared = prepare_spmv_csr(
            data,
            indices,
            indptr,
            shape,
            block_nnz=block_nnz,
            max_segments=max_segments,
            op=op_code,
            index_fallback_policy=index_fallback_policy,
            alg=requested,
            config=config,
        )
    else:
        if op is not None and op_code != prepared.op:
            raise ValueError("op does not match prepared.op")
        if transpose is not None and bool(transpose) != prepared.transpose:
            raise ValueError("transpose does not match prepared.transpose")
        if shape is not None and tuple(shape) != prepared.shape:
            raise ValueError("shape does not match prepared.shape")
        # Historical callers prepare once and select use_opt on invocation.
        if use_opt is not None and prepared.alg_requested == "auto" and alg is None:
            prepared = _configure_spmv_route(copy(prepared), requested, config)
        else:
            _csr_config.assert_route_match(
                prepared.alg,
                prepared.config,
                requested if alg is not None or use_opt is not None else None,
                config,
                prepared.backend_caps,
            )
    return flagsparse_spmv_csr_run(
        prepared,
        x,
        out=out,
        timing=timing,
        return_time=return_time,
        return_meta=return_meta,
    )


def _coo_is_sorted_lex(row_i64, col_i64, n_cols):
    """True iff COO rows are non-decreasing lex order (row, col)."""
    n = row_i64.numel()
    if n <= 1:
        return True
    scale = max(1, int(n_cols))
    key = row_i64 * scale + col_i64
    return bool((key[1:] >= key[:-1]).all().item())


def coo_to_csr_for_spmv(data, row, col, shape, assume_sorted=False):
    """Convert COO to CSR triple (data, csr_col_indices, indptr) for SpMV."""
    n_rows, n_cols = int(shape[0]), int(shape[1])
    row64 = row.to(torch.int64)
    col64 = col.to(torch.int64)
    if row64.numel() == 0:
        indptr = torch.zeros(n_rows + 1, dtype=torch.int64, device=data.device)
        return data, col64.to(torch.int32), indptr

    if assume_sorted or _coo_is_sorted_lex(row64, col64, n_cols):
        row_s, col_s, data_s = row64, col64, data
    else:
        key = row64 * max(1, n_cols) + col64
        order = torch.argsort(key)
        row_s = row64[order]
        col_s = col64[order]
        data_s = _gather_values(data, order).to(data.dtype)

    indptr = torch.zeros(n_rows + 1, dtype=torch.int64, device=data.device)
    nnz = data_s.numel()
    if nnz > 0:
        nnz_per_row = torch.bincount(row_s, minlength=n_rows)
        indptr[1:] = torch.cumsum(nnz_per_row, dim=0)
    indices = col_s.to(torch.int32)
    return data_s, indices, indptr


def prepare_spmv_coo_tocsr(
    data,
    row,
    col,
    shape,
    block_nnz=256,
    max_segments=None,
    assume_sorted=False,
):
    """One-time COO → CSR + bucket metadata; use with ``flagsparse_spmv_coo_tocsr(..., prepared=p)``."""
    if not all(torch.is_tensor(t) for t in (data, row, col)):
        raise TypeError("data, row, col must all be torch.Tensor")
    if not all(_is_accel_tensor(t) for t in (data, row, col)):
        raise ValueError("data, row, col must all be CUDA tensors")
    if data.ndim != 1 or row.ndim != 1 or col.ndim != 1:
        raise ValueError("data, row, col must all be 1D tensors")
    if data.dtype not in SUPPORTED_SPMV_VALUE_DTYPES:
        raise TypeError(_spmv_dtype_error_message())
    n_rows, n_cols = int(shape[0]), int(shape[1])
    if row.numel() != col.numel() or data.numel() != row.numel():
        raise ValueError("data, row, col must have the same length")

    data_s, indices, indptr = coo_to_csr_for_spmv(
        data, row, col, shape, assume_sorted=assume_sorted
    )
    return prepare_spmv_csr(
        data_s,
        indices,
        indptr,
        shape,
        block_nnz=block_nnz,
        max_segments=max_segments,
    )


def flagsparse_spmv_coo_tocsr(
    data=None,
    row=None,
    col=None,
    x=None,
    shape=None,
    block_nnz=256,
    max_segments=None,
    out=None,
    return_time=False,
    use_opt=True,
    prepared=None,
    assume_sorted=False,
):
    """COO SpMV via CSR conversion: y = A @ x.

    Default ``use_opt=True`` enables the fast CSR-Vector path for float32/float64.
    If COO is already lex-sorted by (row, col), pass ``assume_sorted=True`` to skip ``argsort``.

    Steady-state: ``p = prepare_spmv_coo_tocsr(data, row, col, shape)`` then call with ``prepared=p``
    (``data``/``row``/``col`` may be omitted).
    """
    if prepared is not None:
        if x is None:
            raise TypeError("x is required")
        if shape is None:
            shape = prepared.shape
        sh = (int(shape[0]), int(shape[1]))
        if sh != prepared.shape:
            raise ValueError(
                f"shape {sh} does not match prepared.shape {prepared.shape}"
            )
        return flagsparse_spmv_csr(
            x=x,
            block_nnz=block_nnz,
            max_segments=max_segments,
            out=out,
            return_time=return_time,
            use_opt=bool(
                use_opt
                and prepared.supports_opt
                and prepared.data.dtype in (torch.float32, torch.float64)
            ),
            prepared=prepared,
        )

    if not all(torch.is_tensor(t) for t in (data, row, col, x)):
        raise TypeError("data, row, col, x must all be torch.Tensor")
    if not all(_is_accel_tensor(t) for t in (data, row, col, x)):
        raise ValueError("data, row, col, x must all be CUDA tensors")
    if data.ndim != 1 or row.ndim != 1 or col.ndim != 1 or x.ndim != 1:
        raise ValueError("data, row, col, x must all be 1D tensors")

    n_rows, n_cols = int(shape[0]), int(shape[1])
    if data.dtype not in SUPPORTED_SPMV_VALUE_DTYPES:
        raise TypeError(_spmv_dtype_error_message())
    if x.dtype != data.dtype:
        raise TypeError("x dtype must match data dtype")

    data_s, indices, indptr = coo_to_csr_for_spmv(
        data, row, col, shape, assume_sorted=assume_sorted
    )

    return flagsparse_spmv_csr(
        data_s,
        indices,
        indptr,
        x,
        shape,
        block_nnz=block_nnz,
        max_segments=max_segments,
        out=out,
        return_time=return_time,
        use_opt=bool(use_opt and data.dtype in (torch.float32, torch.float64)),
    )
