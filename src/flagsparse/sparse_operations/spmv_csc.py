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

"""Native CSC SpMV kernels and public helpers."""

from ._common import *
from . import mixed_spmx as _mixed_spmx
from ._rocm_sparse_cache import TensorPlanCache

import triton
import triton.language as tl

# Resolved once at import: the runtime cannot change under a live process, and
# prepare_spmv_csc sits on the per-call path.
_SPMV_CSC_CUDA = _backend_name() == "cuda"

SUPPORTED_SPMV_CSC_VALUE_DTYPES = (
    torch.float32,
    torch.float64,
    torch.complex64,
    torch.complex128,
)

SPMV_CSC_OP_NON = 0
SPMV_CSC_OP_TRANS = 1
SPMV_CSC_OP_CONJ_TRANS = 2
SPMV_CSC_OP_NAMES = {
    SPMV_CSC_OP_NON: "non",
    SPMV_CSC_OP_TRANS: "trans",
    SPMV_CSC_OP_CONJ_TRANS: "conj",
}
_SPMV_CSC_OP_NAME_TO_CODE = {name: code for code, name in SPMV_CSC_OP_NAMES.items()}
_ILUVATAR_CSC_GATHER_CACHE = TensorPlanCache(maxsize=16)


def _spmv_csc_dtype_error_message():
    return "CSC SpMV supports float32, float64, complex64, and complex128"


def _normalize_spmv_csc_op(op=None, transpose=False):
    if op is None:
        return SPMV_CSC_OP_TRANS if bool(transpose) else SPMV_CSC_OP_NON
    if isinstance(op, str):
        token = op.strip().lower()
        if token not in _SPMV_CSC_OP_NAME_TO_CODE:
            raise ValueError("op must be one of: 0=non, 1=trans, 2=conj")
        return _SPMV_CSC_OP_NAME_TO_CODE[token]
    try:
        op_code = int(op)
    except (TypeError, ValueError) as exc:
        raise ValueError("op must be one of: 0=non, 1=trans, 2=conj") from exc
    if op_code not in SPMV_CSC_OP_NAMES:
        raise ValueError("op must be one of: 0=non, 1=trans, 2=conj")
    return op_code


def _spmv_csc_op_to_name(op):
    return SPMV_CSC_OP_NAMES[_normalize_spmv_csc_op(op)]


def _spmv_csc_op_transposes(op):
    return _normalize_spmv_csc_op(op) in (
        SPMV_CSC_OP_TRANS,
        SPMV_CSC_OP_CONJ_TRANS,
    )


def _normalize_spmv_csc_index_fallback_policy(index_fallback_policy):
    policy = str(index_fallback_policy).lower()
    if policy not in ("auto", "strict"):
        raise ValueError("index_fallback_policy must be 'auto' or 'strict'")
    return policy


def _iluvatar_csc_nnz_enabled(data, n_cols, max_col_nnz):
    mean = data.numel() / max(1, n_cols)
    return (_is_iluvatar_runtime() and data.dtype in (torch.float32, torch.complex64)
            and mean <= 16 and max_col_nnz > max(128, 16 * mean))


class PreparedCscSpmv:
    """Prepared CSC metadata for repeated SpMV calls."""

    __slots__ = (
        "data",
        "kernel_indices",
        "kernel_indptr",
        "shape",
        "n_rows",
        "n_cols",
        "nnz",
        "block_nnz",
        "max_segments",
        "col_lengths",
        "max_col_nnz",
        "col_ids",
        "csr_delegate",
        "non_gather_plan",
        "maca_trans_plan",
        "iluvatar_nnz_plan",
        "op",
        "transpose",
        "index_fallback_policy",
        "index_fallback_applied",
        "index_fallback_reason",
        "launch_backend",
        "device_warp_size",
        "ascend_state",
    )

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
        max_col_nnz,
        col_lengths=None,
        op=None,
        transpose=False,
        col_ids=None,
        csr_delegate=None,
        index_fallback_policy="auto",
        index_fallback_applied=False,
        index_fallback_reason=None,
        launch_backend=None,
        device_warp_size=None,
    ):
        self.data = data
        self.kernel_indices = kernel_indices
        self.kernel_indptr = kernel_indptr
        self.shape = (int(shape[0]), int(shape[1]))
        self.n_rows = int(n_rows)
        self.n_cols = int(n_cols)
        self.nnz = int(data.numel())
        self.block_nnz = int(block_nnz)
        self.max_segments = int(max_segments)
        if col_lengths is None:
            col_lengths = kernel_indptr[1:] - kernel_indptr[:-1]
        self.col_lengths = col_lengths
        self.col_ids = col_ids
        self.csr_delegate = csr_delegate
        self.non_gather_plan = None
        self.maca_trans_plan = None
        self.iluvatar_nnz_plan = None
        if (_is_iluvatar_runtime() and _spmv_csc_op_transposes(
                _normalize_spmv_csc_op(op, transpose=transpose))
                and _iluvatar_csc_nnz_enabled(data, self.n_cols, max_col_nnz)):
            row_ids = torch.repeat_interleave(
                torch.arange(self.n_cols, device=data.device, dtype=torch.int32),
                col_lengths, output_size=self.nnz,
            )
            empty = torch.nonzero(col_lengths == 0).flatten().to(torch.int32)
            self.iluvatar_nnz_plan = row_ids, empty
        if ((_is_maca_runtime() or _is_iluvatar_runtime()) and _spmv_csc_op_transposes(
                _normalize_spmv_csc_op(op, transpose=transpose))
                and data.dtype in (torch.float32, torch.complex64)
                and not (_is_iluvatar_runtime()
                         and (csr_delegate is not None or self.iluvatar_nnz_plan is not None))):
            from . import _spmv_csr_transpose
            self.maca_trans_plan = _spmv_csr_transpose.make_plan(
                kernel_indices, kernel_indptr, None, self.n_cols)
            if (_is_iluvatar_runtime() and data.dtype == torch.complex64
                    and _normalize_spmv_csc_op(op, transpose=transpose) == SPMV_CSC_OP_CONJ_TRANS):
                self.maca_trans_plan[-1]["csc_c32_conj"] = True
        if (_normalize_spmv_csc_op(op, transpose=transpose) == SPMV_CSC_OP_NON
                and ((_SPMV_CSC_CUDA and data.dtype == torch.complex64)
                     or (_is_rocm_runtime() and not _is_ascend_runtime()
                         and data.dtype in (torch.complex64, torch.float32, torch.float16)))):
            from . import _spmv_csr_transpose
            # CSC(A) is CSR(A.T); transposing this topology gives row owners of A.
            self.non_gather_plan = _spmv_csr_transpose.prepare(
                kernel_indices, kernel_indptr, (self.n_cols, self.n_rows))
        self.max_col_nnz = int(max_col_nnz)
        self.op = _normalize_spmv_csc_op(op, transpose=transpose)
        self.transpose = _spmv_csc_op_transposes(self.op)
        self.index_fallback_policy = str(index_fallback_policy).lower()
        self.index_fallback_applied = bool(index_fallback_applied)
        self.index_fallback_reason = index_fallback_reason
        info = _get_device_backend_info(data.device)
        self.launch_backend = launch_backend or info["backend"]
        self.device_warp_size = int(
            device_warp_size
            if device_warp_size is not None
            else info["device_warp_size"]
        )
        self.ascend_state = None
        if _is_ascend_runtime() and (
            data.device.type != "npu" or data.dtype != torch.float32 or self.transpose
        ):
            _refresh_ascend_spmv_csc(self)


@triton.jit
def _spmv_csc_non_real_kernel(
    data_ptr,
    indices_ptr,
    indptr_ptr,
    x_ptr,
    y_ptr,
    alpha,
    n_cols,
    BLOCK_NNZ: tl.constexpr,
):
    """y += alpha * A @ x, accumulated with atomics.

    Only alpha lives here: this route scatters into y, so ``beta * y`` cannot be
    folded into the store and the C API applies it with a separate prologue
    (``_dense_scale_kernel``) before launching. This module's callers pass
    alpha = 1 into a zeroed y, which is the code this kernel always generated.
    """
    col = tl.program_id(0)
    seg = tl.program_id(1)
    if col >= n_cols:
        return
    start = tl.load(indptr_ptr + col)
    end = tl.load(indptr_ptr + col + 1)
    offs = start + seg * BLOCK_NNZ + tl.arange(0, BLOCK_NNZ)
    mask = offs < end
    rows = tl.load(indices_ptr + offs, mask=mask, other=0)
    vals = tl.load(data_ptr + offs, mask=mask, other=0.0)
    x_val = tl.load(x_ptr + col)
    tl.atomic_add(y_ptr + rows, alpha * vals * x_val, mask=mask, sem="relaxed")


@triton.jit
def _spmv_csc_non_complex_kernel(
    data_ri_ptr,
    indices_ptr,
    indptr_ptr,
    x_ri_ptr,
    y_ri_ptr,
    alpha_re,
    alpha_im,
    n_cols,
    BLOCK_NNZ: tl.constexpr,
):
    """Complex counterpart; see _spmv_csc_non_real_kernel for why beta is absent."""
    col = tl.program_id(0)
    seg = tl.program_id(1)
    if col >= n_cols:
        return
    start = tl.load(indptr_ptr + col)
    end = tl.load(indptr_ptr + col + 1)
    offs = start + seg * BLOCK_NNZ + tl.arange(0, BLOCK_NNZ)
    mask = offs < end
    rows = tl.load(indices_ptr + offs, mask=mask, other=0)
    a_re = tl.load(data_ri_ptr + offs * 2, mask=mask, other=0.0)
    a_im = tl.load(data_ri_ptr + offs * 2 + 1, mask=mask, other=0.0)
    x_re = tl.load(x_ri_ptr + col * 2)
    x_im = tl.load(x_ri_ptr + col * 2 + 1)
    prod_re = a_re * x_re - a_im * x_im
    prod_im = a_re * x_im + a_im * x_re
    out_re = alpha_re * prod_re - alpha_im * prod_im
    out_im = alpha_re * prod_im + alpha_im * prod_re
    tl.atomic_add(y_ri_ptr + rows * 2, out_re, mask=mask, sem="relaxed")
    tl.atomic_add(y_ri_ptr + rows * 2 + 1, out_im, mask=mask, sem="relaxed")


@triton.jit
def _spmv_csc_trans_real_kernel(
    data_ptr,
    indices_ptr,
    indptr_ptr,
    x_ptr,
    y_ptr,
    alpha,
    beta,
    n_cols,
    BLOCK_NNZ: tl.constexpr,
    MAX_SEGMENTS: tl.constexpr,
    HAS_BETA: tl.constexpr,
):
    """y = alpha * op(A) * x + beta * y, one program per column.

    Unlike the op="non" route this one is deterministic and writes every column
    exactly once, so both scalars fold into the store; no prologue is needed and
    an empty column still gets beta * y. This module's callers pass 1 and 0.
    """
    col = tl.program_id(0)
    if col >= n_cols:
        return
    start = tl.load(indptr_ptr + col)
    end = tl.load(indptr_ptr + col + 1)
    acc = tl.load(data_ptr + start, mask=start < end, other=0.0) * 0
    # Trip count comes from *this* column, not from the global longest one.
    # ``MAX_SEGMENTS`` is ceil(max_col_nnz / BLOCK_NNZ), a constexpr, so
    # ``for seg in range(MAX_SEGMENTS)`` made every column execute the same fixed number
    # of BLOCK_NNZ-wide masked loads no matter how short it is.  The waste is
    # ``MAX_SEGMENTS * BLOCK_NNZ / mean_col_nnz``: ~335x on amazon0601 (mean 8.4,
    # longest 2751) and ~93x on TSOPF_FS_b300_c1.  It is the same rectangle the
    # op="non" path had in its grid, just moved inside the kernel.
    # MAX_SEGMENTS is kept as a parameter so the launch signature and any explicit
    # max_segments override stay valid; it now only bounds the loop.
    n_seg = min(tl.cdiv(end - start, BLOCK_NNZ), MAX_SEGMENTS)
    for seg in tl.range(0, n_seg):
        offs = start + seg * BLOCK_NNZ + tl.arange(0, BLOCK_NNZ)
        mask = offs < end
        rows = tl.load(indices_ptr + offs, mask=mask, other=0)
        vals = tl.load(data_ptr + offs, mask=mask, other=0.0)
        x_vals = tl.load(x_ptr + rows, mask=mask, other=0.0)
        acc = acc + tl.sum(tl.where(mask, vals * x_vals, 0.0))
    out = alpha * acc
    if HAS_BETA:
        out = out + beta * tl.load(y_ptr + col)
    tl.store(y_ptr + col, out)


@triton.jit
def _spmv_csc_trans_complex_kernel(
    data_ri_ptr,
    indices_ptr,
    indptr_ptr,
    x_ri_ptr,
    y_ri_ptr,
    alpha_re,
    alpha_im,
    beta_re,
    beta_im,
    n_cols,
    BLOCK_NNZ: tl.constexpr,
    MAX_SEGMENTS: tl.constexpr,
    CONJ: tl.constexpr,
    HAS_BETA: tl.constexpr,
):
    """Complex counterpart; see _spmv_csc_trans_real_kernel."""
    col = tl.program_id(0)
    if col >= n_cols:
        return
    start = tl.load(indptr_ptr + col)
    end = tl.load(indptr_ptr + col + 1)
    acc_re = tl.load(data_ri_ptr + start * 2, mask=start < end, other=0.0) * 0
    acc_im = tl.load(data_ri_ptr + start * 2 + 1, mask=start < end, other=0.0) * 0
    # Same dynamic trip count as the real kernel; see there for the measurement.
    n_seg = min(tl.cdiv(end - start, BLOCK_NNZ), MAX_SEGMENTS)
    for seg in tl.range(0, n_seg):
        offs = start + seg * BLOCK_NNZ + tl.arange(0, BLOCK_NNZ)
        mask = offs < end
        rows = tl.load(indices_ptr + offs, mask=mask, other=0)
        a_re = tl.load(data_ri_ptr + offs * 2, mask=mask, other=0.0)
        a_im_raw = tl.load(data_ri_ptr + offs * 2 + 1, mask=mask, other=0.0)
        if CONJ:
            a_im = -a_im_raw
        else:
            a_im = a_im_raw
        x_re = tl.load(x_ri_ptr + rows * 2, mask=mask, other=0.0)
        x_im = tl.load(x_ri_ptr + rows * 2 + 1, mask=mask, other=0.0)
        prod_re = a_re * x_re - a_im * x_im
        prod_im = a_re * x_im + a_im * x_re
        acc_re = acc_re + tl.sum(tl.where(mask, prod_re, 0.0))
        acc_im = acc_im + tl.sum(tl.where(mask, prod_im, 0.0))
    out_re = alpha_re * acc_re - alpha_im * acc_im
    out_im = alpha_re * acc_im + alpha_im * acc_re
    if HAS_BETA:
        prev_re = tl.load(y_ri_ptr + col * 2)
        prev_im = tl.load(y_ri_ptr + col * 2 + 1)
        out_re = out_re + beta_re * prev_re - beta_im * prev_im
        out_im = out_im + beta_re * prev_im + beta_im * prev_re
    tl.store(y_ri_ptr + col * 2, out_re)
    tl.store(y_ri_ptr + col * 2 + 1, out_im)


def _prepare_spmv_csc_matrix(data, indices, indptr, shape, *, preserve_views=False):
    if not all(torch.is_tensor(t) for t in (data, indices, indptr)):
        raise TypeError("data, indices, indptr must all be torch.Tensor")
    if data.ndim != 1 or indices.ndim != 1 or indptr.ndim != 1:
        raise ValueError("data, indices, indptr must be 1D tensors")
    n_rows, n_cols = int(shape[0]), int(shape[1])
    if indptr.numel() != n_cols + 1:
        raise ValueError(
            f"indptr length must be n_cols+1={n_cols + 1}, got {indptr.numel()}"
        )
    if data.numel() != indices.numel():
        raise ValueError("data and indices must have the same length (nnz)")
    if not all(_is_accel_tensor(t) for t in (data, indices, indptr)):
        raise ValueError("data, indices, indptr must be CUDA tensors")
    if not all(t.device == data.device for t in (indices, indptr)):
        raise ValueError("data, indices, indptr must be on the same CUDA device")
    if data.dtype not in SUPPORTED_SPMV_CSC_VALUE_DTYPES and not (
        _is_ascend_runtime() and data.dtype in (torch.float16, torch.bfloat16, torch.int8)
    ):
        raise TypeError(_spmv_csc_dtype_error_message())
    if indices.dtype not in SUPPORTED_INDEX_DTYPES:
        raise TypeError("indices dtype must be torch.int32 or torch.int64")
    if indptr.dtype not in SUPPORTED_INDEX_DTYPES:
        raise TypeError("indptr dtype must be torch.int32 or torch.int64")
    if not preserve_views:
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
    if data.numel() > 0:
        min_index = int(indices.min().item())
        max_index = int(indices.max().item())
        if min_index < 0 or max_index >= n_rows:
            raise IndexError("indices out of range for n_rows")
    col_lengths = indptr[1:] - indptr[:-1]
    max_col_nnz = int(col_lengths.max().item()) if n_cols > 0 else 0
    return data, indices, indptr, n_rows, n_cols, col_lengths, max_col_nnz


def prepare_spmv_csc(
    data,
    indices,
    indptr,
    shape,
    block_nnz=256,
    max_segments=None,
    transpose=False,
    op=None,
    index_fallback_policy="auto",
    x=None,
):
    """Prepare CSC metadata and, on Ascend, reusable RHS conversion.

    Ascend int8 inputs accumulate in int32 by default, or float32 when the run
    requests that output. Converted operands refresh after in-place writes.
    Ascend FP32 non-transpose uses the original CSC arrays.
    """
    index_fallback_policy = _normalize_spmv_csc_index_fallback_policy(
        index_fallback_policy
    )
    op_code = _normalize_spmv_csc_op(op, transpose=transpose)
    if op is not None and bool(transpose) and op_code == SPMV_CSC_OP_NON:
        raise ValueError("transpose=True conflicts with op=non")
    native_fp32 = (_is_ascend_runtime() and op_code == SPMV_CSC_OP_NON
                   and torch.is_tensor(data) and data.device.type == "npu" and data.dtype == torch.float32)
    data, indices, indptr, n_rows, n_cols, col_lengths, max_col_nnz = (
        _prepare_spmv_csc_matrix(data, indices, indptr, shape, preserve_views=native_fp32)
    )
    block_nnz_use = int(block_nnz)
    if block_nnz_use <= 0:
        raise ValueError("block_nnz must be positive")
    launch = _spmv_rocm_launch_overrides(
        fmt="csc",
        dtype=data.dtype,
        max_row_nnz=max_col_nnz,
        nnz=data.numel(),
        block_nnz=block_nnz_use,
        device=data.device,
    )
    launch_backend = None
    device_warp_size = None
    if launch is not None:
        block_nnz_use = int(launch["block_nnz"])
        launch_backend = launch["backend"]
        device_warp_size = launch["device_warp_size"]
    if max_segments is None:
        max_segments_use = max((max_col_nnz + block_nnz_use - 1) // block_nnz_use, 1)
        while max_segments_use > 2048 and block_nnz_use < 65536:
            block_nnz_use *= 2
            max_segments_use = max(
                (max_col_nnz + block_nnz_use - 1) // block_nnz_use,
                1,
            )
    else:
        max_segments_use = max(1, int(max_segments))
    # Per-nonzero owning column, for the nnz-parallel op="non" kernel.  Built once here
    # (a structural conversion, so outside any timed window) rather than binary-searched
    # per launch; see _spmv_csc_non_real_nnzpar_kernel for why.
    col_ids = None
    if int(data.numel()) > 0 and not _spmv_csc_op_transposes(op_code) and not native_fp32:
        try:
            if _is_ascend_runtime():
                # A CSC indptr runs over columns, so its "row ids" are column ids.
                col_ids = _csr_row_ids_torch(indptr, n_cols, cache=False)
            else:
                # Deferred import: sddmm_csr only depends on _common, so there is no cycle,
                # but keeping it local avoids adding a load-time edge between operators.
                from .sddmm_csr import _build_row_ids

                col_ids = _build_row_ids(indptr.to(torch.int32), int(data.numel()))
        except Exception:
            col_ids = None
    # op="trans"/"conj": CSC(A) and CSR(A.T) are the same three arrays, so the
    # transposed product is a plain CSR SpMV -- and spmv_csr has the tuned CSR-Vector
    # bucket machinery this module never grew.  The bespoke CSC trans kernel runs one
    # program per column with a serial segment loop, which on a mean-8-nnz matrix is
    # mostly masked-off loads; delegating measured 4.39x geomean over 240 cases
    # (fp64 5.73x, complex128 8.22x) with 16 mild regressions, worst 0.75x.
    # prepare_spmv_csr already uses this same transpose-in-prepare technique for its own
    # trans/conj, so the timing convention matches the cuSPARSE baseline, which
    # materialises A.conj().T once outside the timed window.
    # CUDA only: this swaps which kernel actually runs, and the CSR-Vector bucket tiers
    # it lands on were tuned per backend separately.  Elsewhere the original CSC
    # transpose kernel is kept.
    csr_delegate = None
    if (
        (_SPMV_CSC_CUDA or (
            _is_iluvatar_runtime() and data.dtype == torch.float32
            and (data.numel() / max(1, n_cols) > 3 or max_col_nnz > 16)
            and not _iluvatar_csc_nnz_enabled(data, n_cols, max_col_nnz)
        ))
        and _spmv_csc_op_transposes(op_code)
        and int(data.numel()) > 0
    ):
        try:
            from .spmv_csr import prepare_spmv_csr

            delegate_values = data
            if op_code == SPMV_CSC_OP_CONJ_TRANS and _is_complex_dtype(data.dtype):
                delegate_values = data.conj()
                if hasattr(delegate_values, "resolve_conj"):
                    delegate_values = delegate_values.resolve_conj()
                delegate_values = delegate_values.contiguous()
            csr_delegate = prepare_spmv_csr(
                delegate_values,
                indices,
                indptr,
                (n_cols, n_rows),
                op="non",
                index_fallback_policy=index_fallback_policy,
            )
        except Exception:
            csr_delegate = None
    prepared = PreparedCscSpmv(
        data=data,
        kernel_indices=indices,
        kernel_indptr=indptr,
        shape=shape,
        n_rows=n_rows,
        n_cols=n_cols,
        block_nnz=block_nnz_use,
        max_segments=max_segments_use,
        max_col_nnz=max_col_nnz,
        col_lengths=col_lengths,
        col_ids=col_ids,
        csr_delegate=csr_delegate,
        op=op_code,
        index_fallback_policy=index_fallback_policy,
        launch_backend=launch_backend,
        device_warp_size=device_warp_size,
    )
    if _is_ascend_runtime() and x is not None:
        rhs = _validate_spmv_csc_x(x, prepared, op_code)
        if prepared.ascend_state is not None:
            prepared.ascend_state["rhs"] = (rhs, _ascend_spmv_csc_operand(rhs), _ascend_tensor_version(rhs))
    return prepared


def _validate_spmv_csc_x(x, prepared, op_code):
    if x is None or not torch.is_tensor(x):
        raise TypeError("x must be a torch.Tensor")
    if x.ndim != 1:
        raise ValueError("x must be a 1D tensor")
    if not _is_accel_tensor(x):
        raise ValueError("x must be a CUDA tensor")
    if x.dtype != prepared.data.dtype:
        raise TypeError("x dtype must match sparse matrix dtype")
    expected = prepared.n_rows if _spmv_csc_op_transposes(op_code) else prepared.n_cols
    if x.numel() != expected:
        raise ValueError(f"x length must be {expected}, got {x.numel()}")
    if x.device != prepared.data.device:
        raise ValueError("x must be on the same device as sparse matrix data")
    if _is_ascend_runtime() and x.dtype in (torch.float32, torch.complex64):
        return x
    return x.contiguous()


@triton.jit
def _spmv_csc_non_real_nnzpar_kernel(
    data_ptr,
    indices_ptr,
    col_ids_ptr,
    x_ptr,
    y_ptr,
    nnz,
    BLOCK: tl.constexpr,
):
    """One program per BLOCK nonzeros, independent of n_cols and max_col_nnz.

    The segmented kernel above launches ``grid = (n_cols, max_segments)`` with
    ``max_segments = ceil(max_col_nnz / BLOCK_NNZ)``, so the grid is a *rectangle sized
    by the longest column* while the useful work is only ``nnz / BLOCK_NNZ``.  The waste
    factor is roughly ``max_col_nnz / mean_col_nnz``: 327x on amazon0601 (403k columns,
    8.4 nonzeros each, longest 2751) and 93x on TSOPF_FS_b300_c1.  Tuning BLOCK_NNZ
    cannot fix that -- raising it to shrink the rectangle costs more than it saves, and
    a full sweep put the per-matrix oracle at only 1.09-1.38x over the current default.

    Flattening the grid over nonzeros removes the rectangle entirely.  Measured over the
    30-matrix corpus, fp32: **0.338 -> 1.403 of cupy's CSC SpMV**, with 21/30 matrices
    below 0.8x falling to 3/30, and up to 67.7x on a single matrix (wiki-Talk 14.52ms ->
    0.21ms).  BLOCK=256 is within 1% of the per-matrix oracle, so no adaptive rule is
    needed here.

    ``col_ids`` is built once in prepare by the same binary search the SDDMM path uses.
    Inlining that search into this kernel was measured a net loss there (0.710x kernel
    geomean), so it stays a precomputed array.
    """
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < nnz
    rows = tl.load(indices_ptr + offs, mask=mask, other=0)
    cols = tl.load(col_ids_ptr + offs, mask=mask, other=0)
    vals = tl.load(data_ptr + offs, mask=mask, other=0.0)
    xs = tl.load(x_ptr + cols, mask=mask, other=0.0)
    tl.atomic_add(y_ptr + rows, vals * xs, mask=mask, sem="relaxed")


@triton.jit
def _spmv_csc_non_complex_nnzpar_kernel(
    data_ri_ptr,
    indices_ptr,
    col_ids_ptr,
    x_ri_ptr,
    y_ri_ptr,
    nnz,
    BLOCK: tl.constexpr,
):
    """Complex counterpart of :func:`_spmv_csc_non_real_nnzpar_kernel`."""
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < nnz
    rows = tl.load(indices_ptr + offs, mask=mask, other=0)
    cols = tl.load(col_ids_ptr + offs, mask=mask, other=0)
    a_re = tl.load(data_ri_ptr + offs * 2, mask=mask, other=0.0)
    a_im = tl.load(data_ri_ptr + offs * 2 + 1, mask=mask, other=0.0)
    x_re = tl.load(x_ri_ptr + cols * 2, mask=mask, other=0.0)
    x_im = tl.load(x_ri_ptr + cols * 2 + 1, mask=mask, other=0.0)
    tl.atomic_add(y_ri_ptr + rows * 2, a_re * x_re - a_im * x_im, mask=mask, sem="relaxed")
    tl.atomic_add(y_ri_ptr + rows * 2 + 1, a_re * x_im + a_im * x_re, mask=mask, sem="relaxed")


SPMV_CSC_NNZPAR_BLOCK = 256


def _ascend_spmv_csc_indices(indices, indptr, n_cols):
    return (
        indices.to(torch.int64).contiguous(),
        _csr_row_ids_torch(indptr, n_cols, cache=False).to(torch.int64).contiguous(),
    )


def _ascend_spmv_csc_operand(tensor):
    if tensor.dtype == torch.int8:
        return tensor.to(torch.int32).contiguous()
    if tensor.dtype not in (torch.float16, torch.bfloat16):
        return tensor
    return tensor.to(torch.float32).contiguous()


def _ascend_spmv_csc_non(data, indices, indptr, n_cols):
    rows, cols = _ascend_spmv_csc_indices(indices, indptr, n_cols)
    order = torch.argsort(rows, stable=True)
    rows, cols = rows.index_select(0, order), cols.index_select(0, order)
    values = data.to(torch.float32).index_select(0, order)
    return values, rows, cols


def _ascend_tensor_version(tensor):
    try:
        return tensor._version
    except RuntimeError:
        return None


def _refresh_ascend_spmv_csc(prepared):
    versions = tuple(_ascend_tensor_version(tensor) for tensor in (
        prepared.data, prepared.kernel_indices, prepared.kernel_indptr
    ))
    state = prepared.ascend_state
    if state is not None and versions == state["versions"]:
        return
    if state is None or versions[1:] != state["versions"][1:]:
        rows, cols = _ascend_spmv_csc_indices(
            prepared.kernel_indices, prepared.kernel_indptr, prepared.n_cols
        )
        order = None
        if prepared.data.dtype in (torch.float16, torch.bfloat16, torch.float32) and prepared.op == SPMV_CSC_OP_NON:
            order = torch.argsort(rows, stable=True)
            rows, cols = rows.index_select(0, order), cols.index_select(0, order)
        state = {
            "rows": rows,
            "cols": cols,
            "spmv_rows": rows.to(torch.int32).contiguous(),
            "spmv_cols": cols.to(torch.int32).contiguous(),
            "order": order,
            "rhs": None,
        }
        prepared.ascend_state = state
    values = _ascend_spmv_csc_operand(prepared.data)
    if state["order"] is not None:
        values = values.index_select(0, state["order"])
    state["values"] = values
    state["versions"] = versions


def _ascend_spmv_csc_torch(prepared, x, op_code, out_dtype=None):
    """CSC SpMV fallback using torch_npu indexing primitives.

    CANN currently cannot lower the native CSC Triton kernels.  Keep this route
    local to Ascend; all other backends continue to use the kernels above.
    """
    n_rows, n_cols = prepared.n_rows, prepared.n_cols
    result_dtype = out_dtype or (
        torch.int32 if prepared.data.dtype == torch.int8 else prepared.data.dtype
    )
    compute_dtype = (
        torch.float32
        if prepared.data.dtype in (torch.float16, torch.bfloat16)
        else result_dtype if prepared.data.dtype == torch.int8 else prepared.data.dtype
    )
    nnz = int(prepared.nnz)
    if nnz == 0:
        out_len = n_cols if _spmv_csc_op_transposes(op_code) else n_rows
        return torch.zeros(out_len, dtype=result_dtype, device=prepared.data.device)
    _refresh_ascend_spmv_csc(prepared)
    state = prepared.ascend_state
    values, rows, cols = state["values"], state["rows"], state["cols"]
    version = _ascend_tensor_version(x)
    rhs = state["rhs"]
    if rhs is None or rhs[0] is not x or rhs[2] != version or version is None:
        rhs = (x, _ascend_spmv_csc_operand(x), version)
        state["rhs"] = rhs
    x = rhs[1]
    if prepared.data.dtype == torch.int8 and compute_dtype == torch.float32:
        values, x = values.float(), x.float()
    if op_code == SPMV_CSC_OP_CONJ_TRANS:
        values = values.conj()
    transposed = _spmv_csc_op_transposes(op_code)
    target, source = (cols, rows) if transposed else (rows, cols)
    out_len = n_cols if transposed else n_rows
    if x.dtype == torch.float64 or _is_complex_dtype(x.dtype):
        gathered = _gather_values(x, source)
    else:
        gathered = x.index_select(0, source)
    result = torch.zeros(out_len, dtype=compute_dtype, device=values.device)
    _index_add_values(result, 0, target, values * gathered)
    return result.to(result_dtype)


def _triton_spmv_csc_kernel(prepared, x, op_code):
    dtype = prepared.data.dtype
    trans = _spmv_csc_op_transposes(op_code)
    out_len = prepared.n_cols if trans else prepared.n_rows
    if (_is_rocm_runtime() and dtype in (torch.float32, torch.complex64)
            and (trans or prepared.non_gather_plan is not None)):
        from . import _spmv_rocm

        result = _spmv_rocm.multiply(
            prepared.data, prepared.kernel_indices, prepared.kernel_indptr, x,
            (prepared.n_cols, prepared.n_rows), "csr" if trans else "transpose", dtype,
            conjugate=op_code == SPMV_CSC_OP_CONJ_TRANS,
        )
        if result is not None:
            return result
    if (_SPMV_CSC_CUDA and prepared.data.device.type == "cuda" and trans
            and dtype in (torch.float32, torch.complex64)):
        from ._cuda_sparse import csr_spmv, remember_csc

        result = csr_spmv(prepared.data, prepared.kernel_indices,
                          prepared.kernel_indptr, x, out_len,
                          conjugate=op_code == SPMV_CSC_OP_CONJ_TRANS)
        remember_csc(prepared, x, op_code)
        return result
    if trans and prepared.iluvatar_nnz_plan is not None:
        from ._spmv_csr_nnz import _complex_nnz_kernel, _nnz_kernel

        row_ids, empty = prepared.iluvatar_nnz_plan
        result = torch.empty(out_len, dtype=dtype, device=prepared.data.device)
        if dtype == torch.complex64:
            _complex_nnz_kernel[(triton.cdiv(max(prepared.nnz, empty.numel()), 128),)](
                torch.view_as_real(prepared.data.resolve_conj()),
                prepared.kernel_indices, prepared.kernel_indptr, row_ids,
                torch.view_as_real(x.contiguous().resolve_conj()), torch.view_as_real(result),
                empty, empty.numel(), prepared.nnz, 128,
                CONJUGATE=op_code == SPMV_CSC_OP_CONJ_TRANS,
                CACHE_MODIFIER=".cg", num_warps=1,
            )
        else:
            _nnz_kernel[(triton.cdiv(max(prepared.nnz, empty.numel()), 256),)](
                prepared.data, prepared.kernel_indices, prepared.kernel_indptr, row_ids,
                x.contiguous(), result, empty, empty.numel(), prepared.nnz, 256,
                tl.float32, num_warps=1,
            )
        return result
    if trans and prepared.maca_trans_plan is not None:
        from . import _spmv_csr_transpose
        return _spmv_csr_transpose.gather(
            prepared.data, x, prepared.maca_trans_plan, out_len,
            conjugate=op_code == SPMV_CSC_OP_CONJ_TRANS)
    if not trans and prepared.non_gather_plan is not None:
        from . import _spmv_csr_transpose
        return _spmv_csr_transpose.gather(prepared.data, x, prepared.non_gather_plan, out_len)
    if trans and prepared.nnz != 0:
        csr_delegate = getattr(prepared, "csr_delegate", None)
        if csr_delegate is not None:
            from .spmv_csr import flagsparse_spmv_csr

            # Let spmv_csr allocate: it fills the whole vector, so zeroing first is a
            # wasted memset -- that alone moved the operator 0.765 -> 0.940.
            # use_opt=False deliberately: the bucketed path measured 0.39x on fp32,
            # while the default matches the oracle over both (4.39x vs 4.41x).
            return flagsparse_spmv_csr(
                prepared=csr_delegate, x=x, use_opt=None if _is_iluvatar_runtime() else False,
            )
    y = torch.zeros(out_len, dtype=dtype, device=prepared.data.device)
    if prepared.nnz == 0:
        return y
    if not trans:
        col_ids = getattr(prepared, "col_ids", None)
        if col_ids is not None:
            # nnz-parallel path: grid scales with nnz instead of n_cols x max_segments.
            nnz = int(prepared.nnz)
            grid_nnz = (triton.cdiv(nnz, SPMV_CSC_NNZPAR_BLOCK),)
            if _is_complex_dtype(dtype):
                data_ri = torch.view_as_real(prepared.data).reshape(-1)
                x_ri = torch.view_as_real(x).reshape(-1)
                y_ri = torch.zeros(out_len * 2, dtype=data_ri.dtype, device=y.device)
                _spmv_csc_non_complex_nnzpar_kernel[grid_nnz](
                    data_ri,
                    prepared.kernel_indices,
                    col_ids,
                    x_ri,
                    y_ri,
                    nnz,
                    BLOCK=SPMV_CSC_NNZPAR_BLOCK,
                )
                y.copy_(torch.view_as_complex(y_ri.reshape(out_len, 2)))
                return y
            _spmv_csc_non_real_nnzpar_kernel[grid_nnz](
                prepared.data,
                prepared.kernel_indices,
                col_ids,
                x,
                y,
                nnz,
                BLOCK=SPMV_CSC_NNZPAR_BLOCK,
            )
            return y
        grid = (prepared.n_cols, prepared.max_segments)
        if _is_complex_dtype(dtype):
            data_ri = torch.view_as_real(prepared.data).reshape(-1)
            x_ri = torch.view_as_real(x).reshape(-1)
            y_ri = torch.zeros(out_len * 2, dtype=data_ri.dtype, device=y.device)
            _spmv_csc_non_complex_kernel[grid](
                data_ri,
                prepared.kernel_indices,
                prepared.kernel_indptr,
                x_ri,
                y_ri,
            # y = op(A) @ x here; alpha/beta exist for the C API's
            # cuSPARSE-compatible signature and fold away at 1 / 0.
                1,
                0,
                prepared.n_cols,
                BLOCK_NNZ=prepared.block_nnz,
            )
            y.copy_(torch.view_as_complex(y_ri.reshape(out_len, 2)))
            return y
        _spmv_csc_non_real_kernel[grid](
            prepared.data,
            prepared.kernel_indices,
            prepared.kernel_indptr,
            x,
            y,
            1,                       # alpha; beta is a prologue on this route
            prepared.n_cols,
            BLOCK_NNZ=prepared.block_nnz,
        )
        return y
    grid = (prepared.n_cols,)
    if _is_complex_dtype(dtype):
        data_ri = torch.view_as_real(prepared.data).reshape(-1)
        x_ri = torch.view_as_real(x).reshape(-1)
        y_ri = torch.empty(out_len * 2, dtype=data_ri.dtype, device=y.device)
        _spmv_csc_trans_complex_kernel[grid](
            data_ri,
            prepared.kernel_indices,
            prepared.kernel_indptr,
            x_ri,
            y_ri,
            1,
            0,
            0,
            0,
            prepared.n_cols,
            BLOCK_NNZ=prepared.block_nnz,
            MAX_SEGMENTS=prepared.max_segments,
            CONJ=(op_code == SPMV_CSC_OP_CONJ_TRANS),
            HAS_BETA=False,
        )
        y.copy_(torch.view_as_complex(y_ri.reshape(out_len, 2)))
        return y
    _spmv_csc_trans_real_kernel[grid](
        prepared.data,
        prepared.kernel_indices,
        prepared.kernel_indptr,
        x,
        y,
        1,
        0,
        prepared.n_cols,
        BLOCK_NNZ=prepared.block_nnz,
        MAX_SEGMENTS=prepared.max_segments,
        HAS_BETA=False,
    )
    return y


def _spmv_csc_uses_int64_indices(prepared):
    return (
        prepared.kernel_indices.dtype == torch.int64
        or prepared.kernel_indptr.dtype == torch.int64
    )


def _spmv_csc_int32_fallback_blocker(prepared):
    if prepared.nnz > _INDEX_LIMIT_INT32:
        return f"nnz {prepared.nnz} cannot fit int32"
    if prepared.kernel_indices.numel() > 0:
        max_row = int(prepared.kernel_indices.max().item())
        if max_row > _INDEX_LIMIT_INT32:
            return f"row index {max_row} cannot fit int32"
    if prepared.kernel_indptr.numel() > 0:
        max_ptr = int(prepared.kernel_indptr[-1].item())
        if max_ptr > _INDEX_LIMIT_INT32:
            return f"indptr offset {max_ptr} cannot fit int32"
    return None


def _spmv_csc_prepared_with_int32_indices(prepared, reason):
    blocker = _spmv_csc_int32_fallback_blocker(prepared)
    if blocker is not None:
        raise RuntimeError(f"int32 fallback is unsafe: {blocker}") from reason
    return PreparedCscSpmv(
        data=prepared.data,
        kernel_indices=prepared.kernel_indices.to(torch.int32).contiguous(),
        kernel_indptr=prepared.kernel_indptr.to(torch.int32).contiguous(),
        shape=prepared.shape,
        n_rows=prepared.n_rows,
        n_cols=prepared.n_cols,
        block_nnz=prepared.block_nnz,
        max_segments=prepared.max_segments,
        max_col_nnz=prepared.max_col_nnz,
        col_lengths=prepared.col_lengths,
        op=prepared.op,
        index_fallback_policy=prepared.index_fallback_policy,
        index_fallback_applied=True,
        index_fallback_reason=str(reason),
        launch_backend=prepared.launch_backend,
        device_warp_size=prepared.device_warp_size,
    )


def _run_spmv_csc_prepared_with_fallback(prepared, x, op_code):
    if _is_ascend_runtime():
        from . import _ascend_spmx

        transposed = _spmv_csc_op_transposes(op_code)
        n_rows = prepared.n_cols if transposed else prepared.n_rows
        if op_code == SPMV_CSC_OP_TRANS and prepared.data.dtype == x.dtype == torch.float32:
            from . import _ascend_mixed

            if _ascend_mixed.can_run(
                prepared.data, x, n_rows, torch.float32,
                prepared.kernel_indices, prepared.kernel_indptr,
            ):
                return _ascend_mixed.compressed(
                    prepared.data, prepared.kernel_indices, prepared.kernel_indptr, x,
                    (prepared.n_cols, prepared.n_rows), transpose=False,
                    acc_dtype=torch.float32, result_dtype=torch.float32, fast_spmv=True,
                )
        row_owned = (
            not (torch.is_grad_enabled() and (prepared.data.requires_grad or x.requires_grad))
            and (
                (
                    prepared.data.dtype == torch.complex64
                    and x.dtype == torch.complex64
                ) or (
                    prepared.data.dtype == torch.float32
                    and x.dtype == torch.float32
                    and op_code == SPMV_CSC_OP_TRANS
                )
            )
        )
        if row_owned:
            from . import _ascend_spmm_rows

            dense = x.reshape(-1, 1)
            if (not _ascend_spmm_rows.supports(prepared.data, dense)
                    or not _ascend_spmx.fits_narrow(
                        prepared.data, x, n_rows,
                        prepared.kernel_indices, prepared.kernel_indptr,
                    )):
                return _ascend_spmv_csc_torch(prepared, x, op_code)
            values = prepared.data.conj() if op_code == SPMV_CSC_OP_CONJ_TRANS else prepared.data
            if transposed:
                columns, ptr, order = prepared.kernel_indices, prepared.kernel_indptr, None
            else:
                columns, ptr, order = _ascend_spmm_rows.csc_topology(
                    prepared.kernel_indices, prepared.kernel_indptr,
                    prepared.n_rows, prepared.n_cols, cache=None,
                )
            result = _ascend_spmm_rows.run_rows(
                values, columns, ptr, dense, n_rows,
                order=order, result_dtype=values.dtype,
            )
            return result.squeeze(1)
        if not transposed and _ascend_spmx.can_run_spmv_csc_fp32(
            prepared.data, prepared.kernel_indices, prepared.kernel_indptr, x, n_rows,
        ):
            return _ascend_spmx.run_spmv_csc_fp32(
                prepared.data, prepared.kernel_indices, prepared.kernel_indptr, x, n_rows,
            )
        if _ascend_spmx.can_run(prepared.data, x, n_rows, allow_negative=True):
            return _ascend_spmx.run(
                prepared.data, prepared.kernel_indptr, prepared.kernel_indices, x, n_rows,
                major_size=prepared.n_cols, swap=not transposed,
                conjugate=op_code == SPMV_CSC_OP_CONJ_TRANS,
            )
        return _ascend_spmv_csc_torch(prepared, x, op_code)
    try:
        return _triton_spmv_csc_kernel(prepared, x, op_code)
    except RuntimeError as exc:
        if (
            prepared.index_fallback_policy != "auto"
            or not _spmv_csc_uses_int64_indices(prepared)
        ):
            raise
        fallback_prepared = _spmv_csc_prepared_with_int32_indices(prepared, exc)
        return _triton_spmv_csc_kernel(fallback_prepared, x, op_code)


_SPMV_CSC_VIA_MIXED_DTYPES = (torch.float16, torch.bfloat16, torch.int8)
_ROCM_CSC_GATHER_CACHE = TensorPlanCache()
_MACA_CSC_INT_CACHE = TensorPlanCache()
_ILUVATAR_CSC_INT_CACHE = TensorPlanCache()


def _spmv_csc_via_mixed(data, indices, indptr, x, shape, op_code, out, out_dtype,
                        return_time, return_meta):
    """CSC(A) arrays read two ways, both accumulating in float32 / int32.

    op='non': entry p of column c is (row=indices[p], col=c) -- a COO product.
    op='trans'/'conj': CSC(A) is CSR(A.T), so it is a plain CSR product
    (conj is the identity on these real dtypes).
    """
    if _is_complex_dtype(data.dtype):
        raise TypeError("mixed CSC SpMV takes real values")
    n_rows, n_cols = int(shape[0]), int(shape[1])
    if indptr.numel() != n_cols + 1 or data.numel() != indices.numel():
        raise ValueError("invalid CSC dimensions")
    timed = bool(return_time or return_meta)
    if _is_ascend_runtime():
        _mixed_spmx._check_1d((data, "data"), (indices, "indices"), (indptr, "indptr"), (x, "x"))
        transposed = _spmv_csc_op_transposes(op_code)
        n_in, n_out = (n_rows, n_cols) if transposed else (n_cols, n_rows)
        if x.numel() != n_in:
            raise ValueError("x shape does not match CSC operation")
        if out is not None and (out.shape != (n_out,) or out.device != x.device):
            raise ValueError("out shape/device must match the CSC SpMV result")
        result_dtype, acc_dtype = _mixed_spmx._resolve_types(data.dtype, x.dtype, out, out_dtype, True)
        start = _mixed_spmx._start(timed)
        result = _mixed_spmx._ascend_mixed_product(
            data, indices, indptr, x, (n_cols, n_rows), result_dtype, acc_dtype,
            transpose=not transposed,
        )
        if result is not None:
            result = _mixed_spmx._finish(result, out, start, timed)
            if not return_meta:
                return result
            result, elapsed = result
            meta = {"route": "ascend_mixed_rows", "execution_path": "triton",
                    "compute_ms": elapsed, "op_total_ms": elapsed}
            return (result, elapsed, meta) if return_time else (result, meta)
    if (_is_rocm_runtime() and data.dtype == x.dtype == torch.int8
            and op_code == SPMV_CSC_OP_NON
            and _mixed_spmx._requested_out_dtype(out, out_dtype) in (None, torch.int32)):
        from . import _spmv_rocm

        _mixed_spmx._check_1d((data, "data"), (indices, "indices"), (indptr, "indptr"), (x, "x"))
        if indices.dtype not in SUPPORTED_INDEX_DTYPES or indptr.dtype not in SUPPORTED_INDEX_DTYPES:
            raise TypeError("indices and indptr must be int32 or int64")
        if any(t.device != data.device for t in (indices, indptr, x)) or x.numel() != n_cols:
            raise ValueError("x and CSC indices must match matrix shape and device")
        if out is not None and (out.shape != (n_rows,) or out.device != x.device):
            raise ValueError("out shape/device must match the CSC SpMV result")
        t0 = _mixed_spmx._start(timed)
        y = _spmv_rocm.multiply(data, indices, indptr, x, (n_cols, n_rows), "transpose", torch.int32)
        if y is not None:
            result = _mixed_spmx._finish(y, out, t0, timed)
            if not return_meta:
                return result
            y, elapsed = result
            meta = {"route": "rocm_csc_gather", "compute_ms": elapsed, "op_total_ms": elapsed}
            return (y, elapsed, meta) if return_time else (y, meta)
    if (_SPMV_CSC_CUDA and data.device.type == "cuda" and data.dtype == torch.int8):
        from ._cuda_sparse import csr_spmv, transpose_topology

        _mixed_spmx._check_1d((data, "data"), (indices, "indices"),
                              (indptr, "indptr"), (x, "x"))
        trans = _spmv_csc_op_transposes(op_code)
        length, input_length = (n_cols, n_rows) if trans else (n_rows, n_cols)
        if x.numel() != input_length:
            raise ValueError("x shape does not match CSC operation")
        if any(t.device != data.device for t in (indices, indptr, x)):
            raise ValueError("CSC inputs must be on the same device")
        if indices.dtype not in SUPPORTED_INDEX_DTYPES or indptr.dtype not in SUPPORTED_INDEX_DTYPES:
            raise TypeError("indices and indptr must be int32 or int64")
        result_dtype, _ = _mixed_spmx._resolve_types(data.dtype, x.dtype, out, out_dtype, False)
        if out is not None and (out.shape != (length,) or out.device != data.device):
            raise ValueError("out shape/device must match the CSC SpMV result")
        t0 = _mixed_spmx._start(timed)
        cols, ptr, order = indices, indptr, None
        if not trans:
            cols, ptr, order = transpose_topology(indices, indptr, (n_cols, n_rows))
        y = csr_spmv(data, cols, ptr, x, length, out=out,
                     out_dtype=result_dtype, order=order)
        result = _mixed_spmx._finish(y, out, t0, timed)
        if not timed:
            return result
        y, elapsed = result
        if return_meta:
            meta = {"route": "cuda_csc_int_gather", "compute_ms": elapsed, "op_total_ms": elapsed}
            return (y, elapsed, meta) if return_time else (y, meta)
        return y, elapsed
    requested_dtype = _mixed_spmx._requested_out_dtype(out, out_dtype)
    if data.dtype == torch.int8 and (
        (_is_maca_runtime() and requested_dtype in (None, torch.int32, torch.float32))
        or (_is_iluvatar_runtime() and requested_dtype in (None, torch.int32))
    ):
        from . import _spmv_csr_transpose
        from ._spmv_csc_maca import int_gather

        _mixed_spmx._check_1d((data, "data"), (indices, "indices"),
                              (indptr, "indptr"), (x, "x"))
        trans = _spmv_csc_op_transposes(op_code)
        length, input_length = (n_cols, n_rows) if trans else (n_rows, n_cols)
        if x.numel() != input_length:
            raise ValueError("x shape does not match CSC operation")
        if any(t.device != data.device for t in (indices, indptr, x)):
            raise ValueError("CSC inputs must be on the same device")
        if indices.dtype not in SUPPORTED_INDEX_DTYPES or indptr.dtype not in SUPPORTED_INDEX_DTYPES:
            raise TypeError("indices and indptr must be int32 or int64")
        result_dtype, _ = _mixed_spmx._resolve_types(data.dtype, x.dtype, out, out_dtype, False)
        if out is not None and (out.shape != (length,) or out.device != data.device):
            raise ValueError("out shape/device must match the CSC SpMV result")
        t0 = _mixed_spmx._start(timed)
        sources, options = (indices, indptr), (n_rows, n_cols, trans)
        if _is_maca_runtime():
            options += (torch.cuda.current_stream(data.device),)
        cache = _ILUVATAR_CSC_INT_CACHE if _is_iluvatar_runtime() else _MACA_CSC_INT_CACHE
        plan = cache.get(sources, options)
        if plan is None:
            plan = (_spmv_csr_transpose.make_plan(indices.contiguous(), indptr.contiguous(), None, n_cols)
                    if trans else _spmv_csr_transpose.prepare(indices, indptr, (n_cols, n_rows)))
            cache.put(sources, options, plan)
        if _is_iluvatar_runtime():
            state = plan[6]
            try:
                version = data._version
            except RuntimeError:
                version = None
            if (version is None or state.get("int_source") is not data
                    or state.get("int_version") != version):
                values = data if plan[2] is None else _gather_values(data, plan[2]).contiguous()
                mixed_plan = _mixed_spmx.prepare_spmv_csr_mixed(
                    values, plan[0], plan[1], x.dtype, (length, input_length),
                    out_dtype=result_dtype,
                )
                state.update(int_source=data, int_version=version, int_plan=mixed_plan)
            y = _mixed_spmx.spmv_csr_mixed_prepared(state["int_plan"], x, out=out)
        elif result_dtype == torch.float32:
            target = torch.empty(length, dtype=result_dtype, device=data.device)
            y = _spmv_csr_transpose.gather(data, x, plan, length, out=target)
        else:
            y = int_gather(data, x, plan, length, result_dtype, out)
        y = _mixed_spmx._finish(y, out, t0, timed)
        if not timed:
            return y
        y, elapsed = y
        if return_meta:
            route = "iluvatar_csc_int_gather" if _is_iluvatar_runtime() else "maca_csc_int_gather"
            meta = {"route": route, "compute_ms": elapsed, "op_total_ms": elapsed}
            return (y, elapsed, meta) if return_time else (y, meta)
        return y, elapsed
    if (
        _is_iluvatar_runtime()
        and data.dtype == torch.float16
        and not _spmv_csc_op_transposes(op_code)
    ):
        from . import _spmv_csr_transpose

        _mixed_spmx._check_1d((data, "data"), (indices, "indices"), (indptr, "indptr"), (x, "x"))
        if x.numel() != n_cols:
            raise ValueError("x shape does not match CSC operation")
        if x.device != data.device or indices.device != data.device or indptr.device != data.device:
            raise ValueError("CSC inputs must be on the same device")
        result_dtype, _ = _mixed_spmx._resolve_types(data.dtype, x.dtype, out, out_dtype, False)
        if out is not None and (out.shape != (n_rows,) or out.device != data.device):
            raise ValueError("out shape/device must match the CSC SpMV result")
        sources, options = (indices, indptr), (n_rows, n_cols, data.device)
        plan = _ILUVATAR_CSC_GATHER_CACHE.get(sources, options)
        if plan is None:
            plan = _spmv_csr_transpose.prepare(indices, indptr, (n_cols, n_rows))
            _ILUVATAR_CSC_GATHER_CACHE.put(sources, options, plan)
        target = out
        if target is None and result_dtype != data.dtype:
            target = torch.empty(n_rows, dtype=result_dtype, device=data.device)
        t0 = _mixed_spmx._start(timed)
        y = _spmv_csr_transpose.gather(data, x, plan, n_rows, out=target)
        y = _mixed_spmx._finish(y, out, t0, timed)
        if not timed:
            return y
        y, elapsed = y
        if return_meta:
            meta = {"route": "iluvatar_csc_gather", "compute_ms": elapsed, "op_total_ms": elapsed}
            return (y, elapsed, meta) if return_time else (y, meta)
        return y, elapsed
    if (_is_rocm_runtime() and not _is_ascend_runtime()
            and data.dtype == torch.float16 and not _spmv_csc_op_transposes(op_code)):
        # CSC(A) is CSR(A.T).  A prepared gather plan computes A @ x by
        # grouping entries by output row, avoiding the per-nnz FP32 atomic
        # path used by the generic mixed COO fallback.
        from . import _spmv_csr_transpose, _spmv_rocm
        _mixed_spmx._check_1d((data, "data"), (x, "x"), (indices, "indices"), (indptr, "indptr"))
        if x.numel() != n_cols:
            raise ValueError("x shape does not match CSC operation")
        if any(t.device != data.device for t in (x, indices, indptr)):
            raise ValueError("CSC inputs must be on the same device")
        result_dtype, _ = _mixed_spmx._resolve_types(data.dtype, x.dtype, out, out_dtype, False)
        if out is not None and (out.shape != (n_rows,) or out.device != data.device):
            raise ValueError("out shape/device must match the CSC SpMV result")
        t0 = _mixed_spmx._start(timed)
        y = _spmv_rocm.multiply(
            data, indices, indptr, x, (n_cols, n_rows), "transpose", result_dtype, out=out
        )
        if y is None:
            sources = (indices, indptr)
            stream = torch._C._cuda_getCurrentRawStream(data.device.index)
            options = (n_rows, n_cols, stream)
            plan = _ROCM_CSC_GATHER_CACHE.get(sources, options)
            if plan is None:
                plan = _spmv_csr_transpose.prepare(indices, indptr, (n_cols, n_rows))
                _ROCM_CSC_GATHER_CACHE.put(sources, options, plan)
            target = (None if result_dtype == data.dtype
                      else torch.empty(n_rows, dtype=result_dtype, device=data.device))
            y = _spmv_csr_transpose.gather(data.contiguous(), x, plan, n_rows, out=target)
        y = _mixed_spmx._finish(y, out, t0, timed)
        if not timed:
            return y
        y, elapsed = y
        if return_meta:
            meta = {"route": "rocm_csc_gather", "compute_ms": elapsed, "op_total_ms": elapsed}
            return (y, elapsed, meta) if return_time else (y, meta)
        return y, elapsed
    if _spmv_csc_op_transposes(op_code):
        y = _mixed_spmx.spmv_csr_mixed(
            data, indices, indptr, x, (n_cols, n_rows),
            out=out, out_dtype=out_dtype, return_time=timed,
        )
    elif _is_mthreads_runtime() and data.dtype == torch.int8:
        y = _mixed_spmx._musa_csc_spmv(
            data, indices, indptr, x, shape, out=out, out_dtype=out_dtype, return_time=timed)
    elif (_SPMV_CSC_CUDA or _is_maca_runtime() or _is_mthreads_runtime()) and data.dtype == torch.float16:
        y = _mixed_spmx.spmv_csc_half(
            data, indices, indptr, x, shape, out=out, out_dtype=out_dtype, return_time=timed)
    else:
        if _is_ascend_runtime():
            _, col_ids = _ascend_spmv_csc_indices(indices, indptr, n_cols)
        else:
            lengths = (indptr[1:] - indptr[:-1]).to(torch.int64)
            col_ids = torch.repeat_interleave(
                torch.arange(n_cols, device=indptr.device, dtype=torch.int64),
                lengths,
                output_size=int(data.numel()),
            )
        y = _mixed_spmx.spmv_coo_mixed(
            data, indices, col_ids, x, (n_rows, n_cols),
            out=out, out_dtype=out_dtype, return_time=timed,
        )
    if not timed:
        return y
    y, elapsed = y
    if return_meta:
        meta = {"route": "mixed", "compute_ms": elapsed, "op_total_ms": elapsed}
        return (y, elapsed, meta) if return_time else (y, meta)
    return y, elapsed


def flagsparse_spmv_csc(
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
    prepared=None,
    transpose=None,
    op=None,
    index_fallback_policy="auto",
    *,
    out_dtype=None,
):
    """CSC SpMV using native Triton CSC kernels.

    float16 / bfloat16 / int8 values (and widened ``out_dtype``) avoid the native
    kernels, whose op='non' path atomically adds in the value dtype -- fp16 atomics
    are not available on every backend. See ``_spmv_csc_via_mixed``.
    """
    if (isinstance(prepared, PreparedCscSpmv) and _SPMV_CSC_CUDA
            and prepared.data.device.type == "cuda"
            and prepared.data.dtype in (torch.float32, torch.complex64)
            and prepared.op in (SPMV_CSC_OP_TRANS, SPMV_CSC_OP_CONJ_TRANS)
            and all(arg is None for arg in (data, indices, indptr, shape, out, op, transpose))
            and not (return_time or return_meta)):
        from ._cuda_sparse import try_csc

        result = try_csc(prepared, x, prepared.op)
        if result is not None:
            return result
    op_explicit = op is not None
    op_code = _normalize_spmv_csc_op(
        op,
        transpose=False if transpose is None else bool(transpose),
    )
    if (
        op_explicit
        and transpose is not None
        and bool(transpose) != _spmv_csc_op_transposes(op_code)
    ):
        raise ValueError("transpose conflicts with op")
    if (
        prepared is None
        and torch.is_tensor(data)
        and (
            data.dtype in _SPMV_CSC_VIA_MIXED_DTYPES
            or _mixed_spmx.spmv_needs_mixed(
                data.dtype, x.dtype if torch.is_tensor(x) else None, out, out_dtype
            )
        )
    ):
        return _spmv_csc_via_mixed(
            data, indices, indptr, x, shape, op_code, out, out_dtype, return_time, return_meta
        )
    if prepared is None:
        if any(arg is None for arg in (data, indices, indptr, shape)):
            raise ValueError(
                "data, indices, indptr, and shape are required when prepared is not provided"
            )
        prepared = prepare_spmv_csc(
            data,
            indices,
            indptr,
            shape,
            block_nnz=block_nnz,
            max_segments=max_segments,
            op=op_code,
            index_fallback_policy=index_fallback_policy,
        )
    else:
        if op_explicit and op_code != prepared.op:
            raise ValueError(
                f"op={_spmv_csc_op_to_name(op_code)} does not match prepared.op={_spmv_csc_op_to_name(prepared.op)}"
            )
        if (
            not op_explicit
            and transpose is not None
            and bool(transpose) != prepared.transpose
        ):
            raise ValueError(
                f"transpose={bool(transpose)} does not match prepared.transpose={prepared.transpose}"
            )
        if not op_explicit:
            op_code = prepared.op
    if (_SPMV_CSC_CUDA and prepared.data.device.type == "cuda"
            and prepared.data.dtype in (torch.float32, torch.complex64)
            and _spmv_csc_op_transposes(op_code)
            and out is None and not (return_time or return_meta)):
        from ._cuda_sparse import try_csc

        result = try_csc(prepared, x, op_code)
        if result is not None:
            return result
    x = _validate_spmv_csc_x(x, prepared, op_code)
    ascend_out_dtype = None
    if _is_ascend_runtime() and prepared.data.dtype in (torch.float16, torch.bfloat16, torch.int8):
        ascend_out_dtype, ascend_acc_dtype = _mixed_spmx._resolve_types(
            prepared.data.dtype, x.dtype, out, out_dtype, False
        )
    do_timing = bool(return_time or return_meta)
    if do_timing:
        _ACCEL.synchronize()
        t0 = time.perf_counter()
    ascend_mixed = False
    ascend_fp32_rows = False
    if ascend_out_dtype is not None:
        y = _mixed_spmx._ascend_mixed_product(
            prepared.data, prepared.kernel_indices, prepared.kernel_indptr, x,
            (prepared.n_cols, prepared.n_rows), ascend_out_dtype, ascend_acc_dtype,
            transpose=not _spmv_csc_op_transposes(op_code),
        )
        ascend_mixed = y is not None
        if y is None:
            y = _ascend_spmv_csc_torch(prepared, x, op_code, ascend_out_dtype)
    else:
        if (_is_ascend_runtime() and prepared.data.dtype == torch.float32
                and not _spmv_csc_op_transposes(op_code)):
            from . import _ascend_mixed

            ascend_fp32_rows = _ascend_mixed.can_run(
                prepared.data, x, prepared.n_rows, torch.float32,
                prepared.kernel_indices, prepared.kernel_indptr,
            )
            if ascend_fp32_rows:
                _refresh_ascend_spmv_csc(prepared)
                state = prepared.ascend_state
                y = _ascend_mixed.coordinate(
                    state["values"], state["spmv_rows"], state["spmv_cols"], x, prepared.n_rows,
                    acc_dtype=torch.float32, result_dtype=torch.float32, sorted_rows=True,
                    fast_spmv=True,
                )
            else:
                y = _run_spmv_csc_prepared_with_fallback(prepared, x, op_code)
        else:
            y = _run_spmv_csc_prepared_with_fallback(prepared, x, op_code)
    if do_timing:
        _ACCEL.synchronize()
        compute_ms = (time.perf_counter() - t0) * 1000.0
        op_total_ms = compute_ms
    else:
        compute_ms = None
        op_total_ms = None
    if out is not None:
        if not _is_accel_tensor(out):
            raise ValueError("out must be a CUDA tensor")
        if out.device != y.device:
            raise ValueError("out must be on the same CUDA device as the result")
        if out.shape != y.shape or out.dtype != y.dtype:
            raise ValueError("out shape/dtype must match result")
        out.copy_(y)
        y = out
    if return_meta:
        meta = {
            "op": _spmv_csc_op_to_name(op_code),
            "symbolic_ms": 0.0 if do_timing else None,
            "compute_ms": compute_ms,
            "op_total_ms": op_total_ms,
            "block_nnz": prepared.block_nnz,
            "max_segments": prepared.max_segments,
            "launch_backend": prepared.launch_backend,
            "device_warp_size": prepared.device_warp_size,
            "index_fallback_applied": prepared.index_fallback_applied,
            "index_fallback_reason": prepared.index_fallback_reason,
        }
        if ascend_mixed or ascend_fp32_rows:
            meta.update(execution_path="triton", implementation="ascend_mixed_rows", launch_backend="triton")
        if return_time:
            return y, op_total_ms, meta
        return y, meta
    if return_time:
        return y, op_total_ms
    return y
