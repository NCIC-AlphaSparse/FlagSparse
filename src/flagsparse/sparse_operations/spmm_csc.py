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

"""Native CSC SpMM kernels and route helpers."""

import time
import warnings
from dataclasses import dataclass
from types import SimpleNamespace

from ._common import *
from ._rocm_sparse_cache import TensorPlanCache

import triton
import triton.language as tl


SUPPORTED_SPMM_CSC_VALUE_DTYPES = (
    torch.float32,
    torch.float64,
    torch.complex64,
    torch.complex128,
)

SPMM_CSC_OP_NON = 0
SPMM_CSC_OP_TRANS = 1
SPMM_CSC_OP_CONJ_TRANS = 2
SPMM_CSC_OP_NAMES = {
    SPMM_CSC_OP_NON: "non",
    SPMM_CSC_OP_TRANS: "trans",
    SPMM_CSC_OP_CONJ_TRANS: "conj",
}
SPMM_CSC_SUPPORTED_OP_NAMES = ("non", "trans", "conj")
_SPMM_CSC_OP_NAME_TO_CODE = {name: code for code, name in SPMM_CSC_OP_NAMES.items()}

SPMM_CSC_ALG_BASE = "spmm_csc_base"
_SPMM_CSC_RESERVED_OP_MESSAGE = "spmm_csc_base supports op='non', 'trans', and 'conj'"
_ROCM_CSC_PREPARED_CACHE = TensorPlanCache()
_MUSA_CSC_HALF_CACHE = TensorPlanCache()
_ILUVATAR_CSC_CSR_CACHE = TensorPlanCache(maxsize=16)
# CUDA call routes otherwise repeat reductions and row-id construction on
# unchanged CSC operands. These caches validate tensor identity and mutation
# counters; neither RHS tensors nor computed outputs are cached.
_CUDA_CSC_PREPARED_CACHE = TensorPlanCache(maxsize=2)
_CUDA_CSC_HALF_VALUES_CACHE = TensorPlanCache(maxsize=2)


class SpmmCscAlgorithmUnavailable(RuntimeError):
    """Raised when a requested CSC SpMM route is unavailable."""


@dataclass(frozen=True)
class SpmmCscAlgorithm:
    name: str
    display_name: str
    supported_ops: tuple[str, ...]
    supported_dtypes: tuple
    run: object


def _ascend_spmm_csc_torch(prepared, B, result_dtype=None):
    """CSC SpMM fallback for Ascend, implemented with torch index_add."""
    n_rows, n_cols = prepared.n_rows, prepared.n_cols
    nnz = int(prepared.nnz)
    dense_cols = int(B.shape[1])
    transposed = _spmm_csc_op_transposes(prepared.op)
    out_rows = n_cols if transposed else n_rows
    if prepared.data.dtype == torch.float16:
        col_ids = prepared.col_ids
        if col_ids is None:
            col_ids = _csr_row_ids_torch(prepared.kernel_indptr, n_cols)
        rows = prepared.kernel_indices
        target, source = (col_ids, rows) if transposed else (rows, col_ids)
        result = torch.zeros((out_rows, dense_cols), dtype=torch.float32, device=B.device)
        products = prepared.data.float()[:, None] * B.float().index_select(0, source)
        return result.index_add(0, target, products).to(result_dtype or prepared.data.dtype)
    if nnz == 0:
        return torch.zeros(
            (out_rows, dense_cols), dtype=prepared.data.dtype, device=B.device
        )
    if prepared.data.is_complex():
        return _ascend_spmm_csc_real_planes(prepared, B)
    if prepared.ascend_runner is None:
        ascend_data = prepared.data
        ascend_kernel_indices = prepared.kernel_indices
        ascend_col_ids = prepared.col_ids
        ascend_op = prepared.op
        ascend_transposes = _spmm_csc_op_transposes(ascend_op)

        def ascend_spmm(dense):
            result = torch.zeros(
                out_rows, dense.shape[1], dtype=ascend_data.dtype, device=dense.device
            )
            values = ascend_data.conj() if ascend_op == "conj" else ascend_data
            rows = ascend_kernel_indices.to(torch.int64)
            cols = ascend_col_ids.to(torch.int64)
            if ascend_transposes:
                products = (
                    _ascend_complex_products(values, dense, rows)
                    if values.is_complex()
                    else values[:, None] * torch.nn.functional.embedding(rows, dense)
                )
                target = cols
            else:
                products = (
                    _ascend_complex_products(values, dense, cols)
                    if values.is_complex()
                    else values[:, None] * torch.nn.functional.embedding(cols, dense)
                )
                target = rows
            if values.is_complex():
                result_pair = torch.zeros(
                    out_rows, dense.shape[1] * 2, dtype=products.dtype, device=dense.device
                )
                result_pair = _ascend_index_add(
                    result_pair, 0, target, products.reshape(products.shape[0], -1)
                )
                return torch.view_as_complex(
                    result_pair.reshape(out_rows, dense.shape[1], 2).contiguous()
                )
            else:
                result = _ascend_index_add(result, 0, target, products)
            return result

        try:
            prepared.ascend_runner = _ascend_compile(
                ascend_spmm
            )
        except Exception as exc:
            warnings.warn(
                f"CSC SpMM Ascend graph compile failed; using eager fallback: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            prepared.ascend_runner = False
    if prepared.ascend_runner:
        try:
            return _ascend_owned_output(prepared.ascend_runner(B))
        except Exception as exc:
            warnings.warn(
                f"CSC SpMM Ascend graph replay failed; using eager fallback: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            prepared.ascend_runner = False
    col_ids = getattr(prepared, "col_ids", None)
    if col_ids is None:
        col_ids = _csr_row_ids_torch(prepared.kernel_indptr, n_cols)
    rows = prepared.kernel_indices.to(torch.int64)
    cols = col_ids.to(torch.int64)
    values = prepared.data
    C = torch.zeros((out_rows, dense_cols), dtype=values.dtype, device=B.device)
    if prepared.op == "conj":
        values = values.conj()
    if _spmm_csc_op_transposes(prepared.op):
        if values.is_complex():
            products = _ascend_complex_products(values, B, rows)
            result_pair = torch.zeros(
                out_rows, dense_cols * 2, dtype=products.dtype, device=B.device
            )
            result_pair = _ascend_index_add(
                result_pair, 0, cols, products.reshape(nnz, dense_cols * 2)
            )
            C = torch.view_as_complex(
                result_pair.reshape(out_rows, dense_cols, 2).contiguous()
            )
        else:
            products = values[:, None] * torch.nn.functional.embedding(rows, B)
            C = _ascend_index_add(C, 0, cols, products)
    else:
        if values.is_complex():
            products = _ascend_complex_products(values, B, cols)
            result_pair = torch.zeros(
                out_rows, dense_cols * 2, dtype=products.dtype, device=B.device
            )
            result_pair = _ascend_index_add(
                result_pair, 0, rows, products.reshape(nnz, dense_cols * 2)
            )
            C = torch.view_as_complex(
                result_pair.reshape(out_rows, dense_cols, 2).contiguous()
            )
        else:
            products = values[:, None] * torch.nn.functional.embedding(cols, B)
            C = _ascend_index_add(C, 0, rows, products)
    return C


def _ascend_spmm_csc_real_planes(prepared, B):
    rows = prepared.kernel_indices
    cols = prepared.col_ids
    transposed = _spmm_csc_op_transposes(prepared.op)
    source, target = (rows, cols) if transposed else (cols, rows)
    n_rows = prepared.n_cols if transposed else prepared.n_rows
    value_real, value_imag = prepared.ascend_value_planes

    def real_spmm(dense):
        real_rhs = dense[..., 0].contiguous()
        imag_rhs = dense[..., 1].contiguous()
        real_gather = torch.nn.functional.embedding(source, real_rhs)
        imag_gather = torch.nn.functional.embedding(source, imag_rhs)
        real_product = value_real[:, None] * real_gather - value_imag[:, None] * imag_gather
        imag_product = value_real[:, None] * imag_gather + value_imag[:, None] * real_gather
        products = torch.cat((real_product, imag_product), dim=1)
        result = torch.zeros(n_rows, dense.shape[1] * 2, dtype=dense.dtype, device=dense.device)
        result = _ascend_index_add(result, 0, target, products)
        return result.reshape(n_rows, 2, dense.shape[1]).transpose(1, 2).contiguous()

    if prepared.ascend_runner is None:
        try:
            prepared.ascend_runner = _ascend_compile(real_spmm)
        except Exception as exc:
            warnings.warn(f"CSC real-plane graph compile failed; using eager: {exc}", RuntimeWarning, stacklevel=2)
            prepared.ascend_runner = False
    operand = torch.view_as_real(B.resolve_conj())
    if prepared.ascend_runner:
        try:
            return torch.view_as_complex(prepared.ascend_runner(operand).clone())
        except Exception as exc:
            warnings.warn(f"CSC real-plane graph replay failed; using eager: {exc}", RuntimeWarning, stacklevel=2)
            prepared.ascend_runner = False
    return torch.view_as_complex(real_spmm(operand))


def _normalize_spmm_csc_op(op=None, transpose=False):
    if op is None:
        return SPMM_CSC_OP_TRANS if bool(transpose) else SPMM_CSC_OP_NON
    if isinstance(op, str):
        token = op.strip().lower()
        if token not in _SPMM_CSC_OP_NAME_TO_CODE:
            raise ValueError("op must be one of: 0=non, 1=trans, 2=conj")
        return _SPMM_CSC_OP_NAME_TO_CODE[token]
    try:
        op_code = int(op)
    except (TypeError, ValueError) as exc:
        raise ValueError("op must be one of: 0=non, 1=trans, 2=conj") from exc
    if op_code not in SPMM_CSC_OP_NAMES:
        raise ValueError("op must be one of: 0=non, 1=trans, 2=conj")
    return op_code


def _spmm_csc_op_to_name(op):
    return SPMM_CSC_OP_NAMES[_normalize_spmm_csc_op(op)]


def _spmm_csc_op_transposes(op):
    return _normalize_spmm_csc_op(op) in (
        SPMM_CSC_OP_TRANS,
        SPMM_CSC_OP_CONJ_TRANS,
    )


def _ensure_spmm_csc_supported_op(op_code):
    op_name = _spmm_csc_op_to_name(op_code)
    if op_name not in SPMM_CSC_SUPPORTED_OP_NAMES:
        raise ValueError(_SPMM_CSC_RESERVED_OP_MESSAGE)


def _normalize_spmm_csc_alg(alg):
    token = "auto" if alg is None else str(alg).strip().lower().replace("-", "_")
    if token in ("auto", "base", "csc_base", "spmm_csc_base"):
        return "auto" if token == "auto" else SPMM_CSC_ALG_BASE
    raise ValueError("unsupported CSC SpMM algorithm; supported: auto, spmm_csc_base")


def _normalize_spmm_csc_index_fallback_policy(index_fallback_policy):
    policy = str(index_fallback_policy).lower()
    if policy not in ("auto", "strict"):
        raise ValueError("index_fallback_policy must be 'auto' or 'strict'")
    return policy


class PreparedCscSpmm:
    """Prepared CSC metadata for native SpMM routes."""

    __slots__ = (
        "data",
        "kernel_indices",
        "kernel_indptr",
        "shape",
        "n_rows",
        "n_cols",
        "nnz",
        "block_n",
        "block_n_override",
        "block_nnz",
        "max_segments",
        "col_lengths",
        "max_col_nnz",
        "col_ids",
        "op",
        "alg",
        "index_fallback_policy",
        "index_fallback_applied",
        "index_fallback_reason",
        "rocm_non_gather_plan",
        "musa_trans_gather",
        "ascend_runner",
        "ascend_meta",
        "ascend_value_planes",
        "ascend_rows_cache",
    )

    def __init__(
        self,
        *,
        data,
        kernel_indices,
        kernel_indptr,
        shape,
        n_rows,
        n_cols,
        block_n,
        block_nnz,
        max_segments,
        max_col_nnz,
        col_lengths=None,
        col_ids=None,
        op="non",
        alg="auto",
        index_fallback_policy="auto",
        index_fallback_applied=False,
        index_fallback_reason=None,
        musa_trans_gather=False,
        cuda_non_gather=False,
    ):
        self.data = data
        self.kernel_indices = kernel_indices
        self.kernel_indptr = kernel_indptr
        self.shape = (int(shape[0]), int(shape[1]))
        self.n_rows = int(n_rows)
        self.n_cols = int(n_cols)
        self.nnz = int(data.numel())
        self.block_n = int(block_n) if block_n is not None else 0
        self.block_n_override = block_n is not None
        self.block_nnz = int(block_nnz)
        self.max_segments = int(max_segments)
        if col_lengths is None:
            col_lengths = kernel_indptr[1:] - kernel_indptr[:-1]
        self.col_lengths = col_lengths
        self.max_col_nnz = int(max_col_nnz)
        self.col_ids = col_ids
        self.op = _spmm_csc_op_to_name(op)
        self.alg = _normalize_spmm_csc_alg(alg)
        self.index_fallback_policy = str(index_fallback_policy).lower()
        self.index_fallback_applied = bool(index_fallback_applied)
        self.index_fallback_reason = index_fallback_reason
        self.rocm_non_gather_plan = None
        self.musa_trans_gather = bool(musa_trans_gather)
        self.ascend_runner = None
        self.ascend_meta = {}
        self.ascend_value_planes = None
        self.ascend_rows_cache = None
        if (_is_ascend_runtime() and data.device.type == "npu"
                and data.dtype in (torch.float32, torch.float16)
                and not _spmm_csc_op_transposes(self.op)):
            from . import _ascend_spmm_rows

            self.ascend_rows_cache = _ascend_spmm_rows.prepared_topology_cache()
            _ascend_spmm_rows.csc_topology(
                kernel_indices, kernel_indptr, self.n_rows, self.n_cols,
                cache=self.ascend_rows_cache, col_ids=col_ids,
            )
        if _is_ascend_runtime() and data.is_complex():
            planes = torch.view_as_real((data.conj() if self.op == "conj" else data).resolve_conj())
            self.ascend_value_planes = (planes[:, 0].contiguous(), planes[:, 1].contiguous())
        if ((_is_rocm_runtime() or _is_iluvatar_runtime() or cuda_non_gather) and not _is_ascend_runtime()
                and data.dtype == torch.complex64 and self.op == "non"):
            from . import _spmv_csr_transpose
            cols, ptr, order, rows, _, _, _ = _spmv_csr_transpose.prepare(
                kernel_indices, kernel_indptr, (n_cols, n_rows)
            )
            self.rocm_non_gather_plan = (
                cols, ptr, rows, order, {}
            )


@triton.jit
def _spmm_csc_non_real_kernel(
    data_ptr,
    indices_ptr,
    indptr_ptr,
    b_ptr,
    c_ptr,
    n_cols,
    n_dense_cols,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_N: tl.constexpr,
    BLOCK_NNZ: tl.constexpr,
    SEG: tl.constexpr,
):
    col = tl.program_id(0)
    pid_n = tl.program_id(1)
    if col >= n_cols:
        return
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < n_dense_cols
    start = tl.load(indptr_ptr + col)
    end = tl.load(indptr_ptr + col + 1)
    offs = start + SEG * BLOCK_NNZ + tl.arange(0, BLOCK_NNZ)
    mask = offs < end
    rows = tl.load(indices_ptr + offs, mask=mask, other=0)
    vals = tl.load(data_ptr + offs, mask=mask, other=0.0)
    b_vals = tl.load(
        b_ptr + col * stride_bk + offs_n * stride_bn,
        mask=mask_n,
        other=0.0,
    )
    tl.atomic_add(
        c_ptr + rows[:, None] * stride_cm + offs_n[None, :] * stride_cn,
        vals[:, None] * b_vals[None, :],
        mask=mask[:, None] & mask_n[None, :],
    )


@triton.jit
def _spmm_csc_non_complex_kernel(
    data_ri_ptr,
    indices_ptr,
    indptr_ptr,
    b_ri_ptr,
    c_ri_ptr,
    n_cols,
    n_dense_cols,
    stride_bk,
    stride_bn,
    stride_br,
    stride_cm,
    stride_cn,
    stride_cr,
    BLOCK_N: tl.constexpr,
    BLOCK_NNZ: tl.constexpr,
    SEG: tl.constexpr,
):
    col = tl.program_id(0)
    pid_n = tl.program_id(1)
    if col >= n_cols:
        return
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < n_dense_cols
    start = tl.load(indptr_ptr + col)
    end = tl.load(indptr_ptr + col + 1)
    offs = start + SEG * BLOCK_NNZ + tl.arange(0, BLOCK_NNZ)
    mask = offs < end
    rows = tl.load(indices_ptr + offs, mask=mask, other=0)
    a_re = tl.load(data_ri_ptr + offs * 2, mask=mask, other=0.0)
    a_im = tl.load(data_ri_ptr + offs * 2 + 1, mask=mask, other=0.0)
    b_re = tl.load(
        b_ri_ptr + col * stride_bk + offs_n * stride_bn,
        mask=mask_n,
        other=0.0,
    )
    b_im = tl.load(
        b_ri_ptr + col * stride_bk + offs_n * stride_bn + stride_br,
        mask=mask_n,
        other=0.0,
    )
    prod_re = a_re[:, None] * b_re[None, :] - a_im[:, None] * b_im[None, :]
    prod_im = a_re[:, None] * b_im[None, :] + a_im[:, None] * b_re[None, :]
    tl.atomic_add(
        c_ri_ptr + rows[:, None] * stride_cm + offs_n[None, :] * stride_cn,
        prod_re,
        mask=mask[:, None] & mask_n[None, :],
    )
    tl.atomic_add(
        c_ri_ptr
        + rows[:, None] * stride_cm
        + offs_n[None, :] * stride_cn
        + stride_cr,
        prod_im,
        mask=mask[:, None] & mask_n[None, :],
    )


@triton.jit
def _spmm_csc_trans_real_kernel(
    data_ptr,
    indices_ptr,
    indptr_ptr,
    b_ptr,
    c_ptr,
    n_cols,
    n_dense_cols,
    stride_bm,
    stride_bn,
    stride_ck,
    stride_cn,
    BLOCK_N: tl.constexpr,
    BLOCK_NNZ: tl.constexpr,
    SEG: tl.constexpr,
):
    col = tl.program_id(0)
    pid_n = tl.program_id(1)
    if col >= n_cols:
        return
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < n_dense_cols
    start = tl.load(indptr_ptr + col)
    end = tl.load(indptr_ptr + col + 1)
    offs = start + SEG * BLOCK_NNZ + tl.arange(0, BLOCK_NNZ)
    mask = offs < end
    rows = tl.load(indices_ptr + offs, mask=mask, other=0)
    vals = tl.load(data_ptr + offs, mask=mask, other=0.0)
    b_vals = tl.load(
        b_ptr + rows[:, None] * stride_bm + offs_n[None, :] * stride_bn,
        mask=mask[:, None] & mask_n[None, :],
        other=0.0,
    )
    acc = tl.sum(vals[:, None] * b_vals, axis=0)
    tl.atomic_add(
        c_ptr + col * stride_ck + offs_n * stride_cn,
        acc,
        mask=mask_n,
    )


@triton.jit
def _spmm_csc_trans_complex_kernel(
    data_ri_ptr,
    indices_ptr,
    indptr_ptr,
    b_ri_ptr,
    c_ri_ptr,
    n_cols,
    n_dense_cols,
    stride_bm,
    stride_bn,
    stride_br,
    stride_ck,
    stride_cn,
    stride_cr,
    BLOCK_N: tl.constexpr,
    BLOCK_NNZ: tl.constexpr,
    SEG: tl.constexpr,
    CONJ: tl.constexpr,
):
    col = tl.program_id(0)
    pid_n = tl.program_id(1)
    if col >= n_cols:
        return
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < n_dense_cols
    start = tl.load(indptr_ptr + col)
    end = tl.load(indptr_ptr + col + 1)
    offs = start + SEG * BLOCK_NNZ + tl.arange(0, BLOCK_NNZ)
    mask = offs < end
    rows = tl.load(indices_ptr + offs, mask=mask, other=0)
    a_re = tl.load(data_ri_ptr + offs * 2, mask=mask, other=0.0)
    a_im_raw = tl.load(data_ri_ptr + offs * 2 + 1, mask=mask, other=0.0)
    a_im = a_im_raw
    if CONJ:
        a_im = -a_im_raw
    b_re = tl.load(
        b_ri_ptr + rows[:, None] * stride_bm + offs_n[None, :] * stride_bn,
        mask=mask[:, None] & mask_n[None, :],
        other=0.0,
    )
    b_im = tl.load(
        b_ri_ptr + rows[:, None] * stride_bm + offs_n[None, :] * stride_bn + stride_br,
        mask=mask[:, None] & mask_n[None, :],
        other=0.0,
    )
    prod_re = a_re[:, None] * b_re - a_im[:, None] * b_im
    prod_im = a_re[:, None] * b_im + a_im[:, None] * b_re
    acc_re = tl.sum(prod_re, axis=0)
    acc_im = tl.sum(prod_im, axis=0)
    tl.atomic_add(
        c_ri_ptr + col * stride_ck + offs_n * stride_cn,
        acc_re,
        mask=mask_n,
    )
    tl.atomic_add(
        c_ri_ptr + col * stride_ck + offs_n * stride_cn + stride_cr,
        acc_im,
        mask=mask_n,
    )


def _select_block_n(n_dense_cols, dtype, device=None):
    rocm_launch = _spmm_rocm_launch_overrides(
        n_dense_cols=n_dense_cols,
        fmt="csc",
        dtype=dtype,
        device=device,
    )
    if rocm_launch is not None and rocm_launch.get("block_n") is not None:
        return int(rocm_launch["block_n"])
    if dtype in (torch.float64, torch.complex128):
        return 16 if n_dense_cols >= 16 else 8
    return 32 if n_dense_cols >= 32 else 16


def _prepare_spmm_csc_matrix(data, indices, indptr, shape):
    if not all(torch.is_tensor(t) for t in (data, indices, indptr)):
        raise TypeError("data, indices, indptr must all be torch.Tensor")
    if data.ndim != 1 or indices.ndim != 1 or indptr.ndim != 1:
        raise ValueError("data, indices, indptr must be 1D tensors")
    n_rows, n_cols = int(shape[0]), int(shape[1])
    if n_rows < 0 or n_cols < 0:
        raise ValueError("shape dimensions must be non-negative")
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
    ascend_half = _is_ascend_runtime() and data.dtype == torch.float16
    if data.dtype not in SUPPORTED_SPMM_CSC_VALUE_DTYPES and not ascend_half:
        raise TypeError("CSC SpMM supports float32, float64, complex64, and complex128")
    if indices.dtype not in SUPPORTED_INDEX_DTYPES:
        raise TypeError("indices dtype must be torch.int32 or torch.int64")
    if indptr.dtype not in SUPPORTED_INDEX_DTYPES:
        raise TypeError("indptr dtype must be torch.int32 or torch.int64")
    if not ascend_half:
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


def _select_spmm_csc_block_nnz(max_col_nnz, dtype, transposes=False):
    """Pick BLOCK_NNZ for the CSC kernels from the longest column and the value dtype.

    The kernels materialise a ``BLOCK_NNZ x BLOCK_N`` register tile and atomic_add it
    into C, so BLOCK_NNZ is a tile dimension, not a loop trip count.  The old fixed 256
    made that tile 256x32 = 8192 elements per program: heavy spilling, and on short
    columns most of the tile is masked off (ecology1 averages 5 nonzeros per column).

    Swept 4/8/16/32/64/128/256 over the 30-matrix corpus for all four value dtypes and
    scored by geomean loss against the per-matrix optimum (argmin alone is too noisy --
    the curves are flat near the optimum).  Fixed 256 lands 1.70x / 1.83x / 5.58x /
    4.43x off optimal for float32 / float64 / complex64 / complex128, worst case 40.7x.

    ``next_pow2(max_col_nnz)`` clamped to [8, hi] reproduces the optimum closely, and
    ``hi`` is genuinely dtype-dependent: 128 for real dtypes, 64 for complex, whose
    kernels run over ``view_as_real`` and so carry twice the tile bytes.  Complex at
    hi=128 scores 2.09 against 1.71 at 64 -- an 18% gap, well outside the noise, unlike
    the 0.3% that separated the real-dtype variants.

    Confirmed at warmup=20/iters=100 (the sweep used 5/20): 1.69x / 1.73x / 3.30x /
    4.09x against cupy's CSC baseline, with only 3 of 116 cases more than 5% slower and
    relative error against an fp64/complex128 reference unchanged (better on float32 and
    complex64, 1.05x and 1.62x on float64/complex128, all at machine precision).

    Note this does NOT reduce the number of kernel launches: ``max_segments`` is
    ``ceil(max_col_nnz / block_nnz)``, so a smaller BLOCK_NNZ raises it (measured max
    260 -> 1038 across the corpus).  The tile saving outweighs the extra launches, but
    folding the ``for seg in range(...)`` loop into the kernel is the obvious follow-up.

    **The two kernel families need different caps.** ``op='non'`` scatters a
    ``BLOCK_NNZ x BLOCK_N`` tile straight into C with one atomic per element, so a
    larger BLOCK_NNZ costs more atomics and more registers.  ``op='trans'``/``'conj'``
    instead gather ``B[rows, :]``, reduce with ``tl.sum(axis=0)`` and emit only
    ``BLOCK_N`` atomics, so a larger BLOCK_NNZ amortises the reduction and the atomics
    over more nonzeros.  Fitting the non rule on both was a mistake: on the transposing
    kernels ``clamp(np2, 8, 128)`` scores 1.31 against 1.13 for ``clamp(np2, 8, 512)``,
    and 1.57/1.62 on complex64/complex128 alone.

    Swept separately for op=trans over all four dtypes: the cap is 512 and, unlike the
    non path, does *not* want a lower complex cap (a dtype-split variant scores 1.187
    against 1.135 unified).  The old fixed 256 sits at 2.12 with a 27.6x worst case.
    """
    if max_col_nnz <= 0:
        return 8
    pow2 = 1 << max(0, int(max_col_nnz) - 1).bit_length()
    if transposes:
        if _is_maca_runtime() and dtype == torch.complex64:
            # C550 spills the CUDA-sized complex reduction tile. Stream eight
            # entries per iteration instead of materializing 512 x BLOCK_N.
            return 8
        return max(8, min(512, pow2))
    hi = 64 if _is_complex_dtype(dtype) else 128
    return max(8, min(hi, pow2))


def prepare_spmm_csc_route(
    data,
    indices,
    indptr,
    shape,
    *,
    block_n=None,
    block_nnz=None,
    max_segments=None,
    op="non",
    alg="auto",
    index_fallback_policy="auto",
):
    index_fallback_policy = _normalize_spmm_csc_index_fallback_policy(
        index_fallback_policy
    )
    op_code = _normalize_spmm_csc_op(op)
    _ensure_spmm_csc_supported_op(op_code)
    cuda_non_gather = (
        _backend_name() == "cuda" and torch.is_tensor(data)
        and data.device.type == "cuda" and block_n is None
        and block_nnz is None and max_segments is None
    )
    data, indices, indptr, n_rows, n_cols, col_lengths, max_col_nnz = (
        _prepare_spmm_csc_matrix(data, indices, indptr, shape)
    )
    if block_nnz is None:
        block_nnz_use = _select_spmm_csc_block_nnz(
            max_col_nnz, data.dtype, transposes=_spmm_csc_op_transposes(op_code)
        )
    else:
        block_nnz_use = int(block_nnz)
    if block_nnz_use <= 0:
        raise ValueError("block_nnz must be positive")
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
    resolved_alg = _normalize_spmm_csc_alg(alg)
    if resolved_alg != "auto":
        resolve_spmm_csc_algorithm(resolved_alg, _spmm_csc_op_to_name(op_code), data.dtype)
    block_n_use = int(block_n) if block_n is not None else None
    if block_n_use is not None and block_n_use <= 0:
        raise ValueError("block_n must be positive")
    # Per-nonzero owning column for the nnz-parallel op="non" kernel.  Structural, so it
    # is built once here rather than searched per launch (the SDDMM path measured the
    # inlined-search alternative a net loss).
    # Needed by both the op="non" nnz-parallel kernel and the gated trans one.
    col_ids = None
    if int(data.numel()) > 0:
        try:
            if _is_ascend_runtime():
                # A CSC indptr runs over columns, so its "row ids" are column ids.
                col_ids = _csr_row_ids_torch(indptr, n_cols, cache=False)
            else:
                from .sddmm_csr import _build_row_ids

                col_ids = _build_row_ids(indptr.to(torch.int32), int(data.numel()))
        except Exception:
            col_ids = None
    if _is_ascend_runtime():
        # The Ascend graph consumes int64 gather/scatter indices.  Promote the
        # structural arrays once during preparation instead of inserting a
        # dtype conversion into every replayed kernel call.
        indices = indices.to(torch.int64).contiguous()
        if col_ids is not None:
            col_ids = col_ids.to(torch.int64).contiguous()
    return PreparedCscSpmm(
        data=data,
        kernel_indices=indices,
        kernel_indptr=indptr,
        shape=shape,
        n_rows=n_rows,
        n_cols=n_cols,
        block_n=block_n_use,
        block_nnz=block_nnz_use,
        max_segments=max_segments_use,
        max_col_nnz=max_col_nnz,
        col_lengths=col_lengths,
        col_ids=col_ids,
        op=_spmm_csc_op_to_name(op_code),
        alg=resolved_alg,
        index_fallback_policy=index_fallback_policy,
        cuda_non_gather=cuda_non_gather,
        musa_trans_gather=(
            (_is_mthreads_runtime() or (_is_iluvatar_runtime() and data.dtype == torch.float32))
            and _spmm_csc_op_transposes(op_code)
            and data.dtype in (torch.float32, torch.complex64)
            and block_n is None and block_nnz is None and max_segments is None
        ),
    )


def _validate_spmm_csc_B(B, prepared, op_code):
    if B is None or not torch.is_tensor(B):
        raise TypeError("B must be a torch.Tensor")
    if B.ndim != 2:
        raise ValueError("B must be a 2D dense tensor")
    if not _is_accel_tensor(B):
        raise ValueError("B must be a CUDA tensor")
    if B.device != prepared.data.device:
        raise ValueError("B must be on the same CUDA device as sparse matrix data")
    if B.dtype != prepared.data.dtype:
        raise TypeError("B dtype must match sparse matrix dtype")
    if _spmm_csc_op_transposes(op_code):
        expected = prepared.n_rows
        name = "n_rows"
    else:
        expected = prepared.n_cols
        name = "n_cols"
    if B.shape[0] != expected:
        raise ValueError(f"B.shape[0] must be {name}={expected}, got {B.shape[0]}")
    return B


@triton.jit
def _spmm_csc_non_real_folded_kernel(
    data_ptr,
    indices_ptr,
    indptr_ptr,
    b_ptr,
    c_ptr,
    n_cols,
    n_dense_cols,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_N: tl.constexpr,
    BLOCK_NNZ: tl.constexpr,
):
    """op="non" with the segment loop inside the kernel instead of around the launch.

    The caller used to run ``for seg in range(prepared.max_segments)`` and launch the
    *whole* ``(n_cols, ...)`` grid once per segment, where ``max_segments`` is
    ``ceil(max_col_nnz / BLOCK_NNZ)`` -- set by the single longest column.  Every launch
    after the first is nearly all no-op programs: mip1 launched 519 times over 66k
    columns, wiki-Talk 26 times over 2.4M.  Folding the loop in also hoists the
    ``B[col, :]`` load, which is loop-invariant and was being re-read per launch.

    Measured over the 30-matrix corpus (fp32, 32 dense cols): **2.20x geomean on the 15
    matrices with max_segments > 1** (wiki-Talk 16.6x, amazon0601 11.3x, mip1 9.1x), and
    **0.977x on the 15 with max_segments == 1**, which lose the constant-SEG unrolling
    for a runtime trip count.  Hence the caller dispatches on max_segments rather than
    always folding.  Relative error against an fp64 reference is 1.13x the segmented
    kernel's, i.e. the same order -- atomic accumulation order differs.
    """
    col = tl.program_id(0)
    pid_n = tl.program_id(1)
    if col >= n_cols:
        return
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < n_dense_cols
    start = tl.load(indptr_ptr + col)
    end = tl.load(indptr_ptr + col + 1)
    b_vals = tl.load(b_ptr + col * stride_bk + offs_n * stride_bn, mask=mask_n, other=0.0)
    for s in tl.range(0, tl.cdiv(end - start, BLOCK_NNZ)):
        offs = start + s * BLOCK_NNZ + tl.arange(0, BLOCK_NNZ)
        mask = offs < end
        rows = tl.load(indices_ptr + offs, mask=mask, other=0)
        vals = tl.load(data_ptr + offs, mask=mask, other=0.0)
        tl.atomic_add(
            c_ptr + rows[:, None] * stride_cm + offs_n[None, :] * stride_cn,
            vals[:, None] * b_vals[None, :],
            mask=mask[:, None] & mask_n[None, :],
        )


@triton.jit
def _spmm_csc_non_complex_folded_kernel(
    data_ri_ptr,
    indices_ptr,
    indptr_ptr,
    b_ri_ptr,
    c_ri_ptr,
    n_cols,
    n_dense_cols,
    stride_bk,
    stride_bn,
    stride_bc,
    stride_cm,
    stride_cn,
    stride_cc,
    BLOCK_N: tl.constexpr,
    BLOCK_NNZ: tl.constexpr,
):
    """Complex counterpart of :func:`_spmm_csc_non_real_folded_kernel`."""
    col = tl.program_id(0)
    pid_n = tl.program_id(1)
    if col >= n_cols:
        return
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < n_dense_cols
    start = tl.load(indptr_ptr + col)
    end = tl.load(indptr_ptr + col + 1)
    b_re = tl.load(b_ri_ptr + col * stride_bk + offs_n * stride_bn, mask=mask_n, other=0.0)
    b_im = tl.load(
        b_ri_ptr + col * stride_bk + offs_n * stride_bn + stride_bc, mask=mask_n, other=0.0
    )
    for s in tl.range(0, tl.cdiv(end - start, BLOCK_NNZ)):
        offs = start + s * BLOCK_NNZ + tl.arange(0, BLOCK_NNZ)
        mask = offs < end
        rows = tl.load(indices_ptr + offs, mask=mask, other=0)
        a_re = tl.load(data_ri_ptr + offs * 2, mask=mask, other=0.0)
        a_im = tl.load(data_ri_ptr + offs * 2 + 1, mask=mask, other=0.0)
        prod_re = a_re[:, None] * b_re[None, :] - a_im[:, None] * b_im[None, :]
        prod_im = a_re[:, None] * b_im[None, :] + a_im[:, None] * b_re[None, :]
        base = c_ri_ptr + rows[:, None] * stride_cm + offs_n[None, :] * stride_cn
        m2 = mask[:, None] & mask_n[None, :]
        tl.atomic_add(base, prod_re, mask=m2)
        tl.atomic_add(base + stride_cc, prod_im, mask=m2)


@triton.jit
def _spmm_csc_trans_real_folded_kernel(
    data_ptr,
    indices_ptr,
    indptr_ptr,
    b_ptr,
    c_ptr,
    n_cols,
    n_dense_cols,
    stride_bm,
    stride_bn,
    stride_ck,
    stride_cn,
    BLOCK_N: tl.constexpr,
    BLOCK_NNZ: tl.constexpr,
    ACC_DTYPE: tl.constexpr,
):
    """trans/conj with the segment loop folded in, and the atomics gone with it.

    Program ``(col, pid_n)`` owns ``C[col, offs_n]`` outright -- no other program writes
    there -- so once the segment loop is inside the kernel the accumulator is complete
    and a plain ``tl.store`` replaces the per-segment ``tl.atomic_add``.  The segmented
    version paid ``max_segments`` full-grid launches *and* ``max_segments`` atomics per
    output element; this pays one launch and zero atomics.

    Measured over the 30-matrix corpus (fp32, op=trans, 32 dense cols): **6.50x geomean
    on the 6 matrices with max_segments > 1** -- mip1 61.1x (25.97ms -> 0.43ms), TSOPF
    16.8x, wiki-Talk 5.5x -- and 1.013x on the other 24, four of which drop to
    0.81-0.94x.  So the caller dispatches on max_segments, as it does for op="non".
    Only 6 matrices qualify because the trans BLOCK_NNZ cap is 512, so
    ``ceil(max_col_nnz / block_nnz)`` is usually 1.

    Numerically this is *more* stable, not less: accumulation moves from cross-launch
    atomics into a register, and the max relative error against an fp64 reference is
    identical to the segmented kernel's (3.57e-07 on both).
    """
    col = tl.program_id(0)
    pid_n = tl.program_id(1)
    if col >= n_cols:
        return
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < n_dense_cols
    start = tl.load(indptr_ptr + col)
    end = tl.load(indptr_ptr + col + 1)
    acc = tl.zeros([BLOCK_N], dtype=ACC_DTYPE)
    for s in tl.range(0, tl.cdiv(end - start, BLOCK_NNZ)):
        offs = start + s * BLOCK_NNZ + tl.arange(0, BLOCK_NNZ)
        mask = offs < end
        rows = tl.load(indices_ptr + offs, mask=mask, other=0)
        vals = tl.load(data_ptr + offs, mask=mask, other=0.0)
        b_vals = tl.load(
            b_ptr + rows[:, None] * stride_bm + offs_n[None, :] * stride_bn,
            mask=mask[:, None] & mask_n[None, :],
            other=0.0,
        )
        acc += tl.sum(vals[:, None] * b_vals, axis=0).to(ACC_DTYPE)
    tl.store(c_ptr + col * stride_ck + offs_n * stride_cn, acc, mask=mask_n)


@triton.jit
def _spmm_csc_trans_complex_folded_kernel(
    data_ri_ptr,
    indices_ptr,
    indptr_ptr,
    b_ri_ptr,
    c_ri_ptr,
    n_cols,
    n_dense_cols,
    stride_bm,
    stride_bn,
    stride_br,
    stride_ck,
    stride_cn,
    stride_cr,
    BLOCK_N: tl.constexpr,
    BLOCK_NNZ: tl.constexpr,
    CONJ: tl.constexpr,
    ACC_DTYPE: tl.constexpr,
):
    """Complex counterpart of :func:`_spmm_csc_trans_real_folded_kernel`."""
    col = tl.program_id(0)
    pid_n = tl.program_id(1)
    if col >= n_cols:
        return
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < n_dense_cols
    start = tl.load(indptr_ptr + col)
    end = tl.load(indptr_ptr + col + 1)
    acc_re = tl.zeros([BLOCK_N], dtype=ACC_DTYPE)
    acc_im = tl.zeros([BLOCK_N], dtype=ACC_DTYPE)
    for s in tl.range(0, tl.cdiv(end - start, BLOCK_NNZ)):
        offs = start + s * BLOCK_NNZ + tl.arange(0, BLOCK_NNZ)
        mask = offs < end
        rows = tl.load(indices_ptr + offs, mask=mask, other=0)
        a_re = tl.load(data_ri_ptr + offs * 2, mask=mask, other=0.0)
        a_im_raw = tl.load(data_ri_ptr + offs * 2 + 1, mask=mask, other=0.0)
        a_im = a_im_raw
        if CONJ:
            a_im = -a_im_raw
        m2 = mask[:, None] & mask_n[None, :]
        base = b_ri_ptr + rows[:, None] * stride_bm + offs_n[None, :] * stride_bn
        b_re = tl.load(base, mask=m2, other=0.0)
        b_im = tl.load(base + stride_br, mask=m2, other=0.0)
        acc_re += tl.sum(a_re[:, None] * b_re - a_im[:, None] * b_im, axis=0).to(ACC_DTYPE)
        acc_im += tl.sum(a_re[:, None] * b_im + a_im[:, None] * b_re, axis=0).to(ACC_DTYPE)
    out = c_ri_ptr + col * stride_ck + offs_n * stride_cn
    tl.store(out, acc_re, mask=mask_n)
    tl.store(out + stride_cr, acc_im, mask=mask_n)


SPMM_CSC_NNZPAR_BLOCK = 64


@triton.jit
def _spmm_csc_non_real_nnzpar_kernel(
    data_ptr,
    indices_ptr,
    col_ids_ptr,
    b_ptr,
    c_ptr,
    nnz,
    n_dense_cols,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_N: tl.constexpr,
    BLOCK_NNZ: tl.constexpr,
):
    """op="non" parallelised over nonzeros: grid no longer depends on n_cols at all.

    Every other CSC kernel here starts from ``grid = (n_cols, ...)``, one program per
    column, so a matrix with a million short columns launches a million tiny programs
    (ecology1: 1e6 columns, 5 nonzeros each).  Folding the segment loop helped only the
    matrices with max_segments > 1; this decouples the grid from both n_cols and
    max_col_nnz.

    Measured over the 30-matrix corpus (fp32, 32 dense cols) against the current
    folded/segmented path: **1.44x geomean, no matrix slower** (wiki-Talk 3.49x, mip1
    3.29x, ASIC_680ks 3.21x, and ecology1 1.94x where max_segments == 1 and every
    previous round was a no-op).  BLOCK_NNZ=64 is within 0.7% of the per-matrix oracle
    across 32/64/128, so it is a constant.

    ``col_ids`` comes from prepare (see there).  Atomics are still needed -- output rows
    are scattered -- but that was already true of the column-parallel kernel; what
    changes is the program count and the load balance.
    """
    pid_k = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs = pid_k.to(tl.int64) * BLOCK_NNZ + tl.arange(0, BLOCK_NNZ).to(tl.int64)
    mask = offs < nnz
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < n_dense_cols
    rows = tl.load(indices_ptr + offs, mask=mask, other=0)
    cols = tl.load(col_ids_ptr + offs, mask=mask, other=0)
    vals = tl.load(data_ptr + offs, mask=mask, other=0.0)
    m2 = mask[:, None] & mask_n[None, :]
    b_vals = tl.load(
        b_ptr + cols[:, None] * stride_bk + offs_n[None, :] * stride_bn, mask=m2, other=0.0
    )
    tl.atomic_add(
        c_ptr + rows[:, None] * stride_cm + offs_n[None, :] * stride_cn,
        vals[:, None] * b_vals,
        mask=m2,
    )


@triton.jit
def _spmm_csc_non_complex_nnzpar_kernel(
    data_ri_ptr,
    indices_ptr,
    col_ids_ptr,
    b_ri_ptr,
    c_ri_ptr,
    nnz,
    n_dense_cols,
    stride_bk,
    stride_bn,
    stride_bc,
    stride_cm,
    stride_cn,
    stride_cc,
    BLOCK_N: tl.constexpr,
    BLOCK_NNZ: tl.constexpr,
):
    """Complex counterpart of :func:`_spmm_csc_non_real_nnzpar_kernel`."""
    pid_k = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs = pid_k.to(tl.int64) * BLOCK_NNZ + tl.arange(0, BLOCK_NNZ).to(tl.int64)
    mask = offs < nnz
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < n_dense_cols
    rows = tl.load(indices_ptr + offs, mask=mask, other=0)
    cols = tl.load(col_ids_ptr + offs, mask=mask, other=0)
    a_re = tl.load(data_ri_ptr + offs * 2, mask=mask, other=0.0)
    a_im = tl.load(data_ri_ptr + offs * 2 + 1, mask=mask, other=0.0)
    m2 = mask[:, None] & mask_n[None, :]
    base_b = b_ri_ptr + cols[:, None] * stride_bk + offs_n[None, :] * stride_bn
    b_re = tl.load(base_b, mask=m2, other=0.0)
    b_im = tl.load(base_b + stride_bc, mask=m2, other=0.0)
    # One 3-D atomic over the interleaved (re, im) pair instead of two scalar ones.
    # Ablation (ncu has no counter permission on this box, so this was measured by
    # removing one atomic): dropping an atomic makes the kernel 1.70-2.08x faster while
    # loading the values contiguously instead of at stride 2 changes nothing
    # (1.00-1.04x) -- i.e. the atomics dominate and the view_as_real interleaving does
    # not.  That also explains why complex64 fared worse than complex128 relative to
    # their real counterparts: the same atomic count, but half the useful bytes each.
    #
    # Real and imaginary parts are adjacent in C_ri, so a single atomic over a
    # [BLOCK_NNZ, BLOCK_N, 2] tile lets Triton emit one wide transaction (sm_120 has
    # red.global.add.v2.f32).  Measured over the 30-matrix corpus: **1.566x geomean on
    # complex64 (1.36-1.78x) and 1.373x on complex128 (1.24-1.63x), no matrix slower**,
    # with relative error against an fp64 reference at most 1.38x the two-atomic version
    # (same order -- both are a few float32 eps).
    ri = tl.arange(0, 2)[None, None, :]
    pre = a_re[:, None] * b_re - a_im[:, None] * b_im
    pim = a_re[:, None] * b_im + a_im[:, None] * b_re
    tl.atomic_add(
        c_ri_ptr
        + rows[:, None, None] * stride_cm
        + offs_n[None, :, None] * stride_cn
        + ri * stride_cc,
        tl.where(ri == 0, pre[:, :, None], pim[:, :, None]),
        mask=m2[:, :, None],
    )


SPMM_CSC_TRANS_COLS_PER_BLOCK = 8
SPMM_CSC_TRANS_MERGE_MEAN_MAX = 64.0


@triton.jit
def _spmm_csc_trans_real_multicol_kernel(
    data_ptr,
    indices_ptr,
    indptr_ptr,
    b_ptr,
    c_ptr,
    n_cols,
    n_dense_cols,
    stride_bm,
    stride_bn,
    stride_ck,
    stride_cn,
    BLOCK_N: tl.constexpr,
    BLOCK_NNZ: tl.constexpr,
    COLS_PER_BLOCK: tl.constexpr,
    ACC_DTYPE: tl.constexpr,
):
    """trans/conj handling several columns per program, for short-column matrices.

    The folded kernel still launches one program per column, so a matrix with a million
    columns of five nonzeros each launches a million programs that each do almost
    nothing.  This walks COLS_PER_BLOCK columns per program, keeping the zero-atomic
    structure (each column is still owned outright and written with ``tl.store``).

    Two alternatives were measured over the 30-matrix corpus (fp32, op=trans) and
    rejected: parallelising over nonzeros with atomics is **1.099x geomean but slower on
    16 of 30 matrices, worst 0.17x** -- it reintroduces the atomics this kernel does not
    have -- and merging columns unconditionally is 1.121x but regresses TSOPF_FS_b300_c1
    to 0.59x and c8_mat11 to 0.91x.  Merging only helps while a single column is too
    small to fill a program, so it is gated on mean column length:
    ``mean < 64`` with 8 columns per program scores **1.1257x geomean, no matrix below
    0.98x**, which is 97% of the per-matrix oracle (1.1609x).
    """
    base = tl.program_id(0) * COLS_PER_BLOCK
    pid_n = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < n_dense_cols
    for c in tl.static_range(0, COLS_PER_BLOCK):
        col = base + c
        if col < n_cols:
            start = tl.load(indptr_ptr + col)
            end = tl.load(indptr_ptr + col + 1)
            acc = tl.zeros([BLOCK_N], dtype=ACC_DTYPE)
            for s in tl.range(0, tl.cdiv(end - start, BLOCK_NNZ)):
                offs = start + s * BLOCK_NNZ + tl.arange(0, BLOCK_NNZ)
                mask = offs < end
                rows = tl.load(indices_ptr + offs, mask=mask, other=0)
                vals = tl.load(data_ptr + offs, mask=mask, other=0.0)
                b_vals = tl.load(
                    b_ptr + rows[:, None] * stride_bm + offs_n[None, :] * stride_bn,
                    mask=mask[:, None] & mask_n[None, :],
                    other=0.0,
                )
                acc += tl.sum(vals[:, None] * b_vals, axis=0).to(ACC_DTYPE)
            tl.store(c_ptr + col * stride_ck + offs_n * stride_cn, acc, mask=mask_n)


# Per-dtype gate for the nnz-parallel trans path.  None disables it entirely.
SPMM_CSC_TRANS_NNZPAR = {
    torch.float32: (12.0, 64),
    torch.float64: (12.0, 64),
    torch.complex128: (128.0, 32),
    torch.complex64: None,
}


@triton.jit
def _spmm_csc_trans_real_nnzpar_kernel(
    data_ptr,
    indices_ptr,
    col_ids_ptr,
    b_ptr,
    c_ptr,
    nnz,
    n_dense_cols,
    stride_bm,
    stride_bn,
    stride_ck,
    stride_cn,
    BLOCK_N: tl.constexpr,
    BLOCK_NNZ: tl.constexpr,
):
    """trans/conj parallelised over nonzeros, for matrices whose columns are too short.

    The column-parallel kernels above give one program per column, which collapses on
    short-column matrices: wiki-Talk has 2.4M columns averaging 2.1 nonzeros, and an
    ablation measured its effective gather bandwidth at **0.8% of peak** there.  Shrinking
    the B working set from 1226 MB to 0.1 MB changed nothing (1.00x), so that is a
    load-balance problem, not a locality one.

    This trades the column-parallel kernel's zero atomics for one atomic per nonzero, so
    it only pays where columns are short.  The gate is per dtype because the crossover is
    **not** transferable -- measured over the 30-matrix corpus, op=trans:

      float32     mean < 12,  BLOCK_NNZ=64  -> 1.549x geomean, worst 1.03x
      float64     mean < 12,  BLOCK_NNZ=64  -> 1.613x geomean, worst 0.99x
      complex128  mean < 128, BLOCK_NNZ=32  -> 2.485x geomean, worst 1.00x
      complex64   disabled

    complex64 is excluded on purpose: its speedup does not correlate with mean column
    length at all (roadNet-TX 0.76x, wheel_601 0.64x and ASIC_680ks 4.57x all sit near
    mean 3), so every threshold drags in a regression -- CurlCurl_1 falls to 0.30x.
    """
    pid_k = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs = pid_k.to(tl.int64) * BLOCK_NNZ + tl.arange(0, BLOCK_NNZ).to(tl.int64)
    mask = offs < nnz
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < n_dense_cols
    m2 = mask[:, None] & mask_n[None, :]
    rows = tl.load(indices_ptr + offs, mask=mask, other=0)
    cols = tl.load(col_ids_ptr + offs, mask=mask, other=0)
    vals = tl.load(data_ptr + offs, mask=mask, other=0.0)
    b_vals = tl.load(
        b_ptr + rows[:, None] * stride_bm + offs_n[None, :] * stride_bn, mask=m2, other=0.0
    )
    tl.atomic_add(
        c_ptr + cols[:, None] * stride_ck + offs_n[None, :] * stride_cn,
        vals[:, None] * b_vals,
        mask=m2,
    )


@triton.jit
def _spmm_csc_trans_complex_nnzpar_kernel(
    data_ri_ptr,
    indices_ptr,
    col_ids_ptr,
    b_ri_ptr,
    c_ri_ptr,
    nnz,
    n_dense_cols,
    stride_bm,
    stride_bn,
    stride_br,
    stride_ck,
    stride_cn,
    stride_cr,
    BLOCK_N: tl.constexpr,
    BLOCK_NNZ: tl.constexpr,
    CONJ: tl.constexpr,
):
    """Complex counterpart; real and imaginary parts go out in one 3-D atomic."""
    pid_k = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs = pid_k.to(tl.int64) * BLOCK_NNZ + tl.arange(0, BLOCK_NNZ).to(tl.int64)
    mask = offs < nnz
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < n_dense_cols
    m2 = mask[:, None] & mask_n[None, :]
    rows = tl.load(indices_ptr + offs, mask=mask, other=0)
    cols = tl.load(col_ids_ptr + offs, mask=mask, other=0)
    a_re = tl.load(data_ri_ptr + offs * 2, mask=mask, other=0.0)
    a_im_raw = tl.load(data_ri_ptr + offs * 2 + 1, mask=mask, other=0.0)
    a_im = -a_im_raw if CONJ else a_im_raw
    base_b = b_ri_ptr + rows[:, None] * stride_bm + offs_n[None, :] * stride_bn
    b_re = tl.load(base_b, mask=m2, other=0.0)
    b_im = tl.load(base_b + stride_br, mask=m2, other=0.0)
    ri = tl.arange(0, 2)[None, None, :]
    pre = a_re[:, None] * b_re - a_im[:, None] * b_im
    pim = a_re[:, None] * b_im + a_im[:, None] * b_re
    tl.atomic_add(
        c_ri_ptr
        + cols[:, None, None] * stride_ck
        + offs_n[None, :, None] * stride_cn
        + ri * stride_cr,
        tl.where(ri == 0, pre[:, :, None], pim[:, :, None]),
        mask=m2[:, :, None],
    )


@triton.jit
def _spmm_csc_rocm_complex_gather_kernel(
    A, I, P, ROW_ORDER, ORDER, B, C, M: tl.constexpr, N: tl.constexpr,
    BK: tl.constexpr, BN: tl.constexpr,
    R: tl.constexpr, K: tl.constexpr, TILE_N: tl.constexpr,
    INDIRECT: tl.constexpr,
):
    ids = tl.program_id(0) * R + tl.arange(0, R)
    valid_rows = ids < M
    rows = tl.load(ROW_ORDER + ids, valid_rows, other=0)
    starts = tl.load(P + rows, valid_rows, other=0)
    ends = tl.load(P + rows + 1, valid_rows, other=0)
    lanes = tl.arange(0, K)
    dense = tl.program_id(1) * TILE_N + tl.arange(0, TILE_N)
    re = tl.zeros((R, K, TILE_N), tl.float32)
    im = tl.zeros((R, K, TILE_N), tl.float32)
    for base in range(0, tl.max(ends - starts, 0), K):
        pos = starts[:, None] + base + lanes[None, :]
        mask = valid_rows[:, None] & (pos < ends[:, None])
        cols = tl.load(I + pos, mask, other=0)
        source = tl.load(ORDER + pos, mask, other=0) if INDIRECT else pos
        ar = tl.load(A + 2 * source, mask, other=0.)
        ai = tl.load(A + 2 * source + 1, mask, other=0.)
        bpos = cols[:, :, None] * BK + dense[None, None, :] * BN
        bmask = mask[:, :, None] & (dense[None, None, :] < N)
        br = tl.load(B + bpos, bmask, other=0.)
        bi = tl.load(B + bpos + 1, bmask, other=0.)
        re += ar[:, :, None] * br - ai[:, :, None] * bi
        im += ar[:, :, None] * bi + ai[:, :, None] * br
    target = 2 * (rows[:, None] * N + dense[None, :])
    output_mask = valid_rows[:, None] & (dense[None, :] < N)
    tl.store(C + target, tl.sum(re, 1), output_mask)
    tl.store(C + target + 1, tl.sum(im, 1), output_mask)


def _triton_spmm_csc_base_kernel(prepared, B, op_code=None):
    op_code = _normalize_spmm_csc_op(prepared.op if op_code is None else op_code)
    transposes = _spmm_csc_op_transposes(op_code)
    dtype = prepared.data.dtype
    n_dense_cols = int(B.shape[1])
    out_rows = prepared.n_cols if transposes else prepared.n_rows
    if prepared.musa_trans_gather and transposes:
        from . import _spmm_row_gather

        C = torch.empty((out_rows, n_dense_cols), dtype=dtype, device=prepared.data.device)
        values = prepared.data
        if op_code == SPMM_CSC_OP_CONJ_TRANS:
            values = values.conj()
        return _spmm_row_gather.compute(
            values.resolve_conj(), prepared.kernel_indices, prepared.kernel_indptr,
            B.resolve_conj(), C,
        )
    plan = prepared.rocm_non_gather_plan
    if plan is not None and not transposes:
        C = torch.empty((out_rows, n_dense_cols), dtype=dtype, device=prepared.data.device)
        if out_rows and n_dense_cols:
            cols, ptr, rows, order, cache = plan
            values = prepared.data.resolve_conj()
            try:
                version = values._version
            except RuntimeError:
                version = None
            if version is not None:
                stream = (_ACCEL.current_stream(values.device).cuda_stream
                          if _backend_name() == "cuda" else None)
                if (cache.get("source") is not values or cache.get("version") != version
                        or cache.get("cuda_stream") != stream):
                    cache.update(source=values, version=version,
                                 values=_gather_values(values, order).contiguous(),
                                 cuda_stream=stream)
                values = cache["values"]
            B_ri = torch.view_as_real(B)
            tile_n = prepared.block_n if prepared.block_n_override else 32
            rows_per, lanes = (8, 4) if _is_iluvatar_runtime() else (4, 8)
            if _backend_name() == "cuda":
                tile_n = min(32, triton.next_power_of_2(n_dense_cols))
                rows_per, lanes = 8, 4
            _spmm_csc_rocm_complex_gather_kernel[(triton.cdiv(out_rows, rows_per), triton.cdiv(n_dense_cols, tile_n))](
                torch.view_as_real(values), cols, ptr, rows, order, B_ri, torch.view_as_real(C),
                out_rows, n_dense_cols, B_ri.stride(0), B_ri.stride(1),
                R=rows_per, K=lanes, TILE_N=tile_n, INDIRECT=version is None, num_warps=4,
            )
        return C
    C = torch.zeros((out_rows, n_dense_cols), dtype=dtype, device=prepared.data.device)
    if prepared.nnz == 0 or n_dense_cols == 0:
        return C
    block_n = (
        prepared.block_n
        if prepared.block_n_override
        else _select_block_n(n_dense_cols, dtype, prepared.data.device)
    )
    grid = (
        prepared.n_cols,
        triton.cdiv(n_dense_cols, block_n),
    )
    # Fold the segment loop into the kernel when there is more than one segment: the
    # loop below relaunches the whole grid per segment, and past the first segment
    # almost every program is a no-op.  Only worth it above one segment -- at
    # max_segments == 1 the folded kernel measured 0.977x because it trades a
    # constant-SEG unrolled body for a runtime trip count.  See
    # _spmm_csc_non_real_folded_kernel for the numbers.  trans/conj fold too, and
    # additionally shed their atomics -- see _spmm_csc_trans_real_folded_kernel.
    # nnz-parallel first for op="non": it supersedes both the segmented and the folded
    # column-parallel kernels there (1.44x geomean, no regressions), and unlike them it
    # also helps the max_segments == 1 matrices.
    col_ids = getattr(prepared, "col_ids", None)
    if col_ids is not None and not transposes:
        grid_nnz = (
            triton.cdiv(int(prepared.nnz), SPMM_CSC_NNZPAR_BLOCK),
            triton.cdiv(n_dense_cols, block_n),
        )
        if _is_complex_dtype(dtype):
            data_ri = torch.view_as_real(prepared.data).reshape(-1)
            B_ri = torch.view_as_real(B)
            C_ri = torch.view_as_real(C)
            _spmm_csc_non_complex_nnzpar_kernel[grid_nnz](
                data_ri,
                prepared.kernel_indices,
                col_ids,
                B_ri,
                C_ri,
                int(prepared.nnz),
                n_dense_cols,
                B_ri.stride(0),
                B_ri.stride(1),
                B_ri.stride(2),
                C_ri.stride(0),
                C_ri.stride(1),
                C_ri.stride(2),
                BLOCK_N=block_n,
                BLOCK_NNZ=SPMM_CSC_NNZPAR_BLOCK,
            )
            return C
        _spmm_csc_non_real_nnzpar_kernel[grid_nnz](
            prepared.data,
            prepared.kernel_indices,
            col_ids,
            B,
            C,
            int(prepared.nnz),
            n_dense_cols,
            B.stride(0),
            B.stride(1),
            C.stride(0),
            C.stride(1),
            BLOCK_N=block_n,
            BLOCK_NNZ=SPMM_CSC_NNZPAR_BLOCK,
        )
        return C
    # Short-column trans/conj: parallelise over nonzeros.  Gated per dtype because the
    # crossover does not transfer between them; see _spmm_csc_trans_real_nnzpar_kernel.
    _gate = SPMM_CSC_TRANS_NNZPAR.get(dtype)
    col_ids = getattr(prepared, "col_ids", None)
    if (
        transposes
        and _gate is not None
        and col_ids is not None
        and prepared.n_cols > 0
        and (int(prepared.nnz) / prepared.n_cols) < _gate[0]
    ):
        bnz = _gate[1]
        if dtype == torch.float32 and _is_rocm_runtime() and prepared.max_col_nnz > bnz:
            # A short mean can hide long columns. FP32 atomics into one output
            # lose accuracy under cancellation. Each CSC column is a row of A.T.
            from . import _spmm_row_gather

            return _spmm_row_gather.compute(
                prepared.data, prepared.kernel_indices, prepared.kernel_indptr,
                B, C, acc_dtype=tl.float64,
            )
        grid_nnz = (
            triton.cdiv(int(prepared.nnz), bnz),
            triton.cdiv(n_dense_cols, block_n),
        )
        if _is_complex_dtype(dtype):
            data_ri = torch.view_as_real(prepared.data).reshape(-1)
            B_ri = torch.view_as_real(B)
            C_ri = torch.view_as_real(C)
            _spmm_csc_trans_complex_nnzpar_kernel[grid_nnz](
                data_ri,
                prepared.kernel_indices,
                col_ids,
                B_ri,
                C_ri,
                int(prepared.nnz),
                n_dense_cols,
                B_ri.stride(0),
                B_ri.stride(1),
                B_ri.stride(2),
                C_ri.stride(0),
                C_ri.stride(1),
                C_ri.stride(2),
                BLOCK_N=block_n,
                BLOCK_NNZ=bnz,
                CONJ=op_code == SPMM_CSC_OP_CONJ_TRANS,
            )
            return C
        _spmm_csc_trans_real_nnzpar_kernel[grid_nnz](
            prepared.data,
            prepared.kernel_indices,
            col_ids,
            B,
            C,
            int(prepared.nnz),
            n_dense_cols,
            B.stride(0),
            B.stride(1),
            C.stride(0),
            C.stride(1),
            BLOCK_N=block_n,
            BLOCK_NNZ=bnz,
        )
        return C
    # Short-column trans/conj: several columns per program.  Real dtypes only -- the
    # complex path was not measured for this and merging is gated on measurement here.
    if (
        transposes
        and not _is_complex_dtype(dtype)
        and prepared.n_cols > 0
        and (int(prepared.nnz) / prepared.n_cols) < SPMM_CSC_TRANS_MERGE_MEAN_MAX
    ):
        cpb = SPMM_CSC_TRANS_COLS_PER_BLOCK
        _spmm_csc_trans_real_multicol_kernel[
            (triton.cdiv(prepared.n_cols, cpb), triton.cdiv(n_dense_cols, block_n))
        ](
            prepared.data,
            prepared.kernel_indices,
            prepared.kernel_indptr,
            B,
            C,
            prepared.n_cols,
            n_dense_cols,
            B.stride(0),
            B.stride(1),
            C.stride(0),
            C.stride(1),
            BLOCK_N=block_n,
            BLOCK_NNZ=prepared.block_nnz,
            COLS_PER_BLOCK=cpb,
            ACC_DTYPE=tl.float64 if dtype == torch.float64 else tl.float32,
        )
        return C
    if prepared.max_segments > 1 and transposes:
        conj = op_code == SPMM_CSC_OP_CONJ_TRANS
        if _is_complex_dtype(dtype):
            data_ri = torch.view_as_real(prepared.data).reshape(-1)
            B_ri = torch.view_as_real(B)
            C_ri = torch.view_as_real(C)
            _spmm_csc_trans_complex_folded_kernel[grid](
                data_ri,
                prepared.kernel_indices,
                prepared.kernel_indptr,
                B_ri,
                C_ri,
                prepared.n_cols,
                n_dense_cols,
                B_ri.stride(0),
                B_ri.stride(1),
                B_ri.stride(2),
                C_ri.stride(0),
                C_ri.stride(1),
                C_ri.stride(2),
                BLOCK_N=block_n,
                BLOCK_NNZ=prepared.block_nnz,
                CONJ=conj,
                ACC_DTYPE=tl.float64 if dtype == torch.complex128 else tl.float32,
            )
            return C
        _spmm_csc_trans_real_folded_kernel[grid](
            prepared.data,
            prepared.kernel_indices,
            prepared.kernel_indptr,
            B,
            C,
            prepared.n_cols,
            n_dense_cols,
            B.stride(0),
            B.stride(1),
            C.stride(0),
            C.stride(1),
            BLOCK_N=block_n,
            BLOCK_NNZ=prepared.block_nnz,
            ACC_DTYPE=tl.float64 if dtype == torch.float64 else tl.float32,
        )
        return C
    if prepared.max_segments > 1 and not transposes:
        if _is_complex_dtype(dtype):
            data_ri = torch.view_as_real(prepared.data).reshape(-1)
            B_ri = torch.view_as_real(B)
            C_ri = torch.view_as_real(C)
            _spmm_csc_non_complex_folded_kernel[grid](
                data_ri,
                prepared.kernel_indices,
                prepared.kernel_indptr,
                B_ri,
                C_ri,
                prepared.n_cols,
                n_dense_cols,
                B_ri.stride(0),
                B_ri.stride(1),
                B_ri.stride(2),
                C_ri.stride(0),
                C_ri.stride(1),
                C_ri.stride(2),
                BLOCK_N=block_n,
                BLOCK_NNZ=prepared.block_nnz,
            )
            return C
        _spmm_csc_non_real_folded_kernel[grid](
            prepared.data,
            prepared.kernel_indices,
            prepared.kernel_indptr,
            B,
            C,
            prepared.n_cols,
            n_dense_cols,
            B.stride(0),
            B.stride(1),
            C.stride(0),
            C.stride(1),
            BLOCK_N=block_n,
            BLOCK_NNZ=prepared.block_nnz,
        )
        return C
    for seg in range(prepared.max_segments):
        if _is_complex_dtype(dtype):
            data_ri = torch.view_as_real(prepared.data).reshape(-1)
            B_ri = torch.view_as_real(B)
            C_ri = torch.view_as_real(C)
            if transposes:
                _spmm_csc_trans_complex_kernel[grid](
                    data_ri,
                    prepared.kernel_indices,
                    prepared.kernel_indptr,
                    B_ri,
                    C_ri,
                    prepared.n_cols,
                    n_dense_cols,
                    B_ri.stride(0),
                    B_ri.stride(1),
                    B_ri.stride(2),
                    C_ri.stride(0),
                    C_ri.stride(1),
                    C_ri.stride(2),
                    BLOCK_N=block_n,
                    BLOCK_NNZ=prepared.block_nnz,
                    SEG=seg,
                    CONJ=op_code == SPMM_CSC_OP_CONJ_TRANS,
                )
            else:
                _spmm_csc_non_complex_kernel[grid](
                    data_ri,
                    prepared.kernel_indices,
                    prepared.kernel_indptr,
                    B_ri,
                    C_ri,
                    prepared.n_cols,
                    n_dense_cols,
                    B_ri.stride(0),
                    B_ri.stride(1),
                    B_ri.stride(2),
                    C_ri.stride(0),
                    C_ri.stride(1),
                    C_ri.stride(2),
                    BLOCK_N=block_n,
                    BLOCK_NNZ=prepared.block_nnz,
                    SEG=seg,
                )
        else:
            if transposes:
                _spmm_csc_trans_real_kernel[grid](
                    prepared.data,
                    prepared.kernel_indices,
                    prepared.kernel_indptr,
                    B,
                    C,
                    prepared.n_cols,
                    n_dense_cols,
                    B.stride(0),
                    B.stride(1),
                    C.stride(0),
                    C.stride(1),
                    BLOCK_N=block_n,
                    BLOCK_NNZ=prepared.block_nnz,
                    SEG=seg,
                )
            else:
                _spmm_csc_non_real_kernel[grid](
                    prepared.data,
                    prepared.kernel_indices,
                    prepared.kernel_indptr,
                    B,
                    C,
                    prepared.n_cols,
                    n_dense_cols,
                    B.stride(0),
                    B.stride(1),
                    C.stride(0),
                    C.stride(1),
                    BLOCK_N=block_n,
                    BLOCK_NNZ=prepared.block_nnz,
                    SEG=seg,
                )
    return C


def _run_spmm_csc_base_route(prepared, B, *, timing=False, diagnostics=False):
    del diagnostics
    compute_ms = None
    gather_route = (prepared.rocm_non_gather_plan is not None
                    and not _spmm_csc_op_transposes(prepared.op))
    musa_gather = prepared.musa_trans_gather and _spmm_csc_op_transposes(prepared.op)
    if musa_gather:
        block_n = min(32, triton.next_power_of_2(int(B.shape[1])))
    elif gather_route:
        block_n = prepared.block_n if prepared.block_n_override else 32
        if _backend_name() == "cuda":
            block_n = min(32, triton.next_power_of_2(int(B.shape[1])))
    else:
        block_n = (prepared.block_n if prepared.block_n_override else
                   _select_block_n(int(B.shape[1]), prepared.data.dtype, prepared.data.device))
    backend_info = _get_device_backend_info(prepared.data.device)
    if timing:
        _ACCEL.synchronize()
        start = _ACCEL.Event(enable_timing=True)
        end = _ACCEL.Event(enable_timing=True)
        start.record()
    C = _triton_spmm_csc_base_kernel(prepared, B, _normalize_spmm_csc_op(prepared.op))
    if timing:
        end.record()
        _ACCEL.synchronize()
        compute_ms = start.elapsed_time(end)
    return C, {
        "process_cpu_ms": 0.0,
        "process_gpu_ms": 0.0 if timing else None,
        "compute_ms": compute_ms,
        "block_n": int(block_n),
        "block_nnz": (4 if musa_gather or (gather_route and _backend_name() == "cuda")
                      else 8 if gather_route else int(prepared.block_nnz)),
        "launch_backend": backend_info["backend"],
        "device_warp_size": int(backend_info["device_warp_size"]),
    }


SPMM_CSC_ALGORITHMS = {
    SPMM_CSC_ALG_BASE: SpmmCscAlgorithm(
        name=SPMM_CSC_ALG_BASE,
        display_name="CSCBase",
        supported_ops=SPMM_CSC_SUPPORTED_OP_NAMES,
        supported_dtypes=SUPPORTED_SPMM_CSC_VALUE_DTYPES,
        run=_run_spmm_csc_base_route,
    ),
}


def resolve_spmm_csc_algorithm(alg, op, dtype):
    token = _normalize_spmm_csc_alg(alg)
    if token == "auto":
        token = SPMM_CSC_ALG_BASE
    if token not in SPMM_CSC_ALGORITHMS:
        supported = ", ".join(sorted(SPMM_CSC_ALGORITHMS))
        raise ValueError(f"unsupported CSC SpMM algorithm {alg!r}; supported: auto, {supported}")
    algorithm = SPMM_CSC_ALGORITHMS[token]
    op_name = _spmm_csc_op_to_name(op)
    if op_name not in algorithm.supported_ops:
        raise ValueError(_SPMM_CSC_RESERVED_OP_MESSAGE)
    if dtype not in algorithm.supported_dtypes and not (_is_ascend_runtime() and dtype == torch.float16):
        raise TypeError(f"algorithm {token!r} does not support dtype {dtype}")
    return algorithm


def list_spmm_csc_algorithms(op=None, dtype=None):
    op_name = None if op is None else _spmm_csc_op_to_name(op)
    names = []
    for name, algorithm in SPMM_CSC_ALGORITHMS.items():
        if op_name is not None and op_name not in algorithm.supported_ops:
            continue
        if (dtype is not None and dtype not in algorithm.supported_dtypes
                and not (_is_ascend_runtime() and dtype == torch.float16)):
            continue
        names.append(name)
    return tuple(names)


def _spmm_csc_uses_int64_indices(prepared):
    return (
        prepared.kernel_indices.dtype == torch.int64
        or prepared.kernel_indptr.dtype == torch.int64
    )


def _spmm_csc_int32_fallback_blocker(prepared):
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


def _spmm_csc_prepared_with_int32_indices(prepared, reason):
    blocker = _spmm_csc_int32_fallback_blocker(prepared)
    if blocker is not None:
        raise RuntimeError(f"int32 fallback is unsafe: {blocker}") from reason
    return PreparedCscSpmm(
        data=prepared.data,
        kernel_indices=prepared.kernel_indices.to(torch.int32).contiguous(),
        kernel_indptr=prepared.kernel_indptr.to(torch.int32).contiguous(),
        shape=prepared.shape,
        n_rows=prepared.n_rows,
        n_cols=prepared.n_cols,
        block_n=prepared.block_n if prepared.block_n_override else None,
        block_nnz=prepared.block_nnz,
        max_segments=prepared.max_segments,
        max_col_nnz=prepared.max_col_nnz,
        col_lengths=prepared.col_lengths,
        op=prepared.op,
        alg=prepared.alg,
        index_fallback_policy=prepared.index_fallback_policy,
        index_fallback_applied=True,
        index_fallback_reason=str(reason),
        musa_trans_gather=prepared.musa_trans_gather,
    )


def _run_spmm_csc_prepared_with_fallback(prepared, B, algorithm, collect_timing=False, result_dtype=None):
    if _is_ascend_runtime():
        from . import _ascend_mixed, _ascend_spmm_rows, _ascend_spmx

        del algorithm
        compute_ms = None
        if collect_timing:
            _ACCEL.synchronize()
            t0 = time.perf_counter()
        transposed = _spmm_csc_op_transposes(prepared.op)
        n_rows = prepared.n_cols if transposed else prepared.n_rows
        sparse_inputs = prepared.data, B, n_rows
        indices = prepared.kernel_indices, prepared.kernel_indptr
        if prepared.data.dtype == torch.float16:
            use_rows = _ascend_mixed.can_run(*sparse_inputs, torch.float32, *indices)
            use_triton = use_rows or _ascend_mixed.can_run(
                *sparse_inputs, torch.float32, *indices, allow_negative=True, allow_wide=True,
            )
        else:
            use_triton = _ascend_spmx.can_run(*sparse_inputs, allow_negative=True)
            use_rows = (use_triton and not (prepared.data.is_neg() or B.is_neg())
                        and _ascend_spmm_rows.supports(prepared.data, B)
                        and _ascend_spmx.fits_narrow(*sparse_inputs, *indices))
        if use_rows:
            if transposed:
                cols, ptr, order = prepared.kernel_indices, prepared.kernel_indptr, None
            else:
                cols, ptr, order = _ascend_spmm_rows.csc_topology(
                    prepared.kernel_indices, prepared.kernel_indptr, n_rows, prepared.n_cols,
                    cache=prepared.ascend_rows_cache,
                )
            values = prepared.data.conj() if prepared.op == "conj" else prepared.data
            C = _ascend_spmm_rows.run_rows(
                values, cols, ptr, B, n_rows, order=order, result_dtype=result_dtype,
            )
        elif use_triton:
            C = _ascend_spmx.run(
                prepared.data, prepared.kernel_indptr, prepared.kernel_indices, B, n_rows,
                major_size=prepared.n_cols, major_ids=prepared.col_ids,
                swap=not transposed, conjugate=prepared.op == "conj", result_dtype=result_dtype,
            )
        else:
            C = _ascend_spmm_csc_torch(prepared, B, result_dtype=result_dtype)
        if collect_timing:
            _ACCEL.synchronize()
            compute_ms = (time.perf_counter() - t0) * 1000.0
        return C, {
            "process_cpu_ms": 0.0,
            "process_gpu_ms": 0.0,
            "compute_ms": compute_ms,
            "block_n": prepared.block_n,
            "block_nnz": prepared.block_nnz,
            "launch_backend": "triton" if use_triton else "torch_npu",
            **({"execution_path": "triton", "implementation": (
                "ascend_spmm_rows" if use_rows else "ascend_spmx_scatter"
            )} if use_triton else {}),
            "device_warp_size": None,
            "index_fallback_applied": False,
            "index_fallback_reason": None,
        }
    try:
        return algorithm.run(prepared, B, timing=bool(collect_timing))
    except RuntimeError as exc:
        if (
            prepared.index_fallback_policy != "auto"
            or not _spmm_csc_uses_int64_indices(prepared)
        ):
            raise
        fallback_prepared = _spmm_csc_prepared_with_int32_indices(prepared, exc)
        C, meta = algorithm.run(fallback_prepared, B, timing=bool(collect_timing))
        meta["index_fallback_applied"] = True
        meta["index_fallback_reason"] = str(exc)
        return C, meta


def flagsparse_spmm_csc_run(
    prepared,
    B,
    *,
    alg=None,
    op=None,
    return_time=False,
    return_meta=False,
    timing=False,
    diagnostics=False,
    out_dtype=None,
):
    """Run a registered native CSC SpMM route."""
    if not isinstance(prepared, PreparedCscSpmm):
        raise TypeError("prepared must be a PreparedCscSpmm instance")
    op_name = prepared.op if op is None else _spmm_csc_op_to_name(op)
    _ensure_spmm_csc_supported_op(_normalize_spmm_csc_op(op_name))
    if op_name != prepared.op:
        raise ValueError(f"op={op_name} does not match prepared.op={prepared.op}")
    alg_name = prepared.alg if alg is None else _normalize_spmm_csc_alg(alg)
    algorithm = resolve_spmm_csc_algorithm(alg_name, op_name, prepared.data.dtype)
    B = _validate_spmm_csc_B(B, prepared, _normalize_spmm_csc_op(op_name))
    if out_dtype not in (None, prepared.data.dtype) and not (
        _is_ascend_runtime() and prepared.data.dtype == torch.float16 and out_dtype == torch.float32
    ):
        raise TypeError(f"this CSC SpMM writes {prepared.data.dtype}, not {out_dtype}")
    collect_timing = bool(return_time or return_meta)
    if collect_timing:
        _ACCEL.synchronize()
        event_start = _ACCEL.Event(enable_timing=True)
        event_end = _ACCEL.Event(enable_timing=True)
        event_start.record()
    C, route_meta = _run_spmm_csc_prepared_with_fallback(
        prepared,
        B,
        algorithm,
        collect_timing=bool(timing),
        result_dtype=out_dtype,
    )
    if collect_timing:
        event_end.record()
        _ACCEL.synchronize()
        gpu_ms = event_start.elapsed_time(event_end)
    else:
        gpu_ms = None
    process_cpu_ms = float(route_meta.get("process_cpu_ms", 0.0) or 0.0)
    operator_ms = process_cpu_ms + float(gpu_ms) if gpu_ms is not None else None
    if return_meta:
        meta = {
            "alg": algorithm.name,
            "display_name": algorithm.display_name,
            "op": op_name,
            **(_ascend_execution_meta(prepared) if _is_ascend_runtime() else {}),
            "logical_shape": prepared.shape,
            "block_n": route_meta.get("block_n", prepared.block_n),
            "block_nnz": route_meta.get("block_nnz", prepared.block_nnz),
            "launch_backend": route_meta.get("launch_backend"),
            "device_warp_size": route_meta.get("device_warp_size"),
            "max_segments": prepared.max_segments,
            "nnz": prepared.nnz,
            "operator_ms": operator_ms,
            "gpu_ms": gpu_ms,
            "process_cpu_ms": process_cpu_ms,
            "symbolic_ms": process_cpu_ms + float(route_meta.get("process_gpu_ms", 0.0) or 0.0)
            if timing
            else None,
            "process_gpu_ms": float(route_meta.get("process_gpu_ms", 0.0) or 0.0)
            if timing
            else None,
            "compute_ms": route_meta.get("compute_ms") if timing else None,
            "index_fallback_applied": bool(route_meta.get("index_fallback_applied", prepared.index_fallback_applied)),
            "index_fallback_reason": route_meta.get("index_fallback_reason", prepared.index_fallback_reason),
        }
        if _is_ascend_runtime() and route_meta.get("launch_backend") == "triton":
            meta.update(execution_path=route_meta["execution_path"], implementation=route_meta["implementation"])
        if timing:
            meta["op_total_ms"] = (
                process_cpu_ms + meta["process_gpu_ms"] + float(meta["compute_ms"] or 0.0)
            )
        else:
            meta["op_total_ms"] = operator_ms
        if return_time:
            return C, operator_ms, meta
        return C, meta
    if return_time:
        return C, operator_ms
    return C


def flagsparse_spmm_csc(
    data=None,
    indices=None,
    indptr=None,
    B=None,
    shape=None,
    block_n=None,
    block_nnz=None,
    max_segments=None,
    out=None,
    return_time=False,
    return_meta=False,
    prepared=None,
    transpose=None,
    op=None,
    alg="auto",
    timing=False,
    index_fallback_policy="auto",
    *,
    out_dtype=None,
):
    """CSC SpMM using native Triton CSC kernels.

    out_dtype (or out.dtype): float16 -> float16 (default) or float32, as
    cusparseSpMM's CUDA_R_16F x CUDA_R_32F; every other value type writes itself.
    """
    input_data = prepared.data if _is_ascend_runtime() and isinstance(prepared, PreparedCscSpmm) else data
    if out_dtype is None and out is not None and torch.is_tensor(input_data):
        if input_data.dtype == torch.float16 and out.dtype == torch.float32:
            out_dtype = torch.float32
    if out_dtype is not None and data is not None and out_dtype != data.dtype:
        if not (data.dtype == torch.float16 and out_dtype == torch.float32):
            raise TypeError(f"{data.dtype} CSC SpMM has no {out_dtype} output")
    # BI-V's CSC non-transpose scatter path performs one atomic update per
    # (nnz, dense-column) product.  Reuse a prepared CSC->CSR topology and run
    # the row-owned CSR kernel instead; the conversion is cached by the sparse
    # operand versions, so repeated benchmark calls measure only SpMM.
    if (
        _is_iluvatar_runtime()
        and prepared is None
        and data is not None
        and indices is not None
        and indptr is not None
        and shape is not None
        and B is not None
        and _normalize_spmm_csc_op(op, bool(transpose)) == SPMM_CSC_OP_NON
        and (transpose is None or not bool(transpose))
        and _normalize_spmm_csc_alg(alg) == "auto"
        and block_n is None
        and block_nnz is None
        and max_segments is None
        and not timing
        and not return_meta
        # int64 indices and a non-default index policy keep the native route:
        # its int64->int32 fallback and "strict" are part of the contract.
        and torch.is_tensor(indices)
        and indices.dtype == torch.int32
        and str(index_fallback_policy).lower() == "auto"
    ):
        from . import mixed_spmx

        sources = (data, indices, indptr)
        options = (tuple(shape), data.dtype)
        state = _ILUVATAR_CSC_CSR_CACHE.get(sources, options)
        if state is None:
            validation_data = data if data.dtype in SUPPORTED_SPMM_CSC_VALUE_DTYPES else data.to(torch.float32)
            _, csc_rows, csc_ptr, n_rows, n_cols, *_ = _prepare_spmm_csc_matrix(
                validation_data, indices, indptr, shape
            )
            from . import _spmv_csr_transpose

            csr_cols, csr_ptr, order, *_ = _spmv_csr_transpose.prepare(
                csc_rows, csc_ptr, (n_cols, n_rows)
            )
            reordered_data = data.index_select(0, order.to(torch.int64)).contiguous()
            state = (reordered_data, csr_cols, csr_ptr, (n_rows, n_cols))
            _ILUVATAR_CSC_CSR_CACHE.put(sources, options, state)
        csr_data, csr_cols, csr_ptr, csr_shape = state
        # The same B checks (and messages) as the native route.
        _validate_spmm_csc_B(
            B,
            SimpleNamespace(
                data=data, n_rows=csr_shape[0], n_cols=csr_shape[1]
            ),
            SPMM_CSC_OP_NON,
        )
        return mixed_spmx.spmm_csr_mixed(
            csr_data, csr_cols, csr_ptr, B, csr_shape, out=out,
            out_dtype=out_dtype, return_time=return_time,
        )

    # MUSA non-transpose CSC atomics are expensive for real and complex values.
    # Reuse the versioned CSC->CSR preparation and existing Triton row kernels.
    if (
        _is_mthreads_runtime()
        and prepared is None and data is not None
        and data.dtype in (torch.float16, torch.float32, torch.complex64)
        and indices is not None and indptr is not None and shape is not None
        and B is not None and B.dtype == data.dtype
        and not return_meta and not timing
        and block_n is None and block_nnz is None and max_segments is None
        and _normalize_spmm_csc_alg(alg) == "auto"
        and _normalize_spmm_csc_op(op, bool(transpose)) == SPMM_CSC_OP_NON
        and (transpose is None or not bool(transpose))
        # Keep the native route's int64 retry/strict policy for newly covered
        # types. The original FP16-output fast path already supports int64.
        and (
            (data.dtype == torch.float16 and out_dtype in (None, torch.float16))
            or (indices.dtype == torch.int32 and indptr.dtype == torch.int32
                and str(index_fallback_policy).lower() == "auto")
        )
    ):
        from . import _spmv_csr_transpose, mixed_spmx

        result_dtype, _ = mixed_spmx._resolve_types(data.dtype, B.dtype, out, out_dtype, False)
        _normalize_spmm_csc_index_fallback_policy(index_fallback_policy)
        _validate_spmm_csc_B(B, SimpleNamespace(data=data, n_rows=int(shape[0]),
                                               n_cols=int(shape[1])), SPMM_CSC_OP_NON)
        sources = (data, indices, indptr)
        options = tuple(shape)
        t0 = mixed_spmx._start(return_time)
        state = _MUSA_CSC_HALF_CACHE.get(sources, options)
        if state is None:
            validation_data = data.to(torch.float32) if data.dtype == torch.float16 else data
            _, cols, ptr, m, n, *_ = _prepare_spmm_csc_matrix(
                validation_data, indices, indptr, shape
            )
            csr_cols, csr_ptr, order, *_ = _spmv_csr_transpose.prepare(cols, ptr, (n, m))
            state = _gather_values(data, order.long()).contiguous(), csr_cols, csr_ptr
            _MUSA_CSC_HALF_CACHE.put(sources, options, state)
        C = mixed_spmx.spmm_csr_mixed(*state, B, shape, out=out, out_dtype=result_dtype)
        return mixed_spmx._finish(C, out, t0, return_time)

    # float16 is not in SUPPORTED_SPMM_CSC_VALUE_DTYPES: the `non` route scatters
    # into C with tl.atomic_add (see _spmm_csc_non_real_kernel), and fp16
    # atomic_add is not reliably available on every backend -- mixed_spmx.py's
    # "fp16 and complex atomics are never needed" note is exactly this class of
    # gap. Rather than add an fp32-accumulating kernel variant to every one of
    # this file's non/trans/folded/nnzpar/multicol paths, compute the whole
    # thing in float32 (the same "atomic_add on a float32 buffer, cast at the
    # end" shape COO already uses) and cast back once at this public boundary.
    if (not _is_ascend_runtime() and prepared is None and data is not None
            and data.dtype == torch.float16):
        result_dtype = out_dtype or torch.float16
        float_data = None
        if (_backend_name() == "cuda" and data.device.type == "cuda"
                and not timing and not return_meta):
            options = (_ACCEL.current_stream(data.device).cuda_stream,)
            float_data = _CUDA_CSC_HALF_VALUES_CACHE.get((data,), options)
            if float_data is None:
                float_data = data.to(torch.float32)
                _CUDA_CSC_HALF_VALUES_CACHE.put((data,), options, float_data)
        result = flagsparse_spmm_csc(
            float_data if float_data is not None else data.to(torch.float32),
            indices,
            indptr,
            B.to(torch.float32) if B is not None else B,
            shape,
            block_n=block_n,
            block_nnz=block_nnz,
            max_segments=max_segments,
            out=None,
            return_time=return_time,
            return_meta=return_meta,
            prepared=None,
            transpose=transpose,
            op=op,
            alg=alg,
            timing=timing,
            index_fallback_policy=index_fallback_policy,
        )
        pieces = list(result) if isinstance(result, tuple) else [result]
        pieces[0] = pieces[0].to(result_dtype)
        if out is not None:
            out.copy_(pieces[0])
            pieces[0] = out
        return tuple(pieces) if isinstance(result, tuple) else pieces[0]
    op_explicit = op is not None
    op_code = _normalize_spmm_csc_op(
        op,
        transpose=False if transpose is None else bool(transpose),
    )
    if (
        op_explicit
        and transpose is not None
        and bool(transpose) != _spmm_csc_op_transposes(op_code)
    ):
        raise ValueError("transpose conflicts with op")
    _ensure_spmm_csc_supported_op(op_code)
    if prepared is None:
        if any(arg is None for arg in (data, indices, indptr, shape)):
            raise ValueError(
                "data, indices, indptr, and shape are required when prepared is not provided"
            )
        cuda_cacheable = (
            _backend_name() == "cuda" and data.device.type == "cuda"
            and data.dtype in (torch.float32, torch.complex64)
            and not timing and not return_meta
        )
        cacheable = (cuda_cacheable or
                     (_is_rocm_runtime() and not _is_ascend_runtime()
                     and data.dtype == torch.complex64
                     and op_code == SPMM_CSC_OP_NON)
                     or (_is_iluvatar_runtime() and data.dtype == torch.float32
                         and _spmm_csc_op_transposes(op_code)
                         and not timing and not return_meta))
        if cacheable:
            sources = (data, indices, indptr)
            options = (tuple(shape), block_n, block_nnz, max_segments,
                       op_code, alg, index_fallback_policy)
            if cuda_cacheable:
                options += (_ACCEL.current_stream(data.device).cuda_stream,)
            cache = _CUDA_CSC_PREPARED_CACHE if cuda_cacheable else _ROCM_CSC_PREPARED_CACHE
            prepared = cache.get(sources, options)
        if prepared is None:
            prepared = prepare_spmm_csc_route(
                data,
                indices,
                indptr,
                shape,
                block_n=block_n,
                block_nnz=block_nnz,
                max_segments=max_segments,
                op=_spmm_csc_op_to_name(op_code),
                alg=alg,
                index_fallback_policy=index_fallback_policy,
            )
            if cacheable:
                cache.put(sources, options, prepared)
    else:
        if op_explicit and _spmm_csc_op_to_name(op_code) != prepared.op:
            raise ValueError(f"op={_spmm_csc_op_to_name(op_code)} does not match prepared.op={prepared.op}")
        if transpose is not None and bool(transpose) != _spmm_csc_op_transposes(prepared.op):
            raise ValueError(f"transpose={bool(transpose)} does not match prepared.op={prepared.op}")
        if not op_explicit:
            op_code = _normalize_spmm_csc_op(prepared.op)
    C = flagsparse_spmm_csc_run(
        prepared,
        B,
        alg=alg,
        op=_spmm_csc_op_to_name(op_code),
        return_time=return_time,
        return_meta=return_meta,
        timing=timing,
        out_dtype=out_dtype if _is_ascend_runtime() else None,
    )
    result_dtype = (C[0] if return_time or return_meta else C).dtype
    if out_dtype is not None and out_dtype != result_dtype:
        raise TypeError(f"this CSC SpMM writes {result_dtype}, not {out_dtype}")
    if out is None:
        return C
    result = C[0] if return_time or return_meta else C
    if not _is_accel_tensor(out):
        raise ValueError("out must be a CUDA tensor")
    if out.device != result.device:
        raise ValueError("out must be on the same CUDA device as the result")
    if out.shape != result.shape or out.dtype != result.dtype:
        raise ValueError("out shape/dtype must match result")
    out.copy_(result)
    if return_time and return_meta:
        return out, C[1], C[2]
    if return_time:
        return out, C[1]
    if return_meta:
        return out, C[1]
    return out
