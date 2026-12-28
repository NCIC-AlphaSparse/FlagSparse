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

"""Native COO SpMM kernels, route helpers, and internal benchmark entry points."""

import os
import ctypes
import warnings
from dataclasses import dataclass

from . import _common as _common_mod
from ._common import *
from . import mixed_spmx as _mixed_spmx
from ._ascend_fp64_spmm import prepare_fp64_spmm as _prepare_ascend_fp64_spmm
from ._ascend_fp64_spmm import run_fp64_spmm as _run_ascend_fp64_spmm
from ._ascend_fp64_spmm import run_fp64_spmm_once as _run_ascend_fp64_spmm_once
from .spmm_csr import (
    SUPPORTED_SPMM_VALUE_DTYPES,
    _apply_spmm_op_b,
    _route_takes_out,
    _select_spmm_alg1_warp_and_factor,
    _validate_spmm_out,
    _spmm_coo_reference_tolerance,
    _spmm_relative_threshold,
    _spmm_validation_metrics,
)

SPMM_COO_OP_NON = 0
SPMM_COO_OP_TRANS = 1
SPMM_COO_OP_CONJ_TRANS = 2
SPMM_COO_OP_NAMES = {
    SPMM_COO_OP_NON: "non",
    SPMM_COO_OP_TRANS: "trans",
    SPMM_COO_OP_CONJ_TRANS: "conj",
}
_SPMM_COO_OP_NAME_TO_CODE = {name: code for code, name in SPMM_COO_OP_NAMES.items()}

HipPointer = _common_mod.HipPointer


def _normalize_spmm_coo_op(op=None, transpose=False):
    if op is None:
        return SPMM_COO_OP_TRANS if bool(transpose) else SPMM_COO_OP_NON
    if isinstance(op, str):
        token = op.strip().lower()
        if token not in _SPMM_COO_OP_NAME_TO_CODE:
            raise ValueError("op must be one of: 0=non, 1=trans, 2=conj")
        return _SPMM_COO_OP_NAME_TO_CODE[token]
    try:
        op_code = int(op)
    except (TypeError, ValueError) as exc:
        raise ValueError("op must be one of: 0=non, 1=trans, 2=conj") from exc
    if op_code not in SPMM_COO_OP_NAMES:
        raise ValueError("op must be one of: 0=non, 1=trans, 2=conj")
    return op_code


def _spmm_coo_op_to_name(op):
    return SPMM_COO_OP_NAMES[_normalize_spmm_coo_op(op)]


def _spmm_coo_op_transposes(op):
    return _normalize_spmm_coo_op(op) in (SPMM_COO_OP_TRANS, SPMM_COO_OP_CONJ_TRANS)


def _materialize_spmm_coo_op(data, row, col, shape, op_code):
    if op_code == SPMM_COO_OP_NON:
        return data, row, col, shape
    data_op = data
    if op_code == SPMM_COO_OP_CONJ_TRANS and _is_complex_dtype(data.dtype):
        data_op = data.conj()
        if hasattr(data_op, "resolve_conj"):
            data_op = data_op.resolve_conj()
    return data_op, col, row, (int(shape[1]), int(shape[0]))


def _normalize_dense_layout(layout):
    token = "row" if layout is None else str(layout).strip().lower()
    if token in ("auto", "default"):
        return "row"
    if token in ("row", "row_major", "row-major", "c", "c_order"):
        return "row"
    if token in (
        "col",
        "column",
        "col_major",
        "column_major",
        "col-major",
        "column-major",
        "f",
        "fortran",
    ):
        return "col"
    raise ValueError("dense_layout must be one of: auto, row, col")


def _is_col_major_2d(tensor):
    return (
        torch.is_tensor(tensor)
        and tensor.ndim == 2
        and tensor.stride(0) == 1
        and tensor.stride(1) >= max(1, int(tensor.shape[0]))
    )


def _dense_layout_name(tensor):
    if not torch.is_tensor(tensor) or tensor.ndim != 2:
        return "unknown"
    if tensor.is_contiguous():
        return "row"
    if _is_col_major_2d(tensor):
        return "col"
    return "strided"


def _empty_dense_layout(shape, dtype, device, layout):
    layout = _normalize_dense_layout(layout)
    rows, cols = int(shape[0]), int(shape[1])
    if layout == "col":
        return torch.empty_strided(
            (rows, cols),
            (1, max(1, rows)),
            dtype=dtype,
            device=device,
        )
    return torch.empty((rows, cols), dtype=dtype, device=device)


def _zeros_dense_layout(shape, dtype, device, layout):
    out = _empty_dense_layout(shape, dtype, device, layout)
    out.zero_()
    return out


def _materialize_dense_layout(tensor, layout):
    layout = _normalize_dense_layout(layout)
    if tensor.ndim != 2:
        raise ValueError("dense layout materialization expects a 2D tensor")
    if layout == "row":
        return tensor.contiguous()
    if _is_col_major_2d(tensor):
        return tensor
    out = _empty_dense_layout(tensor.shape, tensor.dtype, tensor.device, layout)
    out.copy_(tensor)
    return out


def _spmm_coo_compute_dtype(value_dtype):
    if _is_ascend_runtime() or _is_iluvatar_runtime():
        # CoreX 4.4 silently zeroes device-side fp32-to-fp64 conversions.
        # Preserve native precision rather than feeding a known-invalid fp64
        # intermediate to either the Triton or torch fallback path.
        if value_dtype in (torch.float16, torch.bfloat16):
            return torch.float32
        return value_dtype
    if _is_complex_dtype(value_dtype):
        return torch.complex128 if value_dtype == torch.complex64 else value_dtype
    if value_dtype in (torch.float16, torch.bfloat16):
        return torch.float32
    if value_dtype == torch.float32:
        # The COO row-run kernel passes the native fp32 accuracy contract on
        # gfx936 (max normalized error 0.176 across the delivery sweep). Avoid
        # doubling COO and dense operand traffic solely to accumulate in fp64.
        return torch.float32 if _is_rocm_runtime() else torch.float64
    return value_dtype


def _sort_coo_lex_inplace(data, row, col, n_cols):
    row64 = row.to(torch.int64)
    col64 = col.to(torch.int64)
    if data.numel() == 0:
        return data.contiguous(), row64, col64
    key = row64 * max(1, int(n_cols)) + col64
    order = torch.argsort(key)
    return (
        _gather_values(data, order).contiguous(),
        row64[order].contiguous(),
        col64[order].contiguous(),
    )


def _coalesce_coo_entries(data, row, col, shape):
    """Merge duplicate (row, col) by summing values (PyTorch COO coalesce)."""
    n_rows, n_cols = int(shape[0]), int(shape[1])
    if data.numel() == 0:
        z = torch.empty(0, dtype=torch.int64, device=data.device)
        return data.contiguous(), z, z.clone()
    row64 = row.to(torch.int64)
    col64 = col.to(torch.int64)
    coo = torch.sparse_coo_tensor(
        torch.stack([row64, col64]),
        data,
        size=(n_rows, n_cols),
        device=data.device,
        dtype=data.dtype,
    ).coalesce()
    idx = coo.indices()
    return coo.values().contiguous(), idx[0].contiguous(), idx[1].contiguous()


def _build_torch_sparse_coo(data, row, col, shape):
    """Coalesced CUDA COO tensor for ``torch.sparse.mm`` (indices int64)."""
    n_rows, n_cols = int(shape[0]), int(shape[1])
    if data.numel() == 0:
        empty_idx = torch.empty((2, 0), dtype=torch.int64, device=data.device)
        return torch.sparse_coo_tensor(
            empty_idx,
            data,
            size=(n_rows, n_cols),
            device=data.device,
            dtype=data.dtype,
        )
    row_i = row.to(torch.int64)
    col_i = col.to(torch.int64)
    indices = torch.stack([row_i, col_i])
    return torch.sparse_coo_tensor(
        indices,
        data,
        size=(n_rows, n_cols),
        device=data.device,
        dtype=data.dtype,
    ).coalesce()


def _build_random_coo(n_rows, n_cols, nnz, value_dtype, index_dtype, device):
    nnz = int(nnz)
    if nnz < 0:
        raise ValueError("nnz must be non-negative")
    if int(n_rows) < 0 or int(n_cols) < 0:
        raise ValueError("matrix dimensions must be non-negative")
    if index_dtype not in SUPPORTED_INDEX_DTYPES:
        raise TypeError("index_dtype must be torch.int32 or torch.int64")
    if value_dtype not in SUPPORTED_SPMM_VALUE_DTYPES:
        raise TypeError("value_dtype is not supported by COO SpMM")

    data = _build_random_dense(nnz, value_dtype, device)
    if nnz == 0:
        row = torch.empty((0,), dtype=index_dtype, device=device)
        col = torch.empty((0,), dtype=index_dtype, device=device)
        return data, row, col
    if n_rows == 0 or n_cols == 0:
        raise ValueError("nnz must be 0 when either matrix dimension is zero")
    row = torch.randint(0, int(n_rows), (nnz,), dtype=index_dtype, device=device)
    col = torch.randint(0, int(n_cols), (nnz,), dtype=index_dtype, device=device)
    return data, row, col


def _prepare_spmm_coo_canonical_prepared(
    data,
    row,
    col,
    B,
    n_rows,
    n_cols,
    n_dense_cols,
    dense_layout="row",
):
    dense_layout = _normalize_dense_layout(dense_layout)
    output_dtype = data.dtype
    compute_dtype = _spmm_coo_compute_dtype(output_dtype)
    data_compute = data if compute_dtype == output_dtype else data.to(compute_dtype)
    B_compute = B if compute_dtype == output_dtype else B.to(compute_dtype)
    B_compute = _materialize_dense_layout(B_compute, dense_layout)
    canonical_data, canonical_row, canonical_col = _coalesce_coo_entries(
        data_compute,
        row,
        col,
        (n_rows, n_cols),
    )
    canonical_data, canonical_row, canonical_col = _sort_coo_lex_inplace(
        canonical_data,
        canonical_row,
        canonical_col,
        n_cols,
    )
    return (
        canonical_data,
        canonical_row,
        canonical_col,
        B_compute,
        n_rows,
        n_cols,
        n_dense_cols,
        output_dtype,
        compute_dtype,
    )


def _prepare_spmm_coo_canonical_inputs(data, row, col, B, shape, dense_layout="row"):
    data, kernel_row, kernel_col, B, n_rows, n_cols, n_dense_cols = (
        _prepare_spmm_coo_inputs(data, row, col, B, shape, dense_layout=dense_layout)
    )
    return _prepare_spmm_coo_canonical_prepared(
        data,
        kernel_row,
        kernel_col,
        B,
        n_rows,
        n_cols,
        n_dense_cols,
        dense_layout=dense_layout,
    )


def _spmm_coo_sparse_ref_backend(value_dtype, index_dtype):
    vendor = _vendor_sparse_library()
    if vendor == "hipsparse":
        reason = _hipsparse_spmm_coo_skip_reason(value_dtype, index_dtype)
        if reason is None:
            return "hipsparse", None
        return None, reason
    if vendor != "cupy_cusparse":
        return (
            None,
            f"{_sparse_backend_label(vendor)} COO SpMM baseline is not wired for this runner",
        )
    if cp is None or cpx_sparse is None:
        return None, "CuPy/cuSPARSE is not available"
    skip_reason = _cusparse_baseline_skip_reason(value_dtype)
    if skip_reason is not None:
        return None, skip_reason
    return "cupy_cusparse", None


def _hipsparse_spmm_coo_skip_reason(value_dtype, index_dtype):
    if not _is_rocm_runtime():
        return "hipSPARSE COO SpMM reference requires a ROCm runtime"
    unavailable_reason = _hipsparse_unavailable_reason()
    if unavailable_reason is not None:
        return unavailable_reason
    required_symbols = (
        "hipsparseCreate",
        "hipsparseDestroy",
        "hipsparseCreateCoo",
        "hipsparseCreateDnMat",
        "hipsparseDestroyDnMat",
        "hipsparseDestroySpMat",
        "hipsparseSpMM_bufferSize",
        "hipsparseSpMM_preprocess",
        "hipsparseSpMM",
    )
    for symbol in required_symbols:
        if not hasattr(hipsparse, symbol):
            return f"hipSPARSE COO SpMM direct API is unavailable: missing {symbol}"
    try:
        _ = _hipsparse_value_type(value_dtype)
        _ = _hipsparse_scalar(value_dtype, 1.0, 0.0)
        _ = _hipsparse_scalar(value_dtype, 0.0, 0.0)
        _ = _hipsparse_index_type(index_dtype, "hipSPARSE COO SpMM indices")
        _ = _hipsparse_spmm_order("row", "hipSPARSE COO SpMM")
        _ = _hipsparse_spmm_algorithm("coo")
        _ = _hipsparse_lookup(
            "hipsparseOperation_t",
            ("HIPSPARSE_OPERATION_NON_TRANSPOSE",),
        )
    except Exception as exc:
        return str(exc)
    return None


def _prepare_spmm_coo_ref_hipsparse(
    data,
    row,
    col,
    B,
    shape,
    out=None,
):
    skip_reason = _hipsparse_spmm_coo_skip_reason(data.dtype, row.dtype)
    if skip_reason is not None:
        raise RuntimeError(skip_reason)
    if not all(torch.is_tensor(t) for t in (data, row, col, B)):
        raise TypeError("data, row, col, B must all be torch.Tensor")
    if not all(_is_accel_tensor(t) for t in (data, row, col, B)):
        raise ValueError("data, row, col, B must all be CUDA tensors")
    if not all(t.device == data.device for t in (row, col, B)):
        raise ValueError("data, row, col, B must be on the same CUDA device")
    if data.ndim != 1 or row.ndim != 1 or col.ndim != 1:
        raise ValueError("data, row, col must all be 1D tensors")
    if data.numel() != row.numel() or data.numel() != col.numel():
        raise ValueError("data, row, col must have the same length")
    if B.ndim != 2:
        raise ValueError("hipSPARSE COO SpMM reference expects a 2D dense RHS")

    n_rows = int(shape[0])
    n_cols = int(shape[1])
    if int(B.shape[0]) != n_cols:
        raise ValueError(f"B.shape[0] must equal n_cols={n_cols}")
    if B.dtype != data.dtype:
        raise TypeError("B dtype must match sparse value dtype for direct hipSPARSE COO SpMM")
    if row.dtype != col.dtype:
        raise TypeError("row and col must use the same index dtype for direct hipSPARSE COO SpMM")
    if not B.is_contiguous():
        raise ValueError("hipSPARSE COO SpMM direct reference expects contiguous row-major B")

    n_dense_cols = int(B.shape[1])
    if n_dense_cols == 0:
        return {
            "backend": "hipsparse",
            "buffer_size": 0,
            "format": "coo",
            "C": torch.empty((n_rows, 0), dtype=data.dtype, device=data.device),
            "empty": True,
        }

    data = data.contiguous()
    row = row.contiguous()
    col = col.contiguous()
    B = B.contiguous()
    value_type = _hipsparse_value_type(data.dtype)
    alpha = _hipsparse_scalar(data.dtype, 1.0, 0.0)
    beta = _hipsparse_scalar(data.dtype, 0.0, 0.0)
    index_type = _hipsparse_index_type(row.dtype, "hipSPARSE COO SpMM indices")
    op_enum = _hipsparse_lookup(
        "hipsparseOperation_t",
        ("HIPSPARSE_OPERATION_NON_TRANSPOSE",),
    )
    order = _hipsparse_spmm_order("row", "hipSPARSE COO SpMM")
    alg = _hipsparse_spmm_algorithm("coo")

    C = out
    if C is None:
        C = torch.empty((n_rows, n_dense_cols), dtype=data.dtype, device=data.device)
    else:
        if not torch.is_tensor(C):
            raise TypeError("out must be a torch.Tensor")
        if not _is_accel_tensor(C) or C.device != data.device:
            raise ValueError("out must be a CUDA tensor on the same device as data")
        if C.dtype != data.dtype or C.shape != (n_rows, n_dense_cols):
            raise ValueError("out must match the result shape and dtype")
        if not C.is_contiguous():
            raise ValueError("out must be contiguous row-major")

    handle = None
    spmat = None
    matb = None
    matc = None
    workspace = 0
    workspace_allocated = False
    try:
        handle = _hip_check_result(hipsparse.hipsparseCreate(), "hipsparseCreate")
        ptr_type = type(handle)

        spmat = ptr_type()
        matb = ptr_type()
        matc = ptr_type()
        spmat_ref = spmat.createRef()
        matb_ref = matb.createRef()
        matc_ref = matc.createRef()

        row_ptr = HipPointer.fromObj(row.data_ptr())
        col_ptr = HipPointer.fromObj(col.data_ptr())
        values_ptr = HipPointer.fromObj(data.data_ptr())
        b_ptr = HipPointer.fromObj(B.data_ptr())
        c_ptr = HipPointer.fromObj(C.data_ptr())

        index_base = _hipsparse_lookup(
            "hipsparseIndexBase_t",
            ("HIPSPARSE_INDEX_BASE_ZERO",),
        )

        created_spmat = _hipsparse_create_coo_descriptor(
            spmat_ref,
            n_rows,
            n_cols,
            int(data.numel()),
            row_ptr,
            col_ptr,
            values_ptr,
            index_type,
            index_base,
            value_type,
        )
        if created_spmat is not None:
            spmat = created_spmat
        _hipsparse_create_dnmat_descriptor(
            matb_ref,
            n_cols,
            n_dense_cols,
            int(B.stride(0)),
            b_ptr,
            value_type,
            order,
        )
        _hipsparse_create_dnmat_descriptor(
            matc_ref,
            n_rows,
            n_dense_cols,
            int(C.stride(0)),
            c_ptr,
            value_type,
            order,
        )

        size_out = ctypes.c_size_t()
        _hip_check_result(
            hipsparse.hipsparseSpMM_bufferSize(
                handle,
                op_enum,
                op_enum,
                alpha,
                spmat,
                matb,
                beta,
                matc,
                value_type,
                alg,
                size_out,
            ),
            "hipsparseSpMM_bufferSize",
        )
        buffer_size = int(size_out.value)
        if buffer_size > 0:
            workspace = _hip_check_result(hip.hipMalloc(buffer_size), "hipMalloc")
            workspace_allocated = True
        else:
            workspace = 0
        _hip_check_result(
            hipsparse.hipsparseSpMM_preprocess(
                handle,
                op_enum,
                op_enum,
                alpha,
                spmat,
                matb,
                beta,
                matc,
                value_type,
                alg,
                workspace,
            ),
            "hipsparseSpMM_preprocess",
        )
        return {
            "backend": "hipsparse",
            "buffer_size": buffer_size,
            "format": "coo",
            "handle": handle,
            "spmat": spmat,
            "matb": matb,
            "matc": matc,
            "workspace": workspace,
            "workspace_allocated": workspace_allocated,
            "op_enum": op_enum,
            "alpha": alpha,
            "beta": beta,
            "value_type": value_type,
            "alg": alg,
            "C": C,
            "empty": False,
        }
    finally:
        if handle is None and matc is not None:
            try:
                _hip_check_result(
                    hipsparse.hipsparseDestroyDnMat(matc), "hipsparseDestroyDnMat(C)"
                )
            except Exception:
                pass
        if handle is None and matb is not None:
            try:
                _hip_check_result(
                    hipsparse.hipsparseDestroyDnMat(matb), "hipsparseDestroyDnMat(B)"
                )
            except Exception:
                pass
        if handle is None and spmat is not None:
            try:
                _hip_check_result(
                    hipsparse.hipsparseDestroySpMat(spmat), "hipsparseDestroySpMat"
                )
            except Exception:
                pass
        if handle is None and workspace_allocated:
            try:
                _hip_check_result(hip.hipFree(workspace), "hipFree")
            except Exception:
                pass


def _run_spmm_coo_ref_hipsparse_prepared(state):
    if state.get("empty"):
        return state["C"]
    _hip_check_result(
        hipsparse.hipsparseSpMM(
            state["handle"],
            state["op_enum"],
            state["op_enum"],
            state["alpha"],
            state["spmat"],
            state["matb"],
            state["beta"],
            state["matc"],
            state["value_type"],
            state["alg"],
            state["workspace"],
        ),
        "hipsparseSpMM",
    )
    return state["C"]


def _destroy_spmm_coo_ref_hipsparse_prepared(state):
    matc = state.get("matc")
    matb = state.get("matb")
    spmat = state.get("spmat")
    workspace_allocated = bool(state.get("workspace_allocated"))
    workspace = state.get("workspace", 0)
    handle = state.get("handle")
    if matc is not None:
        try:
            _hip_check_result(
                hipsparse.hipsparseDestroyDnMat(matc), "hipsparseDestroyDnMat(C)"
            )
        except Exception:
            pass
    if matb is not None:
        try:
            _hip_check_result(
                hipsparse.hipsparseDestroyDnMat(matb), "hipsparseDestroyDnMat(B)"
            )
        except Exception:
            pass
    if spmat is not None:
        try:
            _hip_check_result(
                hipsparse.hipsparseDestroySpMat(spmat), "hipsparseDestroySpMat"
            )
        except Exception:
            pass
    if workspace_allocated:
        try:
            _hip_check_result(hip.hipFree(workspace), "hipFree")
        except Exception:
            pass
    if handle is not None:
        try:
            _hip_check_result(hipsparse.hipsparseDestroy(handle), "hipsparseDestroy")
        except Exception:
            pass


def _spmm_coo_ref_hipsparse(
    data,
    row,
    col,
    B,
    shape,
    out=None,
    return_metadata=False,
):
    state = _prepare_spmm_coo_ref_hipsparse(data, row, col, B, shape, out=out)
    try:
        C = _run_spmm_coo_ref_hipsparse_prepared(state)
        metadata = {
            "backend": "hipsparse",
            "buffer_size": int(state.get("buffer_size", 0)),
            "format": "coo",
        }
        if return_metadata:
            return C, metadata
        return C
    finally:
        _destroy_spmm_coo_ref_hipsparse_prepared(state)


def _benchmark_spmm_coo_sparse_ref(data, row, col, B, shape, warmup, iters):
    backend, reason = _spmm_coo_sparse_ref_backend(data.dtype, row.dtype)
    result = {
        "backend": backend,
        "values": None,
        "ms": None,
        "reason": reason,
    }
    if backend is None:
        return result
    if backend == "hipsparse":
        values, ms = _benchmark_prepared_cuda_op(
            lambda: _prepare_spmm_coo_ref_hipsparse(data, row, col, B, shape),
            _run_spmm_coo_ref_hipsparse_prepared,
            _destroy_spmm_coo_ref_hipsparse_prepared,
            warmup=warmup,
            iters=iters,
        )
        result["values"] = values
        result["ms"] = ms
        result["reason"] = None
        return result

    data_cp = _cupy_from_torch(data)
    row_cp = _cupy_from_torch(row.to(torch.int64))
    col_cp = _cupy_from_torch(col.to(torch.int64))
    B_cp = _cupy_from_torch(B)
    A_coo = cpx_sparse.coo_matrix((data_cp, (row_cp, col_cp)), shape=shape)
    # Native cuSPARSE COO SpMM (cusparseSpMM + cusparseCreateCoo), reached through
    # cupyx.cusparse.spmm, which accepts a coo_matrix directly.  Timing ``A_coo @ B``
    # instead measured cupy's *CSR* kernel, because cupyx.scipy.sparse._base.__mul__ is
    # ``self.tocsr().__mul__(other)`` and coo_matrix does not override it -- so a COO
    # operator was being compared against cuSPARSE's CSR path.  Measured on this box,
    # cuSPARSE's COO SpMM is 0.72-0.96x the time of its CSR SpMM, i.e. the CSR stand-in
    # was the *more forgiving* baseline, not a harsher one.
    # sum_duplicates() (canonical form) and asfortranarray() are format conversions and
    # stay outside the timed window, matching how every other baseline here is measured.
    A_coo.sum_duplicates()
    B_f = cp.asfortranarray(B_cp)
    values_cp, ms = _benchmark_cuda_op(
        lambda: _cupy_cusparse.spmm(A_coo, B_f),
        warmup=warmup,
        iters=iters,
    )
    result["values"] = _torch_from_cupy(values_cp)
    result["ms"] = ms
    result["reason"] = None
    return result


def _seg_starts_from_sorted_rows(row_i32, nnz, device):
    if nnz == 0:
        return None
    diff = row_i32[1:] != row_i32[:-1]
    breaks = torch.nonzero(diff, as_tuple=False).flatten().to(torch.int32) + 1
    return torch.cat(
        [
            torch.zeros(1, dtype=torch.int32, device=device),
            breaks,
            torch.tensor([nnz], dtype=torch.int32, device=device),
        ]
    )


@dataclass(frozen=True)
class SpmmCooAlgorithm:
    """Registered COO SpMM route for the route-based run API."""

    name: str
    display_name: str
    supported_ops: tuple
    supported_dtypes: tuple
    run: object


class SpmmCooAlgorithmUnavailable(RuntimeError):
    """Raised when a registered COO SpMM algorithm is unavailable."""


class PreparedCooSpmmRoute:
    """Matrix-level COO SpMM route preparation shared by registered algorithms."""

    __slots__ = (
        "data",
        "row",
        "col",
        "shape",
        "n_rows",
        "n_cols",
        "seg_starts",
        "row_lengths",
        "n_segs",
        "nnz",
        "max_row_nnz",
        "avg_nnz_per_row",
        "output_dtype",
        "compute_dtype",
        "op",
        "alg",
        "gather_ptr",
        "full_row_ptr",
        "ascend_runner",
        "ascend_fp64_plan",
        "ascend_rows_cache",
    )

    def __init__(
        self,
        data,
        row,
        col,
        shape,
        seg_starts,
        row_lengths,
        output_dtype,
        compute_dtype,
        op,
        alg,
    ):
        self.data = data
        self.row = row
        self.col = col
        self.shape = (int(shape[0]), int(shape[1]))
        self.n_rows = int(shape[0])
        self.n_cols = int(shape[1])
        self.seg_starts = seg_starts
        self.row_lengths = row_lengths
        self.n_segs = int(row_lengths.numel())
        self.nnz = int(data.numel())
        self.max_row_nnz = int(row_lengths.max().item()) if row_lengths.numel() else 0
        self.avg_nnz_per_row = float(self.nnz) / float(max(1, self.n_rows))
        self.output_dtype = output_dtype
        self.compute_dtype = compute_dtype
        self.op = str(op)
        self.alg = str(alg)
        self.gather_ptr = None
        self.full_row_ptr = None
        self.ascend_runner = None
        self.ascend_fp64_plan = (
            _prepare_ascend_fp64_spmm(data, row, col, self.shape)
            if _is_ascend_runtime() else None
        )
        self.ascend_rows_cache = None
        if _is_ascend_runtime() and self.output_dtype in (
            torch.float32, torch.float16, torch.bfloat16, torch.complex64,
        ):
            from . import _ascend_spmm_rows

            self.ascend_rows_cache = _ascend_spmm_rows.prepared_topology_cache()
            _ascend_spmm_rows.coo_topology(
                row, col, self.n_rows, sorted_rows=True, cache=self.ascend_rows_cache,
            )
        if _is_iluvatar_runtime() and self.alg in ("auto", "coo_rowrun"):
            # The BI-V rowrun route writes every output row, including empty ones,
            # so its prepared calls can allocate C without a separate zero fill.
            boundaries = torch.arange(self.n_rows + 1, device=row.device, dtype=row.dtype)
            self.full_row_ptr = torch.searchsorted(row, boundaries).to(torch.int32)
        if ((_backend_name() == "cuda" and self.output_dtype == torch.complex64)
                or (_is_mthreads_runtime() and self.output_dtype == torch.float16)):
            if _is_mthreads_runtime():
                boundaries = torch.arange(self.n_rows + 1, device=row.device, dtype=row.dtype)
                self.gather_ptr = torch.searchsorted(row, boundaries).to(row.dtype)
            else:
                counts = torch.bincount(row.long(), minlength=self.n_rows)
                self.gather_ptr = torch.cat((counts.new_zeros(1), counts.cumsum(0))).to(row.dtype)


@triton.jit
def _spmm_coo_rowrun_real_kernel(
    data_ptr,
    row_ptr,
    col_ptr,
    b_ptr,
    c_ptr,
    seg_starts_ptr,
    alpha,
    beta,
    n_segs,
    n_dense_cols,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_N: tl.constexpr,
    BLOCK_NNZ: tl.constexpr,
    ACC_DTYPE: tl.constexpr,
    SEG_IS_ROW: tl.constexpr,
    HAS_BETA: tl.constexpr,
):
    """C[row] = alpha * sum(A[row] * B) + beta * C[row], one program per segment.

    ``alpha``/``beta``/``HAS_BETA`` exist so the C API can express cuSPARSE's
    SpMM in one launch; this module's own callers pass 1 and 0, for which the
    generated code is what it always was.

    ``SEG_IS_ROW`` says what a segment IS.  False (this module's callers) means
    the run-compressed form: ``seg_starts`` holds one entry per RUN of equal row
    ids, so the row is read from the COO itself and rows with no nonzeros get no
    program at all -- fine when C was zeroed first, which is what the Python path
    does.  True means ``seg_starts`` is a full row-offsets array of length
    n_rows + 1, so segment index IS the row id and an empty row still runs, which
    is what makes ``beta * C`` reach every row without a second pass.  Reading
    the row from the COO would be wrong there: an empty row has start == end and
    would pick up the NEXT row's id.
    """
    seg = tl.program_id(0)
    pid_n = tl.program_id(1)
    if seg >= n_segs:
        return

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < n_dense_cols
    start = tl.load(seg_starts_ptr + seg)
    end = tl.load(seg_starts_ptr + seg + 1)
    row_nnz = end - start
    if SEG_IS_ROW:
        row_id = seg
    else:
        row_id = tl.load(row_ptr + start)
    acc = tl.zeros([BLOCK_N], dtype=ACC_DTYPE)

    for chunk_start in tl.range(0, row_nnz, BLOCK_NNZ):
        for kk in tl.static_range(0, BLOCK_NNZ):
            idx = start + chunk_start + kk
            valid = idx < end
            a_val = tl.load(data_ptr + idx, mask=valid, other=0.0)
            a_col = tl.load(col_ptr + idx, mask=valid, other=0)
            b_vals = tl.load(
                b_ptr + a_col * stride_bk + offs_n * stride_bn,
                mask=mask_n & valid,
                other=0.0,
            )
            acc = acc + a_val.to(ACC_DTYPE) * b_vals.to(ACC_DTYPE)

    c_ptrs = c_ptr + row_id * stride_cm + offs_n * stride_cn
    out = alpha * acc
    if HAS_BETA:
        out = out + beta * tl.load(c_ptrs, mask=mask_n, other=0.0).to(ACC_DTYPE)
    tl.store(c_ptrs, out, mask=mask_n)


@triton.jit
def _spmm_coo_rowrun_real_vec_kernel(
    data_ptr,
    row_ptr,
    col_ptr,
    b_ptr,
    c_ptr,
    seg_starts_ptr,
    alpha,
    beta,
    n_segs,
    n_dense_cols,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_N: tl.constexpr,
    BLOCK_NNZ: tl.constexpr,
    ACC_DTYPE: tl.constexpr,
    SEG_IS_ROW: tl.constexpr,
    HAS_BETA: tl.constexpr,
):
    """ROCm COO row-run kernel with vectorized NNZ x dense-column loads."""
    seg = tl.program_id(0)
    pid_n = tl.program_id(1)
    if seg >= n_segs:
        return
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < n_dense_cols
    start = tl.load(seg_starts_ptr + seg)
    end = tl.load(seg_starts_ptr + seg + 1)
    if SEG_IS_ROW:
        row_id = seg
    else:
        row_id = tl.load(row_ptr + start)
    acc = tl.zeros((BLOCK_N,), dtype=ACC_DTYPE)
    for chunk_start in tl.range(0, end - start, BLOCK_NNZ):
        kk = tl.arange(0, BLOCK_NNZ)
        idx = start + chunk_start + kk
        valid_k = idx < end
        a_vals = tl.load(data_ptr + idx, mask=valid_k, other=0.0).to(ACC_DTYPE)
        a_cols = tl.load(col_ptr + idx, mask=valid_k, other=0)
        b_vals = tl.load(
            b_ptr + a_cols[:, None] * stride_bk + offs_n[None, :] * stride_bn,
            mask=valid_k[:, None] & mask_n[None, :],
            other=0.0,
        ).to(ACC_DTYPE)
        acc += tl.sum(a_vals[:, None] * b_vals, axis=0)
    c_ptrs = c_ptr + row_id * stride_cm + offs_n * stride_cn
    out = alpha * acc
    if HAS_BETA:
        out += beta * tl.load(c_ptrs, mask=mask_n, other=0.0).to(ACC_DTYPE)
    tl.store(c_ptrs, out, mask=mask_n)


@triton.jit
def _spmm_coo_rowrun_real_vec_rows2_kernel(
    data_ptr,
    row_ptr,
    col_ptr,
    b_ptr,
    c_ptr,
    seg_starts_ptr,
    alpha,
    beta,
    n_segs,
    n_dense_cols,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_N: tl.constexpr,
    BLOCK_NNZ: tl.constexpr,
    ACC_DTYPE: tl.constexpr,
    SEG_IS_ROW: tl.constexpr,
    HAS_BETA: tl.constexpr,
):
    """ROCm row-run kernel which amortizes dispatch over two adjacent rows."""
    seg_base = tl.program_id(0) * 2
    pid_n = tl.program_id(1)
    segs = seg_base + tl.arange(0, 2)
    valid_row = segs < n_segs
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < n_dense_cols
    start = tl.load(seg_starts_ptr + segs, mask=valid_row, other=0)
    end = tl.load(seg_starts_ptr + segs + 1, mask=valid_row, other=0)
    if SEG_IS_ROW:
        row_ids = segs
    else:
        row_ids = tl.load(row_ptr + start, mask=valid_row, other=0)
    acc = tl.zeros((2, BLOCK_N), dtype=ACC_DTYPE)
    max_row_nnz = tl.max(end - start, axis=0)
    for chunk_start in tl.range(0, max_row_nnz, BLOCK_NNZ):
        kk = tl.arange(0, BLOCK_NNZ)
        idx = start[:, None] + chunk_start + kk[None, :]
        valid_k = valid_row[:, None] & (idx < end[:, None])
        a_vals = tl.load(data_ptr + idx, mask=valid_k, other=0.0).to(ACC_DTYPE)
        a_cols = tl.load(col_ptr + idx, mask=valid_k, other=0)
        b_vals = tl.load(
            b_ptr + a_cols[:, :, None] * stride_bk + offs_n[None, None, :] * stride_bn,
            mask=valid_k[:, :, None] & mask_n[None, None, :],
            other=0.0,
        ).to(ACC_DTYPE)
        acc += tl.sum(a_vals[:, :, None] * b_vals, axis=1)
    c_ptrs = c_ptr + row_ids[:, None] * stride_cm + offs_n[None, :] * stride_cn
    out = alpha * acc
    if HAS_BETA:
        out += beta * tl.load(
            c_ptrs,
            mask=valid_row[:, None] & mask_n[None, :],
            other=0.0,
        ).to(ACC_DTYPE)
    tl.store(c_ptrs, out, mask=valid_row[:, None] & mask_n[None, :])


@triton.jit
def _spmm_coo_rowrun_complex_kernel(
    data_ri_ptr,
    row_ptr,
    col_ptr,
    b_ri_ptr,
    c_ri_ptr,
    seg_starts_ptr,
    alpha_re,
    alpha_im,
    beta_re,
    beta_im,
    n_segs,
    n_dense_cols,
    stride_bk,
    stride_bn,
    stride_br,
    stride_cm,
    stride_cn,
    stride_cr,
    BLOCK_N: tl.constexpr,
    BLOCK_NNZ: tl.constexpr,
    ACC_DTYPE: tl.constexpr,
    SEG_IS_ROW: tl.constexpr,
    HAS_BETA: tl.constexpr,
):
    """Complex counterpart; see the real kernel for SEG_IS_ROW and HAS_BETA."""
    seg = tl.program_id(0)
    pid_n = tl.program_id(1)
    if seg >= n_segs:
        return

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < n_dense_cols
    start = tl.load(seg_starts_ptr + seg)
    end = tl.load(seg_starts_ptr + seg + 1)
    row_nnz = end - start
    if SEG_IS_ROW:
        row_id = seg
    else:
        row_id = tl.load(row_ptr + start)
    acc_re = tl.zeros([BLOCK_N], dtype=ACC_DTYPE)
    acc_im = tl.zeros([BLOCK_N], dtype=ACC_DTYPE)

    for chunk_start in tl.range(0, row_nnz, BLOCK_NNZ):
        for kk in tl.static_range(0, BLOCK_NNZ):
            idx = start + chunk_start + kk
            valid = idx < end
            a_re = tl.load(data_ri_ptr + idx * 2, mask=valid, other=0.0)
            a_im = tl.load(data_ri_ptr + idx * 2 + 1, mask=valid, other=0.0)
            a_col = tl.load(col_ptr + idx, mask=valid, other=0)
            b_re = tl.load(
                b_ri_ptr + a_col * stride_bk + offs_n * stride_bn,
                mask=mask_n & valid,
                other=0.0,
            )
            b_im = tl.load(
                b_ri_ptr + a_col * stride_bk + offs_n * stride_bn + stride_br,
                mask=mask_n & valid,
                other=0.0,
            )
            acc_re = (
                acc_re
                + a_re.to(ACC_DTYPE) * b_re.to(ACC_DTYPE)
                - a_im.to(ACC_DTYPE) * b_im.to(ACC_DTYPE)
            )
            acc_im = (
                acc_im
                + a_re.to(ACC_DTYPE) * b_im.to(ACC_DTYPE)
                + a_im.to(ACC_DTYPE) * b_re.to(ACC_DTYPE)
            )

    c_re_ptrs = c_ri_ptr + row_id * stride_cm + offs_n * stride_cn
    c_im_ptrs = c_re_ptrs + stride_cr
    out_re = alpha_re * acc_re - alpha_im * acc_im
    out_im = alpha_re * acc_im + alpha_im * acc_re
    if HAS_BETA:
        prev_re = tl.load(c_re_ptrs, mask=mask_n, other=0.0).to(ACC_DTYPE)
        prev_im = tl.load(c_im_ptrs, mask=mask_n, other=0.0).to(ACC_DTYPE)
        out_re = out_re + beta_re * prev_re - beta_im * prev_im
        out_im = out_im + beta_re * prev_im + beta_im * prev_re
    tl.store(c_re_ptrs, out_re, mask=mask_n)
    tl.store(c_im_ptrs, out_im, mask=mask_n)


@triton.jit
def _spmm_coo_biv_complex_rows_kernel(
    values, columns, pointers, dense, output, n_rows, n_cols,
    STRIDE_BK: tl.constexpr, STRIDE_BN: tl.constexpr,
    STRIDE_CM: tl.constexpr, STRIDE_CN: tl.constexpr,
    ROWS: tl.constexpr, LANES: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    dense_cols = tl.arange(0, 32)
    lanes = tl.arange(0, LANES)
    start = tl.load(pointers + rows, rows < n_rows, 0)
    end = tl.load(pointers + rows + 1, rows < n_rows, 0)
    real = tl.zeros((ROWS, LANES, 32), tl.float32)
    imag = tl.zeros((ROWS, LANES, 32), tl.float32)
    for step in range(0, tl.max(end - start, 0), LANES):
        position = start[:, None] + step + lanes[None, :]
        valid = (rows[:, None] < n_rows) & (position < end[:, None])
        column = tl.load(columns + position, valid, 0)
        matrix_real = tl.load(values + position * 2, valid, 0)
        matrix_imag = tl.load(values + position * 2 + 1, valid, 0)
        address = (column[:, :, None] * STRIDE_BK
                   + dense_cols[None, None, :] * STRIDE_BN) * 2
        active = valid[:, :, None] & (dense_cols[None, None, :] < n_cols)
        dense_real = tl.load(dense + address, active, 0)
        dense_imag = tl.load(dense + address + 1, active, 0)
        real += matrix_real[:, :, None] * dense_real - matrix_imag[:, :, None] * dense_imag
        imag += matrix_real[:, :, None] * dense_imag + matrix_imag[:, :, None] * dense_real
    address = (rows[:, None] * STRIDE_CM + dense_cols[None, :] * STRIDE_CN) * 2
    active = (rows[:, None] < n_rows) & (dense_cols[None, :] < n_cols)
    tl.store(output + address, tl.sum(real, 1), active)
    tl.store(output + address + 1, tl.sum(imag, 1), active)


@triton.jit
def _spmm_coo_alg1_process_count_kernel(
    row_lengths_ptr, counts_ptr, n_segs, BLOCK_M: tl.constexpr
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = offs < n_segs
    lengths = tl.load(row_lengths_ptr + offs, mask=mask, other=0)
    b0 = mask & (lengths <= 32)
    b1 = mask & (lengths > 32) & (lengths <= 128)
    b2 = mask & (lengths > 128) & (lengths <= 512)
    b3 = mask & (lengths > 512) & (lengths <= 2048)
    b4 = mask & (lengths > 2048)
    tl.atomic_add(counts_ptr + 0, tl.sum(tl.where(b0, 1, 0)), sem="relaxed")
    tl.atomic_add(counts_ptr + 1, tl.sum(tl.where(b1, 1, 0)), sem="relaxed")
    tl.atomic_add(counts_ptr + 2, tl.sum(tl.where(b2, 1, 0)), sem="relaxed")
    tl.atomic_add(counts_ptr + 3, tl.sum(tl.where(b3, 1, 0)), sem="relaxed")
    tl.atomic_add(counts_ptr + 4, tl.sum(tl.where(b4, 1, 0)), sem="relaxed")


@triton.jit
def _spmm_coo_alg1_process_compact_kernel(
    row_lengths_ptr,
    offsets_ptr,
    write_counts_ptr,
    segs_flat_ptr,
    n_segs,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = offs < n_segs
    lengths = tl.load(row_lengths_ptr + offs, mask=mask, other=0)
    bucket = tl.full([BLOCK_M], 4, tl.int32)
    bucket = tl.where(lengths <= 2048, 3, bucket)
    bucket = tl.where(lengths <= 512, 2, bucket)
    bucket = tl.where(lengths <= 128, 1, bucket)
    bucket = tl.where(lengths <= 32, 0, bucket)
    for b in tl.static_range(0, 5):
        in_bucket = mask & (bucket == b)
        local = tl.cumsum(tl.where(in_bucket, 1, 0), 0) - 1
        n_bucket = tl.sum(tl.where(in_bucket, 1, 0))
        base = tl.load(offsets_ptr + b) + tl.atomic_add(
            write_counts_ptr + b, n_bucket, sem="relaxed"
        )
        tl.store(segs_flat_ptr + base + local, offs, mask=in_bucket)


@triton.jit
def _spmm_coo_alg1_bucket_real_kernel(
    data_ptr,
    row_ptr,
    col_ptr,
    b_ptr,
    c_ptr,
    seg_starts_ptr,
    bucket_segs_ptr,
    n_bucket_segs,
    n_dense_cols,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_N: tl.constexpr,
    BLOCK_NNZ: tl.constexpr,
    ACC_DTYPE: tl.constexpr,
):
    bucket_pos = tl.program_id(0)
    pid_n = tl.program_id(1)
    if bucket_pos >= n_bucket_segs:
        return

    seg = tl.load(bucket_segs_ptr + bucket_pos)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < n_dense_cols
    start = tl.load(seg_starts_ptr + seg)
    end = tl.load(seg_starts_ptr + seg + 1)
    row_nnz = end - start
    row_id = tl.load(row_ptr + start)
    acc = tl.zeros([BLOCK_N], dtype=ACC_DTYPE)

    for chunk_start in tl.range(0, row_nnz, BLOCK_NNZ):
        for kk in tl.static_range(0, BLOCK_NNZ):
            idx = start + chunk_start + kk
            valid = idx < end
            a_val = tl.load(data_ptr + idx, mask=valid, other=0.0)
            a_col = tl.load(col_ptr + idx, mask=valid, other=0)
            b_vals = tl.load(
                b_ptr + a_col * stride_bk + offs_n * stride_bn,
                mask=mask_n & valid,
                other=0.0,
            )
            acc = acc + a_val.to(ACC_DTYPE) * b_vals.to(ACC_DTYPE)

    tl.store(c_ptr + row_id * stride_cm + offs_n * stride_cn, acc, mask=mask_n)


@triton.jit
def _spmm_coo_atomic_real_kernel(
    data_ptr,
    row_ptr,
    col_ptr,
    b_ptr,
    c_ptr,
    nnz,
    n_dense_cols,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    ACC_DTYPE: tl.constexpr,
):
    idx = tl.program_id(0)
    dense_col = tl.program_id(1)
    if idx >= nnz or dense_col >= n_dense_cols:
        return

    row_k = tl.load(row_ptr + idx)
    col_k = tl.load(col_ptr + idx)
    val_k = tl.load(data_ptr + idx)
    b_val = tl.load(b_ptr + col_k * stride_bk + dense_col * stride_bn)
    tl.atomic_add(
        c_ptr + row_k * stride_cm + dense_col * stride_cn,
        val_k.to(ACC_DTYPE) * b_val.to(ACC_DTYPE),
        sem="relaxed",
    )


@triton.jit
def _spmm_coo_atomic_complex_kernel(
    data_ri_ptr,
    row_ptr,
    col_ptr,
    b_ri_ptr,
    c_ri_ptr,
    nnz,
    n_dense_cols,
    stride_bk,
    stride_bn,
    stride_br,
    stride_cm,
    stride_cn,
    stride_cr,
    ACC_DTYPE: tl.constexpr,
):
    idx = tl.program_id(0)
    dense_col = tl.program_id(1)
    if idx >= nnz or dense_col >= n_dense_cols:
        return

    row_k = tl.load(row_ptr + idx)
    col_k = tl.load(col_ptr + idx)
    a_re = tl.load(data_ri_ptr + idx * 2)
    a_im = tl.load(data_ri_ptr + idx * 2 + 1)
    b_re = tl.load(b_ri_ptr + col_k * stride_bk + dense_col * stride_bn)
    b_im = tl.load(b_ri_ptr + col_k * stride_bk + dense_col * stride_bn + stride_br)
    contrib_re = a_re.to(ACC_DTYPE) * b_re.to(ACC_DTYPE) - a_im.to(ACC_DTYPE) * b_im.to(
        ACC_DTYPE
    )
    contrib_im = a_re.to(ACC_DTYPE) * b_im.to(ACC_DTYPE) + a_im.to(ACC_DTYPE) * b_re.to(
        ACC_DTYPE
    )
    tl.atomic_add(
        c_ri_ptr + row_k * stride_cm + dense_col * stride_cn,
        contrib_re,
        sem="relaxed",
    )
    tl.atomic_add(
        c_ri_ptr + row_k * stride_cm + dense_col * stride_cn + stride_cr,
        contrib_im,
        sem="relaxed",
    )


def _prepare_spmm_coo_inputs(data, row, col, B, shape, dense_layout="row"):
    dense_layout = _normalize_dense_layout(dense_layout)
    if len(shape) != 2:
        raise ValueError("shape must be a 2-tuple: (n_rows, n_cols)")
    if data.ndim != 1 or row.ndim != 1 or col.ndim != 1:
        raise ValueError("data, row, and col must be 1D tensors")
    if B.ndim != 2:
        raise ValueError("B must be a 2D dense tensor")

    n_rows, n_cols = int(shape[0]), int(shape[1])
    if n_rows < 0 or n_cols < 0:
        raise ValueError("shape dimensions must be non-negative")
    if data.numel() != row.numel() or data.numel() != col.numel():
        raise ValueError("data, row, and col must have the same length (nnz)")
    if B.shape[0] != n_cols:
        raise ValueError(f"B.shape[0] must be n_cols={n_cols}, got {B.shape[0]}")

    if not all(_is_accel_tensor(t) for t in (data, row, col, B)):
        raise ValueError("data, row, col, and B must be CUDA tensors")
    if not all(t.device == data.device for t in (row, col, B)):
        raise ValueError("data, row, col, and B must be on the same CUDA device")
    if data.dtype not in SUPPORTED_SPMM_VALUE_DTYPES:
        raise TypeError(
            "data dtype must be one of: float16, bfloat16, float32, float64, complex64, complex128"
        )
    if B.dtype != data.dtype:
        raise TypeError("B dtype must match data dtype")
    if row.dtype not in SUPPORTED_INDEX_DTYPES:
        raise TypeError("row dtype must be torch.int32 or torch.int64")
    if col.dtype not in SUPPORTED_INDEX_DTYPES:
        raise TypeError("col dtype must be torch.int32 or torch.int64")

    nnz = data.numel()
    if nnz > _INDEX_LIMIT_INT32:
        raise ValueError(
            "nnz exceeds the int32 range supported by the Triton COO kernel"
        )
    if nnz > 0:
        min_row = int(row.min().item())
        max_row = int(row.max().item())
        min_col = int(col.min().item())
        max_col = int(col.max().item())
        if min_row < 0 or max_row >= n_rows:
            raise IndexError("row indices out of range for n_rows")
        if min_col < 0 or max_col >= n_cols:
            raise IndexError("col indices out of range for n_cols")
        if max_row > _INDEX_LIMIT_INT32:
            raise ValueError(
                "row indices exceed the int32 range supported by the Triton kernel"
            )
        if max_col > _INDEX_LIMIT_INT32:
            raise ValueError(
                "column indices exceed the int32 range supported by the Triton kernel"
            )

    data = data.contiguous()
    row = row.contiguous()
    col = col.contiguous()
    if _is_ascend_runtime() and data.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.complex64):
        from . import _ascend_spmx

        if _ascend_spmx.fits_narrow(data, B, n_rows, row, col) and not B.is_neg():
            B = _materialize_dense_layout(B, dense_layout)
        return data, row, col, B, n_rows, n_cols, int(B.shape[1])
    B = _materialize_dense_layout(B, dense_layout)

    kernel_row = row.to(torch.int32) if row.dtype == torch.int64 else row
    kernel_col = col.to(torch.int32) if col.dtype == torch.int64 else col
    return data, kernel_row, kernel_col, B, n_rows, n_cols, int(B.shape[1])


# Largest BLOCK_NNZ a complex COO SpMM kernel can launch with on MetaX/MACA before
# it exceeds the driver's 4 KB/thread private-memory cap.  See the clamp below.
_MACA_SPMM_COO_COMPLEX_BLOCK_NNZ = 4


def _resolve_spmm_coo_launch_config(
    n_dense_cols, nnz, block_n=None, block_nnz=None, device=None, value_dtype=None
):
    warp_size, factor = _select_spmm_alg1_warp_and_factor(n_dense_cols)
    rocm_launch = _spmm_rocm_launch_overrides(
        n_dense_cols=n_dense_cols,
        nnz=nnz,
        fmt="coo",
        device=device,
    )

    if block_n is None:
        block_n = (
            int(rocm_launch["block_n"])
            if rocm_launch is not None and rocm_launch.get("block_n") is not None
            else warp_size * factor
        )
    if block_nnz is None:
        # The default used to be 256 and it dominated COO SpMM's whole cost.
        # ``_spmm_coo_rowrun_*_kernel`` iterates a row with
        # ``for kk in tl.static_range(0, BLOCK_NNZ)``, and BLOCK_NNZ is a constexpr, so
        # the body is unrolled BLOCK_NNZ times *whatever the row length is* and the
        # surplus iterations are masked off.  At 256 a roadNet-TX row (2.8 nonzeros)
        # ran ~253 dead loads per useful one.
        #
        # Swept 4/8/16/32/64/128/256 over the 30-matrix corpus (fp32, 32 dense cols):
        # 256 lands 6.96x off the per-matrix optimum on average and 24.2x off on
        # roadNet-TX, while a flat 4 lands 1.02x off with a 1.24x worst case
        # (TSOPF_FS_b300_c1).  A flat 4 also beat every skew- or mean-conditioned rule
        # tried (best of those was 1.047x), so the constant is deliberate -- long rows
        # simply take more trips round the outer ``tl.range`` loop, which is cheap.
        # Measured effect on the operator: 0.052 -> 0.364 of native cuSPARSE COO SpMM.
        #
        # The ROCm override is deliberately NOT consulted for BLOCK_NNZ. It comes
        # from a table shared with CSR (_backend_launch_overrides: 128 for a
        # non-CSR format, 256 once max_row_nnz >= 512 or nnz >= 1e6), and those
        # values are sized for CSR's dynamically-tiled rows. Feeding them to a
        # kernel that unrolls ``tl.static_range(0, BLOCK_NNZ)`` reproduces on DCU
        # exactly the cost the sweep above measured away. The sweep constant holds
        # for gfx936 too; an explicit ``block_nnz=`` argument still overrides it,
        # since this whole branch only runs when the caller passed none.
        #
        # The constant is flat across backends, NOT ROCm-only: the sweep above ran on
        # CUDA against cuSPARSE, so 256 is the value it measured away, not a CUDA
        # baseline to preserve.  Narrowing this to ``4 if _is_rocm_runtime() else 256``
        # (441edce) restored the 6.96x average cost on CUDA while leaving all of the
        # reasoning above it in place, and turned tests/ci/test_spmm_coo_block_nnz.py red.
        block_nnz = 4

    # MetaX/MACA: the rowrun kernels unroll ``tl.static_range(0, BLOCK_NNZ)``, so
    # BLOCK_NNZ multiplies the kernel's per-thread private memory.  C550's driver caps
    # that at 4 KB/thread (tunable only host-side via ``insmod metax.ko pri_mem_sz=``),
    # and the complex kernels carry real+imag, i.e. twice the real footprint.  At the
    # public default of 256 they ask for 8 KB and the launch is rejected outright with
    # "memory size or pointer value too large to fit in 32 bit" -- every complex
    # SpMM COO case fails, while real dtypes still fit.  Measured on C550: BLOCK_NNZ
    # 256 fails, 4 launches and matches the dense reference.  4 is also what the
    # 30-matrix sweep picked as the optimum, so the cap costs nothing here.
    if (
        _is_maca_runtime()
        and value_dtype is not None
        and _is_complex_dtype(value_dtype)
        and block_nnz > _MACA_SPMM_COO_COMPLEX_BLOCK_NNZ
    ):
        block_nnz = _MACA_SPMM_COO_COMPLEX_BLOCK_NNZ

    if block_n <= 0 or block_nnz <= 0:
        raise ValueError("block_n and block_nnz must be positive when provided")

    backend_info = _get_device_backend_info(device)
    # The rowrun kernels vectorise over BLOCK_N dense columns and nothing else, so the
    # program only needs BLOCK_N lanes.  No num_warps was being passed, leaving Triton's
    # default of 4 warps (128 threads on a 32-wide warp) to work a 32-element vector --
    # three quarters of the threads idle.  Deriving it from the device's own warp size
    # keeps this right on the 64-wide backends (gfx936, MetaX C550) too.
    #
    # Measured over the 30-matrix corpus (fp32, 32 dense cols, BLOCK_N=32 -> 1 warp):
    # 0.355 -> 1.100 of native cuSPARSE COO SpMM, a 1.22-4.33x per-matrix speedup.
    # This is a launch-parameter change only: max relative error against an fp64
    # reference is bit-for-bit unchanged between num_warps 4 and 1 on every matrix.
    warp_size = max(1, int(backend_info.get("device_warp_size") or 32))
    num_warps = max(1, int(block_n) // warp_size)
    return {
        "num_warps": int(num_warps),
        "block_n": int(block_n),
        "block_nnz": int(block_nnz),
        "required_nnz_tiles": int(triton.cdiv(nnz, block_nnz) if nnz > 0 else 0),
        "heuristic_warp_size": int(warp_size),
        "heuristic_factor": int(factor),
        "launch_backend": backend_info["backend"],
        "device_warp_size": int(backend_info["device_warp_size"]),
    }


def _triton_spmm_coo_rowrun_impl(
    data,
    row,
    col,
    B,
    n_rows,
    n_dense_cols,
    block_n,
    block_nnz,
    output_dtype,
    out=None,
    dense_layout="row",
    seg_starts=None,
    num_warps=None,
    full_rows=False,
):
    if _use_spmm_coo_ascend_dispatch():
        return _spmm_coo_ascend_scatter(
            data,
            row,
            col,
            B,
            n_rows,
            n_dense_cols,
            output_dtype=output_dtype,
            out=out,
            dense_layout=dense_layout,
        )
    # Derived by _resolve_spmm_coo_launch_config; falls back to matching BLOCK_N to
    # whole warps if a caller does not supply it.
    if num_warps is None:
        num_warps = max(1, int(block_n) // 32)
    device = data.device
    dtype = data.dtype
    dense_layout = _normalize_dense_layout(dense_layout)
    if out is not None:
        if out.shape != (int(n_rows), int(n_dense_cols)) or out.dtype != output_dtype:
            raise ValueError("out shape/dtype must match result")
        if out.device != device:
            raise ValueError("out must be on the same CUDA device as data")
    if n_rows == 0 or n_dense_cols == 0 or B.shape[0] == 0 or data.numel() == 0:
        if out is not None:
            out.zero_()
            return out
        return _zeros_dense_layout(
            (n_rows, n_dense_cols), output_dtype, device, dense_layout
        )

    if seg_starts is None:
        seg_starts = _seg_starts_from_sorted_rows(row, int(data.numel()), device)
    n_segs = int(seg_starts.numel()) - 1 if seg_starts is not None else 0
    if n_segs == 0:
        if out is not None:
            out.zero_()
            return out
        return _zeros_dense_layout(
            (n_rows, n_dense_cols), output_dtype, device, dense_layout
        )

    if (_is_iluvatar_runtime() and dtype == torch.complex64
            and output_dtype == dtype and full_rows and n_dense_cols == 32):
        C_compute = out if out is not None else _empty_dense_layout(
            (n_rows, n_dense_cols), output_dtype, device, dense_layout
        )
        batch_rows, lanes = (2, 1) if data.numel() <= 8 * n_rows else (1, 2)
        _spmm_coo_biv_complex_rows_kernel[(triton.cdiv(n_rows, batch_rows),)](
            torch.view_as_real(data), col, seg_starts,
            torch.view_as_real(B), torch.view_as_real(C_compute),
            n_rows, n_dense_cols, *B.stride(), *C_compute.stride(),
            ROWS=batch_rows, LANES=lanes, num_warps=1,
        )
        return C_compute

    all_rows_covered = full_rows or (_is_rocm_runtime() and n_segs == n_rows)
    # Low-NNZ COO matrices are dispatch-bound on gfx936. Grouping two adjacent
    # row runs keeps independent output rows while halving the grid height.
    use_rocm_rows2 = _is_rocm_runtime() and not _is_complex_dtype(dtype)
    grid = (
        triton.cdiv(n_segs, 2) if use_rocm_rows2 else n_segs,
        triton.cdiv(n_dense_cols, block_n),
    )
    if not _is_complex_dtype(dtype):
        C_compute = (
            out
            if out is not None and dtype == output_dtype
            else (
                _empty_dense_layout((n_rows, n_dense_cols), dtype, device, dense_layout)
                if all_rows_covered
                else _zeros_dense_layout(
                (n_rows, n_dense_cols), dtype, device, dense_layout
                )
            )
        )
        if C_compute is out and not all_rows_covered:
            C_compute.zero_()
        acc_dtype = tl.float64 if dtype == torch.float64 else tl.float32
        rowrun_kernel = (
            _spmm_coo_rowrun_real_vec_rows2_kernel
            if use_rocm_rows2
            else _spmm_coo_rowrun_real_kernel
        )
        rowrun_kernel[grid](
            data,
            row,
            col,
            B,
            C_compute,
            seg_starts,
            # SEG_IS_ROW switches BI-V's prepared route to full row offsets;
            # other routes keep the run-compressed segment starts.
            1,
            0,
            n_segs,
            n_dense_cols,
            B.stride(0),
            B.stride(1),
            C_compute.stride(0),
            C_compute.stride(1),
            BLOCK_N=block_n,
            BLOCK_NNZ=block_nnz,
            ACC_DTYPE=acc_dtype,
            SEG_IS_ROW=full_rows,
            HAS_BETA=False,
            num_warps=num_warps,
        )
        if dtype != output_dtype:
            C_cast = C_compute.to(output_dtype)
            if out is not None:
                out.copy_(C_cast)
                return out
            if dense_layout == "col":
                C_out = _empty_dense_layout(
                    (n_rows, n_dense_cols), output_dtype, device, dense_layout
                )
                C_out.copy_(C_cast)
                return C_out
            return C_cast
        return C_compute

    data_ri = torch.view_as_real(data).contiguous().reshape(-1)
    B_ri = torch.view_as_real(B)
    C_compute = (
        out
        if out is not None and dtype == output_dtype
        else (
            _empty_dense_layout((n_rows, n_dense_cols), dtype, device, dense_layout)
            if all_rows_covered
            else _zeros_dense_layout(
                (n_rows, n_dense_cols), dtype, device, dense_layout
            )
        )
    )
    if C_compute is out and not all_rows_covered:
        C_compute.zero_()
    C_ri = torch.view_as_real(C_compute)
    acc_dtype = tl.float64 if B_ri.dtype == torch.float64 else tl.float32
    _spmm_coo_rowrun_complex_kernel[grid](
        data_ri,
        row,
        col,
        B_ri,
        C_ri,
        seg_starts,
        # See the real kernel above: identity alpha/beta and segment mapping.
        1,
        0,
        0,
        0,
        n_segs,
        n_dense_cols,
        B_ri.stride(0),
        B_ri.stride(1),
        B_ri.stride(2),
        C_ri.stride(0),
        C_ri.stride(1),
        C_ri.stride(2),
        BLOCK_N=block_n,
        BLOCK_NNZ=block_nnz,
        ACC_DTYPE=acc_dtype,
        SEG_IS_ROW=full_rows,
        HAS_BETA=False,
        num_warps=num_warps,
    )
    if dtype != output_dtype:
        C_cast = C_compute.to(output_dtype)
        if out is not None:
            out.copy_(C_cast)
            return out
        if dense_layout == "col":
            C_out = _empty_dense_layout(
                (n_rows, n_dense_cols), output_dtype, device, dense_layout
            )
            C_out.copy_(C_cast)
            return C_out
        return C_cast
    return C_compute


def _triton_spmm_coo_atomic_impl(
    data,
    row,
    col,
    B,
    n_rows,
    n_dense_cols,
    block_n,
    block_nnz,
    output_dtype,
    out=None,
    dense_layout="row",
):
    if _use_spmm_coo_ascend_dispatch():
        return _spmm_coo_ascend_scatter(
            data,
            row,
            col,
            B,
            n_rows,
            n_dense_cols,
            output_dtype=output_dtype,
            out=out,
            dense_layout=dense_layout,
        )
    device = data.device
    dtype = data.dtype
    dense_layout = _normalize_dense_layout(dense_layout)
    if out is not None:
        if out.shape != (int(n_rows), int(n_dense_cols)) or out.dtype != output_dtype:
            raise ValueError("out shape/dtype must match result")
        if out.device != device:
            raise ValueError("out must be on the same CUDA device as data")
    if n_rows == 0 or n_dense_cols == 0 or B.shape[0] == 0 or data.numel() == 0:
        if out is not None:
            out.zero_()
            return out
        return _zeros_dense_layout(
            (n_rows, n_dense_cols), output_dtype, device, dense_layout
        )

    nnz = int(data.numel())
    if nnz == 0:
        if out is not None:
            out.zero_()
            return out
        return _zeros_dense_layout(
            (n_rows, n_dense_cols), output_dtype, device, dense_layout
        )

    if not _is_complex_dtype(dtype):
        C_compute = (
            out
            if out is not None and dtype == output_dtype
            else _zeros_dense_layout(
                (n_rows, n_dense_cols), dtype, device, dense_layout
            )
        )
        if C_compute is out:
            C_compute.zero_()
        acc_dtype = tl.float64 if dtype == torch.float64 else tl.float32
        _spmm_coo_atomic_real_kernel[(nnz, n_dense_cols)](
            data,
            row,
            col,
            B,
            C_compute,
            nnz,
            n_dense_cols,
            B.stride(0),
            B.stride(1),
            C_compute.stride(0),
            C_compute.stride(1),
            ACC_DTYPE=acc_dtype,
        )
        if dtype != output_dtype:
            C_cast = C_compute.to(output_dtype)
            if out is not None:
                out.copy_(C_cast)
                return out
            if dense_layout == "col":
                C_out = _empty_dense_layout(
                    (n_rows, n_dense_cols), output_dtype, device, dense_layout
                )
                C_out.copy_(C_cast)
                return C_out
            return C_cast
        return C_compute

    data_ri = torch.view_as_real(data).contiguous().reshape(-1)
    B_ri = torch.view_as_real(B)
    C_compute = (
        out
        if out is not None and dtype == output_dtype
        else _zeros_dense_layout(
            (n_rows, n_dense_cols),
            dtype,
            device,
            dense_layout,
        )
    )
    if C_compute is out:
        C_compute.zero_()
    C_ri = torch.view_as_real(C_compute)
    acc_dtype = tl.float64 if B_ri.dtype == torch.float64 else tl.float32
    _spmm_coo_atomic_complex_kernel[(nnz, n_dense_cols)](
        data_ri,
        row,
        col,
        B_ri,
        C_ri,
        nnz,
        n_dense_cols,
        B_ri.stride(0),
        B_ri.stride(1),
        B_ri.stride(2),
        C_ri.stride(0),
        C_ri.stride(1),
        C_ri.stride(2),
        ACC_DTYPE=acc_dtype,
    )
    if dtype != output_dtype:
        C_cast = C_compute.to(output_dtype)
        if out is not None:
            out.copy_(C_cast)
            return out
        if dense_layout == "col":
            C_out = _empty_dense_layout(
                (n_rows, n_dense_cols), output_dtype, device, dense_layout
            )
            C_out.copy_(C_cast)
            return C_out
        return C_cast
    return C_compute


def _normalize_spmm_coo_route(route):
    route = "rowrun" if route is None else str(route).lower()
    if route not in ("rowrun", "atomic"):
        raise ValueError("route must be 'rowrun' or 'atomic'")
    return route


# ---------------------------------------------------------------------------
# Ascend dispatch.
#
# Both COO routes allocate scratchpad inside the kernel -- the rowrun one unrolls
# tl.static_range(0, BLOCK_NNZ) over a shared tile, the atomic one accumulates
# through shared memory -- and CANN's Triton backend fails to compile that shape.
# On Ascend the product is built with torch ops instead.
#
# Unlike the triangular solves this has no dependency chain, so the fallback is
# ONE scatter-add rather than a loop: every nonzero contributes independently.
# That makes it a reasonable path rather than merely a correct one.
#
# SPMM_COO_ASCEND_DISPATCH is the routing table, and
# FLAGSPARSE_SPMM_COO_ASCEND_DISPATCH forces it on any backend, which is how the
# fallback is tested where no NPU is attached -- the body is pure torch.
# ---------------------------------------------------------------------------


def _spmm_coo_ascend_scatter(
    data, row, col, B, n_rows, n_dense_cols, *, output_dtype=None, out=None,
    dense_layout="row"
):
    """C = A @ B for a COO A, as a single index_add over the nonzeros."""
    dense_layout = _normalize_dense_layout(dense_layout)
    dtype = data.dtype if output_dtype is None else output_dtype
    if _is_ascend_runtime() and dtype == data.dtype:
        from . import _ascend_spmx

        if _ascend_spmx.can_run(data, B, n_rows):
            return _ascend_spmx.run(data, row, col, B, n_rows, dense_layout=dense_layout, out=out)
    if n_rows == 0 or n_dense_cols == 0 or data.numel() == 0:
        C = _zeros_dense_layout((n_rows, n_dense_cols), dtype, data.device, dense_layout)
        if out is not None:
            out.zero_()
            return out
        return C

    rows64 = row.to(torch.int64)
    cols64 = col.to(torch.int64)
    # contrib[p] = A.values[p] * B[col[p]], summed into C[row[p]]. conj (for
    # op=conj_trans) is already folded into `data` by _materialize_spmm_coo_op.
    if data.is_complex():
        contrib = _ascend_complex_products(data, B, cols64)
        acc = torch.zeros(
            (n_rows, n_dense_cols, 2), dtype=contrib.dtype, device=data.device
        )
        acc = _ascend_index_add(acc, 0, rows64, contrib)
        acc = torch.view_as_complex(acc)
    else:
        contrib = data.unsqueeze(1) * B.index_select(0, cols64)
        acc = torch.zeros((n_rows, n_dense_cols), dtype=contrib.dtype, device=data.device)
        acc = _ascend_index_add(acc, 0, rows64, contrib)
    acc = acc.to(dtype)

    if out is not None:
        out.copy_(acc)
        return out
    if dense_layout == "col":
        C = _empty_dense_layout((n_rows, n_dense_cols), dtype, data.device, dense_layout)
        C.copy_(acc)
        return C
    return acc


SPMM_COO_ASCEND_DISPATCH: dict[str, object] = {
    "spmm_coo": _spmm_coo_ascend_scatter,
}


def _use_spmm_coo_ascend_dispatch():
    forced = os.environ.get("FLAGSPARSE_SPMM_COO_ASCEND_DISPATCH", "").strip().lower()
    if forced in ("1", "true", "yes", "on"):
        return True
    if forced in ("0", "false", "no", "off"):
        return False
    return _is_ascend_runtime() or _is_xpu_runtime()


def _triton_spmm_coo_impl(
    data,
    row,
    col,
    B,
    n_rows,
    n_dense_cols,
    block_n,
    block_nnz,
    route="rowrun",
    output_dtype=None,
    out=None,
    dense_layout="row",
):
    route = _normalize_spmm_coo_route(route)
    dense_layout = _normalize_dense_layout(dense_layout)
    resolved_output_dtype = output_dtype if output_dtype is not None else data.dtype
    if _use_spmm_coo_ascend_dispatch():
        # Both routes fail to compile on CANN; the scatter gives the same result
        # for either, so the requested route is a hint rather than a promise here.
        return SPMM_COO_ASCEND_DISPATCH["spmm_coo"](
            data,
            row,
            col,
            B,
            n_rows,
            n_dense_cols,
            output_dtype=resolved_output_dtype,
            out=out,
            dense_layout=dense_layout,
        )
    if route == "rowrun":
        return _triton_spmm_coo_rowrun_impl(
            data,
            row,
            col,
            B,
            n_rows,
            n_dense_cols,
            block_n,
            block_nnz,
            output_dtype=resolved_output_dtype,
            out=out,
            dense_layout=dense_layout,
        )
    return _triton_spmm_coo_atomic_impl(
        data,
        row,
        col,
        B,
        n_rows,
        n_dense_cols,
        block_n,
        block_nnz,
        output_dtype=resolved_output_dtype,
        out=out,
        dense_layout=dense_layout,
    )


def _normalize_spmm_coo_alg(alg):
    token = "auto" if alg is None else str(alg).strip().lower()
    aliases = {
        "rowrun": "coo_rowrun",
        "coo": "coo_rowrun",
        "base": "coo_rowrun",
        "coo_base": "coo_rowrun",
        "atomic": "coo_atomic",
        "alg1": "spmm_coo_alg1",
        "coo_alg1": "spmm_coo_alg1",
    }
    if token == "auto":
        return "auto"
    return aliases.get(token, token)


def _prepare_spmm_coo_matrix(data, row, col, shape):
    if len(shape) != 2:
        raise ValueError("shape must be a 2-tuple: (n_rows, n_cols)")
    if data.ndim != 1 or row.ndim != 1 or col.ndim != 1:
        raise ValueError("data, row, and col must be 1D tensors")
    n_rows, n_cols = int(shape[0]), int(shape[1])
    if n_rows < 0 or n_cols < 0:
        raise ValueError("shape dimensions must be non-negative")
    if data.numel() != row.numel() or data.numel() != col.numel():
        raise ValueError("data, row, and col must have the same length (nnz)")
    if not all(_is_accel_tensor(t) for t in (data, row, col)):
        raise ValueError("data, row, and col must be CUDA tensors")
    if not all(t.device == data.device for t in (row, col)):
        raise ValueError("data, row, and col must be on the same CUDA device")
    if data.dtype not in SUPPORTED_SPMM_VALUE_DTYPES:
        raise TypeError(
            "data dtype must be one of: float16, bfloat16, float32, float64, complex64, complex128"
        )
    if row.dtype not in SUPPORTED_INDEX_DTYPES:
        raise TypeError("row dtype must be torch.int32 or torch.int64")
    if col.dtype not in SUPPORTED_INDEX_DTYPES:
        raise TypeError("col dtype must be torch.int32 or torch.int64")
    nnz = int(data.numel())
    if nnz > _INDEX_LIMIT_INT32:
        raise ValueError(
            "nnz exceeds the int32 range supported by the Triton COO kernel"
        )
    if nnz > 0:
        min_row = int(row.min().item())
        max_row = int(row.max().item())
        min_col = int(col.min().item())
        max_col = int(col.max().item())
        if min_row < 0 or max_row >= n_rows:
            raise IndexError("row indices out of range for n_rows")
        if min_col < 0 or max_col >= n_cols:
            raise IndexError("col indices out of range for n_cols")
        if max_row > _INDEX_LIMIT_INT32:
            raise ValueError(
                "row indices exceed the int32 range supported by the Triton kernel"
            )
        if max_col > _INDEX_LIMIT_INT32:
            raise ValueError(
                "column indices exceed the int32 range supported by the Triton kernel"
            )
    if _is_ascend_runtime() and data.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.complex64):
        return data.contiguous(), row.contiguous(), col.contiguous(), (n_rows, n_cols)
    kernel_row = (
        row.contiguous().to(torch.int32)
        if row.dtype == torch.int64
        else row.contiguous()
    )
    kernel_col = (
        col.contiguous().to(torch.int32)
        if col.dtype == torch.int64
        else col.contiguous()
    )
    return data.contiguous(), kernel_row, kernel_col, (n_rows, n_cols)


def _validate_spmm_coo_route_runtime_inputs(prepared, B, dense_layout, *, wide=True):
    if B is None or not torch.is_tensor(B):
        raise TypeError("B must be a torch.Tensor")
    if B.ndim != 2:
        raise ValueError("B must be a 2D dense tensor")
    if not _is_accel_tensor(B):
        raise ValueError("B must be a CUDA tensor")
    if B.device != prepared.data.device:
        raise ValueError("B must be on the same CUDA device as sparse matrix data")
    if B.dtype != prepared.output_dtype:
        raise TypeError("B dtype must match sparse matrix dtype")
    if int(B.shape[0]) != prepared.n_cols:
        raise ValueError(
            f"B.shape[0] must be n_cols={prepared.n_cols}, got {B.shape[0]}"
        )
    B_compute = (
        B
        if not wide or prepared.compute_dtype == prepared.output_dtype
        else B.to(prepared.compute_dtype)
    )
    if _is_ascend_runtime() and B_compute.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.complex64):
        from . import _ascend_spmx

        if B_compute.is_neg() or not _ascend_spmx.fits_narrow(
            prepared.data, B_compute, prepared.n_rows, prepared.row, prepared.col,
        ):
            return B_compute
    return _materialize_dense_layout(B_compute, dense_layout)


def _run_spmm_coo_rowrun_route(
    prepared, B, *, timing=False, diagnostics=False, dense_layout="row", out=None
):
    dense_layout = _normalize_dense_layout(dense_layout)
    use_gather = (prepared.gather_ptr is not None and torch.is_tensor(B)
                  and B.ndim == 2 and int(B.shape[1]) == 32)
    use_biv_half = (_is_iluvatar_runtime() and prepared.output_dtype == torch.float16
                    and prepared.full_row_ptr is not None)
    # Keep canonical sparse values in fp32 (including duplicate sums), but
    # widen dense loads in registers and store directly to the half output.
    # This removes two full dense conversions on BI-V's prepared half route.
    B = _validate_spmm_coo_route_runtime_inputs(
        prepared, B, dense_layout, wide=not (use_gather or use_biv_half)
    )
    if _is_ascend_runtime():
        from . import _ascend_mixed, _ascend_spmm_rows, _ascend_spmx

        use_half_rows = (prepared.output_dtype in (torch.float16, torch.bfloat16)
                         and _ascend_mixed.can_run(prepared.data, B, prepared.n_rows, torch.float32,
                                                   prepared.row, prepared.col))
        if not use_half_rows and prepared.output_dtype in (torch.float16, torch.bfloat16):
            if timing:
                _ACCEL.synchronize()
                start = time.perf_counter()
            result = _ascend_mixed.scatter_product(
                prepared.data, prepared.row, prepared.col, B, prepared.n_rows,
                torch.float32, prepared.output_dtype, coordinate=True, dense_layout=dense_layout, out=out,
            )
            if result is not None:
                if timing:
                    _ACCEL.synchronize()
                return result, {"alg": "coo_ascend_scatter", "op": prepared.op,
                                "compute_ms": (time.perf_counter() - start) * 1000.0 if timing else None,
                                "execution_path": "triton", "implementation": "ascend_spmx_scatter"}
        if (use_half_rows or (prepared.data.dtype == prepared.output_dtype
                             and _ascend_spmx.can_run(prepared.data, B, prepared.n_rows))):
            if timing:
                _ACCEL.synchronize()
                start = time.perf_counter()
            use_rows = use_half_rows or (
                _ascend_spmm_rows.supports(prepared.data, B)
                and _ascend_spmx.fits_narrow(prepared.data, B, prepared.n_rows, prepared.row, prepared.col)
            )
            if use_rows:
                cols, ptr, order = _ascend_spmm_rows.coo_topology(
                    prepared.row, prepared.col, prepared.n_rows,
                    cache=prepared.ascend_rows_cache,
                )
                result = _ascend_spmm_rows.run_rows(
                    prepared.data, cols, ptr, B, prepared.n_rows, order=order,
                    dense_layout=dense_layout, out=out, result_dtype=prepared.output_dtype,
                )
            else:
                result = _ascend_spmx.run(
                    prepared.data, prepared.row, prepared.col, B, prepared.n_rows,
                    dense_layout=dense_layout, out=out,
                )
            if timing:
                _ACCEL.synchronize()
            elapsed = (time.perf_counter() - start) * 1000.0 if timing else None
            return result, {"alg": "coo_ascend_scatter", "op": prepared.op,
                            "compute_ms": elapsed, "execution_path": "triton",
                            "implementation": "ascend_spmm_rows" if use_rows else "ascend_spmx_scatter"}
        native = _run_ascend_fp64_spmm(
            prepared, B, dense_layout, timing=timing, out=out
        )
        if native is not None:
            result, meta = native
            return result, {"alg": "coo_ascend_fp64_native", "op": prepared.op, **meta}
        if prepared.ascend_runner is None:
            ascend_data = prepared.data
            ascend_row = prepared.row
            ascend_col = prepared.col
            ascend_n_rows = prepared.n_rows
            ascend_output_dtype = prepared.output_dtype

            def ascend_spmm(dense):
                result = torch.zeros(
                    ascend_n_rows,
                    dense.shape[1],
                    dtype=ascend_data.dtype,
                    device=dense.device,
                )
                if ascend_data.is_complex():
                    products = _ascend_complex_products(
                        ascend_data, dense, ascend_col
                    )
                    result_pair = torch.zeros(
                        ascend_n_rows,
                        dense.shape[1],
                        2,
                        dtype=products.dtype,
                        device=dense.device,
                    )
                    result_pair = _ascend_index_add(
                        result_pair, 0, ascend_row, products
                    )
                    return torch.view_as_complex(result_pair)
                products = ascend_data[:, None] * dense.index_select(0, ascend_col)
                result = _ascend_index_add(result, 0, ascend_row, products)
                return result.to(ascend_output_dtype)

            try:
                prepared.ascend_runner = _ascend_compile(
                    ascend_spmm
                )
            except Exception as exc:
                warnings.warn(
                    f"COO SpMM Ascend graph compile failed; using eager fallback: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                prepared.ascend_runner = False
        try:
            C = _ascend_owned_output(prepared.ascend_runner(B)) if prepared.ascend_runner else None
        except Exception as exc:
            warnings.warn(
                f"COO SpMM Ascend graph replay failed; using eager fallback: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            prepared.ascend_runner = False
            C = None
        if C is None:
            C = _spmm_coo_ascend_scatter(
                prepared.data,
                prepared.row,
                prepared.col,
                B,
                prepared.n_rows,
                int(B.shape[1]),
                output_dtype=prepared.output_dtype,
                dense_layout=dense_layout,
            )
        return C, {
            "alg": "coo_ascend_scatter",
            **_ascend_execution_meta(prepared),
            "display_name": "COOAscendScatter",
            "op": prepared.op,
            "process_cpu_ms": 0.0,
            "process_gpu_ms": 0.0 if timing else None,
            "compute_ms": None,
            "dense_layout": dense_layout,
            "b_stride": tuple(int(v) for v in B.stride()),
            "c_stride": tuple(int(v) for v in C.stride()),
            "output_layout": _dense_layout_name(C),
        }
    launch = _resolve_spmm_coo_launch_config(
        int(B.shape[1]), prepared.nnz, device=prepared.data.device
    )
    compute_ms = None
    if timing:
        start = _ACCEL.Event(enable_timing=True)
        end = _ACCEL.Event(enable_timing=True)
        start.record()
    if use_gather:
        from . import _spmm_row_gather
        C = _empty_dense_layout((prepared.n_rows, int(B.shape[1])), prepared.output_dtype,
                                prepared.data.device, dense_layout)
        C = _spmm_row_gather.compute(prepared.data, prepared.col, prepared.gather_ptr, B, C)
    else:
        if use_biv_half:
            from .mixed_spmx import _csr_spmm_mixed_rows_kernel

            n = int(B.shape[1])
            C = _empty_dense_layout((prepared.n_rows, n), prepared.output_dtype,
                                    prepared.data.device, dense_layout)
            if prepared.n_rows and n:
                _csr_spmm_mixed_rows_kernel[(triton.cdiv(prepared.n_rows, 8), triton.cdiv(n, 32))](
                    C, prepared.data, prepared.col, prepared.full_row_ptr, B,
                    prepared.n_rows, n, *B.stride(), *C.stride(),
                    ACC=tl.float32, ROWS=8, BLOCK_N=32, num_warps=1,
                )
        else:
            C = _triton_spmm_coo_rowrun_impl(
                prepared.data,
                prepared.row,
                prepared.col,
                B,
                prepared.n_rows,
                int(B.shape[1]),
                block_n=launch["block_n"],
                block_nnz=launch["block_nnz"],
                output_dtype=prepared.output_dtype,
                dense_layout=dense_layout,
                seg_starts=(prepared.full_row_ptr if prepared.full_row_ptr is not None
                            else prepared.seg_starts),
                num_warps=launch["num_warps"],
                full_rows=prepared.full_row_ptr is not None,
            )
    if timing:
        end.record()
        _ACCEL.synchronize()
        compute_ms = start.elapsed_time(end)
    meta = {
        "alg": "coo_rowrun",
        "display_name": "COORowRun",
        "op": prepared.op,
        "process_cpu_ms": 0.0,
        "process_gpu_ms": 0.0 if timing else None,
        "compute_ms": compute_ms,
        "dense_layout": dense_layout,
        "b_stride": tuple(int(v) for v in B.stride()),
        "c_stride": tuple(int(v) for v in C.stride()),
        "output_layout": _dense_layout_name(C),
    }
    if diagnostics:
        meta["diagnostics"] = {
            "launch_config_scope": "matrix",
            "launch_config_count": 1,
            "bucket_count": 0,
            "long_row_count": 0,
            "long_part_count": 0,
            "launch_version": "coo_rowrun_v2",
            "block_n": launch["block_n"],
            "block_nnz": launch["block_nnz"],
            "warp_size": launch["heuristic_warp_size"],
            "factor": launch["heuristic_factor"],
            "launch_backend": launch["launch_backend"],
            "device_warp_size": launch["device_warp_size"],
            "grid_m": triton.cdiv(
                prepared.n_segs,
                2
                if _is_rocm_runtime()
                and not _is_complex_dtype(prepared.data.dtype)
                else 1,
            ),
            "grid_n": triton.cdiv(int(B.shape[1]), launch["block_n"]),
            "dense_layout": dense_layout,
            "b_stride": tuple(int(v) for v in B.stride()),
            "c_stride": tuple(int(v) for v in C.stride()),
            "output_layout": _dense_layout_name(C),
        }
        if use_gather:
            batch, lanes = (8, 4) if prepared.avg_nnz_per_row <= 4 else (4, 8)
            meta["diagnostics"].update(launch_version="coo_batched_gather_v1",
                block_n=32, block_nnz=lanes, batch_rows=batch, num_warps=4,
                grid_m=triton.cdiv(prepared.n_rows, batch), grid_n=1,
                compute_dtype="complex64")
        elif use_biv_half:
            meta["diagnostics"].update(
                launch_version="coo_biv_half_rows_v1", block_n=32, block_nnz=1,
                batch_rows=8, num_warps=1, compute_dtype="float32",
                grid_m=triton.cdiv(prepared.n_rows, 8),
                grid_n=triton.cdiv(int(B.shape[1]), 32),
            )
        elif (_is_iluvatar_runtime() and prepared.output_dtype == torch.complex64
              and prepared.full_row_ptr is not None and int(B.shape[1]) == 32):
            batch, lanes = (2, 1) if prepared.nnz <= 8 * prepared.n_rows else (1, 2)
            meta["diagnostics"].update(
                launch_version="coo_biv_complex_rows_v1", block_n=32,
                block_nnz=lanes, batch_rows=batch, num_warps=1,
                compute_dtype="complex64", grid_m=triton.cdiv(prepared.n_rows, batch),
                grid_n=1,
            )
    return C, meta


def _run_spmm_coo_atomic_route(
    prepared, B, *, timing=False, diagnostics=False, dense_layout="row"
):
    dense_layout = _normalize_dense_layout(dense_layout)
    B = _validate_spmm_coo_route_runtime_inputs(prepared, B, dense_layout)
    launch = _resolve_spmm_coo_launch_config(
        int(B.shape[1]), prepared.nnz, device=prepared.data.device
    )
    compute_ms = None
    if timing:
        start = _ACCEL.Event(enable_timing=True)
        end = _ACCEL.Event(enable_timing=True)
        start.record()
    C = _triton_spmm_coo_atomic_impl(
        prepared.data,
        prepared.row,
        prepared.col,
        B,
        prepared.n_rows,
        int(B.shape[1]),
        block_n=launch["block_n"],
        block_nnz=launch["block_nnz"],
        output_dtype=prepared.output_dtype,
        dense_layout=dense_layout,
    )
    if timing:
        end.record()
        _ACCEL.synchronize()
        compute_ms = start.elapsed_time(end)
    meta = {
        "alg": "coo_atomic",
        "display_name": "COOAtomic",
        "op": prepared.op,
        "process_cpu_ms": 0.0,
        "process_gpu_ms": 0.0 if timing else None,
        "compute_ms": compute_ms,
        "dense_layout": dense_layout,
        "b_stride": tuple(int(v) for v in B.stride()),
        "c_stride": tuple(int(v) for v in C.stride()),
        "output_layout": _dense_layout_name(C),
    }
    if diagnostics:
        meta["diagnostics"] = {
            "launch_config_scope": "matrix",
            "launch_config_count": 1,
            "bucket_count": 0,
            "long_row_count": 0,
            "long_part_count": 0,
            "launch_version": "coo_atomic_v1",
            "block_n": launch["block_n"],
            "block_nnz": launch["block_nnz"],
            "warp_size": launch["heuristic_warp_size"],
            "factor": launch["heuristic_factor"],
            "launch_backend": launch["launch_backend"],
            "device_warp_size": launch["device_warp_size"],
            "grid_m": prepared.nnz,
            "grid_n": int(B.shape[1]),
            "dense_layout": dense_layout,
            "b_stride": tuple(int(v) for v in B.stride()),
            "c_stride": tuple(int(v) for v in C.stride()),
            "output_layout": _dense_layout_name(C),
        }
    return C, meta


def _spmm_coo_alg1_build_bucket_descriptors(segs_flat, counts, offsets):
    _ACCEL.synchronize()
    t0 = time.perf_counter()
    counts_cpu = counts.detach().cpu().tolist()
    offsets_cpu = offsets.detach().cpu().tolist()
    buckets = []
    for bucket_id, count in enumerate(counts_cpu):
        offset = int(offsets_cpu[bucket_id])
        count = int(count)
        buckets.append(
            {
                "bucket_id": bucket_id,
                "rows": segs_flat.narrow(0, offset, count),
                "count": count,
                # Keep large row-run buckets logically separate, but cap the
                # static inner loop to avoid enormous Triton specializations.
                "block_nnz": (32, 64, 128, 128, 256)[bucket_id],
            }
        )
    process_cpu_ms = (time.perf_counter() - t0) * 1000.0
    return buckets, process_cpu_ms


def _run_spmm_coo_alg1_route(
    prepared, B, *, timing=False, diagnostics=False, dense_layout="row"
):
    if prepared.output_dtype not in (torch.float32, torch.float64):
        raise TypeError("spmm_coo_alg1 only supports float32 and float64")
    dense_layout = _normalize_dense_layout(dense_layout)
    B = _validate_spmm_coo_route_runtime_inputs(prepared, B, dense_layout)
    n_dense_cols = int(B.shape[1])
    device = prepared.data.device
    if _use_spmm_coo_ascend_dispatch():
        C = _spmm_coo_ascend_scatter(
            prepared.data,
            prepared.row,
            prepared.col,
            B,
            prepared.n_rows,
            n_dense_cols,
            output_dtype=prepared.output_dtype,
            dense_layout=dense_layout,
        )
        meta = {
            "alg": "coo_ascend_scatter",
            "display_name": "COOAscendScatter",
            "op": prepared.op,
            "process_cpu_ms": 0.0,
            "process_gpu_ms": 0.0 if timing else None,
            "compute_ms": None,
            "dense_layout": dense_layout,
            "b_stride": tuple(int(v) for v in B.stride()),
            "c_stride": tuple(int(v) for v in C.stride()),
            "output_layout": _dense_layout_name(C),
        }
        return C, meta
    bucket_count = 5
    counts = torch.zeros((bucket_count,), dtype=torch.int64, device=device)
    offsets = torch.empty_like(counts)
    write_counts = torch.zeros_like(counts)
    segs_flat = torch.empty((prepared.n_segs,), dtype=torch.int32, device=device)
    block_m = 256
    grid = (triton.cdiv(prepared.n_segs, block_m),)
    process_gpu_ms = None
    if timing:
        start = _ACCEL.Event(enable_timing=True)
        end = _ACCEL.Event(enable_timing=True)
        start.record()
    if prepared.n_segs > 0:
        _spmm_coo_alg1_process_count_kernel[grid](
            prepared.row_lengths,
            counts,
            prepared.n_segs,
            BLOCK_M=block_m,
            num_warps=4,
            num_stages=1,
        )
    offsets[0] = 0
    if bucket_count > 1:
        offsets[1:] = torch.cumsum(counts[:-1], dim=0)
    if prepared.n_segs > 0:
        _spmm_coo_alg1_process_compact_kernel[grid](
            prepared.row_lengths,
            offsets,
            write_counts,
            segs_flat,
            prepared.n_segs,
            BLOCK_M=block_m,
            num_warps=4,
            num_stages=1,
        )
    if timing:
        end.record()
        _ACCEL.synchronize()
        process_gpu_ms = start.elapsed_time(end)
    else:
        _ACCEL.synchronize()
    buckets, process_cpu_ms = _spmm_coo_alg1_build_bucket_descriptors(
        segs_flat, counts, offsets
    )

    C_compute = _zeros_dense_layout(
        (prepared.n_rows, n_dense_cols), prepared.compute_dtype, device, dense_layout
    )
    launch = _resolve_spmm_coo_launch_config(
        n_dense_cols, prepared.nnz, device=prepared.data.device
    )
    acc_dtype = tl.float64 if prepared.compute_dtype == torch.float64 else tl.float32
    compute_ms = None
    if timing:
        compute_start = _ACCEL.Event(enable_timing=True)
        compute_end = _ACCEL.Event(enable_timing=True)
        compute_start.record()
    for bucket in buckets:
        n_bucket = int(bucket["count"])
        if n_bucket <= 0:
            continue
        block_nnz = int(bucket["block_nnz"])
        grid_bucket = (n_bucket, triton.cdiv(n_dense_cols, launch["block_n"]))
        _spmm_coo_alg1_bucket_real_kernel[grid_bucket](
            prepared.data,
            prepared.row,
            prepared.col,
            B,
            C_compute,
            prepared.seg_starts,
            bucket["rows"],
            n_bucket,
            n_dense_cols,
            B.stride(0),
            B.stride(1),
            C_compute.stride(0),
            C_compute.stride(1),
            BLOCK_N=launch["block_n"],
            BLOCK_NNZ=block_nnz,
            ACC_DTYPE=acc_dtype,
        )
    if timing:
        compute_end.record()
        _ACCEL.synchronize()
        compute_ms = compute_start.elapsed_time(compute_end)
    if prepared.compute_dtype != prepared.output_dtype:
        C = C_compute.to(prepared.output_dtype)
        if dense_layout == "col":
            C_out = _empty_dense_layout(
                (prepared.n_rows, n_dense_cols),
                prepared.output_dtype,
                device,
                dense_layout,
            )
            C_out.copy_(C)
            C = C_out
    else:
        C = C_compute
    counts_cpu = [int(bucket["count"]) for bucket in buckets]
    meta = {
        "alg": "spmm_coo_alg1",
        "display_name": "COOAlg1",
        "op": prepared.op,
        "process_cpu_ms": process_cpu_ms,
        "process_gpu_ms": process_gpu_ms,
        "compute_ms": compute_ms,
        "dense_layout": dense_layout,
        "b_stride": tuple(int(v) for v in B.stride()),
        "c_stride": tuple(int(v) for v in C.stride()),
        "output_layout": _dense_layout_name(C),
    }
    if diagnostics:
        meta["diagnostics"] = {
            "launch_config_scope": "bucket",
            "launch_config_count": sum(1 for count in counts_cpu if count > 0),
            "bucket_count": sum(1 for count in counts_cpu if count > 0),
            "bucket_counts": "|".join(str(v) for v in counts_cpu),
            "long_row_count": counts_cpu[-1],
            "long_part_count": counts_cpu[-1],
            "launch_version": "spmm_coo_alg1_v1",
            "block_n": launch["block_n"],
            "block_nnz": "32|64|128|128|256",
            "warp_size": launch["heuristic_warp_size"],
            "factor": launch["heuristic_factor"],
            "launch_backend": launch["launch_backend"],
            "device_warp_size": launch["device_warp_size"],
            "grid_m": prepared.n_segs,
            "grid_n": triton.cdiv(n_dense_cols, launch["block_n"]),
            "dense_layout": dense_layout,
            "b_stride": tuple(int(v) for v in B.stride()),
            "c_stride": tuple(int(v) for v in C.stride()),
            "output_layout": _dense_layout_name(C),
        }
    return C, meta


SPMM_COO_ALGORITHMS = {
    "coo_rowrun": SpmmCooAlgorithm(
        name="coo_rowrun",
        display_name="COORowRun",
        supported_ops=tuple(SPMM_COO_OP_NAMES.values()),
        supported_dtypes=SUPPORTED_SPMM_VALUE_DTYPES,
        run=_run_spmm_coo_rowrun_route,
    ),
    "coo_atomic": SpmmCooAlgorithm(
        name="coo_atomic",
        display_name="COOAtomic",
        supported_ops=tuple(SPMM_COO_OP_NAMES.values()),
        supported_dtypes=SUPPORTED_SPMM_VALUE_DTYPES,
        run=_run_spmm_coo_atomic_route,
    ),
    "spmm_coo_alg1": SpmmCooAlgorithm(
        name="spmm_coo_alg1",
        display_name="COOAlg1",
        supported_ops=tuple(SPMM_COO_OP_NAMES.values()),
        supported_dtypes=(torch.float32, torch.float64),
        run=_run_spmm_coo_alg1_route,
    ),
}


def resolve_spmm_coo_algorithm(alg, op, dtype):
    token = _normalize_spmm_coo_alg(alg)
    if token == "auto":
        token = "coo_rowrun"
    if token not in SPMM_COO_ALGORITHMS:
        supported = ", ".join(sorted(SPMM_COO_ALGORITHMS))
        raise ValueError(
            f"unsupported COO SpMM algorithm {alg!r}; supported: auto, {supported}"
        )
    algorithm = SPMM_COO_ALGORITHMS[token]
    op_name = _spmm_coo_op_to_name(op)
    if op_name not in algorithm.supported_ops:
        raise ValueError(f"algorithm {token!r} does not support op {op_name!r}")
    if dtype not in algorithm.supported_dtypes:
        raise TypeError(f"algorithm {token!r} does not support dtype {dtype}")
    return algorithm


def list_spmm_coo_algorithms(op=None, dtype=None):
    op_name = None if op is None else _spmm_coo_op_to_name(op)
    names = []
    for name, algorithm in SPMM_COO_ALGORITHMS.items():
        if op_name is not None and op_name not in algorithm.supported_ops:
            continue
        if dtype is not None and dtype not in algorithm.supported_dtypes:
            continue
        names.append(name)
    return tuple(names)


def prepare_spmm_coo_route(data, row, col, shape, *, op="non", alg="auto"):
    """Prepare matrix-level canonical COO metadata for registered SpMM algorithms."""
    op_code = _normalize_spmm_coo_op(op)
    op_name = _spmm_coo_op_to_name(op_code)
    data, row, col, shape = _materialize_spmm_coo_op(data, row, col, shape, op_code)
    output_dtype = data.dtype
    compute_dtype = _spmm_coo_compute_dtype(output_dtype)
    data, row, col, shape = _prepare_spmm_coo_matrix(data, row, col, shape)
    data_compute = data if compute_dtype == output_dtype else data.to(compute_dtype)
    if _use_spmm_coo_ascend_dispatch():
        canonical_data, canonical_row, canonical_col = _sort_coo_lex_inplace(
            data_compute, row, col, shape[1]
        )
    else:
        canonical_data, canonical_row, canonical_col = _coalesce_coo_entries(
            data_compute, row, col, shape
        )
        canonical_data, canonical_row, canonical_col = _sort_coo_lex_inplace(
            canonical_data,
            canonical_row,
            canonical_col,
            shape[1],
        )
    if not (_is_ascend_runtime() and output_dtype in (torch.float16, torch.bfloat16, torch.float32, torch.complex64)):
        canonical_row = canonical_row.to(torch.int32)
        canonical_col = canonical_col.to(torch.int32)
    seg_starts = _seg_starts_from_sorted_rows(
        canonical_row, int(canonical_data.numel()), canonical_data.device
    )
    if seg_starts is None:
        row_lengths = torch.empty((0,), dtype=torch.int32, device=canonical_data.device)
    else:
        row_lengths = (seg_starts[1:] - seg_starts[:-1]).contiguous()
    resolved_alg = _normalize_spmm_coo_alg(alg)
    if resolved_alg != "auto":
        resolve_spmm_coo_algorithm(resolved_alg, op_name, output_dtype)
    return PreparedCooSpmmRoute(
        canonical_data,
        canonical_row,
        canonical_col,
        shape,
        seg_starts,
        row_lengths,
        output_dtype,
        compute_dtype,
        op_name,
        resolved_alg,
    )


def _select_spmm_coo_auto_alg(prepared):
    """Resolve ``alg="auto"`` from the matrix, instead of always returning coo_rowrun.

    ``resolve_spmm_coo_algorithm`` maps "auto" to ``coo_rowrun`` unconditionally, and
    ``coo_rowrun`` launches one program per row (``grid = (n_segs, ...)``, with
    ``n_segs == n_rows``).  On short-row matrices that is a fixed ~35ns per row with no
    relation to nnz: roadNet-TX (2.8 nnz/row) took 48.8ms against 7.1ms for
    ``spmm_coo_alg1``, and ecology1 35.4ms against 5.2ms.

    That row-per-program cost was traced to BLOCK_NNZ, not to the mapping: see
    ``_resolve_spmm_coo_launch_config``.  Once BLOCK_NNZ is 4 instead of 256,
    ``coo_rowrun`` is the fastest of the three algorithms on **all 30** matrices in the
    corpus, so "auto" resolves to it unconditionally -- an nnz/row threshold fitted
    against the crippled kernel (rowrun below 100 nnz/row, alg1 above) would now send
    roadNet-TX to ``spmm_coo_alg1`` at 7.14ms instead of ``coo_rowrun`` at 2.02ms.
    ``coo_atomic`` was never the best choice on any matrix -- its grid is
    ``(nnz, n_dense_cols)``, i.e. ~99M single-FMA programs on cfd2, running 18-76ms --
    so "auto" never selects it either.
    """
    del prepared  # currently unconditional; kept as the hook for a future rule
    return "coo_rowrun"


def flagsparse_spmm_coo_run(
    prepared,
    B,
    *,
    alg=None,
    dense_layout="auto",
    return_time=False,
    return_meta=False,
    timing=False,
    diagnostics=False,
    out=None,
):
    """Run a registered COO SpMM algorithm with CSR-style timing metadata.

    ``out``, when given, receives the result and is returned. It lets a caller
    reuse one output buffer across calls, which prepare_spmv_sell's prepared run
    has always allowed and this one did not. On the Ascend native FP64 route the
    operator writes straight through, so the buffer's address stays fixed -- that
    route's run time depends on where its B and C land, and a benchmark can only
    hold both sides at one address by owning C. Other routes still allocate and
    then copy into ``out``, so the semantics hold everywhere even where the copy
    is not avoided.
    """
    if not isinstance(prepared, PreparedCooSpmmRoute):
        raise TypeError("prepared must be a PreparedCooSpmmRoute instance")
    alg_name = prepared.alg if alg is None else _normalize_spmm_coo_alg(alg)
    if (_backend_name() == "cuda" and prepared.data.device.type == "cuda"
            and prepared.output_dtype in (torch.float16, torch.float32, torch.complex64)
            and alg_name == "auto" and dense_layout in ("auto", "row")
            and not (return_time or return_meta or timing or diagnostics)):
        from ._cuda_sparse import coo_topology, csr_spmm

        B = _validate_spmm_coo_route_runtime_inputs(prepared, B, dense_layout, wide=False)
        if out is not None:
            _validate_spmm_out(prepared, B, out, dense_layout)
        cols, ptr, order = coo_topology(prepared.row, prepared.col, prepared.n_rows)
        return csr_spmm(prepared.data, cols, ptr, B, prepared.n_rows, out=out,
                        out_dtype=prepared.output_dtype, order=order)
    if alg_name == "auto":
        # Resolved here rather than in resolve_spmm_coo_algorithm(), which only sees
        # (alg, op, dtype) and cannot look at the matrix.  Falls back to the registry's
        # default if the selected algorithm cannot serve this op/dtype.
        selected = _select_spmm_coo_auto_alg(prepared)
        try:
            algorithm = resolve_spmm_coo_algorithm(
                selected, prepared.op, prepared.output_dtype
            )
        except (ValueError, TypeError):
            algorithm = resolve_spmm_coo_algorithm(
                "auto", prepared.op, prepared.output_dtype
            )
        else:
            alg_name = selected
    else:
        algorithm = resolve_spmm_coo_algorithm(
            alg_name, prepared.op, prepared.output_dtype
        )
    dense_layout = _normalize_dense_layout(dense_layout)
    start = (
        _ACCEL.Event(enable_timing=True) if (return_time or return_meta) else None
    )
    end = _ACCEL.Event(enable_timing=True) if (return_time or return_meta) else None
    if start is not None:
        _ACCEL.synchronize()
        start.record()
    if out is not None:
        _validate_spmm_out(prepared, B, out, dense_layout)
    run_kwargs = dict(
        timing=bool(timing),
        diagnostics=bool(diagnostics),
        dense_layout=dense_layout,
    )
    if out is not None and _route_takes_out(algorithm.run):
        run_kwargs["out"] = out
    C, route_meta = algorithm.run(prepared, B, **run_kwargs)
    if out is not None and C is not out:
        # The route allocated its own output: honour `out` anyway rather than
        # returning a different tensor, at the cost of one copy.
        out.copy_(C)
        C = out
    if end is not None:
        end.record()
        _ACCEL.synchronize()
        gpu_ms = start.elapsed_time(end)
    else:
        gpu_ms = None
    process_cpu_ms = float(route_meta.get("process_cpu_ms", 0.0) or 0.0)
    operator_ms = (process_cpu_ms + float(gpu_ms)) if gpu_ms is not None else None
    meta = None
    if return_meta:
        meta = {
            "alg": algorithm.name,
            "display_name": algorithm.display_name,
            "op": prepared.op,
            **(_ascend_execution_meta(prepared) if _is_ascend_runtime() else {}),
            "operator_ms": operator_ms,
            "gpu_ms": gpu_ms,
            "process_cpu_ms": process_cpu_ms,
            "dense_layout": route_meta.get("dense_layout", dense_layout),
            "b_stride": route_meta.get("b_stride"),
            "c_stride": route_meta.get("c_stride"),
            "output_layout": route_meta.get("output_layout"),
        }
        for key in ("execution_path", "implementation"):
            if key in route_meta:
                meta[key] = route_meta[key]
        if timing:
            meta["process_gpu_ms"] = route_meta.get("process_gpu_ms")
            meta["compute_ms"] = route_meta.get("compute_ms")
        if diagnostics and "diagnostics" in route_meta:
            meta["diagnostics"] = route_meta["diagnostics"]
    if return_time and return_meta:
        return C, operator_ms, meta
    if return_time:
        return C, operator_ms
    if return_meta:
        return C, meta
    return C


def _run_spmm_coo_canonical_route(
    canonical_data,
    canonical_row,
    canonical_col,
    canonical_B,
    n_rows,
    n_dense_cols,
    output_dtype,
    block_n=None,
    block_nnz=None,
    out=None,
    return_time=False,
    route="rowrun",
    dense_layout="row",
):
    route = _normalize_spmm_coo_route(route)
    dense_layout = _normalize_dense_layout(dense_layout)
    launch = _resolve_spmm_coo_launch_config(
        n_dense_cols,
        canonical_data.numel(),
        block_n=block_n,
        block_nnz=block_nnz,
        device=canonical_data.device,
        value_dtype=canonical_data.dtype,
    )

    if out is not None:
        if not _is_accel_tensor(out):
            raise ValueError("out must be a CUDA tensor")
        if out.device != canonical_data.device:
            raise ValueError("out must be on the same CUDA device as the inputs")
        if out.shape != (n_rows, n_dense_cols) or out.dtype != output_dtype:
            raise ValueError("out shape/dtype must match result")
    _ACCEL.synchronize()
    t0 = time.perf_counter()
    C = _triton_spmm_coo_impl(
        canonical_data,
        canonical_row,
        canonical_col,
        canonical_B,
        n_rows,
        n_dense_cols,
        block_n=launch["block_n"],
        block_nnz=launch["block_nnz"],
        route=route,
        output_dtype=output_dtype,
        out=out,
        dense_layout=dense_layout,
    )
    _ACCEL.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if return_time:
        return C, elapsed_ms
    return C


def _run_spmm_coo_route(
    data,
    row,
    col,
    B,
    shape,
    block_n=None,
    block_nnz=None,
    out=None,
    return_time=False,
    return_meta=False,
    route="rowrun",
    op=None,
    transpose=None,
    dense_layout="row",
):
    route = _normalize_spmm_coo_route(route)
    dense_layout = _normalize_dense_layout(dense_layout)
    op_explicit = op is not None
    op_code = _normalize_spmm_coo_op(
        op,
        transpose=False if transpose is None else bool(transpose),
    )
    if (
        op_explicit
        and transpose is not None
        and bool(transpose) != _spmm_coo_op_transposes(op_code)
    ):
        raise ValueError("transpose conflicts with op")
    op_name = _spmm_coo_op_to_name(op_code)
    if block_n is not None and block_n <= 0:
        raise ValueError("block_n must be positive when provided")
    if block_nnz is not None and block_nnz <= 0:
        raise ValueError("block_nnz must be positive when provided")

    do_timing = bool(return_time or return_meta)
    symbolic_ms = 0.0 if do_timing else None
    compute_ms = None
    op_total_ms = None

    if do_timing:
        _ACCEL.synchronize()
        t0 = time.perf_counter()
    data, row, col, shape = _materialize_spmm_coo_op(data, row, col, shape, op_code)
    if do_timing:
        _ACCEL.synchronize()
        symbolic_ms = (
            (time.perf_counter() - t0) * 1000.0
            if _spmm_coo_op_transposes(op_code)
            else 0.0
        )

    # XPU and Ascend cannot use the sparse COO coalesce/Triton route here.
    # Scatter-add preserves duplicates and avoids CANN's unsupported float64
    # plus int32-index coalesce combination.
    if _is_xpu_runtime() or (
        _is_ascend_runtime() and _use_spmm_coo_ascend_dispatch()
    ):
        native_data, native_row, native_col, native_B, n_rows, _n_cols, n_dense_cols = (
            _prepare_spmm_coo_inputs(data, row, col, B, shape, dense_layout=dense_layout)
        )
        compute_dtype = (
            _spmm_coo_compute_dtype(native_data.dtype)
            if _is_ascend_runtime()
            else native_data.dtype
        )
        if do_timing:
            _ACCEL.synchronize()
            compute_start = time.perf_counter()
        use_rows = use_triton = False
        if _is_ascend_runtime():
            from . import _ascend_mixed, _ascend_spmm_rows, _ascend_spmx

            use_half_rows = (native_data.dtype in (torch.float16, torch.bfloat16)
                             and _ascend_mixed.can_run(native_data, native_B, n_rows, torch.float32,
                                                       native_row, native_col))
            use_triton = use_half_rows or (native_data.dtype == compute_dtype
                                          and _ascend_spmx.can_run(native_data, native_B, n_rows))
            use_rows = use_half_rows or (
                use_triton and _ascend_spmm_rows.supports(native_data, native_B)
                and _ascend_spmx.fits_narrow(native_data, native_B, n_rows, native_row, native_col)
            )
        if use_rows:
            cols, ptr, order = _ascend_spmm_rows.coo_topology(
                native_row, native_col, n_rows, sources=(row, col),
            )
            C = _ascend_spmm_rows.run_rows(
                native_data, cols, ptr, native_B, n_rows, order=order,
                dense_layout=dense_layout, out=out, result_dtype=native_data.dtype,
            )
        elif use_triton:
            C = _ascend_spmx.run(native_data, native_row, native_col, native_B, n_rows,
                                 dense_layout=dense_layout, out=out)
        elif _is_ascend_runtime() and native_data.dtype in (torch.float16, torch.bfloat16):
            C = _ascend_mixed.scatter_product(
                native_data, native_row, native_col, native_B, n_rows, torch.float32, native_data.dtype,
                coordinate=True, dense_layout=dense_layout, out=out,
            )
            use_triton = C is not None
        else:
            data_compute = native_data if compute_dtype == native_data.dtype else native_data.to(compute_dtype)
            B_compute = native_B if compute_dtype == native_B.dtype else native_B.to(compute_dtype)
            C = _run_ascend_fp64_spmm_once(
                data_compute, native_row, native_col, B_compute, shape,
                out=out, dense_layout=dense_layout,
            )
        used_native_fp64 = C is not None and not use_triton
        if C is None:
            data_compute = native_data if compute_dtype == native_data.dtype else native_data.to(compute_dtype)
            B_compute = native_B if compute_dtype == native_B.dtype else native_B.to(compute_dtype)
            C = _spmm_coo_ascend_scatter(
                data_compute,
                native_row,
                native_col,
                B_compute,
                n_rows,
                n_dense_cols,
                output_dtype=native_data.dtype,
                out=out,
                dense_layout=dense_layout,
            )
        if do_timing:
            _ACCEL.synchronize()
            compute_ms = (time.perf_counter() - compute_start) * 1000.0
            op_total_ms = symbolic_ms + compute_ms
        if return_meta:
            meta = {
                "symbolic_ms": symbolic_ms,
                "compute_ms": compute_ms,
                "op_total_ms": op_total_ms,
                "alg": "coo_ascend_scatter" if _is_ascend_runtime() else "coo_xpu_scatter",
                "display_name": "COOAscendScatter" if _is_ascend_runtime() else "COOXPUScatter",
                "op": op_name,
                "dense_layout": dense_layout,
                "output_layout": _dense_layout_name(C),
            }
            if use_triton:
                meta.update(execution_path="triton", implementation=(
                    "ascend_spmm_rows" if use_rows else "ascend_spmx_scatter"
                ))
            elif used_native_fp64:
                meta.update(execution_path="native", implementation="cann_sparse_tensor_dense_matmul_fp64")
            return (C, op_total_ms, meta) if return_time else (C, meta)
        return (C, op_total_ms) if return_time else C

    (
        canonical_data,
        canonical_row,
        canonical_col,
        canonical_B,
        n_rows,
        _,
        n_dense_cols,
        output_dtype,
        _,
    ) = _prepare_spmm_coo_canonical_inputs(
        data,
        row,
        col,
        B,
        shape,
        dense_layout=dense_layout,
    )

    result = _run_spmm_coo_canonical_route(
        canonical_data,
        canonical_row,
        canonical_col,
        canonical_B,
        n_rows,
        n_dense_cols,
        output_dtype,
        block_n=block_n,
        block_nnz=block_nnz,
        out=out,
        return_time=do_timing,
        route=route,
        dense_layout=dense_layout,
    )
    if do_timing:
        C, compute_ms = result
        op_total_ms = symbolic_ms + compute_ms
    else:
        C = result

    meta = None
    if return_meta:
        meta = {
            "op": op_name,
            "route": route,
            "symbolic_ms": symbolic_ms,
            "compute_ms": compute_ms,
            "op_total_ms": op_total_ms,
            "dense_layout": dense_layout,
            "b_stride": tuple(int(v) for v in canonical_B.stride()),
            "c_stride": tuple(int(v) for v in C.stride()),
            "output_layout": _dense_layout_name(C),
        }
    if return_time and return_meta:
        return C, op_total_ms, meta
    if return_time:
        return C, op_total_ms
    if return_meta:
        return C, meta
    return C


def flagsparse_spmm_coo(
    data,
    row,
    col,
    B,
    shape,
    block_n=None,
    block_nnz=None,
    out=None,
    return_time=False,
    transpose=None,
    op=None,
    return_meta=False,
    dense_layout="auto",
    *,
    op_b=None,
    out_dtype=None,
):
    """COO SpMM using a native Triton COO row-run kernel by default.

    op: 0/'non' for A @ B, 1/'trans' for A.T @ B,
    2/'conj' for A.conj().T @ B.
    op_b: 'non' (B is K x N), 'trans' (B is N x K, uses B.T) or 'conj' (B.T.conj()),
    as cusparseSpMM's opB -- the same strided view flagsparse_spmm_csr takes.
    out_dtype (or out.dtype): int8 -> int32 (default) or float32; float16/
    bfloat16 -> same type or float32. Both run in ``mixed_spmx`` -- see
    flagsparse_spmm_csr's identical out_dtype for the CSR counterpart.
    """
    B = _apply_spmm_op_b(B, op_b)
    if torch.is_tensor(data) and _mixed_spmx.spmm_needs_mixed(data.dtype, out, out_dtype):
        if transpose or (op is not None and str(op).strip().lower() not in ("0", "n", "non", "non_trans")):
            raise NotImplementedError("mixed-precision/int8 COO SpMM supports op='non' only")
        C = _mixed_spmx.spmm_coo_mixed(
            data, row, col, B, shape,
            out=out, out_dtype=out_dtype, return_time=bool(return_time or return_meta),
        )
        if not (return_time or return_meta):
            return C
        C, elapsed = C
        if return_meta:
            meta = {"route": "mixed", "compute_ms": elapsed, "op_total_ms": elapsed}
            return (C, elapsed, meta) if return_time else (C, meta)
        return C, elapsed
    return _run_spmm_coo_route(
        data,
        row,
        col,
        B,
        shape,
        block_n=block_n,
        block_nnz=block_nnz,
        out=out,
        return_time=return_time,
        return_meta=return_meta,
        route="rowrun",
        op=op,
        transpose=transpose,
        dense_layout=dense_layout,
    )


def _build_spmm_coo_pytorch_reference_from_canonical(
    canonical_data,
    canonical_row,
    canonical_col,
    canonical_B,
    shape,
    output_dtype,
):
    canonical_coo = _build_torch_sparse_coo(
        canonical_data,
        canonical_row,
        canonical_col,
        shape,
    )
    expected = torch.sparse.mm(canonical_coo, canonical_B)
    return expected if expected.dtype == output_dtype else expected.to(output_dtype)


def _build_spmm_coo_pytorch_reference(data, row, col, B, shape, op="non"):
    op_code = _normalize_spmm_coo_op(op)
    data, row, col, shape = _materialize_spmm_coo_op(data, row, col, shape, op_code)
    native_data, native_row, native_col, native_B, n_rows, n_cols, n_dense_cols = (
        _prepare_spmm_coo_inputs(data, row, col, B, shape)
    )
    (
        canonical_data,
        canonical_row,
        canonical_col,
        canonical_B,
        _,
        _,
        _,
        output_dtype,
        _,
    ) = _prepare_spmm_coo_canonical_prepared(
        native_data,
        native_row,
        native_col,
        native_B,
        n_rows,
        n_cols,
        n_dense_cols,
    )
    native_coo = _build_torch_sparse_coo(native_data, native_row, native_col, shape)
    pytorch_format = "COO"
    pytorch_reason = None
    pytorch_op = lambda: torch.sparse.mm(native_coo, native_B)
    expected = _build_spmm_coo_pytorch_reference_from_canonical(
        canonical_data,
        canonical_row,
        canonical_col,
        canonical_B,
        shape,
        output_dtype,
    )
    return expected, pytorch_op, pytorch_format, pytorch_reason


def _benchmark_spmm_coo_canonical_route(
    canonical_data,
    canonical_row,
    canonical_col,
    canonical_B,
    n_rows,
    n_dense_cols,
    output_dtype,
    warmup,
    iters,
    block_n,
    block_nnz,
    route,
):
    route = _normalize_spmm_coo_route(route)
    op = lambda: _run_spmm_coo_canonical_route(
        canonical_data,
        canonical_row,
        canonical_col,
        canonical_B,
        n_rows,
        n_dense_cols,
        output_dtype,
        block_n=block_n,
        block_nnz=block_nnz,
        return_time=False,
        route=route,
    )

    _ACCEL.synchronize()
    t0 = time.perf_counter()
    _ = op()
    _ACCEL.synchronize()
    first_call_ms = (time.perf_counter() - t0) * 1000.0
    values, steady_ms = _benchmark_cuda_op(op, warmup=warmup, iters=iters)
    return values, steady_ms, first_call_ms


def _benchmark_spmm_coo_route(
    data,
    row,
    col,
    B,
    shape,
    warmup,
    iters,
    block_n,
    block_nnz,
    route,
    op="non",
    dense_layout="row",
):
    route = _normalize_spmm_coo_route(route)
    dense_layout = _normalize_dense_layout(dense_layout)
    run = lambda: _run_spmm_coo_route(
        data,
        row,
        col,
        B,
        shape,
        block_n=block_n,
        block_nnz=block_nnz,
        return_time=False,
        route=route,
        op=op,
        dense_layout=dense_layout,
    )
    _ACCEL.synchronize()
    t0 = time.perf_counter()
    _ = run()
    _ACCEL.synchronize()
    first_call_ms = (time.perf_counter() - t0) * 1000.0
    values, steady_ms = _benchmark_cuda_op(run, warmup=warmup, iters=iters)
    return values, steady_ms, first_call_ms


def _spmm_coo_pairwise_summary(candidate, reference, value_dtype):
    metrics = _spmm_validation_metrics(candidate, reference)
    atol, rtol = _spmm_coo_reference_tolerance(value_dtype)
    if candidate.numel() == 0:
        error_ratio = 0.0
    else:
        diff = torch.abs(candidate - reference)
        denom = atol + rtol * torch.abs(reference)
        error_ratio = float(torch.max(diff / denom).item())
    return {
        "match": torch.allclose(candidate, reference, atol=atol, rtol=rtol),
        "error_ratio": error_ratio,
        "max_abs_error": metrics["max_abs_error"],
        "max_relative_error": metrics["max_relative_error"],
        "sum_relative_error": metrics["sum_relative_error"],
    }


def benchmark_spmm_coo_case(
    n_rows=4096,
    n_cols=4096,
    nnz=65536,
    n_dense_cols=32,
    value_dtype=torch.float32,
    index_dtype=torch.int32,
    warmup=20,
    iters=200,
    block_n=None,
    block_nnz=None,
    run_cusparse=True,
    route="rowrun",
    compare_routes=False,
    op="non",
    dense_layout="row",
):
    """Benchmark native COO SpMM vs PyTorch COO sparse.mm and CuPy/cuSPARSE COO @ dense."""
    selected_route = _normalize_spmm_coo_route(route)
    dense_layout = _normalize_dense_layout(dense_layout)
    op_code = _normalize_spmm_coo_op(op)
    op_name = _spmm_coo_op_to_name(op_code)
    device = torch.device(_ACCEL_DEVICE_TYPE)
    data, row, col = _build_random_coo(
        n_rows, n_cols, nnz, value_dtype, index_dtype, device
    )
    shape = (n_rows, n_cols)
    b_rows = n_rows if _spmm_coo_op_transposes(op_code) else n_cols
    B = _materialize_dense_layout(
        _build_random_dense((b_rows, n_dense_cols), value_dtype, device),
        dense_layout,
    )
    effective_data, effective_row, effective_col, effective_shape = (
        _materialize_spmm_coo_op(
            data,
            row,
            col,
            shape,
            op_code,
        )
    )

    native_data, native_row, native_col, native_B, _, _, _ = _prepare_spmm_coo_inputs(
        effective_data,
        effective_row,
        effective_col,
        B,
        effective_shape,
        dense_layout=dense_layout,
    )
    (
        canonical_data,
        canonical_row,
        canonical_col,
        canonical_B,
        n_rows,
        n_cols,
        n_dense_cols,
        output_dtype,
        _,
    ) = _prepare_spmm_coo_canonical_prepared(
        native_data,
        native_row,
        native_col,
        native_B,
        n_rows,
        n_cols,
        native_B.shape[1],
        dense_layout=dense_layout,
    )
    launch = _resolve_spmm_coo_launch_config(
        n_dense_cols,
        canonical_data.numel(),
        block_n=block_n,
        block_nnz=block_nnz,
        device=canonical_data.device,
        value_dtype=canonical_data.dtype,
    )
    seg_starts = _seg_starts_from_sorted_rows(
        canonical_row, canonical_data.numel(), device
    )
    n_row_runs = int(seg_starts.numel()) - 1 if seg_starts is not None else 0
    cusparse_data, cusparse_row, cusparse_col = _coalesce_coo_entries(
        native_data,
        native_row,
        native_col,
        effective_shape,
    )
    cusparse_data, cusparse_row, cusparse_col = _sort_coo_lex_inplace(
        cusparse_data,
        cusparse_row,
        cusparse_col,
        effective_shape[1],
    )

    expected = _build_spmm_coo_pytorch_reference_from_canonical(
        canonical_data,
        canonical_row,
        canonical_col,
        canonical_B,
        effective_shape,
        output_dtype,
    )
    pytorch_coo = _build_torch_sparse_coo(
        native_data, native_row, native_col, effective_shape
    )
    pytorch_op = lambda: torch.sparse.mm(pytorch_coo, native_B)
    pytorch_format = "COO"
    pytorch_reason = None

    triton_C, triton_ms, triton_first_call_ms = _benchmark_spmm_coo_route(
        data,
        row,
        col,
        B,
        shape,
        warmup,
        iters,
        launch["block_n"],
        launch["block_nnz"],
        selected_route,
        op=op_name,
        dense_layout=dense_layout,
    )
    triton_summary = _spmm_coo_pairwise_summary(triton_C, expected, value_dtype)
    triton_match = triton_summary["match"]

    pytorch_values = expected
    pytorch_ms = None
    try:
        pytorch_values, pytorch_ms = _benchmark_cuda_op(
            pytorch_op, warmup=warmup, iters=iters
        )
    except Exception as exc:
        pytorch_reason = (
            str(exc) if pytorch_reason is None else f"{pytorch_reason}; timing: {exc}"
        )

    cusparse_ms = None
    cusparse_match = None
    cusparse_reason = None
    cusparse_values = None
    cusparse_summary = None
    _cupy_supported_dtypes = (
        torch.float32,
        torch.float64,
        torch.complex64,
        torch.complex128,
    )
    sparse_ref_backend, sparse_ref_reason = _spmm_coo_sparse_ref_backend(
        value_dtype, cusparse_row.dtype
    )
    if run_cusparse and sparse_ref_backend == "hipsparse":
        try:
            cusparse_values, cusparse_ms = _benchmark_prepared_cuda_op(
                lambda: _prepare_spmm_coo_ref_hipsparse(
                    cusparse_data, cusparse_row, cusparse_col, native_B, effective_shape
                ),
                _run_spmm_coo_ref_hipsparse_prepared,
                _destroy_spmm_coo_ref_hipsparse_prepared,
                warmup=warmup,
                iters=iters,
            )
            cusparse_summary = _spmm_coo_pairwise_summary(
                cusparse_values, expected, value_dtype
            )
            cusparse_match = cusparse_summary["match"]
        except Exception as exc:
            cusparse_reason = str(exc)
    elif run_cusparse and sparse_ref_backend is None:
        cusparse_reason = sparse_ref_reason or "vendor sparse baseline is unavailable"
    elif run_cusparse:
        if cp is None or cpx_sparse is None:
            cusparse_reason = sparse_ref_reason or "CuPy/cuSPARSE is not available"
        elif value_dtype not in _cupy_supported_dtypes:
            cusparse_reason = "float16/bfloat16 not supported by CuPy sparse; skipped"
        else:
            try:
                data_cp = _cupy_from_torch(cusparse_data)
                row_cp = _cupy_from_torch(cusparse_row.to(torch.int64))
                col_cp = _cupy_from_torch(cusparse_col.to(torch.int64))
                B_cp = _cupy_from_torch(native_B)
                A_coo = cpx_sparse.coo_matrix(
                    (data_cp, (row_cp, col_cp)), shape=effective_shape
                )
                # Native cuSPARSE COO SpMM; see _benchmark_spmm_coo_sparse_ref.
                A_coo.sum_duplicates()
                B_f = cp.asfortranarray(B_cp)
                cusparse_values_cp, cusparse_ms = _benchmark_cuda_op(
                    lambda: _cupy_cusparse.spmm(A_coo, B_f), warmup=warmup, iters=iters
                )
                cusparse_values = _torch_from_cupy(cusparse_values_cp)
                cusparse_summary = _spmm_coo_pairwise_summary(
                    cusparse_values, expected, value_dtype
                )
                cusparse_match = cusparse_summary["match"]
            except Exception as exc:
                cusparse_reason = str(exc)

    route_results = None
    parity = None
    route_samples = None
    if compare_routes:
        route_outputs = {selected_route: triton_C}
        route_results = {
            selected_route: {
                "route": selected_route,
                "ms": triton_ms,
                "first_call_ms": triton_first_call_ms,
                "match_reference": triton_summary["match"],
                "error_ratio": triton_summary["error_ratio"],
                "max_abs_error": triton_summary["max_abs_error"],
                "max_relative_error": triton_summary["max_relative_error"],
                "match_cusparse": (
                    None
                    if cusparse_values is None
                    else torch.allclose(
                        triton_C,
                        cusparse_values,
                        atol=_spmm_coo_reference_tolerance(value_dtype)[0],
                        rtol=_spmm_coo_reference_tolerance(value_dtype)[1],
                    )
                ),
                "error": None,
            }
        }

        for extra_route in ("rowrun", "atomic"):
            if extra_route in route_outputs:
                continue
            try:
                extra_values, extra_ms, extra_first_call_ms = _benchmark_spmm_coo_route(
                    data,
                    row,
                    col,
                    B,
                    shape,
                    warmup,
                    iters,
                    launch["block_n"],
                    launch["block_nnz"],
                    extra_route,
                    op=op_name,
                    dense_layout=dense_layout,
                )
                extra_summary = _spmm_coo_pairwise_summary(
                    extra_values, expected, value_dtype
                )
                route_outputs[extra_route] = extra_values
                route_results[extra_route] = {
                    "route": extra_route,
                    "ms": extra_ms,
                    "first_call_ms": extra_first_call_ms,
                    "match_reference": extra_summary["match"],
                    "error_ratio": extra_summary["error_ratio"],
                    "max_abs_error": extra_summary["max_abs_error"],
                    "max_relative_error": extra_summary["max_relative_error"],
                    "match_cusparse": (
                        None
                        if cusparse_values is None
                        else torch.allclose(
                            extra_values,
                            cusparse_values,
                            atol=_spmm_coo_reference_tolerance(value_dtype)[0],
                            rtol=_spmm_coo_reference_tolerance(value_dtype)[1],
                        )
                    ),
                    "error": None,
                }
            except Exception as exc:
                route_results[extra_route] = {
                    "route": extra_route,
                    "ms": None,
                    "first_call_ms": None,
                    "match_reference": False,
                    "error_ratio": None,
                    "max_abs_error": None,
                    "max_relative_error": None,
                    "match_cusparse": None,
                    "error": str(exc),
                }

        def _safe_parity(lhs, rhs):
            if lhs in route_outputs and rhs in route_outputs:
                return _spmm_coo_pairwise_summary(
                    route_outputs[lhs], route_outputs[rhs], value_dtype
                )
            return {
                "match": None,
                "error_ratio": None,
                "max_abs_error": None,
                "max_relative_error": None,
                "sum_relative_error": None,
            }

        parity = {
            "rowrun_vs_atomic": _safe_parity("rowrun", "atomic"),
        }
        route_samples = route_outputs
    triton_speedup_vs_pytorch = (
        pytorch_ms / triton_ms if (pytorch_ms is not None and triton_ms > 0) else None
    )
    triton_speedup_vs_cusparse = (
        cusparse_ms / triton_ms if (cusparse_ms is not None and triton_ms > 0) else None
    )
    threshold = _spmm_relative_threshold(value_dtype)
    return {
        "parameters": {
            "format": "coo",
            "internal_format": f"native-{selected_route}",
            "route": selected_route,
            "op": op_name,
            "dense_layout": dense_layout,
            "b_stride": tuple(int(v) for v in native_B.stride()),
            "c_stride": tuple(int(v) for v in triton_C.stride()),
            "output_layout": _dense_layout_name(triton_C),
            "compare_routes": bool(compare_routes),
            "n_rows": n_rows,
            "n_cols": n_cols,
            "nnz": nnz,
            "n_dense_cols": n_dense_cols,
            "value_dtype": str(value_dtype),
            "index_dtype": str(index_dtype),
            "warmup": warmup,
            "iters": iters,
            "block_n": launch["block_n"],
            "block_nnz": launch["block_nnz"],
            "required_nnz_tiles": launch["required_nnz_tiles"],
            "heuristic_warp_size": launch["heuristic_warp_size"],
            "heuristic_factor": launch["heuristic_factor"],
            "n_row_runs": n_row_runs,
            "run_cusparse": run_cusparse,
        },
        "performance": {
            "pytorch_ms": pytorch_ms,
            "triton_ms": triton_ms,
            "triton_first_call_ms": triton_first_call_ms,
            "cusparse_ms": cusparse_ms,
            "triton_speedup_vs_pytorch": triton_speedup_vs_pytorch,
            "triton_speedup_vs_cusparse": triton_speedup_vs_cusparse,
        },
        "verification": {
            "triton_match_reference": triton_match,
            "triton_match_pytorch": triton_match,
            "triton_max_error": triton_summary["max_abs_error"],
            "triton_max_abs_error": triton_summary["max_abs_error"],
            "triton_max_relative_error": triton_summary["max_relative_error"],
            "triton_sum_relative_error": triton_summary["sum_relative_error"],
            "triton_relative_threshold": threshold,
            "triton_strict_allclose_match": triton_match,
            "pytorch_match_reference": True,
            "pytorch_max_error": 0.0,
            "pytorch_max_abs_error": 0.0,
            "pytorch_max_relative_error": 0.0,
            "pytorch_sum_relative_error": 0.0,
            "pytorch_relative_threshold": threshold,
            "cusparse_match_reference": cusparse_match,
            "cusparse_match_pytorch": cusparse_match,
            "cusparse_max_error": (
                cusparse_summary["max_abs_error"]
                if cusparse_summary is not None
                else None
            ),
            "cusparse_max_abs_error": (
                cusparse_summary["max_abs_error"]
                if cusparse_summary is not None
                else None
            ),
            "cusparse_max_relative_error": (
                cusparse_summary["max_relative_error"]
                if cusparse_summary is not None
                else None
            ),
            "cusparse_sum_relative_error": (
                cusparse_summary["sum_relative_error"]
                if cusparse_summary is not None
                else None
            ),
            "cusparse_relative_threshold": threshold,
            "cusparse_strict_allclose_match": cusparse_match,
        },
        "backend_status": {
            "pytorch_unavailable_reason": pytorch_reason,
            "pytorch_sparse_format": pytorch_format,
            "cusparse_unavailable_reason": cusparse_reason,
            "flagsparse_internal_route": f"coo-native-{selected_route}",
        },
        "samples": {
            "pytorch": pytorch_values,
            "triton": triton_C,
            "reference": expected,
            "cusparse": cusparse_values,
        },
        "route_results": route_results,
        "parity": parity,
        "route_samples": route_samples,
    }


def comprehensive_spmm_coo_test(
    n_rows=4096,
    n_cols=4096,
    nnz=65536,
    n_dense_cols=32,
    dtype=torch.float32,
    index_dtype=torch.int32,
    warmup=20,
    iters=200,
    block_n=None,
    block_nnz=256,
    run_cusparse=True,
    op="non",
    dense_layout="row",
):
    """Full COO SpMM benchmark entry for one configuration."""
    return benchmark_spmm_coo_case(
        n_rows=n_rows,
        n_cols=n_cols,
        nnz=nnz,
        n_dense_cols=n_dense_cols,
        value_dtype=dtype,
        index_dtype=index_dtype,
        warmup=warmup,
        iters=iters,
        block_n=block_n,
        block_nnz=block_nnz,
        run_cusparse=run_cusparse,
        op=op,
        dense_layout=dense_layout,
    )
