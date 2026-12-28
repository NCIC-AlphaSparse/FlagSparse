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

"""CSR SDDMM kernels and helpers."""

import ctypes
import math

from ._common import *

SUPPORTED_SDDMM_VALUE_DTYPES = (torch.float32, torch.float64, torch.float16, torch.complex64)


# Stored entries per chunk in the Ascend SDDMM fallback (see flagsparse_sddmm_csr).
_ASCEND_SDDMM_CHUNK_NNZ = 1 << 20


def _ascend_sddmm_dot(x, y, rows, cols):
    if not _is_complex_dtype(x.dtype):
        x_rows = x.index_select(0, rows)
        y_rows = y.index_select(0, cols)
        if x.dtype == torch.float16:
            x_rows, y_rows = x_rows.float(), y_rows.float()
        return (x_rows * y_rows).sum(dim=1)
    x_pair = torch.view_as_real(x).index_select(0, rows)
    y_pair = torch.view_as_real(y).index_select(0, cols)
    real = (x_pair[..., 0] * y_pair[..., 0] - x_pair[..., 1] * y_pair[..., 1]).sum(dim=1)
    imag = (x_pair[..., 0] * y_pair[..., 1] + x_pair[..., 1] * y_pair[..., 0]).sum(dim=1)
    return torch.view_as_complex(torch.stack((real, imag), dim=-1))


def _ascend_csr_row_ids(indptr, n_rows):
    """Per-nonzero row index for the Ascend fallbacks.

    Deliberately not ``_build_row_ids``: that is a Triton kernel, and Ascend 910B cannot
    lower it -- which is why these fallbacks exist at all.
    """
    return _csr_row_ids_torch(indptr, n_rows)


SUPPORTED_SDDMM_DIAGNOSTIC_VARIANTS = ("baseline", "acc64", "acc64_out64", "altreduce")


def _hipsparse_sddmm_csr_skip_reason(value_dtype, index_dtype):
    if not _is_rocm_runtime():
        return "hipSPARSE SDDMM reference requires a ROCm runtime"
    unavailable_reason = _hipsparse_unavailable_reason()
    if unavailable_reason is not None:
        return unavailable_reason
    required_symbols = (
        "hipsparseCreate",
        "hipsparseDestroy",
        "hipsparseCreateCsr",
        "hipsparseCreateDnMat",
        "hipsparseDestroyDnMat",
        "hipsparseDestroySpMat",
        "hipsparseSDDMM_bufferSize",
        "hipsparseSDDMM_preprocess",
        "hipsparseSDDMM",
    )
    for symbol in required_symbols:
        if not hasattr(hipsparse, symbol):
            return f"hipSPARSE binding does not expose {symbol}"
    try:
        _hipsparse_value_type(value_dtype)
        _hipsparse_index_type(index_dtype, "hipSPARSE CSR SDDMM")
        _hipsparse_spmm_order("row", "hipSPARSE CSR SDDMM")
        _hipsparse_sddmm_algorithm()
    except Exception as exc:
        return str(exc)
    return None


def _sddmm_csr_sparse_ref_backend(value_dtype, index_dtype):
    vendor = _expected_vendor_sparse_backend()
    if vendor == "hipsparse":
        reason = _hipsparse_sddmm_csr_skip_reason(value_dtype, index_dtype)
        if reason is None:
            return "hipsparse", None
        return None, reason
    if vendor == "cupy_cusparse":
        if _is_iluvatar_runtime():
            # CoreX has no verified SDDMM entry point, and the benchmark's "cusparse"
            # column for this operator is torch.sparse.sampled_addmm, which cannot be
            # trusted on BI-V150 (torch's CSR SpMV/SpMM silently return zeros there).
            # No baseline; the runner's scaled H800 baseline supplies the speedup.
            return None, "CoreX has no verified CSR SDDMM baseline"
        return "cupy_cusparse", None
    if vendor in ("ops_sparse", "torch") and _is_ascend_runtime():
        if value_dtype not in (torch.float16, torch.bfloat16, torch.float32):
            return None, f"PyTorch-NPU SDDMM fallback does not support {value_dtype}"
        if index_dtype != torch.int32:
            return None, "PyTorch-NPU SDDMM fallback requires int32 CSR indices"
        return "torch_npu", "ops-sparse bridge unavailable; using PyTorch-NPU dense matmul gather"
    return (
        None,
        f"{_sparse_backend_label(vendor)} CSR SDDMM baseline is not wired for this runner",
    )


def _prepare_sddmm_csr_ref_hipsparse(
    indices,
    indptr,
    shape,
    x,
    y,
    data_in,
    alpha=1.0,
    beta=0.0,
):
    skip_reason = _hipsparse_sddmm_csr_skip_reason(x.dtype, indices.dtype)
    if skip_reason is not None:
        raise RuntimeError(skip_reason)
    if not all(torch.is_tensor(t) for t in (indices, indptr, x, y, data_in)):
        raise TypeError("indices, indptr, x, y, data_in must all be torch.Tensor")
    if not all(_is_accel_tensor(t) for t in (indices, indptr, x, y, data_in)):
        raise ValueError("indices, indptr, x, y, data_in must all be accelerator tensors")
    if not all(t.device == indices.device for t in (indptr, x, y, data_in)):
        raise ValueError("indices, indptr, x, y, data_in must be on the same device")
    if indices.dtype != indptr.dtype:
        raise ValueError("hipSPARSE CSR SDDMM requires indices/indptr to share dtype")
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError("x and y must be 2D dense matrices")
    n_rows, n_cols = int(shape[0]), int(shape[1])
    if x.shape[0] != n_rows or y.shape[0] != n_cols or x.shape[1] != y.shape[1]:
        raise ValueError("x/y shapes must match CSR SDDMM shape and K dimension")
    if data_in.ndim != 1 or data_in.numel() != indices.numel():
        raise ValueError("data_in must be a 1D tensor with one value per CSR nonzero")

    indices = indices.contiguous()
    indptr = indptr.contiguous()
    x = x.contiguous()
    y = y.contiguous()
    values = data_in.contiguous().clone() if float(beta) != 0.0 else torch.zeros_like(data_in)

    if values.numel() == 0:
        return {
            "backend": "hipsparse",
            "format": "csr",
            "buffer_size": 0,
            "values": values,
            "empty": True,
        }

    handle = None
    spmat = None
    matx = None
    maty = None
    workspace = 0
    workspace_allocated = False
    try:
        handle = _hip_check_result(hipsparse.hipsparseCreate(), "hipsparseCreate")
        ptr_type = type(handle)
        spmat = ptr_type()
        matx = ptr_type()
        maty = ptr_type()

        value_type = _hipsparse_value_type(values.dtype)
        index_type = _hipsparse_index_type(indices.dtype, "hipSPARSE CSR SDDMM")
        index_base = _hipsparse_lookup(
            "hipsparseIndexBase_t", ("HIPSPARSE_INDEX_BASE_ZERO",)
        )
        order = _hipsparse_spmm_order("row", "hipSPARSE CSR SDDMM")
        op_non = _hipsparse_spmm_operation("non", "hipSPARSE CSR SDDMM")
        op_trans = _hipsparse_spmm_operation("trans", "hipSPARSE CSR SDDMM")
        alg = _hipsparse_sddmm_algorithm()
        alpha_scalar = _hipsparse_scalar(values.dtype, float(alpha), 0.0)
        beta_scalar = _hipsparse_scalar(values.dtype, float(beta), 0.0)
        k_dim = int(x.shape[1])

        created_spmat = _hipsparse_create_csr_descriptor(
            spmat.createRef(),
            n_rows,
            n_cols,
            int(indices.numel()),
            HipPointer.fromObj(indptr.data_ptr()),
            HipPointer.fromObj(indices.data_ptr()),
            HipPointer.fromObj(values.data_ptr()),
            index_type,
            index_type,
            index_base,
            value_type,
        )
        if created_spmat is not None:
            spmat = created_spmat
        _hipsparse_create_dnmat_descriptor(
            matx.createRef(),
            n_rows,
            k_dim,
            k_dim,
            HipPointer.fromObj(x.data_ptr()),
            value_type,
            order,
        )
        _hipsparse_create_dnmat_descriptor(
            maty.createRef(),
            n_cols,
            k_dim,
            k_dim,
            HipPointer.fromObj(y.data_ptr()),
            value_type,
            order,
        )

        size_out = ctypes.c_size_t()
        _hip_check_result(
            hipsparse.hipsparseSDDMM_bufferSize(
                handle,
                op_non,
                op_trans,
                alpha_scalar,
                matx,
                maty,
                beta_scalar,
                spmat,
                value_type,
                alg,
                size_out,
            ),
            "hipsparseSDDMM_bufferSize",
        )
        buffer_size = int(size_out.value)
        if buffer_size > 0:
            workspace = _hip_check_result(hip.hipMalloc(buffer_size), "hipMalloc")
            workspace_allocated = True
        _hip_check_result(
            hipsparse.hipsparseSDDMM_preprocess(
                handle,
                op_non,
                op_trans,
                alpha_scalar,
                matx,
                maty,
                beta_scalar,
                spmat,
                value_type,
                alg,
                workspace,
            ),
            "hipsparseSDDMM_preprocess",
        )
        return {
            "backend": "hipsparse",
            "format": "csr",
            "handle": handle,
            "spmat": spmat,
            "matx": matx,
            "maty": maty,
            "workspace": workspace,
            "workspace_allocated": workspace_allocated,
            "op_a": op_non,
            "op_b": op_trans,
            "alpha": alpha_scalar,
            "beta": beta_scalar,
            "value_type": value_type,
            "alg": alg,
            "values": values,
            "buffer_size": buffer_size,
            "empty": False,
        }
    except Exception:
        _destroy_sddmm_csr_ref_hipsparse_prepared(
            {
                "handle": handle,
                "spmat": spmat,
                "matx": matx,
                "maty": maty,
                "workspace": workspace,
                "workspace_allocated": workspace_allocated,
            }
        )
        raise


def _hipsparse_sddmm_csr_index_arrays(indices, indptr):
    """Return CSR indices compatible with the hipSPARSE generic descriptor.

    The FlagSparse SDDMM path accepts a 64-bit row-offset array with 32-bit column
    indices.  hipSPARSE's generic CSR SDDMM descriptor, however, needs both index
    arrays to use the same width.  Keep this conversion in the vendor setup path so
    it is excluded from the timed SDDMM calls and does not change the native input.
    """
    if indices.dtype == indptr.dtype:
        return indices, indptr
    if indices.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            "hipSPARSE CSR SDDMM requires int32 or int64 CSR indices, got "
            f"{indices.dtype}"
        )
    if indptr.numel() and (
        int(indptr.min().item()) < torch.iinfo(indices.dtype).min
        or int(indptr.max().item()) > torch.iinfo(indices.dtype).max
    ):
        raise ValueError(
            f"hipSPARSE CSR SDDMM cannot convert indptr from {indptr.dtype} "
            f"to {indices.dtype} without overflow"
        )
    return indices, indptr.to(dtype=indices.dtype).contiguous()


def _run_sddmm_csr_ref_hipsparse_prepared(state):
    if state.get("empty"):
        return state["values"]
    _hip_check_result(
        hipsparse.hipsparseSDDMM(
            state["handle"],
            state["op_a"],
            state["op_b"],
            state["alpha"],
            state["matx"],
            state["maty"],
            state["beta"],
            state["spmat"],
            state["value_type"],
            state["alg"],
            state["workspace"],
        ),
        "hipsparseSDDMM",
    )
    return state["values"]


def _destroy_sddmm_csr_ref_hipsparse_prepared(state):
    for key, destroy_name in (
        ("maty", "hipsparseDestroyDnMat"),
        ("matx", "hipsparseDestroyDnMat"),
        ("spmat", "hipsparseDestroySpMat"),
    ):
        obj = state.get(key)
        if obj is not None:
            try:
                _hip_check_result(getattr(hipsparse, destroy_name)(obj), destroy_name)
            except Exception:
                pass
    if state.get("workspace_allocated") and state.get("workspace"):
        try:
            _hip_check_result(hip.hipFree(state["workspace"]), "hipFree")
        except Exception:
            pass
    handle = state.get("handle")
    if handle is not None:
        try:
            _hip_check_result(hipsparse.hipsparseDestroy(handle), "hipsparseDestroy")
        except Exception:
            pass


def _benchmark_sddmm_csr_sparse_ref(
    indices,
    indptr,
    shape,
    x,
    y,
    data_in,
    alpha,
    beta,
    warmup,
    iters,
):
    backend, reason = _sddmm_csr_sparse_ref_backend(x.dtype, indices.dtype)
    result = {"backend": backend, "values": None, "ms": None, "reason": reason}
    if backend is None:
        return result
    if backend != "hipsparse":
        if backend == "torch_npu":
            try:
                row_ids = _ascend_csr_row_ids(indptr, int(shape[0]))
                values = data_in.clone() if float(beta) != 0.0 else torch.zeros_like(data_in)

                def fn():
                    values.copy_(
                        float(alpha) * (x[row_ids] * y[indices.to(torch.int64)]).sum(dim=1)
                        + float(beta) * (data_in if float(beta) != 0.0 else 0.0)
                    )
                    return values

                values, ms = _benchmark_cuda_op(fn, warmup, iters)
                result["values"] = values
                result["ms"] = ms
                result["reason"] = "ops-sparse bridge unavailable; PyTorch-NPU fallback"
                return result
            except Exception as exc:
                result["reason"] = f"PyTorch-NPU SDDMM fallback unavailable: {exc}"
                return result
        result["reason"] = "CUDA cuSPARSE SDDMM baseline is implemented in the benchmark runner"
        return result
    try:
        vendor_indices, vendor_indptr = _hipsparse_sddmm_csr_index_arrays(indices, indptr)
    except Exception as exc:
        result["reason"] = str(exc)
        return result
    values, ms = _benchmark_prepared_cuda_op(
        lambda: _prepare_sddmm_csr_ref_hipsparse(
            vendor_indices,
            vendor_indptr,
            shape,
            x,
            y,
            data_in,
            alpha=alpha,
            beta=beta,
        ),
        _run_sddmm_csr_ref_hipsparse_prepared,
        _destroy_sddmm_csr_ref_hipsparse_prepared,
        warmup=warmup,
        iters=iters,
    )
    result["values"] = values
    result["ms"] = ms
    result["reason"] = None
    return result


class SDDMMPrepared:
    """Prepared CSR pattern metadata for SDDMM."""

    __slots__ = (
        "indices",
        "indptr",
        "shape",
        "n_rows",
        "n_cols",
        "nnz",
        "row_ids",
        "block_k",
        "num_warps",
    )

    def __init__(self, indices, indptr, shape, row_ids, block_k, num_warps):
        self.indices = indices
        self.indptr = indptr
        self.shape = (int(shape[0]), int(shape[1]))
        self.n_rows = self.shape[0]
        self.n_cols = self.shape[1]
        self.nnz = int(indices.numel())
        self.row_ids = row_ids
        self.block_k = int(block_k)
        self.num_warps = int(num_warps)


def _resolve_sddmm_launch_config(k, mean_row_len=None, value_dtype=None):
    """Return (block_p, block_k, num_warps) for the nnz-parallel SDDMM kernel.

    Tuned on sm_120 over 14 matrices x k in {32, 64, 128, 256}. BLOCK_K=32 is
    fastest at every k: the kernel is bound by the gathered ``y`` traffic rather
    than by the reduction, so a wider k tile buys nothing and only costs occupancy
    (the previous BLOCK_K=64 at k>=64 cost up to 1.6x on long-row matrices).

    BLOCK_P depends on the pattern -- long rows amortise a wide block, short rows
    just pay for its masked tail -- and on the value dtype: fp64 doubles the
    register footprint of the [BLOCK_P, BLOCK_K] tiles, and a wide block then
    *regresses* by up to 28%, so fp64 always takes the narrow config.

    BI-V150/CoreX is an exception to the NVIDIA profile. A complete 10-matrix,
    K={32,64,128,256} sweep found 64/16/4 within 1% of the per-case optimum and
    2.36x faster geometrically than the NVIDIA defaults. In particular, CoreX
    makes the 512-wide long-row tile markedly slower.
    """
    if _is_iluvatar_runtime() and value_dtype == torch.float32:
        return 64, 16, 4

    # MACA's complex lowering has a substantially higher register and address
    # calculation cost than its real path.  The narrower tile keeps enough
    # resident programs to hide the gathered CSR loads on C550.  This branch is
    # intentionally runtime-local; CUDA/ROCm retain their measured profiles.
    if _is_maca_runtime() and value_dtype == torch.complex64:
        return 16, 16, 2

    block_k = 32 if k >= 32 else max(1, triton.next_power_of_2(int(k)))
    if (
        value_dtype != torch.float64
        and mean_row_len is not None
        and mean_row_len >= 16.0
    ):
        return 512, block_k, 4
    return 64, block_k, 8


@triton.jit
def _sddmm_csr_validation_kernel(
    indices_ptr,
    indptr_ptr,
    block_flags_ptr,
    nnz,
    n_rows,
    n_cols,
    limit,
    BLOCK: tl.constexpr,
):
    """Mark blocks containing a CSR structural violation."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < limit
    ptr_mask = mask & (offs <= n_rows)
    ptr = tl.load(indptr_ptr + offs, mask=ptr_mask, other=0)
    next_ptr = tl.load(indptr_ptr + offs + 1, mask=mask & (offs < n_rows), other=0)
    cols = tl.load(indices_ptr + offs, mask=mask & (offs < nnz), other=0)

    bad = ((offs == 0) & (ptr != 0)) | ((offs == n_rows) & (ptr != nnz))
    bad |= (offs < n_rows) & (ptr > next_ptr)
    bad |= (offs < nnz) & ((cols < 0) | (cols >= n_cols))
    tl.store(block_flags_ptr + pid, tl.sum(bad.to(tl.int32), axis=0))


def _iluvatar_sddmm_csr_pattern_is_valid(indices, indptr, n_rows, n_cols, nnz):
    """Fast valid-input check; detailed generic checks handle error reporting."""
    limit = max(nnz, n_rows + 1)
    blocks = triton.cdiv(limit, 256)
    flags = torch.empty(blocks, dtype=torch.int32, device=indices.device)
    _sddmm_csr_validation_kernel[(blocks,)](
        indices,
        indptr,
        flags,
        nnz,
        n_rows,
        n_cols,
        limit,
        BLOCK=256,
        num_warps=4,
    )
    return not bool(torch.any(flags != 0).item())


@triton.jit
def _ascend_sddmm_pack_kernel(source, target, size, offset,
                             SHAPE: tl.constexpr, STRIDES: tl.constexpr,
                             COMPONENTS: tl.constexpr, NEGATE: tl.constexpr,
                             BLOCK: tl.constexpr):
    lane = offset + (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    remaining = lane
    address = tl.full((BLOCK,), 0, tl.int64)
    for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
        address += remaining % SHAPE[axis] * STRIDES[axis]
        remaining //= SHAPE[axis]
    for component in tl.static_range(COMPONENTS):
        value = tl.load(source + COMPONENTS * address + component, lane < size, 0)
        if NEGATE:
            value = -value
        tl.store(target + COMPONENTS * lane + component, value, lane < size)


def _ascend_sddmm_pack(tensor, dtype=None):
    result = torch.empty(tensor.numel(), dtype=dtype or tensor.dtype, device=tensor.device)
    physical, negate = _ascend_physical_without_neg(tensor)
    if tensor.is_complex():
        source = torch.view_as_real(physical.conj() if physical.is_conj() else physical)
        target = torch.view_as_real(result)
    else:
        source, target = physical, result
    block = 256
    chunk = block * 65535
    for start in range(0, tensor.numel(), chunk):
        _ascend_sddmm_pack_kernel[(triton.cdiv(min(chunk, tensor.numel() - start), block),)](
            source, target, tensor.numel(), start, SHAPE=tensor.shape, STRIDES=tensor.stride(),
            COMPONENTS=2 if tensor.is_complex() else 1, NEGATE=negate, BLOCK=block,
        )
    return result.conj() if tensor.is_conj() else result


@triton.jit
def _ascend_sddmm_validate_kernel(indices, indptr, flags, nnz, n_rows, n_cols, offset,
                                  BLOCK: tl.constexpr, WIDE: tl.constexpr):
    program = tl.program_id(0)
    local = program * BLOCK + tl.arange(0, BLOCK)
    lane = offset + (local.to(tl.int64) if WIDE else local)
    ptr = tl.load(indptr + lane, lane <= n_rows, 0)
    ptr_next = tl.load(indptr + lane + 1, lane < n_rows, 0)
    column = tl.load(indices + lane, lane < nnz, 0)
    first = tl.max(((lane == 0) & (ptr != 0)).to(tl.int32), 0)
    last = tl.max(((lane == n_rows) & (ptr != nnz)).to(tl.int32), 0)
    order = tl.max(((lane < n_rows) & (ptr > ptr_next)).to(tl.int32), 0)
    bounds = tl.max(((lane < nnz) & ((column < 0) | (column >= n_cols))).to(tl.int32), 0)
    tl.store(flags + program, first | (last << 1) | (order << 2) | (bounds << 3))


def _validate_ascend_sddmm_pattern(indices, indptr, n_rows, n_cols):
    nnz = indices.numel()
    size = max(nnz, n_rows + 1)
    block = 512
    chunk = block * 65535
    errors = 0
    for start in range(0, size, chunk):
        programs = triton.cdiv(min(chunk, size - start), block)
        flags = torch.empty(programs, dtype=torch.int32, device=indices.device)
        _ascend_sddmm_validate_kernel[(programs,)](
            indices, indptr, flags, nnz, n_rows, n_cols, start,
            BLOCK=block, WIDE=size > 2**31 - block,
        )
        for flag in flags.tolist():
            errors |= flag
    if errors & 1:
        raise ValueError("indptr[0] must be 0")
    if errors & 2:
        raise ValueError(f"indptr[-1] must equal nnz={nnz}")
    if errors & 4:
        raise ValueError("indptr must be nondecreasing")
    if errors & 8:
        raise IndexError("indices out of range for shape[1]")


def _prepare_sddmm_csr_pattern(indices, indptr, shape, validate=True):
    if len(shape) != 2:
        raise ValueError("shape must be a 2-tuple")
    if indices.ndim != 1 or indptr.ndim != 1:
        raise ValueError("indices and indptr must be 1D tensors")
    n_rows, n_cols = int(shape[0]), int(shape[1])
    if n_rows < 0 or n_cols < 0:
        raise ValueError("shape dimensions must be non-negative")
    if indptr.numel() != n_rows + 1:
        raise ValueError(
            f"indptr length must be n_rows+1={n_rows + 1}, got {indptr.numel()}"
        )
    if not _is_accel_tensor(indices) or not _is_accel_tensor(indptr):
        raise ValueError("indices and indptr must be CUDA tensors")
    if indices.dtype != torch.int32 and not (_is_ascend_runtime() and indices.dtype == torch.int64):
        raise TypeError("indices dtype must be torch.int32")
    if indptr.dtype not in (torch.int32, torch.int64):
        raise TypeError("indptr dtype must be torch.int32 or torch.int64")

    if _is_ascend_runtime() and indices.device.type == "npu":
        if indices.device != indptr.device:
            raise ValueError("indices and indptr must be on the same device")
        if not indices.is_contiguous() or indices.is_neg():
            indices = _ascend_sddmm_pack(indices)
        if indptr.dtype != torch.int64 or not indptr.is_contiguous() or indptr.is_neg():
            indptr = _ascend_sddmm_pack(indptr, torch.int64)
        if validate:
            _validate_ascend_sddmm_pattern(indices, indptr, n_rows, n_cols)
        return indices, indptr, (n_rows, n_cols)

    indptr64 = indptr.to(torch.int64).contiguous()
    indices = indices.contiguous()
    nnz = int(indices.numel())

    # These structural checks cost ~0.09ms -- about 45% of prepare, and prepare in
    # turn can exceed the SDDMM kernel it prepares for. The cost is per-launch
    # overhead across the ~8 small reductions below, essentially independent of nnz;
    # it is *not* host-sync latency, so batching the ``.item()`` calls into one
    # transfer does not help (measured slightly slower: a torch.stack adds a launch,
    # and any(<0)|any(>=n) is one more kernel than min+max). Skipping the checks is
    # the only thing that removes the cost -- hence ``validate`` on the public entry
    # points. cuSPARSE performs no equivalent input validation.
    if not validate:
        return indices, indptr64, (n_rows, n_cols)
    if _is_iluvatar_runtime() and _iluvatar_sddmm_csr_pattern_is_valid(
        indices, indptr64, n_rows, n_cols, nnz
    ):
        return indices, indptr64, (n_rows, n_cols)
    if indptr64.numel() > 0 and int(indptr64[0].item()) != 0:
        raise ValueError("indptr[0] must be 0")
    if indptr64.numel() > 0 and int(indptr64[-1].item()) != nnz:
        raise ValueError(f"indptr[-1] must equal nnz={nnz}")
    if indptr64.numel() > 1 and bool(torch.any(indptr64[1:] < indptr64[:-1]).item()):
        raise ValueError("indptr must be nondecreasing")
    if nnz > 0:
        min_col = int(indices.min().item())
        max_col = int(indices.max().item())
        if min_col < 0 or max_col >= n_cols:
            raise IndexError("indices out of range for shape[1]")
    return indices, indptr64, (n_rows, n_cols)


@triton.jit
def _row_ids_kernel(
    indptr_ptr,
    row_ids_ptr,
    n_rows,
    nnz,
    BLOCK: tl.constexpr,
    STEPS: tl.constexpr,
):
    """row_ids[p] = the row owning nonzero p, by binary search over indptr."""
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < nnz
    # Invariant: indptr[lo] <= offs < indptr[hi], maintained because indptr[0] == 0
    # and indptr[n_rows] == nnz > offs. Converges to lo = the largest row index with
    # indptr[lo] <= offs, which is the owning row even when rows are empty (an empty
    # row shares its offset with the next row, and the *largest* such index wins).
    # Once hi == lo + 1 the update is idempotent, so surplus steps are harmless.
    lo = tl.zeros([BLOCK], dtype=tl.int32)
    hi = tl.full([BLOCK], n_rows, tl.int32)
    for _ in tl.static_range(STEPS):
        mid = (lo + hi) // 2
        v = tl.load(indptr_ptr + mid, mask=mask, other=0)
        take = v <= offs
        lo = tl.where(take, mid, lo)
        hi = tl.where(take, hi, mid)
    tl.store(row_ids_ptr + offs, lo, mask=mask)


def _build_row_ids(indptr, nnz):
    """Expand indptr to a per-nonzero row index.

    A binary-search kernel rather than ``repeat_interleave``: it is one launch
    instead of the arange/diff/interleave chain and measures 2.4-5.5x faster
    (bit-identical output, empty rows included). prepare is launch-overhead bound,
    so collapsing the chain is what matters, not the O(nnz) write itself. ``nnz`` is
    passed in rather than read from ``indptr[-1]``, which would cost a host sync.
    """
    n_rows = int(indptr.numel()) - 1
    if n_rows <= 0 or nnz == 0:
        return torch.empty(max(0, nnz), dtype=torch.int32, device=indptr.device)
    row_ids = torch.empty(nnz, dtype=torch.int32, device=indptr.device)
    block = 1024
    steps = max(1, math.ceil(math.log2(max(2, n_rows))))
    _row_ids_kernel[(triton.cdiv(nnz, block),)](
        indptr, row_ids, n_rows, nnz, BLOCK=block, STEPS=steps, num_warps=4
    )
    return row_ids


@triton.jit
def _ascend_sddmm_row_ids_kernel(indptr, row_ids, nnz, n_rows, offset, steps, stride,
                               BLOCK: tl.constexpr, INDEX: tl.constexpr, NEGATE: tl.constexpr):
    entry = offset + (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(INDEX)
    low = tl.full((BLOCK,), 0, INDEX)
    high = tl.full((BLOCK,), n_rows, INDEX)
    for step in range(steps):
        middle = low + ((high - low) >> 1)
        pointer = tl.load(indptr + middle * stride).to(INDEX)
        if NEGATE:
            pointer = -pointer
        at_or_before = pointer <= entry
        low = tl.where(at_or_before, middle, low)
        high = tl.where(at_or_before, high, middle)
    tl.store(row_ids + entry, low, entry < nnz)


def _ascend_sddmm_row_ids(indptr, nnz, n_rows, *, dtype=None):
    block = 1024
    stride = indptr.stride(0)
    wide = nnz > 2**31 - block or n_rows * max(1, stride) >= 2**31
    result = torch.empty(nnz, dtype=dtype or (torch.int64 if wide else torch.int32), device=indptr.device)
    indptr, negate = _ascend_physical_without_neg(indptr)
    chunk = block * 65535
    for start in range(0, nnz, chunk):
        grid = (triton.cdiv(min(chunk, nnz - start), block),)
        _ascend_sddmm_row_ids_kernel[grid](
            indptr, result, nnz, n_rows, start, max(1, n_rows.bit_length()), stride,
            BLOCK=block, INDEX=tl.int64 if wide else tl.int32, NEGATE=negate,
        )
    return result


def prepare_sddmm_csr(indices, indptr, shape, k_hint=64, validate=True):
    """Build reusable SDDMM pattern metadata.

    ``validate=False`` skips the O(nnz) structural checks on the CSR pattern (~45%
    of this call). Use it only for a pattern already known to be well-formed --
    an out-of-range column index then reads out of bounds instead of raising.
    """
    indices, indptr, shape = _prepare_sddmm_csr_pattern(
        indices, indptr, shape, validate=validate
    )
    if _is_ascend_runtime():
        if indptr.device.type == "npu":
            row_ids = _ascend_sddmm_row_ids(indptr, int(indices.numel()), int(shape[0]))
        else:
            row_ids = _ascend_csr_row_ids(indptr, int(shape[0]))
    else:
        row_ids = _build_row_ids(indptr, int(indices.numel()))
    mean_row_len = int(indices.numel()) / shape[0] if shape[0] > 0 else None
    _, block_k, num_warps = _resolve_sddmm_launch_config(
        int(k_hint), mean_row_len=mean_row_len
    )
    return SDDMMPrepared(
        indices=indices,
        indptr=indptr,
        shape=shape,
        row_ids=row_ids,
        block_k=block_k,
        num_warps=num_warps,
    )


@triton.jit
def _sddmm_csr_real_kernel(
    indices_ptr,
    row_ids_ptr,
    x_ptr,
    y_ptr,
    in_ptr,
    out_ptr,
    nnz,
    k_dim,
    stride_xm,
    stride_xk,
    stride_ym,
    stride_yk,
    alpha,
    beta,
    HAS_IN: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_K: tl.constexpr,
    ACC_DTYPE: tl.constexpr,
    WIDE: tl.constexpr = False,
    NEG_X: tl.constexpr = False,
    NEG_Y: tl.constexpr = False,
    NEG_DATA: tl.constexpr = False,
    NEG_OUT: tl.constexpr = False,
    STRIDE_DATA: tl.constexpr = 1,
    STRIDE_OUT: tl.constexpr = 1,
):
    pid = tl.program_id(0)
    offs_p = pid * BLOCK_P + tl.arange(0, BLOCK_P)
    mask_p = offs_p < nnz

    rows = tl.load(row_ids_ptr + offs_p, mask=mask_p, other=0)
    cols = tl.load(indices_ptr + offs_p, mask=mask_p, other=0)
    if WIDE:
        rows, cols = rows.to(tl.int64), cols.to(tl.int64)
    acc = tl.zeros([BLOCK_P], dtype=ACC_DTYPE)

    for k0 in tl.range(0, k_dim, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        if WIDE:
            offs_k = offs_k.to(tl.int64)
        mask_k = offs_k < k_dim
        x_ptrs = x_ptr + rows[:, None] * stride_xm + offs_k[None, :] * stride_xk
        y_ptrs = y_ptr + cols[:, None] * stride_ym + offs_k[None, :] * stride_yk
        xy_mask = mask_p[:, None] & mask_k[None, :]
        x_vals = tl.load(x_ptrs, mask=xy_mask, other=0.0)
        y_vals = tl.load(y_ptrs, mask=xy_mask, other=0.0)
        if NEG_X:
            x_vals = -x_vals
        if NEG_Y:
            y_vals = -y_vals
        acc += tl.sum(x_vals.to(ACC_DTYPE) * y_vals.to(ACC_DTYPE), axis=1)

    out_vals = acc * alpha
    position = offs_p.to(tl.int64) if WIDE else offs_p
    if HAS_IN:
        in_vals = tl.load(in_ptr + position * STRIDE_DATA, mask=mask_p, other=0.0).to(ACC_DTYPE)
        if NEG_DATA:
            in_vals = -in_vals
        out_vals += in_vals * beta
    if NEG_OUT:
        out_vals = -out_vals
    tl.store(out_ptr + position * STRIDE_OUT, out_vals, mask=mask_p)


@triton.jit
def _sddmm_csr_real_kernel_altreduce(
    indices_ptr,
    row_ids_ptr,
    x_ptr,
    y_ptr,
    in_ptr,
    out_ptr,
    nnz,
    k_dim,
    stride_xm,
    stride_xk,
    stride_ym,
    stride_yk,
    alpha,
    beta,
    HAS_IN: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_K: tl.constexpr,
    ACC_DTYPE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_p = pid * BLOCK_P + tl.arange(0, BLOCK_P)
    mask_p = offs_p < nnz

    rows = tl.load(row_ids_ptr + offs_p, mask=mask_p, other=0)
    cols = tl.load(indices_ptr + offs_p, mask=mask_p, other=0)
    acc = tl.zeros([BLOCK_P], dtype=ACC_DTYPE)

    for k0 in tl.range(0, k_dim, BLOCK_K):
        for kk in tl.static_range(0, BLOCK_K):
            k_idx = k0 + kk
            valid_k = k_idx < k_dim
            x_vals = tl.load(
                x_ptr + rows * stride_xm + k_idx * stride_xk,
                mask=mask_p & valid_k,
                other=0.0,
            )
            y_vals = tl.load(
                y_ptr + cols * stride_ym + k_idx * stride_yk,
                mask=mask_p & valid_k,
                other=0.0,
            )
            acc += x_vals.to(ACC_DTYPE) * y_vals.to(ACC_DTYPE)

    out_vals = acc * alpha
    if HAS_IN:
        in_vals = tl.load(in_ptr + offs_p, mask=mask_p, other=0.0).to(ACC_DTYPE)
        out_vals += in_vals * beta
    tl.store(out_ptr + offs_p, out_vals, mask=mask_p)


@triton.jit
def _sddmm_csr_complex_kernel(
    indices_ptr,
    row_ids_ptr,
    x_ri_ptr,
    y_ri_ptr,
    in_ri_ptr,
    out_ri_ptr,
    nnz,
    k_dim,
    stride_xm,
    stride_xk,
    stride_ym,
    stride_yk,
    alpha,
    beta,
    HAS_IN: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_K: tl.constexpr,
    ACC_DTYPE: tl.constexpr,
):
    """Complex counterpart of _sddmm_csr_real_kernel.

    Triton has no complex type, so x/y/data/out arrive as the real view of the
    interleaved storage (torch.view_as_real), and every index into them is scaled
    by 2 for the (real, imag) pair -- the same convention spmv_csr.py's
    _spmv_csr_complex_kernel uses. alpha/beta stay real here: nothing in this
    package multiplies an SDDMM result by a complex scalar, so a complex alpha/
    beta split is not implemented (would need alpha_re/alpha_im like spv_csr's
    kernel, and cross terms in `out_vals` below).
    """
    pid = tl.program_id(0)
    offs_p = pid * BLOCK_P + tl.arange(0, BLOCK_P)
    mask_p = offs_p < nnz

    rows = tl.load(row_ids_ptr + offs_p, mask=mask_p, other=0)
    cols = tl.load(indices_ptr + offs_p, mask=mask_p, other=0)
    acc_re = tl.zeros([BLOCK_P], dtype=ACC_DTYPE)
    acc_im = tl.zeros([BLOCK_P], dtype=ACC_DTYPE)

    for k0 in tl.range(0, k_dim, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < k_dim
        xy_mask = mask_p[:, None] & mask_k[None, :]
        x_base = (rows[:, None] * stride_xm + offs_k[None, :] * stride_xk) * 2
        y_base = (cols[:, None] * stride_ym + offs_k[None, :] * stride_yk) * 2
        x_re = tl.load(x_ri_ptr + x_base, mask=xy_mask, other=0.0).to(ACC_DTYPE)
        x_im = tl.load(x_ri_ptr + x_base + 1, mask=xy_mask, other=0.0).to(ACC_DTYPE)
        y_re = tl.load(y_ri_ptr + y_base, mask=xy_mask, other=0.0).to(ACC_DTYPE)
        y_im = tl.load(y_ri_ptr + y_base + 1, mask=xy_mask, other=0.0).to(ACC_DTYPE)
        acc_re += tl.sum(x_re * y_re - x_im * y_im, axis=1)
        acc_im += tl.sum(x_re * y_im + x_im * y_re, axis=1)

    out_re = acc_re * alpha
    out_im = acc_im * alpha
    if HAS_IN:
        in_re = tl.load(in_ri_ptr + offs_p * 2, mask=mask_p, other=0.0).to(ACC_DTYPE)
        in_im = tl.load(in_ri_ptr + offs_p * 2 + 1, mask=mask_p, other=0.0).to(ACC_DTYPE)
        out_re += in_re * beta
        out_im += in_im * beta
    tl.store(out_ri_ptr + offs_p * 2, out_re, mask=mask_p)
    tl.store(out_ri_ptr + offs_p * 2 + 1, out_im, mask=mask_p)


@triton.jit
def _sddmm_csr_complex_kernel_maca(
    indices_ptr,
    row_ids_ptr,
    x_ri_ptr,
    y_ri_ptr,
    in_ri_ptr,
    out_ri_ptr,
    nnz,
    k_dim,
    stride_xm,
    stride_xk,
    stride_ym,
    stride_yk,
    alpha,
    beta,
    HAS_IN: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_K: tl.constexpr,
    ACC_DTYPE: tl.constexpr,
):
    """MACA complex SDDMM with pair loads for interleaved complex64."""
    pid = tl.program_id(0)
    offs_p = pid * BLOCK_P + tl.arange(0, BLOCK_P)
    mask_p = offs_p < nnz
    rows = tl.load(row_ids_ptr + offs_p, mask=mask_p, other=0)
    cols = tl.load(indices_ptr + offs_p, mask=mask_p, other=0)
    parts = tl.arange(0, 2)
    acc_re = tl.zeros([BLOCK_P], dtype=ACC_DTYPE)
    acc_im = tl.zeros([BLOCK_P], dtype=ACC_DTYPE)

    for k0 in tl.range(0, k_dim, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask = mask_p[:, None, None] & (offs_k[None, :, None] < k_dim)
        x_base = (rows[:, None] * stride_xm + offs_k[None, :] * stride_xk) * 2
        y_base = (cols[:, None] * stride_ym + offs_k[None, :] * stride_yk) * 2
        x_pair = tl.load(
            x_ri_ptr + x_base[:, :, None] + parts[None, None, :],
            mask=mask,
            other=0.0,
        ).to(ACC_DTYPE)
        y_pair = tl.load(
            y_ri_ptr + y_base[:, :, None] + parts[None, None, :],
            mask=mask,
            other=0.0,
        ).to(ACC_DTYPE)
        x_re, x_im = tl.split(x_pair)
        y_re, y_im = tl.split(y_pair)
        acc_re += tl.sum(x_re * y_re - x_im * y_im, axis=1)
        acc_im += tl.sum(x_re * y_im + x_im * y_re, axis=1)

    out_re = acc_re * alpha
    out_im = acc_im * alpha
    if HAS_IN:
        in_pair = tl.load(
            in_ri_ptr + offs_p[:, None] * 2 + parts[None, :],
            mask=mask_p[:, None],
            other=0.0,
        ).to(ACC_DTYPE)
        in_re, in_im = tl.split(in_pair)
        out_re += in_re * beta
        out_im += in_im * beta
    tl.store(out_ri_ptr + offs_p * 2, out_re, mask=mask_p)
    tl.store(out_ri_ptr + offs_p * 2 + 1, out_im, mask=mask_p)


def _validate_sddmm_dense_inputs(data, prepared, x, y):
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError("x and y must be 2D dense tensors")
    if not _is_accel_tensor(x) or not _is_accel_tensor(y):
        raise ValueError("x and y must be CUDA tensors")
    if x.device != y.device or x.device != prepared.indices.device:
        raise ValueError("x, y, and sparse pattern must be on the same CUDA device")
    if x.dtype not in SUPPORTED_SDDMM_VALUE_DTYPES:
        raise TypeError(
            "x dtype must be torch.float16, torch.float32, torch.float64, or torch.complex64"
        )
    if y.dtype != x.dtype:
        raise TypeError("y dtype must match x dtype")
    if data is not None and data.dtype != x.dtype:
        raise TypeError("data dtype must match x/y dtype")
    if x.shape[0] != prepared.n_rows:
        raise ValueError(
            f"x.shape[0] must be n_rows={prepared.n_rows}, got {x.shape[0]}"
        )
    if y.shape[0] != prepared.n_cols:
        raise ValueError(
            f"y.shape[0] must be n_cols={prepared.n_cols}, got {y.shape[0]}"
        )
    if x.shape[1] != y.shape[1]:
        raise ValueError("x and y must have the same K dimension")
    if data is not None and data.numel() != prepared.nnz:
        raise ValueError("data length must equal nnz of sparse pattern")
    return int(x.shape[1])


def _resolve_sddmm_out_dtype(x, out, out_dtype):
    """None (write x's dtype) or float32 for float16 operands; raises otherwise."""
    if not torch.is_tensor(x):
        return out_dtype
    if out_dtype is None and out is not None and torch.is_tensor(out):
        if x.dtype == torch.float16 and out.dtype == torch.float32:
            out_dtype = torch.float32
    if out_dtype is None or out_dtype == x.dtype:
        return None
    if x.dtype == torch.float16 and out_dtype == torch.float32:
        return out_dtype
    raise TypeError(f"{x.dtype} SDDMM has no {out_dtype} output")


def _prepare_validated_sddmm_out(prepared, x, out, out_dtype=None):
    nnz = prepared.nnz
    target_dtype = x.dtype if out_dtype is None else out_dtype
    if out is None:
        return torch.empty(nnz, dtype=target_dtype, device=x.device)
    if out.ndim != 1 or out.numel() != nnz:
        raise ValueError("out must be a 1D tensor with length nnz")
    if not _is_accel_tensor(out) or out.device != x.device:
        raise ValueError("out must be a CUDA tensor on the same device as x")
    if out.dtype != target_dtype:
        raise TypeError("out dtype must match the requested output dtype")
    return out


def _normalize_sddmm_diagnostic_variant(variant):
    if variant is None:
        return "baseline"
    variant = str(variant).strip().lower()
    if variant not in SUPPORTED_SDDMM_DIAGNOSTIC_VARIANTS:
        supported = ", ".join(SUPPORTED_SDDMM_DIAGNOSTIC_VARIANTS)
        raise ValueError(
            f"Unsupported SDDMM diagnostic variant {variant!r}; expected one of: {supported}"
        )
    return variant


def _resolve_sddmm_diagnostic_kernel(variant, value_dtype):
    variant = _normalize_sddmm_diagnostic_variant(variant)
    if variant == "baseline":
        if _is_complex_dtype(value_dtype):
            return _sddmm_csr_complex_kernel, tl.float32
        acc_dtype = tl.float64 if value_dtype == torch.float64 else tl.float32
        return _sddmm_csr_real_kernel, acc_dtype
    if variant in ("acc64", "acc64_out64"):
        return _sddmm_csr_real_kernel, tl.float64
    acc_dtype = tl.float64 if value_dtype == torch.float64 else tl.float32
    return _sddmm_csr_real_kernel_altreduce, acc_dtype


def _resolve_sddmm_diagnostic_out_dtype(variant, value_dtype):
    variant = _normalize_sddmm_diagnostic_variant(variant)
    if variant == "acc64_out64":
        return torch.float64
    return value_dtype


@triton.jit
def _ascend_sddmm_tile(indices, row_ids, lhs, rhs, values, output, nnz,
                       lhs_row_stride, lhs_k_stride, rhs_row_stride, rhs_k_stride,
                       alpha, beta, WIDTH: tl.constexpr, COMPLEX: tl.constexpr,
                       HAS_IN: tl.constexpr, NEG_X: tl.constexpr, NEG_Y: tl.constexpr,
                       NEG_DATA: tl.constexpr, NEG_OUT: tl.constexpr,
                       CONJ_X: tl.constexpr, CONJ_Y: tl.constexpr, CONJ_DATA: tl.constexpr,
                       CONJ_OUT: tl.constexpr, STRIDE_DATA: tl.constexpr, STRIDE_OUT: tl.constexpr,
                       BLOCK_P: tl.constexpr, BLOCK_K: tl.constexpr):
    entries = tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)
    valid = entries < nnz
    rows = tl.load(row_ids + entries, valid, 0)
    cols = tl.load(indices + entries, valid, 0)
    inner = tl.arange(0, BLOCK_K)
    mask = valid[:, None] & (inner[None, :] < WIDTH)
    lhs_offsets = rows[:, None] * lhs_row_stride + inner[None, :] * lhs_k_stride
    rhs_offsets = cols[:, None] * rhs_row_stride + inner[None, :] * rhs_k_stride
    if COMPLEX:
        pair = tl.arange(0, 2)
        lhs_re, lhs_im = tl.split(tl.load(lhs + 2 * lhs_offsets[:, :, None] + pair, mask[:, :, None], 0))
        rhs_re, rhs_im = tl.split(tl.load(rhs + 2 * rhs_offsets[:, :, None] + pair, mask[:, :, None], 0))
        if NEG_X:
            lhs_re, lhs_im = -lhs_re, -lhs_im
        if NEG_Y:
            rhs_re, rhs_im = -rhs_re, -rhs_im
        if CONJ_X:
            lhs_im = -lhs_im
        if CONJ_Y:
            rhs_im = -rhs_im
        result_re = alpha * tl.sum(lhs_re * rhs_re - lhs_im * rhs_im, 1)
        result_im = alpha * tl.sum(lhs_re * rhs_im + lhs_im * rhs_re, 1)
        if HAS_IN:
            input_re, input_im = tl.split(tl.load(
                values + 2 * entries[:, None] * STRIDE_DATA + pair, valid[:, None], 0
            ))
            if NEG_DATA:
                input_re, input_im = -input_re, -input_im
            if CONJ_DATA:
                input_im = -input_im
            result_re += beta * input_re
            result_im += beta * input_im
        if NEG_OUT:
            result_re, result_im = -result_re, -result_im
        if CONJ_OUT:
            result_im = -result_im
        tl.store(output + 2 * entries[:, None] * STRIDE_OUT + pair,
                 tl.join(result_re, result_im), valid[:, None])
    else:
        left = tl.load(lhs + lhs_offsets, mask, 0).to(tl.float32)
        right = tl.load(rhs + rhs_offsets, mask, 0).to(tl.float32)
        if NEG_X:
            left = -left
        if NEG_Y:
            right = -right
        result = alpha * tl.sum(left * right, 1)
        if HAS_IN:
            input_values = tl.load(values + entries * STRIDE_DATA, valid, 0).to(tl.float32)
            if NEG_DATA:
                input_values = -input_values
            result += beta * input_values
        if NEG_OUT:
            result = -result
        tl.store(output + entries * STRIDE_OUT, result, valid)


@triton.jit
def _ascend_sddmm_complex(indices, row_ids, lhs, rhs, values, output, width,
                           lhs_row_stride, lhs_k_stride, rhs_row_stride, rhs_k_stride,
                           alpha, beta, HAS_IN: tl.constexpr, BLOCK_K: tl.constexpr,
                           WIDE: tl.constexpr, NEG_X: tl.constexpr, NEG_Y: tl.constexpr,
                           NEG_DATA: tl.constexpr, NEG_OUT: tl.constexpr,
                           CONJ_X: tl.constexpr, CONJ_Y: tl.constexpr, CONJ_DATA: tl.constexpr,
                           CONJ_OUT: tl.constexpr, STRIDE_DATA: tl.constexpr, STRIDE_OUT: tl.constexpr):
    entry = tl.program_id(0)
    row = tl.load(row_ids + entry)
    column = tl.load(indices + entry)
    if WIDE:
        row, column = row.to(tl.int64), column.to(tl.int64)
    acc_re = tl.full((BLOCK_K,), 0, tl.float32)
    acc_im = tl.full((BLOCK_K,), 0, tl.float32)
    for start in range(0, width, BLOCK_K):
        inner = start + tl.arange(0, BLOCK_K)
        if WIDE:
            inner = inner.to(tl.int64)
        lhs_ptr = lhs + 2 * (row * lhs_row_stride + inner * lhs_k_stride)
        rhs_ptr = rhs + 2 * (column * rhs_row_stride + inner * rhs_k_stride)
        lhs_re = tl.load(lhs_ptr, inner < width, 0)
        lhs_im = tl.load(lhs_ptr + 1, inner < width, 0)
        rhs_re = tl.load(rhs_ptr, inner < width, 0)
        rhs_im = tl.load(rhs_ptr + 1, inner < width, 0)
        if NEG_X:
            lhs_re, lhs_im = -lhs_re, -lhs_im
        if NEG_Y:
            rhs_re, rhs_im = -rhs_re, -rhs_im
        if CONJ_X:
            lhs_im = -lhs_im
        if CONJ_Y:
            rhs_im = -rhs_im
        acc_re += lhs_re * rhs_re - lhs_im * rhs_im
        acc_im += lhs_re * rhs_im + lhs_im * rhs_re
    out_re = alpha * tl.sum(acc_re, 0)
    out_im = alpha * tl.sum(acc_im, 0)
    position = entry.to(tl.int64) if WIDE else entry
    if HAS_IN:
        value_re = tl.load(values + 2 * position * STRIDE_DATA)
        value_im = tl.load(values + 2 * position * STRIDE_DATA + 1)
        if NEG_DATA:
            value_re, value_im = -value_re, -value_im
        if CONJ_DATA:
            value_im = -value_im
        out_re += beta * value_re
        out_im += beta * value_im
    if NEG_OUT:
        out_re, out_im = -out_re, -out_im
    if CONJ_OUT:
        out_im = -out_im
    tl.store(output + 2 * position * STRIDE_OUT, out_re)
    tl.store(output + 2 * position * STRIDE_OUT + 1, out_im)


def _ascend_sddmm_triton_supported(x, y):
    return torch.is_tensor(x) and torch.is_tensor(y) and x.device.type == "npu" and x.dtype in (
        torch.float16, torch.float32, torch.complex64
    )


def _ascend_physical_without_neg(tensor):
    if tensor is None or not tensor.is_neg():
        return tensor, False
    alias = tensor.as_strided(tensor.shape, tensor.stride(), tensor.storage_offset())
    torch._C._set_neg(alias, False)
    return alias, True


def _ascend_sddmm_wide(*tensors):
    limit = 2**30 if tensors[0].is_complex() else 2**31
    return any(sum(max(0, size - 1) * stride for size, stride in zip(t.shape, t.stride())) >= limit
               for t in tensors if t is not None)


def _run_ascend_sddmm(prepared, x, y, data, alpha, beta, out):
    from ._ascend_index_copy import _copy_vector, _shares_storage

    complex_values = x.is_complex()
    block_p, block_k, num_warps = 1 if complex_values else 8, 32, 4
    width = x.shape[1]
    if beta == 0:
        data = None
    elif data is not None and data.ndim != 1:
        try:
            data = data.view(-1)
        except RuntimeError:
            data = _ascend_sddmm_pack(data)
    if out.numel() > 1 and out.stride(0) == 0:
        raise RuntimeError("SDDMM output has overlapping elements")
    physical_out, negate_out = _ascend_physical_without_neg(out)
    conj_x, conj_y, conj_out = x.is_conj(), y.is_conj(), out.is_conj()
    conj_data = data is not None and data.is_conj()
    x, negate_x = _ascend_physical_without_neg(x.conj() if conj_x else x)
    y, negate_y = _ascend_physical_without_neg(y.conj() if conj_y else y)
    data, negate_data = _ascend_physical_without_neg(data.conj() if conj_data else data)
    if conj_out:
        physical_out = physical_out.conj()
    target = physical_out
    data_in_place = (data is not None and data.data_ptr() == target.data_ptr()
                     and data.stride() == target.stride() and data.dtype == target.dtype)
    if (any(_shares_storage(target, source) for source in (x, y, prepared.indices, prepared.row_ids))
            or (data is not None and not data_in_place and _shares_storage(target, data))):
        target = torch.empty_like(out, memory_format=torch.contiguous_format)
    wide = _ascend_sddmm_wide(x, y, data, target) or prepared.row_ids.dtype == torch.int64
    tiled = not wide and 0 < width <= 64
    if tiled:
        block_k = triton.next_power_of_2(width)
        block_p = min(128, (512 if complex_values else 1024) // block_k)
        if (
            x.dtype in (torch.float16, torch.float32) and width == 32 and prepared.nnz >= 65536
            and x.stride(0) == y.stride(0) == width and target.stride(0) == 1
            and data is None and not (negate_x or negate_y or negate_out)
        ):
            block_p = 256
    view = torch.view_as_real if complex_values else lambda tensor: tensor
    lhs, rhs = view(x), view(y)
    output_options = dict(NEG_OUT=negate_out, STRIDE_DATA=data.stride(0) if data is not None else 1,
                          STRIDE_OUT=target.stride(0))
    conjugate_options = dict(CONJ_X=conj_x, CONJ_Y=conj_y, CONJ_DATA=conj_data, CONJ_OUT=conj_out)
    chunk = block_p * 65535
    for start in range(0, prepared.nnz, chunk):
        stop = min(start + chunk, prepared.nnz)
        output = target[start:stop]
        input_values = data[start:stop] if data is not None else output
        if tiled:
            _ascend_sddmm_tile[(triton.cdiv(stop - start, block_p),)](
                prepared.indices[start:stop], prepared.row_ids[start:stop],
                lhs, rhs, view(input_values), view(output), stop - start,
                *x.stride(), *y.stride(), float(alpha), float(beta), WIDTH=width,
                COMPLEX=complex_values, HAS_IN=data is not None and beta != 0,
                NEG_X=negate_x, NEG_Y=negate_y, NEG_DATA=negate_data,
                **output_options, **conjugate_options,
                BLOCK_P=block_p, BLOCK_K=block_k, num_warps=num_warps, multibuffer=False,
            )
        elif complex_values:
            _ascend_sddmm_complex[(stop - start,)](
                prepared.indices[start:stop], prepared.row_ids[start:stop],
                lhs, rhs, view(input_values), view(output), width, *x.stride(), *y.stride(),
                float(alpha), float(beta), HAS_IN=data is not None and beta != 0,
                BLOCK_K=block_k, WIDE=wide, NEG_X=negate_x, NEG_Y=negate_y,
                NEG_DATA=negate_data, **output_options, **conjugate_options, num_warps=num_warps,
            )
        else:
            _sddmm_csr_real_kernel[(triton.cdiv(stop - start, block_p),)](
                prepared.indices[start:stop], prepared.row_ids[start:stop], x, y,
                input_values,
                output, stop - start, width, *x.stride(), *y.stride(),
                float(alpha), float(beta), HAS_IN=data is not None and beta != 0,
                BLOCK_P=block_p, BLOCK_K=block_k, ACC_DTYPE=tl.float32, WIDE=wide,
                NEG_X=negate_x, NEG_Y=negate_y, NEG_DATA=negate_data, **output_options,
                num_warps=num_warps,
            )
    if target is not physical_out:
        _copy_vector(target, physical_out)
    torch.autograd.graph.increment_version(out)
    return out, {
        "block_p": block_p, "block_k": block_k, "num_warps": num_warps,
        "fallback_used": False, "variant": "baseline", "backend": "triton",
        "implementation": "ascend_compact_sampled_dot", "acc_dtype": "float32",
        "out_dtype": str(out.dtype).replace("torch.", ""),
    }


def _run_sddmm_prepared(
    prepared,
    x,
    y,
    data,
    alpha,
    beta,
    out,
    allow_fallback=False,
    variant="baseline",
    out_dtype=None,
):
    nnz = prepared.nnz
    variant = _normalize_sddmm_diagnostic_variant(variant)
    target_out_dtype = (
        _resolve_sddmm_diagnostic_out_dtype(variant, x.dtype)
        if out_dtype is None
        else out_dtype
    )
    out = _prepare_validated_sddmm_out(prepared, x, out, out_dtype=target_out_dtype)
    if nnz == 0:
        return out, {
            "block_k": prepared.block_k,
            "num_warps": prepared.num_warps,
            "fallback_used": False,
            "variant": variant,
            "acc_dtype": "float64" if target_out_dtype == torch.float64 else "float32",
            "out_dtype": str(target_out_dtype).replace("torch.", ""),
        }

    if (_backend_name() == "cuda" and x.device.type == "cuda"
            and x.dtype == torch.complex64 and variant == "baseline"
            and not allow_fallback
            and x.shape[1] <= 64):
        from ._cuda_sparse import sddmm, sddmm_launch_config

        config = sddmm_launch_config(x, y)
        rows, columns, warps = config
        sddmm(prepared, x, y, data, alpha, beta, out, config=config)
        return out, {"block_p": columns, "block_k": triton.next_power_of_2(x.shape[1]),
                     "num_warps": warps, "fallback_used": False, "variant": variant,
                     "implementation": "cuda_row_reuse", "rows_per_program": rows,
                     "acc_dtype": "float32", "out_dtype": str(out.dtype).replace("torch.", "")}

    if (_is_ascend_runtime() and variant == "baseline" and _ascend_sddmm_triton_supported(x, y)):
        return _run_ascend_sddmm(prepared, x, y, data, alpha, beta, out)

    # XPU's Triton lowering rejects the reduction accumulator in the generic
    # kernel (the accumulator and reduction result receive incompatible
    # encodings).  Advanced indexing and reduction are supported by the XPU
    # runtime, so compute the same sampled dot product directly on-device.
    if _is_ascend_runtime() or _is_xpu_runtime():
        row_ids = prepared.row_ids.to(torch.int64)
        cols = prepared.indices.to(torch.int64)
        acc_dtype = torch.float32 if x.dtype == torch.float16 else x.dtype
        vals = torch.empty((nnz,), device=x.device, dtype=acc_dtype)
        for begin in range(0, nnz, _ASCEND_SDDMM_CHUNK_NNZ):
            end = min(begin + _ASCEND_SDDMM_CHUNK_NNZ, nnz)
            vals[begin:end] = _ascend_sddmm_dot(
                x, y, row_ids[begin:end], cols[begin:end]
            )
        vals = vals * float(alpha)
        if data is not None:
            data_acc = data.float() if x.dtype == torch.float16 else data
            vals = vals + float(beta) * data_acc
        out.copy_(vals.to(out.dtype))
        return out, {
            "block_p": None,
            "block_k": None,
            "num_warps": None,
            "fallback_used": True,
            "variant": variant,
            "acc_dtype": "float64" if x.dtype == torch.float64 else "float32",
            "out_dtype": str(out.dtype).replace("torch.", ""),
        }

    k_dim = int(x.shape[1])
    mean_row_len = nnz / prepared.n_rows if prepared.n_rows > 0 else float(nnz)
    biv_complex = _is_iluvatar_runtime() and x.dtype == torch.complex64 and k_dim == 32
    if (
        _is_iluvatar_runtime()
        and x.dtype == torch.float32
        and k_dim == 32
        and mean_row_len > 4
        and x.stride(1) != 1
        and y.stride(1) != 1
    ):
        # BI-V's transposed dense operands otherwise gather across large K
        # strides for every nonzero. At this reuse level, packing both operands
        # on each call is cheaper; short sparse rows retain the zero-copy path.
        # Always read live operands, including updates between prepared calls.
        x, y = x.contiguous(), y.contiguous()
    if biv_complex:
        # The small one-warp complex tile avoids register pressure on BI-V.
        # Packing the live operands makes its K-axis loads contiguous.
        x, y = x.contiguous(), y.contiguous()
    block_p, block_k, num_warps = _resolve_sddmm_launch_config(
        k_dim, mean_row_len=mean_row_len, value_dtype=x.dtype
    )
    if biv_complex:
        block_p, block_k, num_warps = 8, 32, 1
    kernel, acc_dtype = _resolve_sddmm_diagnostic_kernel(variant, x.dtype)
    if _is_maca_runtime() and x.dtype == torch.complex64 and variant == "baseline":
        kernel = _sddmm_csr_complex_kernel_maca
    grid = (triton.cdiv(nnz, block_p),)
    fallback_used = False
    # Strides captured in COMPLEX-element units before view_as_real (which adds
    # a trailing size-2 axis); the complex kernel scales indices by 2 itself, the
    # same convention _spmv_csr_complex_kernel uses.
    stride_xm, stride_xk = x.stride(0), x.stride(1)
    stride_ym, stride_yk = y.stride(0), y.stride(1)
    in_arg = data if data is not None else out
    if _is_complex_dtype(x.dtype):
        x_arg, y_arg, in_arg, out_arg = (
            torch.view_as_real(x), torch.view_as_real(y),
            torch.view_as_real(in_arg), torch.view_as_real(out),
        )
    else:
        x_arg, y_arg, out_arg = x, y, out
    if allow_fallback:
        try:
            kernel[grid](
                prepared.indices,
                prepared.row_ids,
                x_arg,
                y_arg,
                in_arg,
                out_arg,
                nnz,
                k_dim,
                stride_xm,
                stride_xk,
                stride_ym,
                stride_yk,
                float(alpha),
                float(beta),
                HAS_IN=data is not None,
                BLOCK_P=block_p,
                BLOCK_K=block_k,
                ACC_DTYPE=acc_dtype,
                num_warps=num_warps,
            )
        except Exception:
            out.copy_(
                _sddmm_reference(
                    prepared.indices, prepared.indptr, x, y, data, alpha, beta
                ).to(out.dtype)
            )
            fallback_used = True
    else:
        kernel[grid](
            prepared.indices,
            prepared.row_ids,
            x_arg,
            y_arg,
            in_arg,
            out_arg,
            nnz,
            k_dim,
            stride_xm,
            stride_xk,
            stride_ym,
            stride_yk,
            float(alpha),
            float(beta),
            HAS_IN=data is not None,
            BLOCK_P=block_p,
            BLOCK_K=block_k,
            ACC_DTYPE=acc_dtype,
            num_warps=num_warps,
        )
    return out, {
        "block_p": block_p,
        "block_k": block_k,
        "num_warps": num_warps,
        "fallback_used": fallback_used,
        "variant": variant,
        "acc_dtype": "float64" if acc_dtype == tl.float64 else "float32",
        "out_dtype": str(out.dtype).replace("torch.", ""),
    }


def _normalize_sddmm_dense_op(op, default):
    token = default if op is None else str(op).strip().lower()
    token = {"0": "non", "n": "non", "non_trans": "non", "1": "trans", "t": "trans",
             "2": "conj", "c": "conj", "conj_trans": "conj"}.get(token, token)
    if token not in ("non", "trans", "conj"):
        raise ValueError("op_a/op_b must be one of: non, trans, conj")
    # SDDMM values are real (float32/float64), so conj(B^T) is B^T.
    return "trans" if token == "conj" else token


def _apply_sddmm_dense_ops(x, y, op_a, op_b, dense_layout):
    """Map cuSPARSE (op_a, op_b, layout) onto the kernel's x: M x K, y: N x K views."""
    if op_a is None and op_b is None and dense_layout is None:
        return x, y
    if not (torch.is_tensor(x) and torch.is_tensor(y) and x.ndim == 2 and y.ndim == 2):
        raise ValueError("x and y must be 2D tensors")
    if dense_layout is not None:
        layout = str(dense_layout).strip().lower()
        if layout not in ("row", "col"):
            raise ValueError("dense_layout must be 'row' or 'col'")
        for t, name in ((x, "x"), (y, "y")):
            unit = t.stride(1) == 1 if layout == "row" else t.stride(0) == 1
            if not unit and t.numel() > 1:
                raise ValueError(f"{name} is not stored {layout}-major")
    if _normalize_sddmm_dense_op(op_a, "non") == "trans":
        x = x.transpose(0, 1)
    if _normalize_sddmm_dense_op(op_b, "trans") == "non":
        y = y.transpose(0, 1)

    # MetaX C550 pays a large penalty for the strided views produced by the
    # cuSPARSE-style transpose flags (and by column-major dense inputs).  The
    # SDDMM kernel is nnz-parallel, so each lane otherwise walks a large stride
    # in the K dimension.  Materialize only these non-contiguous views on MACA;
    # other runtimes keep the original zero-copy stride behavior.
    if _is_maca_runtime() and x.dtype in (torch.float32, torch.complex64):
        if x.ndim == 2 and x.stride(1) != 1:
            x = x.contiguous()
        if y.ndim == 2 and y.stride(1) != 1:
            y = y.contiguous()
    return x, y


def flagsparse_sddmm_csr(
    data=None,
    indices=None,
    indptr=None,
    x=None,
    y=None,
    shape=None,
    alpha=1.0,
    beta=0.0,
    prepared=None,
    out=None,
    return_time=False,
    return_meta=False,
    allow_fallback=False,
    validate=True,
    *,
    op_a=None,
    op_b=None,
    dense_layout=None,
    out_dtype=None,
):
    """CSR SDDMM: out[p] = alpha * dot(x[row(p)], y[col(p)]) + beta * data[p].

    ``out_dtype`` (or ``out.dtype``): float16 x/y -> float16 (default) or float32,
    as cusparseSDDMM's CUDA_R_16F inputs with a CUDA_R_32F C; every other value
    type writes itself. Both accumulate in float32.

    ``validate=False`` is forwarded to :func:`prepare_sddmm_csr` and only applies
    when this call builds the prepared pattern itself.

    ``op_a`` / ``op_b`` follow ``cusparseSDDMM``: C = op(A) @ op(B) sampled on the
    pattern, with ``x`` holding A and ``y`` holding B. ``op_a='non'``: x is M x K;
    ``'trans'``: x is K x M. ``op_b='non'``: y is K x N; ``'trans'``: y is N x K.
    ``op_b=None`` keeps this function's historical layout, y is N x K -- which is
    cuSPARSE opB=TRANS (the hipSPARSE baseline calls it that way). ``dense_layout``
    ('row' / 'col') checks how x and y are stored; any strides are read in place.
    """
    x, y = _apply_sddmm_dense_ops(x, y, op_a, op_b, dense_layout)
    if torch.is_tensor(x) and x.dtype not in SUPPORTED_SDDMM_VALUE_DTYPES:
        raise TypeError(
            "x dtype must be torch.float16, torch.float32, torch.float64, or torch.complex64"
        )
    ascend_triton = _is_ascend_runtime() and _ascend_sddmm_triton_supported(x, y)
    out_dtype = _resolve_sddmm_out_dtype(x, out, out_dtype)
    if (_is_ascend_runtime() and prepared is None and not _ascend_sddmm_triton_supported(x, y)):
        if any(v is None for v in (indices, indptr, x, y, shape)):
            raise ValueError("indices, indptr, x, y, and shape are required on Ascend")
        n_rows, n_cols = int(shape[0]), int(shape[1])
        if (
            x.ndim != 2
            or y.ndim != 2
            or x.shape[0] != n_rows
            or y.shape[0] != n_cols
            or x.shape[1] != y.shape[1]
        ):
            raise ValueError("x/y shapes do not match CSR SDDMM shape")
        if (data is not None and data.numel() != indices.numel()) or indptr.numel() != n_rows + 1:
            raise ValueError("invalid CSR dimensions")
        if data is None and beta != 0.0:
            raise ValueError("data is required when beta is non-zero")
        row_ids = _ascend_csr_row_ids(indptr, n_rows)
        ascend_timed = bool(return_time or return_meta)
        if ascend_timed:
            _ACCEL.synchronize()
        t0 = time.perf_counter()
        # Sample dot(x[row], y[col]) per stored entry, in chunks of nonzeros. The
        # earlier form built the full n_rows x n_cols torch.matmul(x, y.T) and
        # sampled it, which exhausts NPU memory on million-row .mtx inputs; the
        # chunk bounds the temporaries to _ASCEND_SDDMM_CHUNK_NNZ x K.
        cols = indices.to(torch.int64)
        nnz = int(indices.numel())
        acc_dtype = torch.float32 if x.dtype == torch.float16 else x.dtype
        vals = torch.empty((nnz,), device=x.device, dtype=acc_dtype)
        for begin in range(0, nnz, _ASCEND_SDDMM_CHUNK_NNZ):
            end = min(begin + _ASCEND_SDDMM_CHUNK_NNZ, nnz)
            vals[begin:end] = _ascend_sddmm_dot(
                x, y, row_ids[begin:end], cols[begin:end]
            )
        vals = vals * float(alpha)
        if beta != 0.0:
            data_acc = data.float() if x.dtype == torch.float16 else data
            vals = vals + float(beta) * data_acc
        if out is not None:
            out.copy_(vals)
            vals = out
        else:
            vals = vals.to(out_dtype or x.dtype)
        if ascend_timed:
            _ACCEL.synchronize()
            elapsed = (time.perf_counter() - t0) * 1000.0
        else:
            elapsed = None
        meta = {"prepare_ms": 0.0 if ascend_timed else None, "fallback_used": True, "backend": "torch_npu"}
        if return_time and return_meta:
            return vals, elapsed, meta
        if return_time:
            return vals, elapsed
        if return_meta:
            return vals, meta
        return vals

    # The perf_counter timings below need device syncs to be meaningful, but those
    # syncs are pure instrumentation: they cost 0.05-0.09ms per call (6-23% of a
    # single-shot SDDMM) and used to run even when the caller asked for neither
    # timing, so the value was computed and thrown away. Only pay for what is asked.
    timed = bool(return_time or return_meta)

    prepare_ms = 0.0
    if prepared is None:
        if any(v is None for v in (indices, indptr, shape)):
            raise ValueError(
                "indices, indptr, and shape are required when prepared is not provided"
            )
        if timed:
            _ACCEL.synchronize()
        t_prepare0 = time.perf_counter()
        k_hint = int(x.shape[1]) if (x is not None and x.ndim == 2) else 64
        prepared = prepare_sddmm_csr(
            indices, indptr, shape, k_hint=k_hint, validate=validate
        )
        if timed:
            _ACCEL.synchronize()
            prepare_ms = (time.perf_counter() - t_prepare0) * 1000.0
    elif not isinstance(prepared, SDDMMPrepared):
        raise TypeError("prepared must be a SDDMMPrepared instance")

    if x is None or y is None:
        raise ValueError("x and y are required")
    if data is None and float(beta) != 0.0:
        raise ValueError("data is required when beta is non-zero")
    k_dim = _validate_sddmm_dense_inputs(data, prepared, x, y)
    if k_dim == 0 and not ascend_triton:
        out = _prepare_validated_sddmm_out(prepared, x, out, out_dtype=out_dtype)
        if beta == 0.0 or data is None:
            out.zero_()
        else:
            out.copy_(data * beta)
        meta = {
            "prepare_ms": prepare_ms,
            "block_k": prepared.block_k,
            "num_warps": prepared.num_warps,
            "fallback_used": False,
        }
        if return_time and return_meta:
            return out, 0.0, meta
        if return_time:
            return out, 0.0
        if return_meta:
            return out, meta
        return out

    if timed:
        _ACCEL.synchronize()
    t0 = time.perf_counter()
    # x / y go in as views: the kernel reads them through their strides, so a
    # transposed op_a/op_b or a column-major operand needs no copy (``contiguous``
    # here used to copy both inside the timed window; row-major input is unchanged).
    out_tensor, launch_meta = _run_sddmm_prepared(
        prepared,
        x,
        y,
        data.contiguous() if data is not None and not ascend_triton else data,
        alpha,
        beta,
        out,
        allow_fallback=allow_fallback,
        out_dtype=out_dtype,
    )
    elapsed_ms = 0.0
    if timed:
        _ACCEL.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if return_time and return_meta:
        meta = {"prepare_ms": prepare_ms, **launch_meta}
        return out_tensor, elapsed_ms, meta
    if return_time:
        return out_tensor, elapsed_ms
    if return_meta:
        meta = {"prepare_ms": prepare_ms, **launch_meta}
        return out_tensor, meta
    return out_tensor


def _sddmm_reference(indices, indptr, x, y, data, alpha, beta):
    n_rows = int(indptr.numel()) - 1
    row_ids = torch.repeat_interleave(
        torch.arange(n_rows, dtype=torch.int64, device=indices.device),
        indptr[1:] - indptr[:-1],
    )
    if row_ids.numel() == 0:
        return torch.empty(0, dtype=x.dtype, device=x.device)
    vals = torch.sum(x[row_ids] * y[indices.to(torch.int64)], dim=1)
    vals = alpha * vals
    if data is not None:
        vals = vals + beta * data
    return vals


def _cupy_sampled_dot_reference(
    indices, indptr, x, y, data, alpha, beta, chunk_nnz=262144
):
    _require_cupy()
    n_rows = int(indptr.numel()) - 1
    row_ids = torch.repeat_interleave(
        torch.arange(n_rows, dtype=torch.int64, device=indices.device),
        indptr[1:] - indptr[:-1],
    )
    row_ids_cp = _cupy_from_torch(row_ids)
    col_ids_cp = _cupy_from_torch(indices.to(torch.int64))
    x_cp = _cupy_from_torch(x)
    y_cp = _cupy_from_torch(y)
    nnz = int(indices.numel())
    if nnz == 0:
        vals = torch.empty(0, dtype=x.dtype, device=x.device)
        if data is not None and beta != 0.0:
            vals = vals + data * beta
        return vals

    out_cp = cp.empty((nnz,), dtype=x_cp.dtype)
    chunk_nnz = max(1, int(chunk_nnz))
    for start in range(0, nnz, chunk_nnz):
        end = min(nnz, start + chunk_nnz)
        rows = row_ids_cp[start:end]
        cols = col_ids_cp[start:end]
        out_cp[start:end] = cp.sum(x_cp[rows] * y_cp[cols], axis=1)
    out = _torch_from_cupy(out_cp)
    out = out * alpha
    if data is not None and beta != 0.0:
        out = out + data * beta
    return out


def benchmark_sddmm_case(
    n_rows=1024,
    n_cols=1024,
    nnz=16384,
    k_dim=64,
    value_dtype=torch.float32,
    warmup=10,
    iters=30,
    alpha=1.0,
    beta=0.0,
    run_cusparse=False,
):
    """Benchmark SDDMM and compare with sampled-dot reference."""
    if value_dtype not in SUPPORTED_SDDMM_VALUE_DTYPES:
        raise TypeError("value_dtype must be torch.float32 or torch.float64")
    device = torch.device(_ACCEL_DEVICE_TYPE if _is_mthreads_runtime() else "cuda")
    data, indices, indptr = _build_random_csr(
        n_rows, n_cols, nnz, value_dtype, torch.int32, device
    )
    x = _build_random_dense((n_rows, k_dim), value_dtype, device)
    y = _build_random_dense((n_cols, k_dim), value_dtype, device)

    prepared = prepare_sddmm_csr(indices, indptr, (n_rows, n_cols), k_hint=k_dim)
    op = lambda: flagsparse_sddmm_csr(
        data=data,
        x=x,
        y=y,
        alpha=alpha,
        beta=beta,
        prepared=prepared,
        return_time=False,
    )
    triton_values, triton_ms = _benchmark_cuda_op(op, warmup=warmup, iters=iters)
    ref_op = lambda: _sddmm_reference(
        indices, indptr.to(torch.int64), x, y, data, alpha, beta
    )
    ref_values, pytorch_ms = _benchmark_cuda_op(ref_op, warmup=warmup, iters=iters)

    atol, rtol = _tolerance_for_dtype(value_dtype)
    match = bool(torch.allclose(triton_values, ref_values, atol=atol, rtol=rtol))
    max_abs = (
        float(torch.max(torch.abs(triton_values - ref_values)).item())
        if triton_values.numel() > 0
        else 0.0
    )

    cusparse_ms = None
    cusparse_reason = None
    cusparse_match = None
    if run_cusparse:
        if cp is None:
            cusparse_reason = "CuPy is not available"
        else:
            try:
                ref_cu, cusparse_ms = _benchmark_cuda_op(
                    lambda: _cupy_sampled_dot_reference(
                        indices=indices,
                        indptr=indptr.to(torch.int64),
                        x=x,
                        y=y,
                        data=data,
                        alpha=alpha,
                        beta=beta,
                    ),
                    warmup=warmup,
                    iters=iters,
                )
                cusparse_match = bool(
                    torch.allclose(triton_values, ref_cu, atol=atol, rtol=rtol)
                )
            except Exception as exc:
                cusparse_reason = str(exc)

    return {
        "parameters": {
            "n_rows": n_rows,
            "n_cols": n_cols,
            "nnz": nnz,
            "k_dim": k_dim,
            "value_dtype": str(value_dtype),
            "warmup": warmup,
            "iters": iters,
            "alpha": alpha,
            "beta": beta,
        },
        "performance": {
            "triton_ms": triton_ms,
            "pytorch_ms": pytorch_ms,
            "cusparse_ms": cusparse_ms,
            "triton_speedup_vs_pytorch": (
                pytorch_ms / triton_ms if triton_ms > 0 else None
            ),
            "triton_speedup_vs_cusparse": (
                cusparse_ms / triton_ms if (cusparse_ms and triton_ms > 0) else None
            ),
        },
        "verification": {
            "triton_match_pytorch": match,
            "triton_max_abs_error": max_abs,
            "cusparse_match_pytorch": cusparse_match,
        },
        "backend_status": {
            "cusparse_unavailable_reason": cusparse_reason,
        },
        "samples": {
            "triton": triton_values,
            "pytorch": ref_values,
        },
    }
