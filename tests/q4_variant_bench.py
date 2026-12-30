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

"""q4 variants of existing operators, for the operators' own benchmark scripts.

docs/NEW_OPERATORS_CUSPARSE_12_5.md lists mixed-precision, integer, transposed and
layout variants of spmv_csr / spmv_coo / spmv_csc / spmm_csr / spmm_coo / sddmm_csr.
Their scripts pass ``--q4-variants``; this module measures each variant on each
.mtx matrix and appends one row per (variant, matrix) to the script's CSV, under
that script's own column names (``COLUMN_MAPS``), tagged with a ``variant`` column.
The script's original rows are left exactly as they were.

Timing matches the scripts' own rows: where the operator has a prepare step
(prepare_spmv_csr / _coo / _csc, prepare_spmm_*_route, prepare_sddmm_csr) it runs
once outside the timed window, as cuSPARSE's descriptor setup does; the mixed
precision / int8 paths have no prepare step and are timed as one call. The row's
``timed`` column says which.
Ascend mixed CSR transpose and CSC int8 variants prepare their scatter/gather
indices and arithmetic conversion once, outside the timed computation.

Per row: FlagSparse, native cuSPARSE with the same type combination (CUDA only;
``tests/cusparse_generic_baseline.py``), and PyTorch on the same matrix. Accuracy
is checked against a CPU float64 / complex128 SciPy product; int outputs exactly.
"""

import csv
import gc
import glob
import os
import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import torch

import cusparse_generic_baseline as cusparse_baseline
import ascend_sparse_baseline as cann_baseline
import ascend_gemvi_geam_baseline as cann_sparse_result_baseline
import flagsparse as fs
from benchmark_utils import accelerator_device
from flagsparse.sparse_operations import mixed_spmx
from flagsparse.sparse_operations import sddmm_csr
from flagsparse.sparse_operations._common import (
    _ascend_execution_meta,
    _benchmark_cuda_op,
    _gather_values,
    _is_ascend_runtime,
    _is_maca_runtime,
    _is_rocm_runtime,
)
from flagsparse.sparse_operations._spmv_csr_benchmark import _prepared_row_tile_op
from mtx_fast import read_scipy_csr

DENSE_COLS = 32  # N for SpMM, K for SDDMM
_SDDMM_REF_CHUNK = 1 << 20


@dataclass(frozen=True)
class Variant:
    name: str
    kind: str  # spmv / spmm / sddmm
    fmt: str  # csr / coo / csc
    value: torch.dtype
    out: torch.dtype
    op_a: str = "non"
    op_b: str = "non"
    layout: str = "row"
    x: torch.dtype = None  # SpMV vector dtype when it differs from the matrix's


f16, bf16, f32, c32 = torch.float16, torch.bfloat16, torch.float32, torch.complex64
i8, i32 = torch.int8, torch.int32

# Keep the existing order within each parent and append new batches at the end.

VARIANTS = {
    "spmv_csr": [
        Variant("spmv_csr_f16f32_int_non", "spmv", "csr", f16, f32),
        Variant("spmv_csr_f16_int_non", "spmv", "csr", f16, f16),
        Variant("spmv_csr_f32c32_int_non", "spmv", "csr", f32, c32, x=c32),
        Variant("spmv_csr_c32_int_non", "spmv", "csr", c32, c32),
        Variant("spmv_csr_f32_int_trans", "spmv", "csr", f32, f32, op_a="trans"),
        Variant("spmv_csr_i8f32_int_non", "spmv", "csr", i8, f32),
        Variant("spmv_csr_i8i32_int_non", "spmv", "csr", i8, i32),
        Variant("spmv_csr_c32_int_conj", "spmv", "csr", c32, c32, op_a="conj"),
        Variant("spmv_csr_bf16f32_int_non", "spmv", "csr", bf16, f32),
        Variant("spmv_csr_bf16_int_non", "spmv", "csr", bf16, bf16),
        Variant("spmv_csr_f16f32_int_trans", "spmv", "csr", f16, f32, op_a="trans"),
        Variant("spmv_csr_f32c32_int_trans", "spmv", "csr", f32, c32, op_a="trans", x=c32),
        Variant("spmv_csr_i8i32_int_trans", "spmv", "csr", i8, i32, op_a="trans"),
        Variant("spmv_csr_f16_int_trans", "spmv", "csr", f16, f16, op_a="trans"),
    ],
    "spmv_coo": [
        Variant("spmv_coo_f16f32_int_non", "spmv", "coo", f16, f32),
        Variant("spmv_coo_f32_int_trans", "spmv", "coo", f32, f32, op_a="trans"),
        Variant("spmv_coo_c32_int_non", "spmv", "coo", c32, c32),
        Variant("spmv_coo_f16_int_non", "spmv", "coo", f16, f16),
        Variant("spmv_coo_c32_int_conj", "spmv", "coo", c32, c32, op_a="conj"),
        Variant("spmv_coo_i8i32_int_non", "spmv", "coo", i8, i32),
        Variant("spmv_coo_i8f32_int_non", "spmv", "coo", i8, f32),
        Variant("spmv_coo_f32c32_int_non", "spmv", "coo", f32, c32, x=c32),
        Variant("spmv_coo_f16_int_trans", "spmv", "coo", f16, f16, op_a="trans"),
    ],
    "spmv_csc": [
        Variant("spmv_csc_f32_int_non", "spmv", "csc", f32, f32),
        Variant("spmv_csc_c32_int_non", "spmv", "csc", c32, c32),
        Variant("spmv_csc_f16_int_non", "spmv", "csc", f16, f16),
        Variant("spmv_csc_f32_int_trans", "spmv", "csc", f32, f32, op_a="trans"),
        Variant("spmv_csc_c32_int_conj", "spmv", "csc", c32, c32, op_a="conj"),
        Variant("spmv_csc_f16f32_int_non", "spmv", "csc", f16, f32),
        Variant("spmv_csc_i8i32_int_non", "spmv", "csc", i8, i32),
        Variant("spmv_csc_i8f32_int_non", "spmv", "csc", i8, f32),
    ],
    "spmm_csr": [
        Variant("spmm_csr_f16f32_int_non_non_row", "spmm", "csr", f16, f32),
        Variant("spmm_csr_f16_int_non_non_row", "spmm", "csr", f16, f16),
        Variant("spmm_csr_f32_int_non_non_col", "spmm", "csr", f32, f32, layout="col"),
        Variant("spmm_csr_f32_int_non_trans_row", "spmm", "csr", f32, f32, op_b="trans"),
        Variant("spmm_csr_c32_int_non_non_row", "spmm", "csr", c32, c32),
        Variant("spmm_csr_i8i32_int_non_non_row", "spmm", "csr", i8, i32),
        Variant("spmm_csr_f32_int_trans_non_row", "spmm", "csr", f32, f32, op_a="trans"),
        Variant("spmm_csr_bf16f32_int_non_non_row", "spmm", "csr", bf16, f32),
        Variant("spmm_csr_f16f32_int_non_non_col", "spmm", "csr", f16, f32, layout="col"),
        Variant("spmm_csr_i8f32_int_non_non_row", "spmm", "csr", i8, f32),
        Variant("spmm_csr_c32_int_non_trans_row", "spmm", "csr", c32, c32, op_b="trans"),
        Variant("spmm_csr_i8i32_int_non_non_col", "spmm", "csr", i8, i32, layout="col"),
        Variant("spmm_csr_c32_int_conj_non_row", "spmm", "csr", c32, c32, op_a="conj"),
        Variant("spmm_csr_f16f32_int_trans_non_row", "spmm", "csr", f16, f32, op_a="trans"),
        Variant("spmm_csr_i8i32_int_non_trans_row", "spmm", "csr", i8, i32, op_b="trans"),
        Variant("spmm_csr_f16f32_int_non_trans_row", "spmm", "csr", f16, f32, op_b="trans"),
        Variant("spmm_csr_c32_int_non_non_col", "spmm", "csr", c32, c32, layout="col"),
        Variant("spmm_csr_f32_int_trans_trans_row", "spmm", "csr", f32, f32, op_a="trans", op_b="trans"),
    ],
    # Tagged here so the row carries a cuSPARSE Blocked-ELL baseline: the script's own
    # CuPy baseline has no Blocked-ELL SpMM, so its rows have no speedup on CUDA.
    "spmm_bell": [
        Variant("spmm_bell_f32_int_non_non_row", "spmm", "bell", f32, f32),
    ],
    "spmm_coo": [
        Variant("spmm_coo_c32_int_non_non_row", "spmm", "coo", c32, c32),
        Variant("spmm_coo_f16_int_non_non_row", "spmm", "coo", f16, f16),
        Variant("spmm_coo_i8i32_int_non_non_row", "spmm", "coo", i8, i32),
        Variant("spmm_coo_f16f32_int_non_non_row", "spmm", "coo", f16, f32),
        Variant("spmm_coo_f32_int_non_non_col", "spmm", "coo", f32, f32, layout="col"),
        Variant("spmm_coo_f32_int_trans_non_row", "spmm", "coo", f32, f32, op_a="trans"),
        Variant("spmm_coo_f32_int_non_trans_row", "spmm", "coo", f32, f32, op_b="trans"),
        Variant("spmm_coo_i8f32_int_non_non_row", "spmm", "coo", i8, f32),
        Variant("spmm_coo_c32_int_conj_non_row", "spmm", "coo", c32, c32, op_a="conj"),
    ],
    "spmm_csc": [
        Variant("spmm_csc_f16_int_non_non_row", "spmm", "csc", f16, f16),
        Variant("spmm_csc_f32_int_non_non_row", "spmm", "csc", f32, f32),
        Variant("spmm_csc_c32_int_non_non_row", "spmm", "csc", c32, c32),
        Variant("spmm_csc_f32_int_trans_non_row", "spmm", "csc", f32, f32, op_a="trans"),
        Variant("spmm_csc_f16f32_int_non_non_row", "spmm", "csc", f16, f32),
        Variant("spmm_csc_f32_int_non_non_col", "spmm", "csc", f32, f32, layout="col"),
    ],
    "sddmm_csr": [
        Variant("sddmm_csr_f32_int_non_non_col", "sddmm", "csr", f32, f32, layout="col"),
        Variant("sddmm_csr_f32_int_non_trans_row", "sddmm", "csr", f32, f32, op_b="trans"),
        Variant("sddmm_csr_f32_int_trans_non_row", "sddmm", "csr", f32, f32, op_a="trans"),
        Variant("sddmm_csr_c32_int_non_non_row", "sddmm", "csr", c32, c32),
        Variant("sddmm_csr_f16_int_non_non_row", "sddmm", "csr", f16, f16),
        Variant("sddmm_csr_f32_int_trans_trans_row", "sddmm", "csr", f32, f32, op_a="trans", op_b="trans"),
        Variant("sddmm_csr_c32_int_non_trans_row", "sddmm", "csr", c32, c32, op_b="trans"),
        Variant("sddmm_csr_f16_int_non_trans_row", "sddmm", "csr", f16, f16, op_b="trans"),
        Variant("sddmm_csr_f16f32_int_non_non_row", "sddmm", "csr", f16, f32),
        Variant("sddmm_csr_c32_int_trans_non_row", "sddmm", "csr", c32, c32, op_a="trans"),
    ],
    # Sparse results: C = A @ B (A @ A when square, A @ A^T otherwise, as
    # tests/test_spgemm.py's input_mode=auto) and C = A + B (B = A^T when square,
    # otherwise a second value set on A's pattern).
    "spgemm_csr": [
        Variant("spgemm_csr_c32_int_non_non", "spgemm", "csr", c32, c32),
    ],
    "geam_csr": [
        Variant("geam_csr_f32_int", "geam", "csr", f32, f32),
        Variant("geam_csr_c32_int", "geam", "csr", c32, c32),
    ],
}

# generic key -> the column each script already uses for it. Keys missing from a
# map keep their generic name (the header is widened for them).
COLUMN_MAPS = {
    "spmv_csr": {
        "value_dtype": "dtype", "n_rows": "m", "n_cols": "n", "ours_ms": "ms",
        "speedup_vs_vendor": "speedup_vs_vendor", "speedup_vs_pytorch": "triton_speedup_vs_pytorch",
        "vendor_reason": "vendor_reason", "error": "reason",
    },
    "spmv_coo": {
        "ours_ms": "opt_ms", "vendor_ms": "cusparse_ms", "speedup_vs_vendor": "opt_speedup_vs_cusparse",
        "speedup_vs_pytorch": "opt_speedup_vs_pytorch", "max_error": "err_opt", "vendor_max_error": "err_cu",
    },
    "spmv_csc": {
        "ours_ms": "csc_ms", "vendor_ms": "cusparse_ms", "speedup_vs_vendor": "csc_speedup_vs_cusparse",
        "speedup_vs_pytorch": "csc_speedup_vs_pytorch", "max_error": "err",
    },
    "spmm_csr": {
        "ours_ms": "triton_ms", "vendor_ms": "cusparse_ms", "speedup_vs_vendor": "triton_speedup_vs_cusparse",
        "speedup_vs_pytorch": "triton_speedup_vs_pytorch", "vendor_max_error": "err_cu",
    },
    "spmm_bell": {
        "value_dtype": "dtype", "ours_ms": "ms", "speedup_vs_vendor": "speedup_vs_vendor",
        "speedup_vs_pytorch": "triton_speedup_vs_pytorch", "vendor_max_error": "err_vs_vendor",
        "error": "reason",
    },
    "spmm_coo": {
        "value_dtype": "dtype", "ours_ms": "ms", "vendor_ms": "cusparse_ms", "pytorch_ms": "torch_ms",
        "speedup_vs_vendor": "cusparse_vs_alg_speedup", "speedup_vs_pytorch": "triton_speedup_vs_pytorch",
        "vendor_max_error": "err_vs_cusparse", "vendor_reason": "cusparse_reason", "error": "reason",
    },
    "spmm_csc": {
        "value_dtype": "dtype", "ours_ms": "ms", "vendor_ms": "cusparse_ms",
        "pytorch_ms": "pytorch_ms", "speedup_vs_vendor": "cusparse_vs_alg_speedup",
        "speedup_vs_pytorch": "triton_speedup_vs_pytorch", "vendor_max_error": "err_vs_cusparse",
        "vendor_reason": "cusparse_reason", "error": "reason",
    },
    "sddmm_csr": {
        "ours_ms": "triton_ms", "vendor_ms": "cusparse_ms", "speedup_vs_vendor": "triton_speedup_vs_cusparse",
        "speedup_vs_pytorch": "triton_speedup_vs_pytorch", "vendor_max_error": "err_cu",
        "vendor_reason": "cu_reason", "dense_cols": "k",
    },
    "spgemm_csr": {
        "ours_ms": "triton_ms", "vendor_ms": "cusparse_ms", "speedup_vs_vendor": "triton_speedup_vs_cusparse",
        "speedup_vs_pytorch": "triton_speedup_vs_pytorch", "vendor_max_error": "err_cu",
        "pytorch_max_error": "err_pt", "vendor_reason": "cusparse_reason",
    },
    "geam_csr": {
        "ours_ms": "triton_ms", "vendor_ms": "cusparse_ms", "speedup_vs_vendor": "triton_speedup_vs_cusparse",
        "speedup_vs_pytorch": "triton_speedup_vs_pytorch", "vendor_max_error": "cusparse_max_error",
        "vendor_reason": "cusparse_reason",
    },
}
# Script columns that must hold a fixed value on q4 rows (e.g. their ``alg``).
CONSTANTS = {
    "spmv_csr": {"alg": "q4"},
    "spmm_coo": {"alg": "q4"},
    "spmm_csc": {"alg": "q4"},
    "spmm_bell": {"alg": "q4", "block_dim": 2, "layout": "row", "index_dtype": "int32"},
}
BELL_BLOCK = 2  # the runner's spmm_bell command measures --block-dims 2
# Blocked-ELL pads every block row to the widest one; past this much combined
# data+index storage the conversion is skipped rather than risk an OOM. Mirrors
# tests/test_spmm_bell.py's DEFAULT_MAX_BELL_STORAGE_MB (2048 MiB, data+index) --
# that test already clears ASIC_680ks.mtx at this threshold, whereas the old
# values-only 1 GiB cap here rejected it on every backend (MUSA/DCU/MACA).
_BELL_MAX_STORAGE_BYTES = 2048 * 1024 * 1024

_TOL = {torch.float16: 2e-3, torch.bfloat16: 1e-2, torch.float32: 1e-4, torch.complex64: 1e-4}


def _name(dtype):
    return str(dtype).replace("torch.", "")


def _compute_dtype(v):
    if v.x is not None:  # real A x complex x
        return v.x
    if v.value in (torch.float16, torch.bfloat16):
        return torch.float32
    if v.value == torch.int8:
        return v.out
    return v.value


def _wide_np(t):
    return t.detach().cpu().to(torch.complex128 if t.is_complex() else torch.float64).numpy()


def _rand(shape, dtype, gen):
    if dtype == torch.int8:
        return torch.randint(-3, 4, shape, dtype=dtype, generator=gen)
    if dtype.is_complex:
        return torch.randn(shape, dtype=dtype, generator=gen)
    return torch.randn(shape, generator=gen).to(dtype)


def _matrix_values(csr, dtype, gen):
    """Values in ``dtype``: int8 is drawn (.mtx values do not fit), halves are scaled."""
    if dtype == torch.int8:
        return torch.randint(-3, 4, (csr.nnz,), dtype=dtype, generator=gen)
    data = np.asarray(csr.data)
    if np.iscomplexobj(data) and not dtype.is_complex:
        data = data.real
    t = torch.from_numpy(np.ascontiguousarray(data, dtype=np.float64))
    if dtype.is_complex:
        t = torch.complex(t, torch.randn(csr.nnz, dtype=torch.float64, generator=gen))
    elif dtype in (torch.float16, torch.bfloat16):
        t = t / max(1.0, float(t.abs().max()))
    return t.to(dtype)


def _error(got, ref):
    got = _wide_np(got) if torch.is_tensor(got) else np.asarray(got)
    scale = max(1.0, float(np.abs(ref).max())) if ref.size else 1.0
    return float(np.abs(got - ref).max() / scale) if ref.size else 0.0


def _passes(out_dtype, err):
    if not (out_dtype.is_floating_point or out_dtype.is_complex):
        return err == 0.0
    return err <= _TOL.get(out_dtype, 1e-10)


def _ratio(base, ours):
    return None if base is None or not ours else base / ours


def _op_sp(a, op):
    return a if op == "non" else (a.T if op == "trans" else a.conj().T)


def _op_t(t, op):
    return t if op == "non" else (t.t() if op == "trans" else t.conj().t())


def _col_major(t):
    return t.t().contiguous().t()


def _sparse_torch(ptr, cols, values, shape, op):
    """PyTorch CSR of op(A), built outside the timed window."""
    a = torch.sparse_csr_tensor(ptr.long(), cols.long(), values, shape)
    if op == "non":
        return a
    t = a.to_sparse_coo().t()
    if op == "conj":
        t = t.conj().resolve_conj()
    return t.coalesce().to_sparse_csr()


class _Matrix:
    """One .mtx file on the device, in each layout the variants need."""

    def __init__(self, path, dev):
        self.path = path
        self.csr = read_scipy_csr(path)
        self.shape = tuple(int(s) for s in self.csr.shape)
        self.dev = dev
        self.ptr = torch.from_numpy(self.csr.indptr.astype(np.int32)).to(dev)
        self.cols = torch.from_numpy(self.csr.indices.astype(np.int32)).to(dev)
        rows = np.repeat(np.arange(self.shape[0], dtype=np.int32), np.diff(self.csr.indptr))
        self.rows = torch.from_numpy(rows).to(dev)
        csc = self.csr.tocsc()
        csc.sort_indices()
        self.csc_order = torch.from_numpy(
            sp.csr_matrix(
                (np.arange(self.csr.nnz, dtype=np.float64) + 1, self.csr.indices, self.csr.indptr), self.shape
            ).tocsc().data.astype(np.int64) - 1
        )
        self.csc_ptr = torch.from_numpy(csc.indptr.astype(np.int32)).to(dev)
        self.csc_rows = torch.from_numpy(csc.indices.astype(np.int32)).to(dev)

    def bell(self, values, bd):
        """Blocked-ELL of this matrix: (data[mb, width, bd, bd], block cols[mb, width]).

        Built on the device from the CSR arrays (torch.unique over block keys); rows and
        columns are padded to multiples of ``bd``.
        """
        m, n = self.shape
        mb, nb = -(-m // bd), -(-n // bd)
        rows, cols = self.rows.long(), self.cols.long()
        keys = (rows // bd) * nb + cols // bd
        uniq, inverse = torch.unique(keys, return_inverse=True)
        brow, bcol = uniq // nb, uniq % nb
        counts = torch.bincount(brow, minlength=mb)
        width = max(1, int(counts.max().item())) if uniq.numel() else 1
        stored_values = mb * width * bd * bd
        index_values = mb * width
        storage_bytes = stored_values * values.element_size() + index_values * 4  # index is int32
        if storage_bytes > _BELL_MAX_STORAGE_BYTES:
            raise MemoryError(
                f"Blocked-ELL would store {stored_values} values + {index_values} indices "
                f"({storage_bytes / (1024.0 * 1024.0):.1f} MiB > "
                f"{_BELL_MAX_STORAGE_BYTES / (1024.0 * 1024.0):.1f} MiB guard)"
            )
        starts = torch.cumsum(counts, 0) - counts
        slot = torch.arange(uniq.numel(), device=keys.device) - starts[brow]
        data = torch.zeros(mb, width, bd, bd, dtype=values.dtype, device=values.device)
        data[brow[inverse], slot[inverse], rows % bd, cols % bd] = values
        index = torch.full((mb, width), -1, dtype=torch.int32, device=values.device)
        index[brow, slot] = bcol.to(torch.int32)
        return data, index, (mb * bd, nb * bd)

    def arrays(self, fmt, values):
        """(values, a, b) in cusparse_generic_baseline's order for ``fmt``."""
        if fmt == "csr":
            return values, self.cols, self.ptr
        if fmt == "coo":
            return values, self.rows, self.cols
        order = self.csc_order.to(values.device)
        csc_values = _gather_values(values, order).contiguous()
        return csc_values, self.csc_rows, self.csc_ptr

    def scipy(self, values_cpu):
        return sp.csr_matrix((_wide_np(values_cpu), self.csr.indices, self.csr.indptr), self.shape)


# A baseline is only a baseline if it computes the right thing. Loose enough for
# TF32 (cuSPARSE's float32 Blocked-ELL SpMM runs on tensor cores, ~5e-4), tight
# enough to reject a result that silently was not computed: cuSPARSE Blocked-ELL
# SpMM on roadNet-TX (696,692 block rows) returns in 3 us with every output 0 and
# no error status.
_VENDOR_MAX_ERROR = 1e-2


def _vendor(row, build, baseline=cusparse_baseline):
    reason = baseline.skip_reason()
    plan = None
    if reason is None:
        try:
            plan, check = build()
            plan.run()
            err = check()
            row["vendor_max_error"] = err
            valid = (_passes(getattr(torch, row["out_dtype"]), err) if baseline is cann_baseline
                     else err <= _VENDOR_MAX_ERROR)
            if valid:
                if baseline is cann_baseline:
                    plan.check = check
                return plan, None
            plan.close()
            reason = f"{getattr(baseline, 'NAME', 'cuSPARSE')} result off by {err:.3g} (relative); baseline not used"
        except Exception as exc:
            if baseline is cann_baseline and plan is not None:
                plan.close()
            reason = f"{type(exc).__name__}: {exc}"
    if baseline is cann_baseline:
        row.update(cann_status="FAIL", cann_reason=reason)
    row["vendor_reason"] = reason
    return None, reason


def _time_vendor(row, plan, warmup, iters):
    if plan is not None:
        try:
            _, elapsed_ms = _benchmark_cuda_op(plan.run, warmup, iters)
            if row.get("baseline_kind") == "cann":
                plan.run()
                post_error = plan.check()
                if _passes(getattr(torch, row["out_dtype"]), post_error):
                    error = max(row["vendor_max_error"], post_error)
                    cann_baseline.record_result(row, plan, elapsed_ms, error, row["ours_ms"])
                else:
                    row.update(cann_status="FAIL", cann_reason=f"CANN post-timing CPU golden validation failed: {post_error}")
            else:
                row["vendor_ms"] = elapsed_ms
        finally:
            plan.close()


def _time_pytorch(row, build, warmup, iters, reference):
    try:
        op = build()
        # Checked like the vendor baseline: Iluvatar's torch.sparse returns wrong
        # values without raising, and a speedup over a wrong result is meaningless.
        got = op()
        if got.layout != torch.strided:
            got = got.values()
        elif got.dim() and got.shape[0] > reference.shape[0]:
            got = got[: reference.shape[0]]  # BELL pads rows
        err = _error(got, reference)
        row["pytorch_max_error"] = err
        if err > _VENDOR_MAX_ERROR:
            row["pytorch_reason"] = f"PyTorch result off by {err:.3g} (relative); baseline not used"
            return
        _, row["pytorch_ms"] = _benchmark_cuda_op(op, warmup, iters)
    except Exception as exc:  # e.g. MUSA registers no sparse matmul, no sparse int8
        row["pytorch_reason"] = f"{type(exc).__name__}: {exc}"


def _time_maca_sddmm_pytorch(row, build, warmup, iters, reference):
    """Publish only validated local timings; a broken sparse API is not a baseline."""
    row.pop("pytorch_ms", None)
    row.pop("pytorch_reason", None)

    def validate(got):
        if got.layout != torch.strided:
            got = got.values()
        if tuple(got.shape) != tuple(reference.shape):
            raise ValueError("PyTorch SDDMM baseline output shape mismatch")
        err = _error(got, reference)
        row["pytorch_max_error"] = err
        if not np.isfinite(err) or err > _VENDOR_MAX_ERROR:
            raise ValueError(f"PyTorch result off by {err:.3g} (relative); baseline not used")

    for fallback in (False, True):
        try:
            op = build(fallback=fallback)
            validate(op())
            got, elapsed = _benchmark_cuda_op(op, warmup, iters)
            validate(got)  # Validate the actual timed output as well as the probe.
            if elapsed is None or not np.isfinite(elapsed) or elapsed <= 0:
                raise ValueError("PyTorch SDDMM baseline returned invalid latency")
            row["pytorch_ms"] = elapsed
            return
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            if not fallback:
                row["pytorch_sampled_addmm_reason"] = reason
            else:
                row["pytorch_reason"] = reason


def _time_cupy(row, mat, values, dense, op_a, op_b, warmup, iters, reference):
    """CuPy CSR of op(A), with the same outside-timing setup as PyTorch."""
    try:
        import cupy as cp
        import cupyx.scipy.sparse as cps
        compute = torch.float32 if values.dtype in (torch.float16, torch.bfloat16, torch.int8) else values.dtype
        compute = torch.promote_types(compute, dense.dtype)
        row["cupy_compute_dtype"] = _name(compute)
        a = cps.csr_matrix((cp.from_dlpack(values.to(compute)),
                            cp.from_dlpack(mat.cols), cp.from_dlpack(mat.ptr)), shape=mat.shape)
        if op_a != "non":
            a = (a.conj().T if op_a == "conj" else a.T).tocsr()
        b = cp.from_dlpack(_op_t(dense, op_b).to(compute).contiguous())
        if b.ndim == 2:
            # CuPy converts a row-major RHS inside sparse matmul. Hoist it out,
            # just like its sparse-format setup and our prepared layout setup.
            b = cp.asfortranarray(b)
        row["cupy_rhs_layout"] = "column-major" if b.ndim == 2 else "vector"
        run = lambda: a @ b
        output, elapsed = _benchmark_cuda_op(run, warmup, iters)
        error = _error(cp.asnumpy(output), reference)
        row["cupy_max_error"] = error
        if error > _TOL.get(compute, 1e-10):
            raise RuntimeError(f"CuPy correctness check failed: {error}")
        row["cupy_ms"] = elapsed
    except Exception as exc:
        row["cupy_reason"] = f"{type(exc).__name__}: {exc}"


def _ascend_prepare(row, device, build):
    synchronize = torch.device(device).type == "npu"
    if synchronize:
        torch.npu.synchronize(device)
    started = time.perf_counter()
    prepared = build()
    if synchronize:
        torch.npu.synchronize(device)
    row["ours_prepare_ms"] = (time.perf_counter() - started) * 1000
    row["ours_timing_scope"] = "prepared_compute; structural expansion and conversion excluded"
    return prepared


def _spmv(v, mat, gen, warmup, iters, row):
    m, n = mat.shape
    x_len = n if v.op_a == "non" else m
    y_len = m if v.op_a == "non" else n
    vals_cpu = _matrix_values(mat.csr, v.value, gen)
    x_cpu = _rand((x_len,), v.x or v.value, gen)
    ref = _op_sp(mat.scipy(vals_cpu), v.op_a) @ _wide_np(x_cpu)
    vals, x = vals_cpu.to(mat.dev), x_cpu.to(mat.dev)
    default_out = v.x or ({torch.int8: torch.int32}.get(v.value, v.value))
    kw = {} if v.out == default_out else {"out_dtype": v.out}
    mixed = mixed_spmx.spmv_needs_mixed(
        v.value, x.dtype, None, kw.get("out_dtype"), coo=v.fmt == "coo"
    ) or (v.fmt == "csc" and v.value in (torch.float16, torch.bfloat16, torch.int8))
    csc_vals = mat.arrays("csc", vals)[0] if v.fmt == "csc" else None
    if mixed or _is_ascend_runtime():
        row["timed"] = "call"
        if v.fmt == "csr":
            if v.name == "spmv_csr_f32c32_int_non" and not _is_ascend_runtime():
                prepared = mixed_spmx.prepare_spmv_csr_mixed(
                    vals, mat.cols, mat.ptr, x.dtype, mat.shape,
                    out_dtype=v.out, route=os.environ.get(
                        "FLAGSPARSE_ILUVATAR_CSR_COMPLEX_ROUTE", "auto"
                    ),
                )
                target = torch.empty(y_len, dtype=v.out, device=mat.dev)
                # MUSA keeps its own call route; there the plan only holds the inputs.
                row["timed"] = "call" if prepared.route == "call" else "prepared"
                ours = lambda: fs.flagsparse_spmv_csr(  # noqa: E731
                    prepared=prepared, x=x, out=target
                )
            elif _is_ascend_runtime():
                if mixed:
                    prepared = _ascend_prepare(
                        row, mat.dev, lambda: mixed_spmx.prepare_spmv_csr_mixed(
                            vals, mat.cols, mat.ptr, x.dtype, mat.shape,
                            out_dtype=v.out, op=v.op_a,
                        ),
                    )
                else:
                    prepared = fs.prepare_spmv_csr(
                        vals, mat.cols, mat.ptr, mat.shape, op=v.op_a
                    )
                row["timed"] = "prepared"
                ours = lambda: fs.flagsparse_spmv_csr(  # noqa: E731
                    prepared=prepared, x=x
                )
            else:
                if mixed and not _is_ascend_runtime():
                    # The vendor writes a preallocated y; so does the prepared path below.
                    kw["out"] = torch.empty(y_len, dtype=v.out, device=mat.dev)
                ours = lambda: fs.flagsparse_spmv_csr(vals, mat.cols, mat.ptr, x, shape=mat.shape, op=v.op_a, **kw)  # noqa: E731
        elif v.fmt == "coo":
            prepared = fs.prepare_spmv_coo(
                vals, mat.rows, mat.cols, mat.shape, op=v.op_a
            )
            row["timed"] = "prepared"
            ours = lambda: fs.flagsparse_spmv_coo(  # noqa: E731
                prepared=prepared, x=x, **kw
            )
        else:
            if _is_ascend_runtime():
                prepared = _ascend_prepare(
                    row, mat.dev, lambda: fs.prepare_spmv_csc(
                        csc_vals, mat.csc_rows, mat.csc_ptr, mat.shape, op=v.op_a, x=x
                    ),
                )
                row["timed"] = "prepared"
                ours = lambda: fs.flagsparse_spmv_csc(  # noqa: E731
                    prepared=prepared, x=x, **kw
                )
            else:
                ours = lambda: fs.flagsparse_spmv_csc(csc_vals, mat.csc_rows, mat.csc_ptr, x, shape=mat.shape, op=v.op_a, **kw)  # noqa: E731
    else:
        row["timed"] = "prepared"
        if v.fmt == "csr":
            prepared = fs.prepare_spmv_csr(vals, mat.cols, mat.ptr, mat.shape, op=v.op_a)
            if (
                _is_rocm_runtime()
                and prepared.alg == "row_tile"
                and v.op_a == "non"
                and v.value in (
                    torch.float16,
                    torch.bfloat16,
                    torch.float32,
                    torch.float64,
                    torch.complex64,
                )
            ):
                # The vendor plan owns its output buffer. Bind the same
                # prepared Triton launch so allocation and wrapper dispatch do
                # not dominate short-row delivery timings.
                target = torch.empty(m, dtype=v.out, device=mat.dev)
                ours = _prepared_row_tile_op(prepared, x, target)
            else:
                target = torch.empty(y_len, dtype=v.out, device=mat.dev)
                ours = lambda: fs.flagsparse_spmv_csr(  # noqa: E731
                    prepared=prepared, x=x, out=target
                )
        elif v.fmt == "coo":
            prepared = fs.prepare_spmv_coo(vals, mat.rows, mat.cols, mat.shape, op=v.op_a)
            ours = lambda: fs.flagsparse_spmv_coo(prepared=prepared, x=x)  # noqa: E731
        else:
            prepared = fs.prepare_spmv_csc(csc_vals, mat.csc_rows, mat.csc_ptr, mat.shape, op=v.op_a)
            ours = lambda: fs.flagsparse_spmv_csc(prepared=prepared, x=x)  # noqa: E731
    first = ours()
    row["max_error"] = _error(first, ref)
    row["out_dtype"] = _name(first.dtype)
    last, row["ours_ms"] = _benchmark_cuda_op(ours, warmup, iters)
    post_error = _error(last, ref)
    row["max_error"] = max(row["max_error"], post_error) if np.isfinite(post_error) else float("inf")

    baseline = (
        cann_baseline
        if _is_ascend_runtime() and v.name in ("spmv_csc_i8f32_int_non", "spmv_csr_f16_int_trans")
        else cusparse_baseline
    )
    if baseline is cann_baseline:
        cann_baseline.mark_row(row)

    def build_vendor():
        y = torch.empty(y_len, dtype=v.out, device=mat.dev)
        plan = baseline.prepare_spmv(v.fmt, mat.arrays(v.fmt, vals), mat.shape, x, y, v.op_a, _compute_dtype(v))
        return plan, lambda: _error(y, ref)

    plan, _ = _vendor(row, build_vendor, baseline)
    try:
        _time_vendor(row, plan, warmup, iters)
    except Exception as exc:
        if baseline is not cann_baseline:
            raise
        row.update(cann_status="FAIL", cann_reason=f"{type(exc).__name__}: {exc}")

    def build_torch():
        c = _compute_dtype(v) if v.value in (torch.int8, torch.float16, torch.bfloat16) else (v.x or v.value)
        c = torch.float32 if c == torch.int32 else c
        if _is_ascend_runtime():
            values = vals.to(c)
            dense = x.to(c)
            if v.op_a == "non":
                target = mat.rows.to(torch.int64)
                source_index = mat.cols.to(torch.int64)
                out_size = m
            else:
                target = mat.cols.to(torch.int64)
                source_index = mat.rows.to(torch.int64)
                values = values.conj() if v.op_a == "conj" else values
                out_size = n

            def index_add_spmv():
                product = values * dense.index_select(0, source_index)
                if product.is_complex():
                    out = torch.zeros(out_size, dtype=c, device=mat.dev)
                    torch.view_as_real(out).index_add_(
                        0, target, torch.view_as_real(product)
                    )
                    return out
                out = torch.zeros(out_size, dtype=c, device=mat.dev)
                out.index_add_(0, target, product)
                return out

            return index_add_spmv
        a = _sparse_torch(mat.ptr, mat.cols, vals.to(c), mat.shape, v.op_a)
        xc = x.to(c)
        return lambda: a @ xc

    _time_pytorch(row, build_torch, warmup, iters, ref)
    if os.environ.get("FLAGSPARSE_BENCH_CUPY") == "1":
        _time_cupy(row, mat, vals, x, v.op_a, "non", warmup, iters, ref)
    return v.out


def _spmm(v, mat, gen, warmup, iters, row):
    prepared = None
    m, n = mat.shape
    k_eff, m_eff = (n, m) if v.op_a == "non" else (m, n)
    vals_cpu = _matrix_values(mat.csr, v.value, gen)
    b_cpu = _rand((k_eff, DENSE_COLS) if v.op_b == "non" else (DENSE_COLS, k_eff), v.value, gen)
    ref = _op_sp(mat.scipy(vals_cpu), v.op_a) @ _op_t(torch.from_numpy(_wide_np(b_cpu)), v.op_b).numpy()
    vals = vals_cpu.to(mat.dev)
    B = b_cpu.to(mat.dev)
    if v.layout == "col":
        B = _col_major(B)
    default_out = {torch.int8: torch.int32}.get(v.value, v.value)
    if v.fmt == "bell":
        return _spmm_bell(v, mat, vals, vals_cpu, B, ref, warmup, iters, row)
    kw = {} if v.out == default_out else {"out_dtype": v.out}
    if v.fmt == "csc":
        csc_vals, csc_rows, csc_ptr = mat.arrays("csc", vals)
        if _is_ascend_runtime() and v.value == torch.float16:
            row["timed"] = "prepared"
            prepared = mixed_spmx.prepare_spmm_csc_mixed(
                csc_vals, csc_rows, csc_ptr, mat.shape, out_dtype=v.out
            )
            B_eff = _op_t(B, v.op_b).to(prepared.acc_dtype)
            ours = lambda: mixed_spmx.spmm_csc_mixed_prepared(prepared, B_eff)
        elif _is_ascend_runtime():
            row["timed"] = "prepared"
            prepared = fs.prepare_spmm_csc_route(
                csc_vals, csc_rows, csc_ptr, mat.shape, op=v.op_a
            )
            B_eff = _op_t(B, v.op_b)
            ours = lambda: fs.flagsparse_spmm_csc_run(prepared, B_eff)
        else:
            row["timed"] = "call"
            ours = lambda: fs.flagsparse_spmm_csc(
                csc_vals, csc_rows, csc_ptr, _op_t(B, v.op_b), mat.shape, op=v.op_a, **kw
            )
    elif (
        v.fmt in ("csr", "coo")
        and (
            mixed_spmx.spmm_needs_mixed(v.value, None, kw.get("out_dtype"))
        )
    ):
        if _is_ascend_runtime() and v.fmt == "csr":
            row["timed"] = "prepared"
            prepared = _ascend_prepare(
                row, mat.dev, lambda: mixed_spmx.prepare_spmm_csr_mixed(
                    vals, mat.cols, mat.ptr, mat.shape, out_dtype=v.out, op=v.op_a
                ),
            )
            B_eff = _op_t(B, v.op_b).to(prepared.acc_dtype)
            ours = lambda: mixed_spmx.spmm_csr_mixed_prepared(prepared, B_eff)
        elif _is_ascend_runtime() and v.fmt == "coo":
            row["timed"] = "prepared"
            prepared = mixed_spmx.prepare_spmm_coo_mixed(
                vals, mat.rows, mat.cols, mat.shape, out_dtype=v.out
            )
            B_eff = _op_t(B, v.op_b).to(prepared.acc_dtype)
            ours = lambda: mixed_spmx.spmm_coo_mixed_prepared(prepared, B_eff)
        elif v.fmt == "csr":
            row["timed"] = "call"
            ours = lambda: fs.flagsparse_spmm_csr(  # noqa: E731
                vals, mat.cols, mat.ptr, B, mat.shape, op=v.op_a, op_b=v.op_b, **kw
            )
        else:
            row["timed"] = "call"
            ours = lambda: fs.flagsparse_spmm_coo(  # noqa: E731
                vals,
                mat.rows,
                mat.cols,
                B,
                mat.shape,
                op=v.op_a,
                **({"dense_layout": v.layout} if _is_ascend_runtime() else {}),
                **kw,
            )
    else:
        row["timed"] = "prepared"
        B_eff = _op_t(B, v.op_b)  # op(B) as a strided view; the run reads its strides
        if v.fmt == "csr":
            prepared = fs.prepare_spmm_csr_route(vals, mat.cols, mat.ptr, mat.shape, op=v.op_a)
            ours = lambda: fs.flagsparse_spmm_csr_run(  # noqa: E731
                prepared, B_eff, alg="auto", **({"dense_layout": v.layout} if _is_ascend_runtime() else {})
            )
        else:
            prepared = fs.prepare_spmm_coo_route(vals, mat.rows, mat.cols, mat.shape, op=v.op_a)
            ours = lambda: fs.flagsparse_spmm_coo_run(  # noqa: E731
                prepared, B_eff, alg="auto", **({"dense_layout": v.layout} if _is_ascend_runtime() else {})
            )
    first = ours()
    first = first[0] if isinstance(first, tuple) else first
    row["max_error"] = _error(first, ref)
    row["out_dtype"] = _name(first.dtype)
    last, row["ours_ms"] = _benchmark_cuda_op(ours, warmup, iters)
    last = last[0] if isinstance(last, tuple) else last
    post_error = _error(last, ref)
    row["max_error"] = max(row["max_error"], post_error) if np.isfinite(post_error) else float("inf")

    if _is_ascend_runtime():
        row.update(_ascend_execution_meta(
            prepared, "runner" if hasattr(prepared, "runner") else "ascend_runner"
        ))

    baseline = cann_baseline if _is_ascend_runtime() and v.fmt in ("coo", "csr", "csc") else cusparse_baseline
    if baseline is cann_baseline:
        cann_baseline.mark_row(row)

    def build_vendor():
        C = torch.empty(m_eff, DENSE_COLS, dtype=v.out, device=mat.dev)
        if v.layout == "col" and baseline is not cann_baseline:
            C = _col_major(C)
        plan = baseline.prepare_spmm(
            v.fmt, mat.arrays(v.fmt, vals), mat.shape, B, C, v.op_a, v.op_b, _compute_dtype(v)
        )
        return plan, lambda: _error(C, ref)

    plan, _ = _vendor(row, build_vendor, baseline)
    _time_vendor(row, plan, warmup, iters)

    def build_torch():
        c = torch.float32 if v.value in (torch.int8, torch.float16, torch.bfloat16) else v.value
        a = _sparse_torch(mat.ptr, mat.cols, vals.to(c), mat.shape, v.op_a)
        bc = _op_t(B, v.op_b).to(c)
        return lambda: torch.sparse.mm(a, bc)

    _time_pytorch(row, build_torch, warmup, iters, ref)
    if os.environ.get("FLAGSPARSE_BENCH_CUPY") == "1":
        _time_cupy(row, mat, vals, B, v.op_a, v.op_b, warmup, iters, ref)
    if (os.environ.get("FLAGSPARSE_BENCH_CAPI") == "1"
            and v.fmt == "csr" and v.value == torch.float32 and v.op_a == "trans"):
        from flagsparse_capi_bench import prepare_spmm
        target = torch.empty(m_eff, DENSE_COLS, dtype=v.out, device=mat.dev)
        run, close = prepare_spmm(vals, mat.cols, mat.ptr, mat.shape, B, target, v.op_a, v.op_b)
        try:
            result, elapsed = _benchmark_cuda_op(run, warmup, iters)
            row["capi_max_error"] = _error(result, ref)
            if not _passes(v.out, row["capi_max_error"]):
                raise RuntimeError("C API correctness check failed")
            row["capi_ms"] = elapsed
            row["capi_speedup_vs_pytorch"] = _ratio(row.get("pytorch_ms"), elapsed)
            row["capi_speedup_vs_cupy"] = _ratio(row.get("cupy_ms"), elapsed)
        finally:
            close()
    return v.out


def _spmm_bell(v, mat, vals, vals_cpu, B, ref, warmup, iters, row):
    """Blocked-ELL SpMM on the zero-padded matrix; the first n_rows rows are compared."""
    bd = BELL_BLOCK
    m, _ = mat.shape
    data, index, padded = mat.bell(vals, bd)
    B_pad = torch.zeros(padded[1], B.shape[1], dtype=B.dtype, device=B.device)
    B_pad[: B.shape[0]] = B
    row["timed"] = "prepared"
    prepared = fs.prepare_spmm_bell_route(data, index, padded, block_dim=bd)

    def ours():
        out = fs.flagsparse_spmm_bell_run(prepared, B_pad)
        return out[0] if isinstance(out, tuple) else out

    first = ours()
    row["max_error"] = _error(first[:m], ref)
    row["out_dtype"] = _name(first.dtype)
    _, row["ours_ms"] = _benchmark_cuda_op(ours, warmup, iters)

    def build_vendor():
        mb, width = index.shape
        ell_values = data.permute(0, 2, 1, 3).reshape(mb * bd, width * bd).contiguous()
        C = torch.empty(padded[0], B.shape[1], dtype=v.out, device=B.device)
        plan = cusparse_baseline.prepare_spmm(
            "bell", (ell_values, index, bd), padded, B_pad, C, "non", "non", _compute_dtype(v)
        )
        return plan, lambda: _error(C[:m], ref)

    plan, _ = _vendor(row, build_vendor)
    _time_vendor(row, plan, warmup, iters)

    def build_torch():
        a = _sparse_torch(mat.ptr, mat.cols, vals.to(v.value), mat.shape, "non")
        return lambda: torch.sparse.mm(a, B)

    _time_pytorch(row, build_torch, warmup, iters, ref)
    return v.out


def _sddmm_ref(mat, a_eff, b_eff):
    """Compute stored-entry dot products in float64/complex128 chunks."""
    rows = mat.rows.cpu().long().numpy()
    cols = mat.cols.cpu().long().numpy()
    # Complex q4 SDDMM must retain the imaginary component.  The previous
    # float64 buffer silently discarded it while assigning the einsum result,
    # making a correct complex kernel look like a benchmark failure.
    out_dtype = np.complex128 if np.iscomplexobj(a_eff) or np.iscomplexobj(b_eff) else np.float64
    out = np.empty(rows.size, dtype=out_dtype)
    for lo in range(0, rows.size, _SDDMM_REF_CHUNK):
        hi = min(lo + _SDDMM_REF_CHUNK, rows.size)
        out[lo:hi] = np.einsum("ij,ij->i", a_eff[rows[lo:hi]], b_eff[:, cols[lo:hi]].T)
    return out


def _ascend_complex_sddmm_reference(indices, indptr, x, y):
    row_ids = torch.repeat_interleave(
        torch.arange(indptr.numel() - 1, dtype=torch.int64, device=indices.device),
        indptr[1:] - indptr[:-1],
    )
    if row_ids.numel() == 0:
        return torch.empty(0, dtype=x.dtype, device=x.device)
    left = torch.view_as_real(x.resolve_conj()).index_select(0, row_ids)
    right = torch.view_as_real(y.resolve_conj()).index_select(0, indices.to(torch.int64))
    real = (left[..., 0] * right[..., 0] - left[..., 1] * right[..., 1]).sum(dim=1)
    imag = (left[..., 0] * right[..., 1] + left[..., 1] * right[..., 0]).sum(dim=1)
    return torch.view_as_complex(torch.stack((real, imag), dim=-1))


def _sddmm(v, mat, gen, warmup, iters, row):
    m, n = mat.shape
    kd = DENSE_COLS
    a_cpu = _rand((m, kd) if v.op_a == "non" else (kd, m), v.value, gen)
    b_cpu = _rand((kd, n) if v.op_b == "non" else (n, kd), v.value, gen)
    a_eff = _op_t(torch.from_numpy(_wide_np(a_cpu)), v.op_a).numpy()
    b_eff = _op_t(torch.from_numpy(_wide_np(b_cpu)), v.op_b).numpy()
    ref = _sddmm_ref(mat, a_eff, b_eff)
    A, B = a_cpu.to(mat.dev), b_cpu.to(mat.dev)
    if v.layout == "col":
        A, B = _col_major(A), _col_major(B)
    out_dtype = None if v.out == v.value else v.out

    if _is_ascend_runtime():
        row["timed"] = "prepared"
        prepared = fs.prepare_sddmm_csr(mat.cols, mat.ptr, mat.shape, k_hint=kd)

        def ours():
            return fs.flagsparse_sddmm_csr(
                prepared=prepared,
                x=A,
                y=B,
                op_a=v.op_a,
                op_b=v.op_b,
                dense_layout=v.layout,
                out_dtype=out_dtype,
            )
    else:
        row["timed"] = "prepared"
        prepared = fs.prepare_sddmm_csr(mat.cols, mat.ptr, mat.shape, k_hint=kd)

        def ours():
            return fs.flagsparse_sddmm_csr(
                x=A, y=B, prepared=prepared, op_a=v.op_a, op_b=v.op_b, dense_layout=v.layout,
                out_dtype=out_dtype,
            )

    first = ours()
    row["max_error"] = _error(first, ref)
    row["out_dtype"] = _name(first.dtype)
    row["dense_cols"] = kd
    _, row["ours_ms"] = _benchmark_cuda_op(ours, warmup, iters)

    def build_vendor():
        out_vals = torch.empty(mat.csr.nnz, dtype=v.out, device=mat.dev)
        plan = cusparse_baseline.prepare_sddmm(
            (None, mat.cols, mat.ptr), mat.shape, A, B, out_vals, v.op_a, v.op_b, _compute_dtype(v)
        )
        return plan, lambda: _error(out_vals, ref)

    plan, _ = _vendor(row, build_vendor)
    _time_vendor(row, plan, warmup, iters)

    def build_torch(fallback=False):
        compute = torch.float32 if v.value == torch.float16 else v.value
        row["pytorch_compute_dtype"] = _name(compute)
        # Transposed once here, outside the timed callable, so op='trans' and
        # layout='col' are judged on the kernel rather than on a transpose --
        # exactly as the sampled_addmm path below has always done.
        a_op, b_op = _op_t(A, v.op_a).to(compute), _op_t(B, v.op_b).to(compute)
        if fallback:
            # torch_npu registers no aten::sparse_sampled_addmm, so on Ascend
            # every op/layout variant of this operator used to carry no PyTorch
            # baseline at all and fell through to the scaled-H800 tier while the
            # plain non/non/row rows kept a PyTorch one -- the same kernel then
            # read 6.5x or 0.15x depending only on which tier its row landed in.
            # Fall back to the gather/multiply/sum formulation that the
            # sddmm_csr script already times for those rows, so all five
            # variants share one denominator. pytorch_formulation records which
            # formulation produced the number.
            row["pytorch_formulation"] = "gather/multiply/sum"
            indices = mat.cols
            indptr = mat.ptr.to(torch.int64)
            # _sddmm_reference indexes y by COLUMN id, so it wants (n, K).
            y_rows = b_op.t().contiguous()
            if _is_ascend_runtime() and compute.is_complex:
                row["pytorch_complex_strategy"] = "real_planes"
                return lambda: _ascend_complex_sddmm_reference(
                    indices, indptr, a_op, y_rows
                )
            return lambda: sddmm_csr._sddmm_reference(
                indices, indptr, a_op, y_rows, None, 1.0, 0.0
            )
        pattern = torch.sparse_csr_tensor(
            mat.ptr.long(), mat.cols.long(), torch.zeros(mat.csr.nnz, dtype=compute, device=mat.dev), mat.shape
        )
        sampled = lambda: torch.sparse.sampled_addmm(pattern, a_op, b_op, beta=0.0)
        row["pytorch_formulation"] = "sampled_addmm"
        if not _is_maca_runtime():
            try:
                sampled()
            except Exception as exc:
                row["pytorch_sampled_addmm_reason"] = f"{type(exc).__name__}: {exc}"
                return build_torch(fallback=True)
        return sampled

    if _is_maca_runtime():
        _time_maca_sddmm_pytorch(row, build_torch, warmup, iters, ref)
    else:
        _time_pytorch(row, build_torch, warmup, iters, ref)
    if os.environ.get("FLAGSPARSE_BENCH_CUPY") == "1":
        _time_cupy_sddmm(row, mat, A, B, v.op_a, v.op_b, warmup, iters, ref)
    return v.out


def _time_cupy_sddmm(row, mat, A, B, op_a, op_b, warmup, iters, reference):
    """CuPy gather/product/reduction; CuPy has no native sampled_addmm API.

    Chunking bounds temporary memory; gathering and reduction remain timed.
    Complex multiplication is not conjugated, matching sampled_addmm.
    """
    try:
        import cupy as cp
        compute = torch.float32 if A.dtype == torch.float16 else A.dtype
        a = cp.from_dlpack(_op_t(A, op_a).to(compute).contiguous())
        bt = cp.from_dlpack(_op_t(B, op_b).t().to(compute).contiguous())
        rows, cols = cp.from_dlpack(mat.rows), cp.from_dlpack(mat.cols)
        row["cupy_compute_dtype"] = _name(compute)
        row["cupy_method"] = "chunked gather, multiply, sum (not native cuSPARSE SDDMM)"
        row["cupy_chunk_nnz"] = 262144

        def run():
            out = cp.empty(cols.size, dtype=a.dtype)
            for lo in range(0, cols.size, 262144):
                hi = min(lo + 262144, cols.size)
                out[lo:hi] = cp.sum(a[rows[lo:hi]] * bt[cols[lo:hi]], axis=1)
            return out

        output, elapsed = _benchmark_cuda_op(run, warmup, iters)
        error = _error(cp.asnumpy(output), reference)
        row["cupy_max_error"] = error
        if error > _TOL.get(compute, 1e-10):
            raise RuntimeError(f"CuPy correctness check failed: {error}")
        row["cupy_ms"] = elapsed
    except Exception as exc:
        row["cupy_reason"] = f"{type(exc).__name__}: {exc}"


def _scipy_from(c_vals, c_cols, c_ptr, shape):
    return sp.csr_matrix(
        (_wide_np(c_vals), c_cols.detach().cpu().numpy(), c_ptr.detach().cpu().numpy()), shape
    )


def _sparse_error(result, reference):
    """Relative max error of a CSR result against a SciPy matrix (any column order)."""
    c_vals, c_cols, c_ptr = result[:3]
    diff = _scipy_from(c_vals, c_cols, c_ptr, reference.shape) - reference
    scale = max(1.0, float(abs(reference).max())) if reference.nnz else 1.0
    return float(abs(diff).max() / scale) if diff.nnz else 0.0


def _sparse_baseline(row, prefix, build, warmup, iters, reference):
    """Time a sparse-result baseline after checking it computes ``reference``."""
    plan = None
    try:
        plan = build()
        err = _sparse_error(plan.run(), reference)
        row[f"{prefix}_max_error"] = err
        if err > _VENDOR_MAX_ERROR:
            row[f"{prefix}_reason"] = f"result off by {err:.3g} (relative); baseline not used"
            return
        _, row[f"{prefix}_ms"] = _benchmark_cuda_op(plan.run, warmup, iters)
    except Exception as exc:
        row[f"{prefix}_reason"] = f"{type(exc).__name__}: {exc}"
    finally:
        if plan is not None and hasattr(plan, "close"):
            plan.close()


class _CallPlan:
    """A torch callable shaped like a cuSPARSE plan: ``run`` returns CSR arrays."""

    def __init__(self, fn):
        self._fn = fn

    def run(self):
        out = self._fn()
        if out.layout == torch.sparse_csr:
            return out.values(), out.col_indices(), out.crow_indices()
        return out


def _second_operand(v, mat, vals, vals_cpu, gen):
    """B for SpGEMM / geam: A^T (from the CSC arrays) when square or for SpGEMM."""
    t_vals = mat.arrays("csc", vals)[0]
    t_cpu = _gather_values(vals_cpu, mat.csc_order)
    t_shape = (mat.shape[1], mat.shape[0])
    t_scipy = sp.csr_matrix((_wide_np(t_cpu), mat.csc_rows.cpu().numpy(), mat.csc_ptr.cpu().numpy()), t_shape)
    return (t_vals, mat.csc_rows, mat.csc_ptr), t_shape, t_scipy


def _sparse_result(v, mat, gen, warmup, iters, row):
    native_geam = _is_ascend_runtime() and v.kind == "geam"
    if native_geam:
        cann_sparse_result_baseline.mark_row(row, "geam")
    m, n = mat.shape
    vals_cpu = _matrix_values(mat.csr, v.value, gen)
    vals = vals_cpu.to(mat.dev)
    A = (vals, mat.cols, mat.ptr)
    a_scipy = mat.scipy(vals_cpu)
    if v.kind == "spgemm":
        if m == n:
            B, b_shape, b_scipy = A, mat.shape, a_scipy
            row["input_mode"] = "A_EQUALS_B"
        else:
            B, b_shape, b_scipy = _second_operand(v, mat, vals, vals_cpu, gen)
            row["input_mode"] = "A_AT"
        reference = (a_scipy @ b_scipy).tocsr()
        ours = lambda: fs.flagsparse_spgemm_csr(*A, mat.shape, *B, b_shape)  # noqa: E731
        vendor = lambda: cusparse_baseline.prepare_spgemm_csr(A, mat.shape, B, b_shape)  # noqa: E731
        torch_b_shape = b_shape
    else:
        if m == n:
            B, _, b_scipy = _second_operand(v, mat, vals, vals_cpu, gen)
            row["input_mode"] = "A_PLUS_AT"
        else:
            b_cpu = _rand((mat.csr.nnz,), v.value, gen)
            B, b_scipy = (b_cpu.to(mat.dev), mat.cols, mat.ptr), mat.scipy(b_cpu)
            row["input_mode"] = "A_PLUS_A_PATTERN"
        reference = (a_scipy + b_scipy).tocsr()
        ours = lambda: fs.flagsparse_geam_csr(*A, *B, mat.shape, validate=False)  # noqa: E731
        vendor = lambda: cusparse_baseline.prepare_geam_csr(A, B, mat.shape, 1.0, 1.0)  # noqa: E731
        torch_b_shape = mat.shape
    row["timed"] = "call"  # count + allocate + fill on every call, as cuSPARSE's sequence
    first = ours()
    row["max_error"] = _sparse_error(first, reference)
    row["out_dtype"] = _name(first[0].dtype)
    row["nnz_c"] = int(first[0].numel())
    _, row["ours_ms"] = _benchmark_cuda_op(ours, warmup, iters)

    reason = cusparse_baseline.skip_reason()
    if native_geam:
        cann_sparse_result_baseline.measure(
            row, lambda: cann_sparse_result_baseline.prepare_geam_csr(A, B, mat.shape),
            lambda output: _sparse_error(output, reference), v.out,
            row["ours_ms"], warmup, iters,
        )
    elif reason is None:
        _sparse_baseline(row, "vendor", vendor, warmup, iters, reference)
    else:
        row["vendor_reason"] = reason

    def torch_plan():
        a = torch.sparse_csr_tensor(mat.ptr.long(), mat.cols.long(), vals, mat.shape)
        b = torch.sparse_csr_tensor(B[2].long(), B[1].long(), B[0], torch_b_shape)
        return _CallPlan((lambda: a @ b) if v.kind == "spgemm" else (lambda: a + b))

    _sparse_baseline(row, "pytorch", torch_plan, warmup, iters, reference)
    return v.out


_KINDS = {"spmv": _spmv, "spmm": _spmm, "sddmm": _sddmm, "spgemm": _sparse_result, "geam": _sparse_result}


def matrix_paths(inputs):
    paths = []
    for item in inputs or []:
        item = str(item)
        if os.path.isdir(item):
            paths.extend(sorted(glob.glob(os.path.join(item, "**", "*.mtx"), recursive=True)))
        elif item.endswith(".mtx"):
            paths.append(item)
    return list(dict.fromkeys(paths))


def run_variants(
    op, inputs, warmup, iters, seed=2026, log=print, variant_names=None, *, on_row=None
):
    """Generic rows for every q4 variant of ``op`` on every .mtx in ``inputs``."""
    dev = accelerator_device()
    gen = torch.Generator().manual_seed(seed)
    variants = VARIANTS[op]
    if variant_names is not None:
        requested = set(variant_names)
        known = {variant.name for variant in variants}
        unknown = sorted(requested - known)
        if unknown:
            raise ValueError(f"unknown {op} q4 variant(s): {', '.join(unknown)}")
        variants = [variant for variant in variants if variant.name in requested]
    rows = []
    for path in matrix_paths(inputs):
        try:
            mat = _Matrix(path, dev)
        except Exception as exc:
            log(f"[q4] {os.path.basename(path)}: cannot load: {exc}")
            continue
        for v in variants:
            row = {
                "variant": v.name,
                "matrix": os.path.basename(path),
                "value_dtype": _name(v.value),
                "index_dtype": "int32",
                "indptr_dtype": "int32",
                "op": v.op_a,
                "op_b": v.op_b,
                "layout": v.layout,
                "n_rows": mat.shape[0],
                "n_cols": mat.shape[1],
                "nnz": mat.csr.nnz,
            }
            if _is_ascend_runtime():
                row.update(execution_path="eager", implementation="torch_npu")
            try:
                out_dtype = _KINDS[v.kind](v, mat, gen, warmup, iters, row)
                row["status"] = "PASS" if _passes(out_dtype, row["max_error"]) else "FAIL"
                if row["status"] == "FAIL":
                    row["error"] = f"max error {row['max_error']:.3g} over tolerance"
            except Exception as exc:
                row["status"] = "ERROR"
                row["error"] = f"{type(exc).__name__}: {exc}"
            row["speedup_vs_vendor"] = _ratio(row.get("vendor_ms"), row.get("ours_ms"))
            row["speedup_vs_pytorch"] = _ratio(row.get("pytorch_ms"), row.get("ours_ms"))
            rows.append(row)
            if on_row is not None:
                on_row(row)
            log(
                f"[q4] {row['matrix']} {v.name}: {row['status']} ours={row.get('ours_ms')} "
                f"vendor={row.get('vendor_name', 'cuSPARSE')} vendor_ms={row.get('cann_ms', row.get('vendor_ms'))} "
                f"torch={row.get('pytorch_ms')} {row.get('error') or ''}"
            )
            if _is_ascend_runtime():
                torch._dynamo.reset()
                gc.collect()
                torch.npu.empty_cache()
    return rows


def append_to_csv(op, csv_path, rows):
    """Append ``rows`` to the script's CSV under its column names, widening the header."""
    mapping = COLUMN_MAPS[op]
    translated = []
    for row in rows:
        out = {mapping.get(k, k): v for k, v in row.items()}
        out.update(CONSTANTS.get(op, {}))
        translated.append(out)
    existing, fields = [], []
    if os.path.isfile(csv_path) and os.path.getsize(csv_path):
        with open(csv_path, newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fields = list(reader.fieldnames or [])
            existing = list(reader)
    for row in translated:
        fields += [k for k in row if k not in fields]
    temp_path = f"{csv_path}.tmp"
    with open(temp_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(existing)
        for row in translated:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in fields})
    os.replace(temp_path, csv_path)
    return len(translated)


def run_and_append(op, inputs, csv_path, warmup, iters, variant_names=None, *, checkpoint=False):
    """Entry point for the scripts: measure ``op``'s q4 variants, append to ``csv_path``."""
    if os.environ.get("FLAGSPARSE_OPTEST_CORE_ONLY") == "1" and variant_names is None:
        # GEAM uses this module for its entire benchmark. Other scripts already
        # measured their core case, so their extra delivery variants are omitted.
        if op == "geam_csr":
            variant_names = ("geam_csr_f32_int",)
        else:
            return 0
    if not csv_path:
        print("[q4] --q4-variants needs the script's CSV output option; skipped")
        return 0
    def save_row(row):
        append_to_csv(op, csv_path, [row])

    rows = run_variants(
        op, inputs, warmup, iters, variant_names=variant_names,
        on_row=save_row if checkpoint else None,
    )
    count = len(rows) if checkpoint else append_to_csv(op, csv_path, rows)
    failed = sum(1 for r in rows if r.get("status") != "PASS")
    print(f"[q4] appended {count} {op} q4-variant row(s) to {csv_path}; {failed} not PASS")
    return count
