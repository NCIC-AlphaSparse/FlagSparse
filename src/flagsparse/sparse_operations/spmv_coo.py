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

"""COO SpMV **without CSR / indptr** (fp32/fp64/complex64/complex128).

- ``sort_by_row=True`` (default): lex-sort (row,col), build compact **row-run** offsets
  ``seg_starts`` (length #runs+1, not ``n_rows+1``), one Triton program per run — register
  reduction + single ``tl.store`` per output row (no atomics on ``y``).
- ``sort_by_row=False``: grid over NNZ with ``tl.atomic_add`` (slower / contentions).

Storage: sorted ``data, row, col`` plus optional ``seg_starts`` vector. Prepared
gather routes additionally store row pointers; callers still provide COO arrays.
Ascend FP32 reads the original COO order regardless of ``sort_by_row``.
"""

from ._common import *
from . import mixed_spmx as _mixed_spmx
from ._rocm_sparse_cache import TensorPlanCache

import os
import time
from functools import lru_cache

import triton
import triton.language as tl

_CUDA_SPARSE = None
_ROCM_COO_LAUNCH_CACHE = TensorPlanCache()

SUPPORTED_SPMV_COO_VALUE_DTYPES = (
    torch.float32,
    torch.float64,
    torch.complex64,
    torch.complex128,
)

SPMV_COO_OP_NON = 0
SPMV_COO_OP_TRANS = 1
SPMV_COO_OP_CONJ_TRANS = 2
SPMV_COO_OP_NAMES = {
    SPMV_COO_OP_NON: "non",
    SPMV_COO_OP_TRANS: "trans",
    SPMV_COO_OP_CONJ_TRANS: "conj",
}
_SPMV_COO_OP_NAME_TO_CODE = {name: code for code, name in SPMV_COO_OP_NAMES.items()}


def _spmv_coo_dtype_error_message():
    return "COO SpMV supports float32, float64, complex64, and complex128"


def _normalize_spmv_coo_op(op=None, transpose=False):
    if op is None:
        return SPMV_COO_OP_TRANS if bool(transpose) else SPMV_COO_OP_NON
    if isinstance(op, str):
        token = op.strip().lower()
        if token not in _SPMV_COO_OP_NAME_TO_CODE:
            raise ValueError("op must be one of: 0=non, 1=trans, 2=conj")
        return _SPMV_COO_OP_NAME_TO_CODE[token]
    try:
        op_code = int(op)
    except (TypeError, ValueError) as exc:
        raise ValueError("op must be one of: 0=non, 1=trans, 2=conj") from exc
    if op_code not in SPMV_COO_OP_NAMES:
        raise ValueError("op must be one of: 0=non, 1=trans, 2=conj")
    return op_code


def _spmv_coo_op_to_name(op):
    op_code = _normalize_spmv_coo_op(op)
    return SPMV_COO_OP_NAMES[op_code]


def _spmv_coo_op_transposes(op):
    return _normalize_spmv_coo_op(op) in (
        SPMV_COO_OP_TRANS,
        SPMV_COO_OP_CONJ_TRANS,
    )


def _normalize_spmv_coo_index_fallback_policy(index_fallback_policy):
    policy = str(index_fallback_policy).lower()
    if policy not in ("auto", "strict"):
        raise ValueError("index_fallback_policy must be 'auto' or 'strict'")
    return policy


class PreparedCoo:
    """Prepared COO structure metadata that can serve non/trans/conj at runtime."""

    __slots__ = (
        "data_non",
        "row_non",
        "col_non",
        "seg_starts_non",
        "data_trans",
        "row_trans",
        "col_trans",
        "seg_starts_trans",
        "shape",
        "n_rows",
        "n_cols",
        "nnz",
        "sort_by_row",
        "op",
        "transpose",
        "transpose_csr_plan",
        "transpose_torch_plan",
        "non_csr_plan",
        "sell_plans",
        "sell_choices",
        "sell_times",
        "mixed_plans",
        "index_fallback_policy",
        "index_fallback_applied",
        "index_fallback_reason",
    )

    def __init__(
        self,
        data_non,
        row_non,
        col_non,
        shape,
        seg_starts_non=None,
        data_trans=None,
        row_trans=None,
        col_trans=None,
        seg_starts_trans=None,
        sort_by_row=True,
        transpose=False,
        op=None,
        index_fallback_policy="auto",
        index_fallback_applied=False,
        index_fallback_reason=None,
    ):
        self.data_non = data_non
        self.row_non = row_non
        self.col_non = col_non
        self.seg_starts_non = seg_starts_non
        self.data_trans = data_trans if data_trans is not None else data_non
        self.row_trans = row_trans if row_trans is not None else col_non
        self.col_trans = col_trans if col_trans is not None else row_non
        native_fp32 = _ascend_native_coo_fp32(data_non)
        if _is_ascend_runtime() and not native_fp32:
            self.row_non = self.row_non.to(torch.int64).contiguous()
            self.col_non = self.col_non.to(torch.int64).contiguous()
            self.row_trans = self.row_trans.to(torch.int64).contiguous()
            self.col_trans = self.col_trans.to(torch.int64).contiguous()
        self.seg_starts_trans = seg_starts_trans
        self.shape = (int(shape[0]), int(shape[1]))
        self.n_rows, self.n_cols = self.shape
        self.nnz = int(data_non.numel())
        self.sort_by_row = bool(sort_by_row)
        self.op = _normalize_spmv_coo_op(op, transpose=transpose)
        self.transpose = _spmv_coo_op_transposes(self.op)
        self.transpose_csr_plan = None
        self.transpose_torch_plan = None
        self.non_csr_plan = None
        self.sell_plans = {}
        self.sell_choices = {}
        self.sell_times = {}
        self.mixed_plans = TensorPlanCache(maxsize=2) if _is_iluvatar_runtime() else None
        if self.sort_by_row and not native_fp32 and self.data_trans.dtype in (
            torch.float32,
            torch.complex64,
        ):
            from . import _spmv_csr_transpose

            if _is_mthreads_runtime():
                boundaries = torch.arange(self.n_cols + 1, device=self.row_trans.device,
                                          dtype=self.row_trans.dtype)
                ptr = torch.searchsorted(self.row_trans, boundaries).to(self.row_trans.dtype)
            else:
                counts = torch.bincount(self.row_trans.long(), minlength=self.n_cols)
                ptr = torch.cat((counts.new_zeros(1), counts.cumsum(0))).to(
                    self.row_trans.dtype
                )
            self.transpose_csr_plan = _spmv_csr_transpose.make_plan(
                self.col_trans, ptr, None, self.n_cols
            )
            if (
                _backend_name() == "cuda" or _is_maca_runtime() or _is_rocm_runtime()
            ) and self.data_non.dtype == torch.complex64:
                counts = torch.bincount(self.row_non.long(), minlength=self.n_rows)
                ptr = torch.cat((counts.new_zeros(1), counts.cumsum(0))).to(
                    self.row_non.dtype
                )
                self.non_csr_plan = _spmv_csr_transpose.make_plan(
                    self.col_non, ptr, None, self.n_rows
                )
                if _is_iluvatar_runtime():
                    cols, plan_ptr, order, rows, _lanes, _batch, cache = (
                        self.non_csr_plan
                    )
                    mean = self.nnz / max(1, self.n_rows)
                    maximum = int((plan_ptr[1:] - plan_ptr[:-1]).max().item()) if self.n_rows else 0
                    nnz_route = os.environ.get("FLAGSPARSE_ILUVATAR_COO_C32_NNZ", "auto").lower()
                    use_nnz = nnz_route == "1" or (
                        nnz_route == "auto" and mean <= 4.0 and maximum > 128
                    )
                    if nnz_route not in ("auto", "0", "1"):
                        raise ValueError("FLAGSPARSE_ILUVATAR_COO_C32_NNZ must be auto, 0, or 1")
                    if use_nnz:
                        row_ids = torch.repeat_interleave(
                            torch.arange(self.n_rows, device=plan_ptr.device, dtype=torch.int32),
                            plan_ptr[1:] - plan_ptr[:-1],
                            output_size=self.nnz,
                        )
                        empty = torch.nonzero(plan_ptr[1:] == plan_ptr[:-1]).flatten().to(torch.int32)
                        self.non_csr_plan = _CooNnzPlan(
                            self.data_non, cols, plan_ptr, row_ids, empty, self.n_rows,
                        )
                    elif mean <= 4.0 and maximum <= 512:
                        self.non_csr_plan = _CooCsrRowTilePlan(
                            self.data_non, cols, plan_ptr, self.n_rows, maximum,
                        )
                    else:
                        if mean <= 4.0:
                            rows = torch.arange(
                                self.n_rows,
                                device=plan_ptr.device,
                                dtype=rows.dtype,
                            )
                        self.non_csr_plan = (
                            cols, plan_ptr, order, rows, 16, 16, cache
                        )
                        cache["coo_c32_non"] = True
                if _is_rocm_runtime():
                    # gfx936's wave64 complex gather is register-pressure
                    # bound at the default 8-lane row tile. Four lanes and a
                    # 128-row batch improve the C32 COO delivery corpus;
                    # keep this override local to ROCm and this route.
                    cols, plan_ptr, order, rows, _lanes, _batch, cache = (
                        self.non_csr_plan
                    )
                    self.non_csr_plan = (cols, plan_ptr, order, rows, 4, 128, cache)
            elif _is_iluvatar_runtime() and self.data_non.dtype == torch.complex64:
                counts = torch.bincount(self.row_non.long(), minlength=self.n_rows)
                ptr = torch.cat((counts.new_zeros(1), counts.cumsum(0))).to(
                    self.row_non.dtype
                )
                mean = self.nnz / max(1, self.n_rows)
                maximum = int((ptr[1:] - ptr[:-1]).max().item()) if self.n_rows else 0
                nnz_route = os.environ.get("FLAGSPARSE_ILUVATAR_COO_C32_NNZ", "auto").lower()
                use_nnz = nnz_route == "1" or (
                    nnz_route == "auto" and mean <= 4.0 and maximum > 128
                )
                if nnz_route not in ("auto", "0", "1"):
                    raise ValueError("FLAGSPARSE_ILUVATAR_COO_C32_NNZ must be auto, 0, or 1")
                if use_nnz:
                    row_ids = torch.repeat_interleave(
                        torch.arange(self.n_rows, device=ptr.device, dtype=torch.int32),
                        ptr[1:] - ptr[:-1],
                        output_size=self.nnz,
                    )
                    empty = torch.nonzero(ptr[1:] == ptr[:-1]).flatten().to(torch.int32)
                    self.non_csr_plan = _CooNnzPlan(
                        self.data_non, self.col_non, ptr, row_ids, empty, self.n_rows,
                    )
                elif mean <= 4.0 and maximum <= 512 and not (mean <= 3.0 and maximum <= 16):
                    self.non_csr_plan = _CooCsrRowTilePlan(
                        self.data_non, self.col_non, ptr, self.n_rows, maximum,
                    )
                else:
                    plan = _spmv_csr_transpose.make_plan(
                        self.col_non, ptr, None, self.n_rows
                    )
                    cols, plan_ptr, order, rows, _lanes, _batch, cache = plan
                    if mean <= 4.0:
                        rows = torch.arange(
                            self.n_rows,
                            device=plan_ptr.device,
                            dtype=rows.dtype,
                        )
                    self.non_csr_plan = (
                        cols, plan_ptr, order, rows, 16, 16, cache
                    )
                    cache["coo_c32_non"] = True
            if (
                _is_iluvatar_runtime()
                and self.transpose
                and self.data_trans.dtype == torch.float32
                and self.sort_by_row
            ):
                scatter_route = os.environ.get(
                    "FLAGSPARSE_ILUVATAR_COO_TRANS_TORCH", "auto"
                ).strip().lower()
                if scatter_route not in ("auto", "0", "1"):
                    raise ValueError(
                        "FLAGSPARSE_ILUVATAR_COO_TRANS_TORCH must be auto, 0, or 1"
                    )
                trans_lengths = torch.bincount(
                    self.row_trans.long(), minlength=self.n_cols
                )
                mean = self.nnz / max(1, self.n_cols)
                maximum = int(trans_lengths.max().item()) if self.n_cols else 0
                use_scatter = scatter_route == "1" or (
                    scatter_route == "auto" and mean <= 4.0 and maximum > 128
                )
                if use_scatter:
                    self.transpose_torch_plan = _CooTorchScatterPlan(
                        self.row_trans.to(torch.int64).contiguous(),
                        self.col_trans.to(torch.int64).contiguous(),
                        self.n_cols,
                    )
        self.index_fallback_policy = str(index_fallback_policy).lower()
        self.index_fallback_applied = bool(index_fallback_applied)
        self.index_fallback_reason = index_fallback_reason


class _PreparedCooLaunch:
    """Concrete launch view for one runtime op on top of structure-only prepare."""

    __slots__ = (
        "data",
        "row",
        "col",
        "shape",
        "n_rows",
        "n_cols",
        "nnz",
        "seg_starts",
        "n_segs",
        "use_seg_kernel",
        "op",
        "transpose",
        "index_fallback_policy",
        "index_fallback_applied",
        "index_fallback_reason",
        "csr_plan",
    )

    def __init__(
        self,
        data,
        row,
        col,
        shape,
        seg_starts=None,
        op=SPMV_COO_OP_NON,
        index_fallback_policy="auto",
        index_fallback_applied=False,
        index_fallback_reason=None,
        csr_plan=None,
    ):
        self.data = data
        self.row = row
        self.col = col
        self.shape = (int(shape[0]), int(shape[1]))
        self.n_rows, self.n_cols = self.shape
        self.nnz = int(data.numel())
        self.seg_starts = seg_starts
        if seg_starts is None:
            self.n_segs = 0
            self.use_seg_kernel = False
        else:
            self.n_segs = int(seg_starts.numel()) - 1
            self.use_seg_kernel = self.n_segs > 0
        self.op = _normalize_spmv_coo_op(op)
        self.transpose = _spmv_coo_op_transposes(self.op)
        self.index_fallback_policy = str(index_fallback_policy).lower()
        self.index_fallback_applied = bool(index_fallback_applied)
        self.index_fallback_reason = index_fallback_reason
        self.csr_plan = csr_plan


class _CooCsrRowTilePlan:
    __slots__ = ("data", "cols", "ptr", "n_rows", "max_row_nnz")

    def __init__(self, data, cols, ptr, n_rows, max_row_nnz):
        self.data = data
        self.cols = cols
        self.ptr = ptr
        self.n_rows = int(n_rows)
        self.max_row_nnz = int(max_row_nnz)


class _CooNnzPlan:
    __slots__ = ("data", "cols", "ptr", "rows", "empty", "n_rows")

    def __init__(self, data, cols, ptr, rows, empty, n_rows):
        self.data = data
        self.cols = cols
        self.ptr = ptr
        self.rows = rows
        self.empty = empty
        self.n_rows = int(n_rows)


class _CooTorchScatterPlan:
    __slots__ = ("rows", "cols", "n_rows")

    def __init__(self, rows, cols, n_rows):
        self.rows = rows
        self.cols = cols
        self.n_rows = int(n_rows)


def _iluvatar_coo_sell_mode():
    mode = os.environ.get("FLAGSPARSE_ILUVATAR_COO_SELL", "auto").strip().lower()
    if mode not in ("auto", "0", "1"):
        raise ValueError("FLAGSPARSE_ILUVATAR_COO_SELL must be auto, 0, or 1")
    return mode


def _benchmark_coo_sell_candidate(fn):
    for _ in range(2):
        fn()
    _ACCEL.synchronize()
    start = _ACCEL.Event(enable_timing=True)
    end = _ACCEL.Event(enable_timing=True)
    start.record()
    for _ in range(5):
        fn()
    end.record()
    _ACCEL.synchronize()
    return start.elapsed_time(end) / 5.0


class _CooSellPlan:
    """The SELL-C-sigma plan a prepared Iluvatar f16 / int8 COO runs on.

    With ``sort_by_row=False`` ``data_non`` is the caller's tensor; the existing path
    reads it on every call, so an in-place value update is re-encoded here too.
    """

    __slots__ = ("sell", "plan", "data", "order", "cols", "ptr", "n_rows", "version")

    def __init__(self, sell, plan, data, order, cols, ptr, n_rows):
        self.sell, self.plan, self.data, self.order = sell, plan, data, order
        self.cols, self.ptr, self.n_rows = cols, ptr, n_rows
        self.version = _coo_tensor_version(data)

    def run(self, x, out, return_time):
        version = _coo_tensor_version(self.data)
        if version != self.version:
            data = self.data if self.order is None else self.data.index_select(0, self.order)
            values, _, _ = self.sell.csr_to_sell(
                data.contiguous(), self.cols, self.ptr, self.n_rows, 32, index_dtype=torch.int32
            )
            self.plan.values.copy_(values)  # the plan refreshes on its next run
            self.version = version
        return self.sell.spmv_sell_prepared(self.plan, x, out=out, return_time=return_time)


def _coo_tensor_version(t):
    try:
        return t._version
    except RuntimeError:  # inference tensors carry no version counter
        return None


def _prepare_iluvatar_coo_sell(prepared):
    """Prepare-time choice between the existing f16 / int8 path and SELL-C-sigma.

    On BI-V150 the SELL kernel wins on most delivery matrices but loses up to 0.62x
    on others (ASIC_680ks, roadNet-TX, NACA0015, filter3D) that row-length
    statistics do not separate, so each output dtype is timed here, as cuSPARSE's
    analysis step would. SELL needs a 5% win; between K=2 and K=4 the smaller K is
    kept unless K=4 is 3% faster.
    """
    if not _is_iluvatar_runtime() or prepared.op != SPMV_COO_OP_NON:
        return
    if prepared.data_non.dtype not in (torch.float16, torch.int8):
        return
    mode = _iluvatar_coo_sell_mode()
    if mode == "0" or not prepared.nnz or not prepared.n_rows:
        return

    from . import spmv_sell as _spmv_sell

    output_dtypes = (
        (torch.float16, torch.float32)
        if prepared.data_non.dtype == torch.float16
        else (torch.int32, torch.float32)
    )
    rows = prepared.row_non.to(torch.int64)
    order = None
    # sort_by_row=False keeps the caller's entry order; CSR needs the rows grouped.
    if not prepared.sort_by_row and rows.numel() > 1 and not bool(torch.all(rows[1:] >= rows[:-1]).item()):
        order = torch.argsort(rows, stable=True)
    data = prepared.data_non if order is None else prepared.data_non.index_select(0, order)
    cols = prepared.col_non if order is None else prepared.col_non.index_select(0, order)
    cols = cols.to(torch.int32).contiguous()
    counts = torch.bincount(rows, minlength=prepared.n_rows)
    ptr = torch.cat((counts.new_zeros(1), counts.cumsum(0))).to(torch.int32)
    sell_values, sell_cols, sell_offsets = _spmv_sell.csr_to_sell(
        data.contiguous(), cols, ptr, prepared.n_rows, 32, index_dtype=torch.int32
    )
    # One re-encoding; every (out dtype, K) candidate shares its layout.
    base = _spmv_sell.prepare_spmv_sell(
        sell_values, sell_cols, sell_offsets, prepared.shape, slice_size=32,
        out_dtype=output_dtypes[0], route="sigma", c=32, group=1, num_warps=1, k=1,
    )
    if mode == "1":
        forced = os.environ.get("FLAGSPARSE_SELL_PREP_K", "")
        candidate_ks = (int(forced) if forced else 4,)
    else:
        candidate_ks = (2, 4)

    x = torch.ones(prepared.n_cols, dtype=prepared.data_non.dtype, device=prepared.data_non.device)
    for output_dtype in output_dtypes:
        plans = {
            k: _spmv_sell._sell_plan_variant(base, k=k, out_dtype=output_dtype)
            for k in candidate_ks
        }
        if mode == "1":
            choice = f"sell_k{candidate_ks[0]}"
            times = {}
        else:
            y = torch.empty(prepared.n_rows, dtype=output_dtype, device=prepared.data_non.device)

            def existing(output_dtype=output_dtype, y=y):
                return _mixed_spmx.spmv_coo_mixed(
                    prepared.data_non, prepared.row_non, prepared.col_non, x,
                    prepared.shape, out=y, out_dtype=output_dtype,
                )

            times = {"existing": _benchmark_coo_sell_candidate(existing)}
            for k, plan in plans.items():
                times[f"sell_k{k}"] = _benchmark_coo_sell_candidate(
                    lambda plan=plan, y=y: _spmv_sell.spmv_sell_prepared(plan, x, out=y)
                )
            choice = "sell_k2" if times["sell_k2"] <= times["sell_k4"] * 1.03 else "sell_k4"
            if times[choice] >= times["existing"] * 0.95:
                choice = "existing"
        prepared.sell_choices[output_dtype] = choice
        prepared.sell_times[output_dtype] = times
        if choice != "existing":
            # Keep only the chosen plan: the others would hold the layout's memory.
            prepared.sell_plans[output_dtype] = _CooSellPlan(
                _spmv_sell, plans[int(choice.rsplit("k", 1)[1])], prepared.data_non, order,
                cols, ptr, prepared.n_rows,
            )


def _iluvatar_coo_c32_row_tile(nnz, n_rows, max_row_nnz=0):
    mean = nnz / max(1, n_rows)
    if mean <= 4.0:
        if max_row_nnz > 128:
            rows, block, stages = 16, 8, 2
        else:
            rows, block, stages = 32, 2, 1
    elif mean <= 8.0:
        rows, block, stages = 8, 8, 2
    elif mean <= 16.0:
        rows, block, stages = 8, 16, 2
    else:
        rows, block, stages = 4, 16, 2
    rows = max(1, int(os.environ.get("FLAGSPARSE_ILUVATAR_COO_C32_ROWS", rows)))
    block = max(1, int(os.environ.get("FLAGSPARSE_ILUVATAR_COO_C32_BLOCK", block)))
    warps = max(1, min(8, int(os.environ.get("FLAGSPARSE_ILUVATAR_COO_C32_WARPS", 1))))
    stages = max(1, min(3, int(os.environ.get("FLAGSPARSE_ILUVATAR_COO_C32_STAGES", stages))))
    return rows, block, warps, stages


@triton.jit
def _spmv_coo_seg_f32(
    data_ptr,
    col_ptr,
    row_ptr,
    x_ptr,
    y_ptr,
    seg_starts_ptr,
    alpha,
    beta,
    n_segs,
    BLOCK_INNER: tl.constexpr,
    SEG_IS_ROW: tl.constexpr,
    HAS_BETA: tl.constexpr,
    USE_MASKED_SELECT: tl.constexpr,
):
    """y[row] = alpha * sum(A[row] * x) + beta * y[row].

    alpha/beta/HAS_BETA exist so the C API can express cuSPARSE's SpMV in one
    launch; this module's callers pass 1 and 0 and the generated code is
    unchanged. SEG_IS_ROW says what a segment IS: False (this module) means one
    entry per RUN of equal row ids, so a row with no nonzeros gets no program at
    all -- fine when y was zeroed first. True means seg_starts is a full
    row-offsets array and the segment index IS the row id, which is what lets
    beta * y reach an empty row. Reading the row from the COO would be wrong
    there: an empty row has start == end and would pick up the NEXT row's id.
    """
    seg = tl.program_id(0)
    if seg >= n_segs:
        return
    start = tl.load(seg_starts_ptr + seg)
    end = tl.load(seg_starts_ptr + seg + 1)
    if SEG_IS_ROW:
        row_id = seg
    else:
        row_id = tl.load(row_ptr + start)
    acc = tl.zeros((), dtype=tl.float32)
    pos = start
    while pos < end:
        offs = pos + tl.arange(0, BLOCK_INNER)
        m = offs < end
        v = tl.load(data_ptr + offs, mask=m, other=0.0)
        c = tl.load(col_ptr + offs, mask=m, other=0)
        xv = tl.load(x_ptr + c, mask=m, other=0.0)
        # Masked loads already return zero, so the select only adds an extra
        # instruction to the FP32 reduction.
        acc += tl.sum(tl.where(m, v * xv, 0.0)) if USE_MASKED_SELECT else tl.sum(v * xv)
        pos += BLOCK_INNER
    out = alpha * acc
    if HAS_BETA:
        out = out + beta * tl.load(y_ptr + row_id)
    tl.store(y_ptr + row_id, out)


@triton.jit
def _spmv_coo_seg_f64(
    data_ptr,
    col_ptr,
    row_ptr,
    x_ptr,
    y_ptr,
    seg_starts_ptr,
    alpha,
    beta,
    n_segs,
    BLOCK_INNER: tl.constexpr,
    SEG_IS_ROW: tl.constexpr,
    HAS_BETA: tl.constexpr,
    USE_MASKED_SELECT: tl.constexpr,
):
    """y[row] = alpha * sum(A[row] * x) + beta * y[row].

    alpha/beta/HAS_BETA exist so the C API can express cuSPARSE's SpMV in one
    launch; this module's callers pass 1 and 0 and the generated code is
    unchanged. SEG_IS_ROW says what a segment IS: False (this module) means one
    entry per RUN of equal row ids, so a row with no nonzeros gets no program at
    all -- fine when y was zeroed first. True means seg_starts is a full
    row-offsets array and the segment index IS the row id, which is what lets
    beta * y reach an empty row. Reading the row from the COO would be wrong
    there: an empty row has start == end and would pick up the NEXT row's id.
    """
    seg = tl.program_id(0)
    if seg >= n_segs:
        return
    start = tl.load(seg_starts_ptr + seg)
    end = tl.load(seg_starts_ptr + seg + 1)
    if SEG_IS_ROW:
        row_id = seg
    else:
        row_id = tl.load(row_ptr + start)
    acc = tl.zeros((), dtype=tl.float64)
    pos = start
    while pos < end:
        offs = pos + tl.arange(0, BLOCK_INNER)
        m = offs < end
        v = tl.load(data_ptr + offs, mask=m, other=0.0)
        c = tl.load(col_ptr + offs, mask=m, other=0)
        xv = tl.load(x_ptr + c, mask=m, other=0.0)
        # Masked loads return zero for inactive lanes, so no select is needed
        # around the FP64 product before reduction.
        acc += tl.sum(tl.where(m, v * xv, 0.0)) if USE_MASKED_SELECT else tl.sum(v * xv)
        pos += BLOCK_INNER
    out = alpha * acc
    if HAS_BETA:
        out = out + beta * tl.load(y_ptr + row_id)
    tl.store(y_ptr + row_id, out)


@triton.jit
def _spmv_coo_seg_complex(
    data_ri_ptr,
    col_ptr,
    row_ptr,
    x_ri_ptr,
    y_ri_ptr,
    seg_starts_ptr,
    alpha_re,
    alpha_im,
    beta_re,
    beta_im,
    n_segs,
    BLOCK_INNER: tl.constexpr,
    ACC_DTYPE: tl.constexpr,
    SEG_IS_ROW: tl.constexpr,
    HAS_BETA: tl.constexpr,
):
    """Complex counterpart; see _spmv_coo_seg_f32 for SEG_IS_ROW and HAS_BETA."""
    seg = tl.program_id(0)
    if seg >= n_segs:
        return
    start = tl.load(seg_starts_ptr + seg)
    end = tl.load(seg_starts_ptr + seg + 1)
    if SEG_IS_ROW:
        row_id = seg
    else:
        row_id = tl.load(row_ptr + start)
    acc_re = tl.zeros((), dtype=ACC_DTYPE)
    acc_im = tl.zeros((), dtype=ACC_DTYPE)
    pos = start
    while pos < end:
        offs = pos + tl.arange(0, BLOCK_INNER)
        m = offs < end
        a_re = tl.load(data_ri_ptr + offs * 2, mask=m, other=0.0)
        a_im = tl.load(data_ri_ptr + offs * 2 + 1, mask=m, other=0.0)
        c = tl.load(col_ptr + offs, mask=m, other=0)
        x_re = tl.load(x_ri_ptr + c * 2, mask=m, other=0.0)
        x_im = tl.load(x_ri_ptr + c * 2 + 1, mask=m, other=0.0)
        prod_re = tl.where(m, a_re * x_re - a_im * x_im, 0.0)
        prod_im = tl.where(m, a_re * x_im + a_im * x_re, 0.0)
        acc_re += tl.sum(prod_re)
        acc_im += tl.sum(prod_im)
        pos += BLOCK_INNER
    out_re = alpha_re * acc_re - alpha_im * acc_im
    out_im = alpha_re * acc_im + alpha_im * acc_re
    if HAS_BETA:
        prev_re = tl.load(y_ri_ptr + row_id * 2)
        prev_im = tl.load(y_ri_ptr + row_id * 2 + 1)
        out_re = out_re + beta_re * prev_re - beta_im * prev_im
        out_im = out_im + beta_re * prev_im + beta_im * prev_re
    tl.store(y_ri_ptr + row_id * 2, out_re)
    tl.store(y_ri_ptr + row_id * 2 + 1, out_im)


@triton.jit
def _spmv_coo_atomic_f32(
    data_ptr,
    row_ptr,
    col_ptr,
    x_ptr,
    y_ptr,
    nnz,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < nnz
    r = tl.load(row_ptr + offs, mask=m, other=0)
    c = tl.load(col_ptr + offs, mask=m, other=0)
    v = tl.load(data_ptr + offs, mask=m, other=0.0)
    xv = tl.load(x_ptr + c, mask=m, other=0.0)
    contrib = tl.where(m, v * xv, 0.0).to(tl.float32)
    tl.atomic_add(y_ptr + r, contrib, mask=m, sem="relaxed")


@triton.jit
def _spmv_coo_atomic_complex(
    data_ri_ptr,
    row_ptr,
    col_ptr,
    x_ri_ptr,
    y_ri_ptr,
    nnz,
    BLOCK: tl.constexpr,
    ACC_DTYPE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < nnz
    r = tl.load(row_ptr + offs, mask=m, other=0)
    c = tl.load(col_ptr + offs, mask=m, other=0)
    a_re = tl.load(data_ri_ptr + offs * 2, mask=m, other=0.0)
    a_im = tl.load(data_ri_ptr + offs * 2 + 1, mask=m, other=0.0)
    x_re = tl.load(x_ri_ptr + c * 2, mask=m, other=0.0)
    x_im = tl.load(x_ri_ptr + c * 2 + 1, mask=m, other=0.0)
    prod_re = tl.where(m, a_re * x_re - a_im * x_im, 0.0).to(ACC_DTYPE)
    prod_im = tl.where(m, a_re * x_im + a_im * x_re, 0.0).to(ACC_DTYPE)
    tl.atomic_add(y_ri_ptr + r * 2, prod_re, mask=m, sem="relaxed")
    tl.atomic_add(y_ri_ptr + r * 2 + 1, prod_im, mask=m, sem="relaxed")


@triton.jit
def _spmv_coo_atomic_f64(
    data_ptr,
    row_ptr,
    col_ptr,
    x_ptr,
    y_ptr,
    nnz,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < nnz
    r = tl.load(row_ptr + offs, mask=m, other=0)
    c = tl.load(col_ptr + offs, mask=m, other=0)
    v = tl.load(data_ptr + offs, mask=m, other=0.0)
    xv = tl.load(x_ptr + c, mask=m, other=0.0)
    contrib = tl.where(m, v * xv, 0.0).to(tl.float64)
    tl.atomic_add(y_ptr + r, contrib, mask=m, sem="relaxed")


@triton.jit
def _spmv_coo_run_add(row_a, val_a, row_b, val_b):
    same = row_a == row_b
    return row_b, val_b + tl.where(same, val_a, 0.0)


@triton.jit
def _spmv_coo_atomic_runs_real(
    data_ptr,
    row_ptr,
    col_ptr,
    x_ptr,
    y_ptr,
    nnz,
    BLOCK: tl.constexpr,
    ACC: tl.constexpr,
):
    """Reduce adjacent COO entries before the global atomic update.

    This also handles unsorted COO: only adjacent equal rows are combined;
    disjoint runs still contribute through separate atomics.
    """
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    offs = pid * BLOCK + lane
    valid = offs < nnz
    row = tl.load(row_ptr + offs, valid, 0)
    col = tl.load(col_ptr + offs, valid, 0)
    value = tl.load(data_ptr + offs, valid, 0.0).to(ACC)
    vector = tl.load(x_ptr + col, valid, 0.0).to(ACC)
    _, run_sum = tl.associative_scan(
        (row, value * vector), axis=0, combine_fn=_spmv_coo_run_add
    )
    next_row = tl.load(row_ptr + offs + 1, valid & (offs + 1 < nnz), -1)
    boundary = valid & ((row != next_row) | (lane == BLOCK - 1))
    tl.atomic_add(y_ptr + row, run_sum, mask=boundary, sem="relaxed")


def _sort_coo_lex_inplace(data, row, col, n_cols):
    row64 = row.to(torch.int64)
    col64 = col.to(torch.int64)
    index_dtype = torch.promote_types(row.dtype, col.dtype)
    if data.numel() == 0:
        return (
            data.contiguous(),
            row.to(index_dtype).contiguous(),
            col.to(index_dtype).contiguous(),
        )
    key = row64 * max(1, int(n_cols)) + col64
    order = torch.argsort(key)
    return (
        _gather_values(data, order).contiguous(),
        row[order].to(index_dtype).contiguous(),
        col[order].to(index_dtype).contiguous(),
    )


def _seg_starts_from_sorted_rows(row, nnz, device):
    """Boundaries of constant-row runs in sorted COO."""
    if nnz == 0:
        return None
    index_dtype = row.dtype
    if nnz > _INDEX_LIMIT_INT32:
        index_dtype = torch.int64
    diff = row[1:] != row[:-1]
    breaks = torch.nonzero(diff, as_tuple=False).flatten().to(index_dtype) + 1
    return torch.cat(
        [
            torch.zeros(1, dtype=index_dtype, device=device),
            breaks,
            torch.tensor([nnz], dtype=index_dtype, device=device),
        ]
    )


def _ascend_native_coo_fp32(data):
    return (_is_ascend_runtime() and torch.is_tensor(data)
            and data.device.type == "npu" and data.dtype == torch.float32)


def _prepare_coo_tensors(data, row, col, shape, sort_by_row):
    if not all(torch.is_tensor(t) for t in (data, row, col)):
        raise TypeError("data, row, col must all be torch.Tensor")
    if data.ndim != 1 or row.ndim != 1 or col.ndim != 1:
        raise ValueError("data, row, col must be 1D")
    if not all(_is_accel_tensor(t) for t in (data, row, col)):
        raise ValueError("data, row, col must be CUDA tensors")
    n_rows, n_cols = int(shape[0]), int(shape[1])
    if data.numel() != row.numel() or data.numel() != col.numel():
        raise ValueError("data, row, col must have the same length")
    prepare_value_dtypes = SUPPORTED_SPMV_COO_VALUE_DTYPES + (
        torch.float16,
        torch.bfloat16,
        torch.int8,
    )
    if data.dtype not in prepare_value_dtypes:
        raise TypeError(_spmv_coo_dtype_error_message())
    if row.dtype not in SUPPORTED_INDEX_DTYPES:
        raise TypeError("row dtype must be torch.int32 or torch.int64")
    if col.dtype not in SUPPORTED_INDEX_DTYPES:
        raise TypeError("col dtype must be torch.int32 or torch.int64")
    index_dtype = torch.promote_types(row.dtype, col.dtype)
    native_fp32 = _ascend_native_coo_fp32(data)
    if native_fp32:
        kr, kc, seg = row, col, None
    elif sort_by_row:
        data, kr, kc = _sort_coo_lex_inplace(data, row, col, n_cols)
        seg = _seg_starts_from_sorted_rows(kr, data.numel(), data.device)
    else:
        data = data.contiguous()
        kr = row.to(index_dtype).contiguous()
        kc = col.to(index_dtype).contiguous()
        seg = None
    if data.numel() > 0:
        check_row, check_col = (kr, kc) if native_fp32 else (kr.to(torch.int64), kc.to(torch.int64))
        if int(check_row.min().item()) < 0 or int(check_row.max().item()) >= n_rows:
            raise IndexError("row indices out of range")
        if int(check_col.min().item()) < 0 or int(check_col.max().item()) >= n_cols:
            raise IndexError("col indices out of range")
    return data, kr, kc, seg


def prepare_spmv_coo(
    data,
    row,
    col,
    shape,
    sort_by_row=True,
    transpose=False,
    op=None,
    index_fallback_policy="auto",
):
    """Cache sorted COO and row runs, except Ascend FP32 which keeps the input order."""
    index_fallback_policy = _normalize_spmv_coo_index_fallback_policy(
        index_fallback_policy
    )
    op_code = _normalize_spmv_coo_op(op, transpose=transpose)
    if op is not None and bool(transpose) and op_code == SPMV_COO_OP_NON:
        raise ValueError("transpose=True conflicts with op=non")
    shape = (int(shape[0]), int(shape[1]))
    data_non, row_non, col_non, seg_non = _prepare_coo_tensors(
        data, row, col, shape, sort_by_row
    )
    trans_shape = (shape[1], shape[0])
    if sort_by_row and not _ascend_native_coo_fp32(data):
        data_trans, row_trans, col_trans, seg_trans = _prepare_coo_tensors(
            data,
            col,
            row,
            trans_shape,
            True,
        )
    else:
        data_trans = data_non
        row_trans = col_non
        col_trans = row_non
        seg_trans = None
    prepared = PreparedCoo(
        data_non,
        row_non,
        col_non,
        shape,
        seg_starts_non=seg_non,
        data_trans=data_trans,
        row_trans=row_trans,
        col_trans=col_trans,
        seg_starts_trans=seg_trans,
        sort_by_row=sort_by_row,
        transpose=transpose,
        op=op_code,
        index_fallback_policy=index_fallback_policy,
    )
    _prepare_iluvatar_coo_sell(prepared)
    return prepared


def _prepare_spmv_coo_launch_from_raw(
    data,
    row,
    col,
    shape,
    sort_by_row=True,
    transpose=False,
    op=None,
    index_fallback_policy="auto",
):
    """Build a runtime launch view for one operation on raw COO inputs."""
    index_fallback_policy = _normalize_spmv_coo_index_fallback_policy(
        index_fallback_policy
    )
    op_code = _normalize_spmv_coo_op(op, transpose=transpose)
    if op is not None and bool(transpose) and op_code == SPMV_COO_OP_NON:
        raise ValueError("transpose=True conflicts with op=non")
    shape = (int(shape[0]), int(shape[1]))
    if (_is_rocm_runtime() and sort_by_row and op_code == SPMV_COO_OP_NON
            and torch.is_tensor(data) and data.dtype == torch.float32
            and torch.is_tensor(row) and torch.is_tensor(col)
            and data.device.type == "cuda" and data.device == row.device == col.device):
        sources = (data, row, col)
        options = (shape, index_fallback_policy, torch._C._cuda_getCurrentRawStream(data.device.index))
        cached = _ROCM_COO_LAUNCH_CACHE.get(sources, options)
        if cached is not None:
            return cached
    else:
        sources = None
    launch_shape = shape
    launch_data = data
    launch_row = row
    launch_col = col
    if _spmv_coo_op_transposes(op_code):
        launch_shape = (shape[1], shape[0])
        launch_row = col
        launch_col = row
        if op_code == SPMV_COO_OP_CONJ_TRANS and _is_complex_dtype(data.dtype):
            launch_data = data.conj()
            if hasattr(launch_data, "resolve_conj"):
                launch_data = launch_data.resolve_conj()
    launch_data, launch_row, launch_col, launch_seg_starts = _prepare_coo_tensors(
        launch_data,
        launch_row,
        launch_col,
        launch_shape,
        sort_by_row,
    )
    launch = _PreparedCooLaunch(
        data=launch_data,
        row=launch_row,
        col=launch_col,
        shape=launch_shape,
        seg_starts=launch_seg_starts,
        op=op_code,
        index_fallback_policy=index_fallback_policy,
    )
    if sources is not None:
        _ROCM_COO_LAUNCH_CACHE.put(sources, options, launch)
    return launch


def _resolve_spmv_coo_launch(prepared, op):
    op_code = _normalize_spmv_coo_op(op)
    if op_code == SPMV_COO_OP_NON:
        return _PreparedCooLaunch(
            data=prepared.data_non,
            row=prepared.row_non,
            col=prepared.col_non,
            shape=prepared.shape,
            seg_starts=prepared.seg_starts_non,
            op=op_code,
            index_fallback_policy=prepared.index_fallback_policy,
            index_fallback_applied=prepared.index_fallback_applied,
            index_fallback_reason=prepared.index_fallback_reason,
            csr_plan=prepared.non_csr_plan,
        )
    data = prepared.data_trans
    # The csr_plan path (built whenever dtype qualifies, independent of backend --
    # see _PreparedCooLaunch.__init__) folds conj in internally, so the direct
    # conjugation below is normally skipped when a plan exists. Ascend's
    # _ascend_spmv_coo_index_add never touches csr_plan at all (plain index_add_
    # over launch.data/.row/.col), so it always needs the direct conj here
    # regardless of whether a plan was built -- same bug shape already fixed in
    # spmv_csr/spmm_csr/sddmm_csr's Ascend fallbacks.
    if (
        op_code == SPMV_COO_OP_CONJ_TRANS
        and _is_complex_dtype(data.dtype)
        and (prepared.transpose_csr_plan is None or _is_ascend_runtime())
    ):
        data = data.conj()
        if hasattr(data, "resolve_conj"):
            if not (_is_ascend_runtime() and data.dtype == torch.complex64):
                data = data.resolve_conj()
    return _PreparedCooLaunch(
        data=data,
        row=prepared.row_trans,
        col=prepared.col_trans,
        shape=(prepared.n_cols, prepared.n_rows),
        seg_starts=prepared.seg_starts_trans,
        op=op_code,
        index_fallback_policy=prepared.index_fallback_policy,
        index_fallback_applied=prepared.index_fallback_applied,
        index_fallback_reason=prepared.index_fallback_reason,
        csr_plan=(
            prepared.transpose_torch_plan
            if prepared.transpose_torch_plan is not None
            else prepared.transpose_csr_plan
        ),
    )


def _validate_x_coo(x, prepared):
    if x is None or not torch.is_tensor(x):
        raise TypeError("x must be a torch.Tensor")
    if x.ndim != 1:
        raise ValueError("x must be a 1D tensor")
    if not _is_accel_tensor(x):
        raise ValueError("x must be a CUDA tensor")
    if x.dtype != prepared.data.dtype:
        raise TypeError("x dtype must match sparse matrix dtype")
    if x.numel() != prepared.n_cols:
        raise ValueError(f"x length must be n_cols={prepared.n_cols}, got {x.numel()}")
    if x.device != prepared.data.device:
        raise ValueError("x must be on the same device as sparse matrix data")
    if _is_ascend_runtime() and x.dtype in (torch.float32, torch.complex64):
        return x
    return x.contiguous()


def _triton_spmv_coo_kernel(prepared, x, block_size, num_warps, block_inner):
    if (_is_rocm_runtime() and prepared.data.dtype == torch.float32 and prepared.use_seg_kernel
            and block_inner == 128
            and prepared.data.device == prepared.row.device == prepared.col.device):
        from . import _spmv_rocm

        result = _spmv_rocm.multiply(
            prepared.data, prepared.row, prepared.col, x, prepared.shape, "coo", x.dtype
        )
        if result is not None:
            return result
    if (_is_rocm_runtime() and prepared.data.dtype == torch.complex64
            and isinstance(prepared.csr_plan, tuple) and prepared.csr_plan[2] is None):
        from . import _spmv_rocm

        cols, ptr = prepared.csr_plan[:2]
        result = _spmv_rocm.multiply(
            prepared.data, cols, ptr, x, prepared.shape, "csr", x.dtype,
            conjugate=prepared.op == SPMV_COO_OP_CONJ_TRANS,
        )
        if result is not None:
            return result
    if prepared.csr_plan is not None:
        if isinstance(prepared.csr_plan, _CooTorchScatterPlan):
            plan = prepared.csr_plan
            y = torch.zeros(
                plan.n_rows, dtype=prepared.data.dtype, device=prepared.data.device
            )
            if prepared.nnz:
                product = prepared.data * x.index_select(0, plan.cols)
                y.scatter_add_(0, plan.rows, product)
            return y
        if isinstance(prepared.csr_plan, _CooNnzPlan):
            from ._spmv_csr_nnz import _complex_nnz_kernel

            plan = prepared.csr_plan
            block = max(32, int(os.environ.get("FLAGSPARSE_ILUVATAR_COO_C32_NNZ_BLOCK", "128")))
            warps = max(1, min(8, int(os.environ.get("FLAGSPARSE_ILUVATAR_COO_C32_NNZ_WARPS", "1"))))
            y = torch.empty(plan.n_rows, dtype=prepared.data.dtype, device=prepared.data.device)
            _complex_nnz_kernel[(triton.cdiv(max(plan.data.numel(), plan.empty.numel()), block),)](
                torch.view_as_real(plan.data).reshape(-1),
                plan.cols,
                plan.ptr,
                plan.rows,
                torch.view_as_real(x),
                torch.view_as_real(y),
                plan.empty,
                plan.empty.numel(),
                plan.data.numel(),
                block,
                PAIR_LOADS=True,
                PREFIX_BLOCK=64,
                num_warps=warps,
            )
            return y
        if isinstance(prepared.csr_plan, _CooCsrRowTilePlan):
            from .spmv_csr import _spmv_csr_complex_row_tile_kernel

            rows_per, block_nnz, num_warps, num_stages = _iluvatar_coo_c32_row_tile(
                prepared.csr_plan.data.numel(),
                prepared.csr_plan.n_rows,
                prepared.csr_plan.max_row_nnz,
            )
            y = torch.empty(
                prepared.n_rows,
                dtype=prepared.data.dtype,
                device=prepared.data.device,
            )
            y_ri = torch.view_as_real(y).reshape(-1)
            _spmv_csr_complex_row_tile_kernel[
                (triton.cdiv(prepared.n_rows, rows_per),)
            ](
                torch.view_as_real(prepared.csr_plan.data).reshape(-1),
                prepared.csr_plan.cols,
                prepared.csr_plan.ptr,
                torch.view_as_real(x).reshape(-1),
                y_ri,
                prepared.n_rows,
                ROWS=rows_per,
                BLOCK_NNZ=block_nnz,
                num_warps=num_warps,
                num_stages=num_stages,
            )
            return y
        from . import _spmv_csr_transpose

        return _spmv_csr_transpose.gather(
            prepared.data,
            x,
            prepared.csr_plan,
            prepared.n_rows,
            prepared.op == SPMV_COO_OP_CONJ_TRANS,
        )
    dtype = prepared.data.dtype
    # A run-compressed launch stores exactly one value for every non-empty row.
    # When every row has a run, avoid a full output memset before the kernel;
    # retain zero initialization for genuinely empty rows.
    if (
        _is_rocm_runtime()
        and prepared.use_seg_kernel
        and prepared.n_segs == prepared.n_rows
    ):
        y = torch.empty(prepared.n_rows, dtype=dtype, device=prepared.data.device)
    else:
        y = torch.zeros(prepared.n_rows, dtype=dtype, device=prepared.data.device)
    nnz = prepared.nnz
    if nnz == 0:
        return y
    if _is_xpu_runtime() and not _is_complex_dtype(dtype):
        y.index_add_(0, prepared.row, prepared.data * x[prepared.col])
        return y
    if _is_complex_dtype(dtype):
        data_ri = torch.view_as_real(prepared.data).reshape(-1)
        x_ri = torch.view_as_real(x).reshape(-1)
        y_ri = torch.view_as_real(y).reshape(-1)
        acc_dtype = tl.float64 if dtype == torch.complex128 else tl.float32
        if prepared.use_seg_kernel:
            grid = (prepared.n_segs,)
            _spmv_coo_seg_complex[grid](
                data_ri,
                prepared.col,
                prepared.row,
                x_ri,
                y_ri,
                prepared.seg_starts,
                # y = A @ x here; alpha/beta exist for the C API's
                # cuSPARSE-compatible signature and SEG_IS_ROW=False keeps the
                # run-compressed seg_starts this path builds. All three fold away.
                1,
                0,
                0,
                0,
                prepared.n_segs,
                BLOCK_INNER=block_inner,
                ACC_DTYPE=acc_dtype,
                SEG_IS_ROW=False,
                HAS_BETA=False,
                num_warps=1,
            )
        else:
            grid = (triton.cdiv(nnz, block_size),)
            _spmv_coo_atomic_complex[grid](
                data_ri,
                prepared.row,
                prepared.col,
                x_ri,
                y_ri,
                nnz,
                BLOCK=block_size,
                ACC_DTYPE=acc_dtype,
                num_warps=num_warps,
            )
        return y
    if prepared.use_seg_kernel:
        ker = _spmv_coo_seg_f64 if dtype == torch.float64 else _spmv_coo_seg_f32
        grid = (prepared.n_segs,)
        ker[grid](
            prepared.data,
            prepared.col,
            prepared.row,
            x,
            y,
            prepared.seg_starts,
            # See the complex branch above: identity alpha/beta, run-compressed
            # segments, both constexprs fold away.
            1,
            0,
            prepared.n_segs,
            BLOCK_INNER=block_inner,
            SEG_IS_ROW=False,
            HAS_BETA=False,
            USE_MASKED_SELECT=not _is_rocm_runtime(),
            num_warps=1,
        )
        return y
    ker = _spmv_coo_atomic_f64 if dtype == torch.float64 else _spmv_coo_atomic_f32
    grid = (triton.cdiv(nnz, block_size),)
    if (_is_rocm_runtime() and dtype in (torch.float32, torch.float64)
            and prepared.row.device == prepared.col.device == prepared.data.device):
        from ._rocm_launch import launch

        launch(
            ker,
            grid[0],
            (prepared.data, prepared.row, prepared.col, x, y),
            (nnz,),
            (block_size,),
            num_warps=num_warps,
        )
        return y
    if _is_rocm_runtime():
        _spmv_coo_atomic_runs_real[grid](
            prepared.data, prepared.row, prepared.col, x, y, nnz,
            BLOCK=block_size, ACC=tl.float64 if dtype == torch.float64 else tl.float32,
            num_warps=num_warps,
        )
        return y
    ker[grid](
        prepared.data,
        prepared.row,
        prepared.col,
        x,
        y,
        nnz,
        BLOCK=block_size,
        num_warps=num_warps,
    )
    return y


def _spmv_coo_uses_int64_indices(prepared):
    return (
        prepared.row.dtype == torch.int64
        or prepared.col.dtype == torch.int64
        or (
            prepared.seg_starts is not None and prepared.seg_starts.dtype == torch.int64
        )
    )


def _spmv_coo_int32_fallback_blocker(prepared):
    for name, tensor in (("row", prepared.row), ("col", prepared.col)):
        if tensor.numel() > 0:
            min_index = int(tensor.min().item())
            max_index = int(tensor.max().item())
            if min_index < 0 or max_index > _INDEX_LIMIT_INT32:
                return (
                    f"{name} index range [{min_index}, {max_index}] cannot fit int32 "
                    f"for shape={prepared.shape}"
                )
    if prepared.seg_starts is not None and prepared.seg_starts.numel() > 0:
        max_offset = int(prepared.seg_starts[-1].item())
        if max_offset > _INDEX_LIMIT_INT32:
            return f"COO nnz offset {max_offset} cannot fit int32 for shape={prepared.shape}"
    if prepared.n_rows > _INDEX_LIMIT_INT32 or prepared.n_cols > _INDEX_LIMIT_INT32:
        return f"shape {prepared.shape} cannot fit int32 row/col metadata"
    return None


def _spmv_coo_prepared_with_int32_indices(prepared, reason):
    blocker = _spmv_coo_int32_fallback_blocker(prepared)
    if blocker is not None:
        raise RuntimeError(
            f"native int64 COO SpMV failed and int32 fallback is unsafe: {blocker}"
        )
    seg_starts = (
        None
        if prepared.seg_starts is None
        else prepared.seg_starts.to(torch.int32).contiguous()
    )
    return _PreparedCooLaunch(
        data=prepared.data,
        row=prepared.row.to(torch.int32).contiguous(),
        col=prepared.col.to(torch.int32).contiguous(),
        shape=prepared.shape,
        seg_starts=seg_starts,
        op=prepared.op,
        index_fallback_policy=prepared.index_fallback_policy,
        index_fallback_applied=True,
        index_fallback_reason=str(reason),
    )


def _run_spmv_coo_prepared_with_fallback(
    prepared, x, block_size, num_warps, block_inner
):
    try:
        return _triton_spmv_coo_kernel(
            prepared,
            x,
            block_size=block_size,
            num_warps=num_warps,
            block_inner=block_inner,
        )
    except Exception as exc:
        if prepared.index_fallback_policy != "auto" or not _spmv_coo_uses_int64_indices(
            prepared
        ):
            raise
        fallback_prepared = _spmv_coo_prepared_with_int32_indices(prepared, exc)
        return _triton_spmv_coo_kernel(
            fallback_prepared,
            x,
            block_size=block_size,
            num_warps=num_warps,
            block_inner=block_inner,
        )


def _ascend_spmv_coo_index_add(launch, x):
    """Run COO SpMV through torch_npu primitives instead of Triton lowering."""
    y = torch.zeros(launch.n_rows, dtype=launch.data.dtype, device=launch.data.device)
    if launch.nnz:
        row = launch.row.to(torch.int64).contiguous()
        col = launch.col.to(torch.int64).contiguous()
        # conj (for op=conj_trans) is already folded into launch.data by
        # _resolve_spmv_coo_launch / _prepare_spmv_coo_launch.
        if _is_complex_dtype(x.dtype):
            gathered = torch.view_as_complex(torch.view_as_real(x).index_select(0, col))
        elif x.dtype == torch.float64:
            gathered = x[col]
        else:
            gathered = x.index_select(0, col)
        _index_add_values(y, 0, row, launch.data * gathered)
    return y


@lru_cache(maxsize=128)
def _cached_rocm_coo_launch(device, dtype, nnz, block_size, num_warps):
    # Device properties and launch clipping do not change between executions.
    # Cache only immutable launch values, never tensors or output buffers.
    launch = _spmv_rocm_launch_overrides(
        fmt="coo",
        dtype=dtype,
        nnz=nnz,
        block_size=block_size,
        num_warps=num_warps,
        device=device,
    )
    return int(launch["block_size"]), int(launch["num_warps"])


def _resolve_spmv_coo_kernel_launch(prepared, block_size, num_warps):
    # A 256-element tile lets FP32 use a full group of four wave64 wavefronts.
    # Keep the launch geometry supplied explicitly by callers.
    if block_size is None:
        block_size = 256
    if num_warps is None:
        num_warps = 4
    if _is_rocm_runtime():
        return _cached_rocm_coo_launch(
            prepared.data.device,
            prepared.data.dtype,
            prepared.nnz,
            int(block_size),
            int(num_warps),
        )
    launch = _spmv_rocm_launch_overrides(
        fmt="coo",
        dtype=prepared.data.dtype,
        nnz=prepared.nnz,
        block_size=block_size,
        num_warps=num_warps,
        device=prepared.data.device,
    )
    if launch is None:
        return int(block_size), int(num_warps)
    return int(launch["block_size"]), int(launch["num_warps"])


def flagsparse_spmv_coo(
    data=None,
    row=None,
    col=None,
    x=None,
    shape=None,
    out=None,
    return_time=False,
    prepared=None,
    sort_by_row=True,
    block_size=None,
    num_warps=None,
    block_inner=128,
    transpose=None,
    op=None,
    index_fallback_policy="auto",
    *,
    out_dtype=None,
):
    """COO SpMV with no CSR indptr. See module docstring.

    ``block_inner``: tile for the row-run kernel (``sort_by_row=True``).
    ``block_size`` / ``num_warps``: grid over NNZ when ``sort_by_row=False`` (atomics).
    float16 / bfloat16 / int8 matrices and widened outputs (``out_dtype`` or
    ``out.dtype``: half -> float32, int8 -> int32 / float32) run in ``mixed_spmx``.
    """
    global _CUDA_SPARSE
    if prepared is not None and torch.is_tensor(x):
        mixed_data = prepared.data_non
        if ((_CUDA_SPARSE is not None or _backend_name() == "cuda")
                and mixed_data.device.type == "cuda"
                and prepared.op == SPMV_COO_OP_NON and op in (None, "non", 0)
                and transpose in (None, False)
                and block_size is None and num_warps is None and block_inner == 128
                and not return_time
                and (mixed_data.dtype in (torch.float16, torch.bfloat16, torch.int8, torch.complex64)
                     or (mixed_data.dtype == torch.float32 and x.dtype == torch.complex64))):
            if _CUDA_SPARSE is None:
                from . import _cuda_sparse as _CUDA_SPARSE

            if shape is not None and tuple(shape) != prepared.shape:
                raise ValueError("shape does not match prepared.shape")
            if out is None:
                result = _CUDA_SPARSE.try_coo(prepared, x, out_dtype)
                if result is not None:
                    return result
            _mixed_spmx._check_1d((x, "x"))
            if x.device != mixed_data.device or x.numel() != prepared.n_cols:
                raise ValueError("x shape/device does not match COO operation")
            result_dtype, _ = _mixed_spmx._resolve_types(
                mixed_data.dtype, x.dtype, out, out_dtype, True
            )
            if out is not None and (out.shape != (prepared.n_rows,) or out.device != x.device):
                raise ValueError("out shape/device must match the COO SpMV result")
            cols, ptr, order = _CUDA_SPARSE.coo_topology(
                prepared.row_non, prepared.col_non, prepared.n_rows
            )
            result = _CUDA_SPARSE.csr_spmv(
                mixed_data, cols, ptr, x, prepared.n_rows,
                out=out, out_dtype=result_dtype, order=order,
            )
            if out is None:
                _CUDA_SPARSE.remember_coo(prepared, x, result_dtype)
            return result
        if _mixed_spmx.spmv_needs_mixed(
            mixed_data.dtype, x.dtype, out, out_dtype, coo=True
        ):
            transpose_flag = False if transpose is None else bool(transpose)
            op_code = _normalize_spmv_coo_op(
                op if op is not None else prepared.op,
                transpose=transpose_flag if op is None else False,
            )
            if (_is_mthreads_runtime() and op_code == SPMV_COO_OP_NON
                    and (not x.is_complex() or
                         (mixed_data.dtype == torch.float32 and x.dtype == torch.complex64))):
                # The mixed MUSA route validates and caches the same original
                # operands; constructing an intermediate launch adds no work.
                return _mixed_spmx._musa_coo_spmv_non(
                    mixed_data, prepared.row_non, prepared.col_non, x,
                    prepared.shape, out=out, out_dtype=out_dtype,
                    return_time=return_time,
                )
            if _is_iluvatar_runtime() and op_code == SPMV_COO_OP_NON:
                result_dtype, _ = _mixed_spmx._resolve_types(
                    mixed_data.dtype, x.dtype, out, out_dtype, True
                )
                plan = prepared.sell_plans.get(result_dtype)
                if plan is not None:
                    return plan.run(x, out, return_time)
                if mixed_data.dtype == torch.float32 and x.dtype == torch.complex64:
                    sources = (mixed_data, prepared.row_non, prepared.col_non)
                    options = (prepared.shape, result_dtype)
                    plan = prepared.mixed_plans.get(sources, options)
                    if plan is None:
                        rows, cols = prepared.row_non, prepared.col_non
                        sorted_rows = prepared.sort_by_row and (
                            rows.numel() < 2 or bool(torch.all(rows[1:] >= rows[:-1]))
                        )
                        if sorted_rows:
                            values = mixed_data
                        else:
                            order = torch.argsort(rows, stable=True)
                            values = mixed_data.index_select(0, order)
                            cols = cols.index_select(0, order)
                        counts = torch.bincount(rows.long(), minlength=prepared.n_rows)
                        ptr = torch.cat((counts.new_zeros(1), counts.cumsum(0))).to(rows.dtype)
                        plan = _mixed_spmx.prepare_spmv_csr_mixed(
                            values, cols, ptr, x.dtype, prepared.shape, out_dtype=result_dtype,
                        )
                        prepared.mixed_plans.put(sources, options, plan)
                    return _mixed_spmx.spmv_csr_mixed_prepared(
                        plan, x, out=out, return_time=return_time,
                    )
            launch = _resolve_spmv_coo_launch(prepared, op_code)
            return _mixed_spmx.spmv_coo_mixed(
                launch.data,
                launch.row,
                launch.col,
                x,
                launch.shape,
                op=None,
                transpose=False,
                out=out,
                out_dtype=out_dtype,
                return_time=return_time,
            )
    if (
        prepared is None
        and torch.is_tensor(data)
        and _mixed_spmx.spmv_needs_mixed(
            data.dtype,
            x.dtype if torch.is_tensor(x) else None,
            out,
            out_dtype,
            coo=True,
        )
    ):
        return _mixed_spmx.spmv_coo_mixed(
            data,
            row,
            col,
            x,
            shape,
            op=op,
            transpose=transpose,
            out=out,
            out_dtype=out_dtype,
            return_time=return_time,
        )
    transpose_flag = False if transpose is None else bool(transpose)
    op_explicit = op is not None
    op_code = _normalize_spmv_coo_op(op, transpose=transpose_flag)
    if (
        op_explicit
        and transpose is not None
        and bool(transpose) != _spmv_coo_op_transposes(op_code)
    ):
        raise ValueError("transpose conflicts with op")
    if prepared is None and any(a is None for a in (data, row, col, x, shape)):
        raise ValueError("data, row, col, x, shape required when prepared is None")
    if (prepared is None and _is_rocm_runtime() and sort_by_row
            and op_code == SPMV_COO_OP_NON and torch.is_tensor(data)
            and data.is_cuda and data.dtype == torch.float32):
        launch = _prepare_spmv_coo_launch_from_raw(
            data, row, col, shape, index_fallback_policy=index_fallback_policy
        )
    elif prepared is None:
        prepared = prepare_spmv_coo(
            data,
            row,
            col,
            shape,
            sort_by_row=sort_by_row,
            transpose=transpose_flag,
            op=op,
            index_fallback_policy=index_fallback_policy,
        )
        launch = _resolve_spmv_coo_launch(prepared, op_code)
    else:
        if x is None:
            raise TypeError("x is required when prepared is set")
        if shape is None:
            shape = prepared.shape
        sh = (int(shape[0]), int(shape[1]))
        if sh != prepared.shape:
            raise ValueError(
                f"shape {sh} does not match prepared.shape {prepared.shape}"
            )
        if not op_explicit and transpose is None:
            op_code = prepared.op
        elif not op_explicit and transpose is not None:
            op_code = _normalize_spmv_coo_op(None, transpose=transpose_flag)
        launch = _resolve_spmv_coo_launch(prepared, op_code)
    x = _validate_x_coo(x, launch)
    if num_warps is not None and num_warps not in (1, 2, 4, 8, 16, 32):
        raise ValueError("num_warps must be a power of 2 in [1, 32]")
    if block_inner <= 0 or (block_inner & (block_inner - 1)) != 0:
        raise ValueError("block_inner must be a positive power of 2")
    t0 = None
    if return_time:
        _ACCEL.synchronize()
        t0 = time.perf_counter()
    if _is_ascend_runtime():
        from . import _ascend_mixed, _ascend_spmx

        y = None
        if (launch.data.dtype == torch.float32
                and _ascend_mixed.can_run(
                    launch.data, x, launch.n_rows, torch.float32, launch.row, launch.col
                )):
            y = _ascend_mixed.coordinate(
                launch.data, launch.row, launch.col, x, launch.n_rows,
                acc_dtype=torch.float32,
                result_dtype=torch.complex64 if x.dtype == torch.complex64 else torch.float32,
                fast_spmv=_spmv_coo_op_transposes(launch.op),
            )
        elif launch.data.dtype == torch.complex64:
            conjugate = prepared is not None and launch.op == SPMV_COO_OP_CONJ_TRANS
            y = _ascend_mixed.complex_coordinate(
                prepared.data_trans if conjugate else launch.data,
                launch.row, launch.col, x, launch.n_rows, conjugate=conjugate,
            )
        if y is None and _ascend_spmx.can_run(launch.data, x, launch.n_rows, allow_negative=True):
            fast_fp32 = launch.data.dtype == torch.float32 and _ascend_spmx.fits_narrow(
                launch.data, x, launch.n_rows,
            )
            run = _ascend_spmx.run_spmv_coo_fp32 if fast_fp32 else _ascend_spmx.run
            y = run(launch.data, launch.row, launch.col, x, launch.n_rows)
        if y is None:
            if launch.data.dtype in (torch.float16, torch.bfloat16) and launch.data.dtype == x.dtype:
                y = _mixed_spmx._ascend_mixed_product(
                    launch.data, launch.row, launch.col, x, (launch.n_rows, launch.n_cols),
                    launch.data.dtype, torch.float32, coordinate=True,
                )
            if y is None:
                y = _ascend_spmv_coo_index_add(launch, x)
    else:
        # The gather kernel owns its R/K/warp geometry. COO atomic launch
        # overrides are unused on this route, so avoid resolving them per call.
        if ((_is_rocm_runtime() or (_is_iluvatar_runtime()
                and block_size is None and num_warps is None))
                and launch.csr_plan is not None):
            block_size = 256 if block_size is None else block_size
            num_warps = 2 if num_warps is None else num_warps
        else:
            block_size, num_warps = _resolve_spmv_coo_kernel_launch(
                launch, block_size, num_warps
            )
        y = _run_spmv_coo_prepared_with_fallback(
            launch,
            x,
            block_size=block_size,
            num_warps=num_warps,
            block_inner=block_inner,
        )
    elapsed_ms = None
    if return_time:
        _ACCEL.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if out is not None:
        if out.shape != y.shape or out.dtype != y.dtype:
            raise ValueError("out shape/dtype must match result")
        out.copy_(y)
        y = out
    if return_time:
        return y, elapsed_ms
    return y
