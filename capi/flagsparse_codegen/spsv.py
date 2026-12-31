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

"""C API triangular-solve kernels.

The imported chain-wave kernels claim rows from an atomic counter and wait on
the dependencies' ready flags. The dispatch layer clears both in scratch before
the solve. MUSA FP32 CSR and COO use the level kernel with a row order computed
during analysis. Analysis checks that each row's columns are sorted.
"""

import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import _bootstrap  # noqa: F401,E402

import triton
import triton.language as tl

from flagsparse.sparse_operations.spsv import (  # noqa: E402,F401
    _spsv_csr_cw_kernel,
    _spsv_csr_cw_kernel_complex,
)

__all__ = ["_spsv_csr_cw_kernel", "_spsv_csr_cw_kernel_complex"]


# ---------------------------------------------------------------------------
# Sliced-ELL. A FlagSparse extension with no cuSPARSE counterpart, so its
# algorithm ids are FlagSparse's own (FLAGSPARSE_SPSV_SELL_ALG1 / _ALG2).
#
# Two routes over the same data and the same scratch:
#
#   alg1  one program per row, the same chain-wave shape as the CSR route.
#   alg2  one program per SLICE, a lane per row. Advancing every row through its
#         current SELL slot keeps the column loads coalesced, and the per-lane
#         slot state lets an independent row continue instead of waiting for the
#         most serialised row in its slice.
#
# LOWER TRIANGLES ONLY, all four kernels. The dependency test is a bare
# ``col < row`` with no fill-mode constexpr, so an upper triangle would be
# solved as though its entries were below the diagonal -- a plausible wrong
# answer. The dispatch layer refuses UPPER rather than returning it.
#
# There is also no DIAG_EPS here, unlike the CSR route: a missing diagonal on a
# NON_UNIT matrix divides by zero rather than being clamped. That is the
# structure requirement the SELL format already states -- exactly one diagonal
# entry per row, padding (-1) strictly trailing.
#
# Padding is ``col < 0``, and the kernels skip it, so a short row costs only its
# own slots rather than the slice's widest.
# ---------------------------------------------------------------------------

from flagsparse.sparse_operations.spsv import (  # noqa: E402,F401
    _spsv_sell_cw_kernel_alg1,
    _spsv_sell_cw_kernel_alg1_complex,
    _spsv_sell_slice_kernel_alg2,
    _spsv_sell_slice_kernel_alg2_complex,
)

__all__ += [
    "_spsv_sell_cw_kernel_alg1",
    "_spsv_sell_cw_kernel_alg1_complex",
    "_spsv_sell_slice_kernel_alg2",
    "_spsv_sell_slice_kernel_alg2_complex",
    "spsv_f32_level",
]


@triton.jit
def spsv_f32_level(
    data_ptr, indices_ptr, indptr_ptr, b_ptr, x_ptr, row_map_ptr,
    alpha, begin, end, LOWER: tl.constexpr, UNIT_DIAG: tl.constexpr,
    EMPTY: tl.constexpr, ROWS: tl.constexpr, ENTRIES: tl.constexpr,
):
    logical = begin + tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    active = logical < end
    row = tl.load(row_map_ptr + logical, active, other=0)
    rhs = alpha * tl.load(b_ptr + row, active, other=0.0)
    if EMPTY:
        result = rhs if UNIT_DIAG else tl.zeros((ROWS,), tl.float32)
    else:
        start = tl.load(indptr_ptr + row, active, other=0)
        stop = tl.load(indptr_ptr + row + 1, active, other=0)
        length = stop - start
        lanes = tl.arange(0, ENTRIES)
        partial = tl.zeros((ROWS, ENTRIES), tl.float32)
        diagonal = tl.zeros((ROWS, ENTRIES), tl.float32)
        found = tl.full((ROWS, ENTRIES), False, tl.int1)
        for chunk in range(tl.cdiv(tl.max(length, axis=0), ENTRIES)):
            slot = chunk * ENTRIES + lanes
            valid = slot[None, :] < length[:, None]
            offset = start[:, None] + tl.where(valid, slot[None, :], 0)
            col = tl.load(indices_ptr + offset, valid, other=0)
            dep = valid & ((col < row[:, None]) if LOWER else (col > row[:, None]))
            coeff = tl.load(data_ptr + offset, dep, other=0.0)
            solved = tl.load(x_ptr + col, dep, other=0.0)
            partial += coeff * solved
            if not UNIT_DIAG:
                diag = valid & (col == row[:, None])
                diagonal += tl.load(data_ptr + offset, diag, other=0.0)
                found = found | diag
        result = rhs - tl.sum(partial, axis=1)
        if not UNIT_DIAG:
            divisor = tl.sum(diagonal, axis=1)
            divisor = tl.where(tl.abs(divisor) < 1e-6, 1.0, divisor)
            result = tl.where(tl.sum(found.to(tl.int32), axis=1) > 0, result / divisor, 0.0)
    tl.store(x_ptr + row, tl.where(result == result, result, 0.0), active)
