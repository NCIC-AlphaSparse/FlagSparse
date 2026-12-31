// Copyright 2026 FlagOS Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.


// SpSV: solve op(A) * y = alpha * x for a triangular A.
//
// This is the first operator with a DESCRIPTOR lifecycle, and the reason for it
// is cuSPARSE's own shape: flagsparseSpSV_solve takes no externalBuffer, so the
// scratch handed to _analysis has to be remembered somewhere. That somewhere is
// the SpSV descriptor.
//
// The chain-wave route takes rows from an atomic counter and spins on
// a per-row ready flag until every dependency has been published. One launch
// solves the whole system -- no level-by-level dispatch, and no level analysis
// to compute. Over-subscribing workers cannot deadlock, because a program only
// ever waits on rows with a LOWER logical index and those can only have been
// claimed by a program that already ran its atomic_add, i.e. a resident one.
// MUSA FP32 CSR/COO can instead compute dependency levels during analysis and
// solve each level in stream order, without polling.

#include <algorithm>
#include <climits>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

#include "adaptor/adaptor.hpp"
#include "core/internal.hpp"
#include "core/jit.hpp"

using namespace flagsparse;

namespace {

// Where the worker-count sweep saturates on the reference card; past this the
// solve stops getting faster and only costs launch width.
constexpr int64_t kMaxWorkers = 2048;
// The chain-wave kernel polls global ready flags.  Its CUDA occupancy model is
// not portable to MUSA: a large persistent grid can exhaust the runtime's
// context-switch watchdog before the dependency wave completes.
constexpr int64_t kMusaMaxWorkers = 32;

bool is_musa_backend() {
    return std::string(adaptor::backend_name()) == "musa";
}

bool is_sell_alg(flagsparseSpSVAlg_t alg) {
    return alg == FLAGSPARSE_SPSV_SELL_ALG1 || alg == FLAGSPARSE_SPSV_SELL_ALG2;
}
constexpr int kNumWarps = 1;
constexpr int kNumStages = 1;
constexpr int kLevelRows = 4;
constexpr int kLevelEntries = 8;

// Internal shape of flagsparseSpSVDescr_t.
struct SpSVDescr {
    void* buffer = nullptr;                // scratch handed to _analysis
    const void* analysed_matrix = nullptr; // which matrix it was analysed for
    flagsparseOperation_t analysed_op = FLAGSPARSE_OPERATION_NON_TRANSPOSE;
    // SpSV_solve takes the alg again, but the SELL routes differ in how the
    // scratch is USED, so the one analysis ran with is what the solve must use.
    flagsparseSpSVAlg_t analysed_alg = FLAGSPARSE_SPSV_ALG_DEFAULT;
    flagsparseFillMode_t level_fill = FLAGSPARSE_FILL_MODE_LOWER;
    std::vector<int32_t> level_offsets;
    bool analysed = false;
};

SpSVDescr* spsv(flagsparseSpSVDescr_t d) { return reinterpret_cast<SpSVDescr*>(d); }

flagsparseStatus_t read_scalar(flagsparseHandle_t handle, const void* p,
                               flagsparseDataType_t ctype, double* re, double* im) {
    if (p == nullptr) return FLAGSPARSE_STATUS_INVALID_VALUE;
    if (ctx(handle)->pointer_mode != FLAGSPARSE_POINTER_MODE_HOST) {
        return FLAGSPARSE_STATUS_NOT_SUPPORTED;
    }
    *im = 0.0;
    switch (ctype) {
        case FLAGSPARSE_R_32F: *re = static_cast<const float*>(p)[0];  return FLAGSPARSE_STATUS_SUCCESS;
        case FLAGSPARSE_R_64F: *re = static_cast<const double*>(p)[0]; return FLAGSPARSE_STATUS_SUCCESS;
        case FLAGSPARSE_C_32F:
            *re = static_cast<const float*>(p)[0];
            *im = static_cast<const float*>(p)[1];
            return FLAGSPARSE_STATUS_SUCCESS;
        case FLAGSPARSE_C_64F:
            *re = static_cast<const double*>(p)[0];
            *im = static_cast<const double*>(p)[1];
            return FLAGSPARSE_STATUS_SUCCESS;
        default: return FLAGSPARSE_STATUS_NOT_SUPPORTED;
    }
}

// [ ready flags : n_rows int32 | row counter : 1 int32 ] for every format, plus
// for COO the row-offsets array that makes it addressable as CSR. Sliced-ELL
// needs no extra: its slice offsets already describe the structure.
size_t chain_scratch_bytes(const SpMatDescr* A) {
    const size_t base = static_cast<size_t>(A->rows + 1) * sizeof(int32_t);
    return A->format == FLAGSPARSE_FORMAT_COO ? base * 2 : base;
}

bool use_level_schedule(const SpMatDescr* A) {
    return is_musa_backend() && A->value_type == FLAGSPARSE_R_32F &&
           (A->format == FLAGSPARSE_FORMAT_CSR || A->format == FLAGSPARSE_FORMAT_COO) &&
           A->offsets_type == FLAGSPARSE_INDEX_32I && A->indices_type == FLAGSPARSE_INDEX_32I &&
           A->rows > 0 && A->rows <= INT32_MAX - kLevelRows &&
           A->nnz <= INT32_MAX - kLevelEntries;
}

size_t scratch_bytes(const SpMatDescr* A) {
    // Keep the level order separate from the chain-wave flags so a solve with
    // a different fill mode can still use the chain-wave path.
    return chain_scratch_bytes(A) +
           (use_level_schedule(A) ? static_cast<size_t>(A->rows) * sizeof(int32_t) : 0);
}

// A row-sorted COO plus that offsets array IS a CSR matrix -- same column
// indices, same values -- so the solve runs the CSR kernel over this view
// rather than a second kernel or a converted copy.
SpMatDescr csr_view_of_coo(const SpMatDescr* A, void* offsets) {
    SpMatDescr view = *A;
    view.format = FLAGSPARSE_FORMAT_CSR;
    view.offsets = offsets;
    view.offsets_type = FLAGSPARSE_INDEX_32I;
    return view;
}

flagsparseStatus_t build_level_schedule(const SpMatDescr& A, adaptor::DevicePtr row_map,
                                        std::vector<int32_t>& level_offsets) {
    const auto rows = static_cast<int32_t>(A.rows);
    std::vector<int32_t> offsets(static_cast<size_t>(rows) + 1, 0);
    std::vector<int32_t> columns(static_cast<size_t>(A.nnz));
    if (!columns.empty()) {
        if (auto s = adaptor::memcpy_d2h(offsets.data(),
                reinterpret_cast<adaptor::DevicePtr>(A.offsets), offsets.size() * sizeof(int32_t))) {
            return s;
        }
        if (auto s = adaptor::memcpy_d2h(columns.data(),
                reinterpret_cast<adaptor::DevicePtr>(A.indices), columns.size() * sizeof(int32_t))) {
            return s;
        }
    }

    const bool lower = A.fill_mode == FLAGSPARSE_FILL_MODE_LOWER;
    std::vector<int32_t> levels(rows, 0);
    std::vector<int32_t> counts;
    for (int32_t logical_row = 0; logical_row < rows; ++logical_row) {
        const int32_t row = lower ? logical_row : rows - 1 - logical_row;
        const int32_t begin = offsets[row], end = offsets[row + 1];
        if (begin < 0 || end < begin || end > A.nnz) return FLAGSPARSE_STATUS_INVALID_VALUE;
        int32_t level = 0;
        for (int32_t p = begin; p < end; ++p) {
            const int32_t col = columns[p];
            if (col < 0 || col >= rows || (p > begin && col <= columns[p - 1])) {
                return FLAGSPARSE_STATUS_INVALID_VALUE;
            }
            if (lower ? col < row : col > row) level = std::max(level, levels[col] + 1);
        }
        levels[row] = level;
        if (static_cast<size_t>(level) >= counts.size()) counts.resize(level + 1, 0);
        ++counts[level];
    }

    level_offsets.resize(counts.size() + 1);
    level_offsets[0] = 0;
    std::partial_sum(counts.begin(), counts.end(), level_offsets.begin() + 1);
    std::copy(level_offsets.begin(), level_offsets.end() - 1, counts.begin());
    std::vector<int32_t> order(rows);
    for (int32_t row = 0; row < rows; ++row) order[counts[levels[row]]++] = row;
    return adaptor::memcpy_h2d(row_map, order.data(), order.size() * sizeof(int32_t));
}

flagsparseStatus_t solve_level_schedule(flagsparseHandle_t handle, const SpMatDescr& A,
                                        const DnVecDescr* X, const DnVecDescr* Y, float alpha,
                                        adaptor::DevicePtr row_map,
                                        const std::vector<int32_t>& level_offsets) {
    const std::string module = jit::codegen_module("spsv.py");
    // The scratch-backed COO offsets and row map can start at any int32 boundary.
    std::string sig = "*fp32:16,*i32:16,*i32,*fp32:16,*fp32:16,*i32,fp32,i32,i32,";
    sig += A.fill_mode == FLAGSPARSE_FILL_MODE_LOWER ? "True," : "False,";
    sig += A.diag_type == FLAGSPARSE_DIAG_TYPE_UNIT ? "True," : "False,";
    sig += A.nnz == 0 ? "True," : "False,";
    sig += std::to_string(kLevelRows) + "," + std::to_string(kLevelEntries);
    std::vector<jit::Arg> args{
        jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(A.values)),
        jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(A.indices)),
        jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(A.offsets)),
        jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(X->values)),
        jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(Y->values)),
        jit::Arg::ptr(row_map), jit::Arg::f(alpha), jit::Arg::i(0), jit::Arg::i(0)};
    std::string err;
    for (size_t level = 1; level < level_offsets.size(); ++level) {
        const int32_t begin = level_offsets[level - 1], end = level_offsets[level];
        args[7].i32 = begin;
        args[8].i32 = end;
        if (auto status = jit::launch(module, "spsv_f32_level", sig, ctx(handle)->stream,
                                      (end - begin + kLevelRows - 1) / kLevelRows, 1, 1,
                                      kNumWarps, kNumStages, args, &err)) {
            ctx(handle)->last_error = err;
            return status;
        }
    }
    return FLAGSPARSE_STATUS_SUCCESS;
}

flagsparseStatus_t validate(flagsparseHandle_t handle, flagsparseOperation_t opA,
                            flagsparseConstSpMatDescr_t matA,
                            flagsparseConstDnVecDescr_t vecX,
                            flagsparseConstDnVecDescr_t vecY,
                            flagsparseDataType_t computeType,
                            flagsparseSpSVAlg_t alg,
                            flagsparseSpSVDescr_t spsvDescr) {
    if (handle == nullptr) return FLAGSPARSE_STATUS_NOT_INITIALIZED;
    if (matA == nullptr || vecX == nullptr || vecY == nullptr || spsvDescr == nullptr) {
        return FLAGSPARSE_STATUS_INVALID_VALUE;
    }
    // The SELL algorithm ids name a FORMAT, not a tuning knob: asking for one
    // on a CSR/COO matrix, or omitting one on a SELL matrix, is a caller mistake
    // rather than a hint to ignore.
    const bool sell = (spmat(matA)->format == FLAGSPARSE_FORMAT_SLICED_ELL);
    if (sell) {
        if (alg != FLAGSPARSE_SPSV_ALG_DEFAULT && !is_sell_alg(alg)) {
            return FLAGSPARSE_STATUS_NOT_SUPPORTED;
        }
    } else if (alg != FLAGSPARSE_SPSV_ALG_DEFAULT) {
        return FLAGSPARSE_STATUS_NOT_SUPPORTED;
    }

    const SpMatDescr* A = spmat(matA);
    const DnVecDescr* X = dnvec(vecX);
    const DnVecDescr* Y = dnvec(vecY);
    if (A->value_type != computeType || X->value_type != computeType ||
        Y->value_type != computeType) {
        return FLAGSPARSE_STATUS_NOT_SUPPORTED;
    }
    if (A->format != FLAGSPARSE_FORMAT_CSR && A->format != FLAGSPARSE_FORMAT_COO &&
        A->format != FLAGSPARSE_FORMAT_SLICED_ELL) {
        return FLAGSPARSE_STATUS_NOT_SUPPORTED;
    }
    if (A->format == FLAGSPARSE_FORMAT_COO &&
        A->nnz > static_cast<int64_t>(INT32_MAX)) {
        return FLAGSPARSE_STATUS_NOT_SUPPORTED;
    }
    if (A->idx_base != FLAGSPARSE_INDEX_BASE_ZERO) return FLAGSPARSE_STATUS_NOT_SUPPORTED;
    if (A->rows != A->cols) return FLAGSPARSE_STATUS_INVALID_VALUE;   // must be square
    if (X->size != A->rows || Y->size != A->rows) return FLAGSPARSE_STATUS_INVALID_VALUE;

    // op(A) = A^T needs the transposed traversal kernel, which is a separate
    // route in the operator package; refuse rather than solve the wrong system.
    if (opA != FLAGSPARSE_OPERATION_NON_TRANSPOSE) return FLAGSPARSE_STATUS_NOT_SUPPORTED;

    const flagsparseDataType_t component = component_dtype(computeType);
    if (component != FLAGSPARSE_R_32F && component != FLAGSPARSE_R_64F) {
        return FLAGSPARSE_STATUS_NOT_SUPPORTED;
    }
    if (triton_index_dtype(A->indices_type)[0] == '\0' ||
        triton_index_dtype(A->offsets_type)[0] == '\0') {
        return FLAGSPARSE_STATUS_NOT_SUPPORTED;
    }
    // Which triangle and whether the diagonal is implicit are attributes, not
    // guesses: cuSPARSE requires them to be set before analysis, and picking a
    // default here would silently solve a different system.
    if (!A->fill_mode_set) {
        ctx(handle)->last_error =
            "SpSV needs FLAGSPARSE_SPMAT_FILL_MODE on the matrix descriptor "
            "(flagsparseSpMatSetAttribute) -- there is no safe default.";
        return FLAGSPARSE_STATUS_INVALID_VALUE;
    }
    if (A->format == FLAGSPARSE_FORMAT_SLICED_ELL) {
        if (A->slice_size <= 0) return FLAGSPARSE_STATUS_INVALID_VALUE;
        // All four SELL kernels test dependencies with a bare `col < row` and
        // carry no fill-mode constexpr, so an upper triangle would be solved as
        // though its entries were below the diagonal. Refusing beats returning
        // a plausible wrong answer.
        if (A->fill_mode != FLAGSPARSE_FILL_MODE_LOWER) {
            ctx(handle)->last_error =
                "SpSV on a sliced-ELL matrix supports FILL_MODE_LOWER only: the "
                "kernels have no fill-mode switch.";
            return FLAGSPARSE_STATUS_NOT_SUPPORTED;
        }
        // The column indices are i32 in every SELL kernel (padding is -1).
        if (A->indices_type != FLAGSPARSE_INDEX_32I ||
            A->offsets_type != FLAGSPARSE_INDEX_32I) {
            return FLAGSPARSE_STATUS_NOT_SUPPORTED;
        }
    }
    return FLAGSPARSE_STATUS_SUCCESS;
}

// Enough workers to fill the device once; rows are handed out dynamically, so
// more workers is strictly more parallelism until the machine is full.
int64_t resolve_worker_count(int64_t n_rows, int device_index) {
    if (is_musa_backend()) {
        // Keep the C API aligned with Python's conservative MUSA route.
        return std::max<int64_t>(1, std::min(n_rows, kMusaMaxWorkers));
    }
    const int warp = std::max(1, adaptor::warp_size(device_index));
    const int64_t per_mp = std::max<int64_t>(
        1, adaptor::max_threads_per_multiprocessor(device_index) / warp);
    const int64_t device_max =
        std::max<int64_t>(1, adaptor::multiprocessor_count(device_index) * per_mp);
    return std::max<int64_t>(1, std::min({n_rows, device_max, kMaxWorkers}));
}

// Sliced-ELL. Same scratch and the same no-deadlock argument as the CSR route
// -- workers take rows (ALG1) or slices (ALG2) from one ascending counter and
// only ever wait on lower indices -- so the only differences are the traversal
// and two extra constexprs.
flagsparseStatus_t solve_sell(flagsparseHandle_t handle, const SpMatDescr* A,
                              const DnVecDescr* X, DnVecDescr* Y,
                              flagsparseDataType_t computeType,
                              flagsparseSpSVAlg_t alg, std::int32_t* flags,
                              double alpha_re, double alpha_im) {
    const int64_t n = A->rows;
    const int64_t slice_size = A->slice_size;
    const int64_t n_slices = (n + slice_size - 1) / slice_size;
    // ALG2 gives one lane per row of a slice, and tl.arange needs a power of two.
    int64_t block_rows = 1;
    while (block_rows < slice_size) block_rows <<= 1;

    const bool complex_op = is_complex(computeType);
    const flagsparseDataType_t component = component_dtype(computeType);
    const bool acc_fp64 = (component == FLAGSPARSE_R_64F);
    const bool unit_diag = (A->diag_type == FLAGSPARSE_DIAG_TYPE_UNIT);
    // DEFAULT picks ALG1: it is the simpler traversal and the one that does not
    // depend on the slice being wide enough to keep its lanes busy.
    const bool use_alg2 = (alg == FLAGSPARSE_SPSV_SELL_ALG2);

    const char* vt = triton_dtype(component);
    std::string sig;
    sig.reserve(192);
    sig += "*"; sig += vt; sig += ":16,";   // values
    sig += "*i32:16,";                      // col_indices (padding is -1)
    sig += "*i32:16,";                      // slice_offsets
    sig += "*"; sig += vt; sig += ":16,";   // b
    sig += "*"; sig += vt; sig += ":16,";   // x
    sig += "*i32:16,";                      // ready
    sig += "*i32:16,";                      // row_counter
    sig += vt; sig += ",";                  // alpha (re)
    if (complex_op) { sig += vt; sig += ","; }
    sig += "i32,";                          // n_rows
    if (use_alg2) sig += "i32,";            // n_slices
    sig += std::to_string(slice_size) + ",";
    if (use_alg2) sig += std::to_string(block_rows) + ",";
    sig += unit_diag ? "True," : "False,";
    sig += acc_fp64 ? "True" : "False";

    std::vector<jit::Arg> args;
    args.reserve(12);
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(A->values)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(A->indices)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(A->offsets)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(X->values)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(Y->values)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(flags)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(flags + n)));
    if (acc_fp64) {
        args.push_back(jit::Arg::d(alpha_re));
        if (complex_op) args.push_back(jit::Arg::d(alpha_im));
    } else {
        args.push_back(jit::Arg::f(static_cast<float>(alpha_re)));
        if (complex_op) args.push_back(jit::Arg::f(static_cast<float>(alpha_im)));
    }
    args.push_back(jit::Arg::i(static_cast<std::int32_t>(n)));
    if (use_alg2) args.push_back(jit::Arg::i(static_cast<std::int32_t>(n_slices)));

    const char* kernel;
    if (use_alg2) kernel = complex_op ? "_spsv_sell_slice_kernel_alg2_complex"
                                      : "_spsv_sell_slice_kernel_alg2";
    else          kernel = complex_op ? "_spsv_sell_cw_kernel_alg1_complex"
                                      : "_spsv_sell_cw_kernel_alg1";

    // ALG2's unit of work is a slice, so it needs proportionally fewer workers.
    const int64_t units = use_alg2 ? n_slices : n;
    const int64_t workers = resolve_worker_count(units, ctx(handle)->device_index);
    std::string err;
    const flagsparseStatus_t st = jit::launch(
        jit::codegen_module("spsv.py"), kernel, sig, ctx(handle)->stream,
        workers, 1, 1, kNumWarps, kNumStages, args, &err);
    if (st != FLAGSPARSE_STATUS_SUCCESS) ctx(handle)->last_error = err;
    return st;
}

flagsparseStatus_t solve(flagsparseHandle_t handle, const void* alpha,
                         flagsparseConstSpMatDescr_t matA,
                         flagsparseConstDnVecDescr_t vecX, flagsparseDnVecDescr_t vecY,
                         flagsparseDataType_t computeType, SpSVDescr* d) {
    const SpMatDescr* A0 = spmat(matA);
    const DnVecDescr* X = dnvec(vecX);
    DnVecDescr* Y = dnvec(vecY);

    if (!d->analysed || d->buffer == nullptr) {
        ctx(handle)->last_error =
            "flagsparseSpSV_solve requires flagsparseSpSV_analysis first: the "
            "solve takes no externalBuffer, so the descriptor holds it.";
        return FLAGSPARSE_STATUS_INVALID_VALUE;
    }
    if (d->analysed_matrix != static_cast<const void*>(A0)) {
        ctx(handle)->last_error =
            "this SpSV descriptor was analysed for a different matrix; call "
            "flagsparseSpSV_analysis again.";
        return FLAGSPARSE_STATUS_INVALID_VALUE;
    }

    double alpha_re = 1.0, alpha_im = 0.0;
    if (flagsparseStatus_t s = read_scalar(handle, alpha, computeType, &alpha_re,
                                           &alpha_im)) {
        return s;
    }
    const int64_t n = A0->rows;
    if (n == 0) return FLAGSPARSE_STATUS_SUCCESS;

    auto* flags32 = reinterpret_cast<std::int32_t*>(d->buffer);
    if (A0->format == FLAGSPARSE_FORMAT_SLICED_ELL) {
        // The ready flags and the row counter must start at zero; the kernels
        // only ever set flags, they never clear them.
        if (flagsparseStatus_t s = adaptor::memset_device(
                reinterpret_cast<adaptor::DevicePtr>(d->buffer), 0,
                static_cast<size_t>(n + 1) * sizeof(std::int32_t))) {
            return s;
        }
        return solve_sell(handle, A0, X, Y, computeType, d->analysed_alg, flags32,
                          alpha_re, alpha_im);
    }

    // COO runs through the CSR kernel over the offsets built by _analysis, which
    // live in the second half of the scratch.
    const SpMatDescr view =
        (A0->format == FLAGSPARSE_FORMAT_COO)
            ? csr_view_of_coo(A0, flags32 + (n + 1))
            : *A0;
    const SpMatDescr* A = &view;

    if (!d->level_offsets.empty() && d->level_fill == A->fill_mode) {
        const auto row_map = reinterpret_cast<adaptor::DevicePtr>(d->buffer) +
                             chain_scratch_bytes(A0);
        return solve_level_schedule(handle, *A, X, Y, static_cast<float>(alpha_re),
                                    row_map, d->level_offsets);
    }

    // The ready flags and the row counter must start at zero; the kernel only
    // ever sets flags, it never clears them.
    // Only the flags and the counter are cleared -- the offsets region, if any,
    // was filled by _analysis and must survive.
    if (flagsparseStatus_t s = adaptor::memset_device(
            reinterpret_cast<adaptor::DevicePtr>(d->buffer), 0,
            static_cast<size_t>(n + 1) * sizeof(std::int32_t))) {
        return s;
    }

    const bool complex_op = is_complex(computeType);
    const flagsparseDataType_t component = component_dtype(computeType);
    const bool acc_fp64 = (component == FLAGSPARSE_R_64F);
    const bool lower = (A->fill_mode == FLAGSPARSE_FILL_MODE_LOWER);
    const bool unit_diag = (A->diag_type == FLAGSPARSE_DIAG_TYPE_UNIT);
    // Matches _spsv_diag_eps_for_dtype: a diagonal smaller than this is treated
    // as 1 rather than dividing by ~0.
    const char* diag_eps = acc_fp64 ? "1e-12" : "1e-6";

    const char* vt = triton_dtype(component);
    const char* it = triton_index_dtype(A->indices_type);
    const char* ot = triton_index_dtype(A->offsets_type);

    std::string sig;
    sig.reserve(192);
    sig += "*"; sig += vt; sig += ":16,";   // data
    sig += "*"; sig += it; sig += ":16,";   // indices
    sig += "*"; sig += ot; sig += ":16,";   // indptr
    sig += "*"; sig += vt; sig += ":16,";   // b (x)
    sig += "*"; sig += vt; sig += ":16,";   // x (y)
    sig += "*i32:16,";                      // ready
    sig += "*i32:16,";                      // row_counter
    sig += vt; sig += ",";                  // alpha (re)
    if (complex_op) { sig += vt; sig += ","; }
    sig += "i32,";                          // n_rows
    sig += lower ? "True," : "False,";      // LOWER
    sig += lower ? "False," : "True,";      // REVERSE_ORDER: upper solves backwards
    sig += unit_diag ? "True," : "False,";  // UNIT_DIAG
    sig += acc_fp64 ? "True," : "False,";   // USE_FP64_ACC
    sig += diag_eps; sig += ",";            // DIAG_EPS
    sig += "False,";                        // SERIAL_EXECUTION
    // Scan from the far end of the row for an upper triangle. The scan stops at
    // the diagonal, so it needs the diagonal last; with cuSPARSE's universal
    // ascending column order that is the END of an upper row and the START of a
    // lower one. Doing it this way means no reordered copy of the matrix.
    sig += lower ? "False" : "True";        // SCAN_BACKWARD

    std::int32_t* flags = flags32;
    std::vector<jit::Arg> args;
    args.reserve(11);
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(A->values)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(A->indices)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(A->offsets)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(X->values)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(Y->values)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(flags)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(flags + n)));
    if (acc_fp64) {
        args.push_back(jit::Arg::d(alpha_re));
        if (complex_op) args.push_back(jit::Arg::d(alpha_im));
    } else {
        args.push_back(jit::Arg::f(static_cast<float>(alpha_re)));
        if (complex_op) args.push_back(jit::Arg::f(static_cast<float>(alpha_im)));
    }
    args.push_back(jit::Arg::i(static_cast<std::int32_t>(n)));

    const int64_t workers = resolve_worker_count(n, ctx(handle)->device_index);
    std::string err;
    const flagsparseStatus_t st = jit::launch(
        jit::codegen_module("spsv.py"),
        complex_op ? "_spsv_csr_cw_kernel_complex" : "_spsv_csr_cw_kernel", sig,
        ctx(handle)->stream, workers, 1, 1, kNumWarps, kNumStages, args, &err);
    if (st != FLAGSPARSE_STATUS_SUCCESS) ctx(handle)->last_error = err;
    return st;
}

}  // namespace

extern "C" {

flagsparseStatus_t flagsparseSpSV_createDescr(flagsparseSpSVDescr_t* descr) {
    if (descr == nullptr) return FLAGSPARSE_STATUS_INVALID_VALUE;
    *descr = nullptr;
    auto* d = new (std::nothrow) SpSVDescr();
    if (d == nullptr) return FLAGSPARSE_STATUS_ALLOC_FAILED;
    *descr = reinterpret_cast<flagsparseSpSVDescr_t>(d);
    return FLAGSPARSE_STATUS_SUCCESS;
}

flagsparseStatus_t flagsparseSpSV_destroyDescr(flagsparseSpSVDescr_t descr) {
    if (descr == nullptr) return FLAGSPARSE_STATUS_INVALID_VALUE;
    delete spsv(descr);
    return FLAGSPARSE_STATUS_SUCCESS;
}

flagsparseStatus_t flagsparseSpSV_bufferSize(
    flagsparseHandle_t handle, flagsparseOperation_t opA, const void* alpha,
    flagsparseConstSpMatDescr_t matA, flagsparseConstDnVecDescr_t vecX,
    flagsparseDnVecDescr_t vecY, flagsparseDataType_t computeType,
    flagsparseSpSVAlg_t alg, flagsparseSpSVDescr_t spsvDescr, size_t* bufferSize) {
    (void)alpha;
    if (bufferSize == nullptr) return FLAGSPARSE_STATUS_INVALID_VALUE;
    *bufferSize = 0;
    return guard(handle, [&]() -> flagsparseStatus_t {
        if (flagsparseStatus_t s = validate(handle, opA, matA, vecX, vecY, computeType,
                                            alg, spsvDescr)) {
            return s;
        }
        *bufferSize = scratch_bytes(spmat(matA));
        return FLAGSPARSE_STATUS_SUCCESS;
    });
}

flagsparseStatus_t flagsparseSpSV_analysis(
    flagsparseHandle_t handle, flagsparseOperation_t opA, const void* alpha,
    flagsparseConstSpMatDescr_t matA, flagsparseConstDnVecDescr_t vecX,
    flagsparseDnVecDescr_t vecY, flagsparseDataType_t computeType,
    flagsparseSpSVAlg_t alg, flagsparseSpSVDescr_t spsvDescr, void* externalBuffer) {
    (void)alpha;
    return guard(handle, [&]() -> flagsparseStatus_t {
        if (flagsparseStatus_t s = validate(handle, opA, matA, vecX, vecY, computeType,
                                            alg, spsvDescr)) {
            return s;
        }
        auto* A = const_cast<SpMatDescr*>(spmat(matA));
        if (A->rows > 0 && externalBuffer == nullptr) return FLAGSPARSE_STATUS_INVALID_VALUE;
        auto* d = spsv(spsvDescr);
        d->analysed = false;
        d->level_offsets.clear();

        // Sliced-ELL carries its own structure: slice offsets plus padding, and
        // the format already requires exactly one diagonal per row with padding
        // trailing. There is no CSR view to build and no column order to check.
        if (A->format == FLAGSPARSE_FORMAT_SLICED_ELL) {
            d->buffer = externalBuffer;
            d->analysed_matrix = static_cast<const void*>(A);
            d->analysed_op = opA;
            d->analysed_alg = alg;
            d->analysed = true;
            return FLAGSPARSE_STATUS_SUCCESS;
        }

        // A COO matrix gets its row-offsets array built here, into the second
        // half of the scratch; that is also where an unsorted COO is rejected.
        SpMatDescr checked = *A;
        if (A->format == FLAGSPARSE_FORMAT_COO && A->rows > 0) {
            auto* offsets = reinterpret_cast<std::int32_t*>(externalBuffer) + (A->rows + 1);
            if (flagsparseStatus_t s = build_coo_row_offsets(A, offsets)) return s;
            checked = csr_view_of_coo(A, offsets);
        }
        // The one structural requirement the kernel cannot check for itself: it
        // scans a row up to the diagonal, so an unsorted row stops early.
        flagsparseStatus_t structure;
        if (use_level_schedule(A)) {
            const auto row_map = reinterpret_cast<adaptor::DevicePtr>(externalBuffer) +
                                 chain_scratch_bytes(A);
            structure = build_level_schedule(checked, row_map, d->level_offsets);
            d->level_fill = A->fill_mode;
        } else {
            structure = check_csr_columns_sorted(&checked);
        }
        if (structure != FLAGSPARSE_STATUS_SUCCESS) {
            ctx(handle)->last_error =
                "SpSV needs column indices sorted ascending within each row.";
            return structure;
        }
        d->buffer = externalBuffer;
        d->analysed_matrix = static_cast<const void*>(A);
        d->analysed_op = opA;
        d->analysed_alg = alg;
        d->analysed = true;
        return FLAGSPARSE_STATUS_SUCCESS;
    });
}

flagsparseStatus_t flagsparseSpSV_solve(
    flagsparseHandle_t handle, flagsparseOperation_t opA, const void* alpha,
    flagsparseConstSpMatDescr_t matA, flagsparseConstDnVecDescr_t vecX,
    flagsparseDnVecDescr_t vecY, flagsparseDataType_t computeType,
    flagsparseSpSVAlg_t alg, flagsparseSpSVDescr_t spsvDescr) {
    return guard(handle, [&]() -> flagsparseStatus_t {
        if (flagsparseStatus_t s = validate(handle, opA, matA, vecX, vecY, computeType,
                                            alg, spsvDescr)) {
            return s;
        }
        return solve(handle, alpha, matA, vecX, vecY, computeType, spsv(spsvDescr));
    });
}

}  // extern "C"
