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


// SpMM: C = alpha * op(A) * op(B) + beta * C, with A in CSR or COO.
//
// Shaped like src/ops/spmv.cpp -- validate, route, size the launch, hand raw
// pointers to libtriton_jit. Two things are specific to this operator:
//
//  * Both dense operands are addressed through explicit strides, so
//    FLAGSPARSE_ORDER_ROW and _COL are the same kernel with different strides,
//    and opB = TRANSPOSE is the two B strides swapped. Nothing is materialised.
//  * The kernel's accumulator dtype is a Triton dtype OBJECT, which the
//    raw-args signature parser cannot spell. The call therefore goes through
//    the thin jit wrapper in flagsparse_codegen/spmm_csr.py, which takes a bool
//    and picks the dtype; Triton inlines it away. See that file for the why.

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "adaptor/adaptor.hpp"
#include "core/internal.hpp"
#include "core/jit.hpp"
#include "core/prologue.hpp"
#include "core/sparse_gather.hpp"

using namespace flagsparse;

namespace {

// ------------------------------------------------------------- launch ---

struct LaunchConfig {
    int block_n = 32;
    int block_nnz = 32;
    int num_warps = 4;
    int num_stages = 2;
};

// Resolved once: the backend cannot change under a running process, and this
// sits on the per-call launch path.
bool musa_backend() {
    static const bool is_musa = std::string(adaptor::backend_name()) == "musa";
    return is_musa;
}

// AlphaSparse's csrspmm_rb_sr warp/factor choice, as the Python package uses it
// for row-major dense operands (_select_alpha_spmm_alg1_warp_and_factor).
// BLOCK_N = warp_size * factor and BLOCK_NNZ = warp_size, so both stay powers
// of two, which tl.arange requires.
void select_warp_and_factor(int64_t n_dense_cols, int* warp_size, int* factor) {
    if (n_dense_cols > 64)      { *warp_size = 32; *factor = 4; }
    else if (n_dense_cols > 32) { *warp_size = 32; *factor = 2; }
    else if (n_dense_cols > 16) { *warp_size = 32; *factor = 1; }
    else if (n_dense_cols > 8)  { *warp_size = 16; *factor = 1; }
    else if (n_dense_cols > 4)  { *warp_size = 8;  *factor = 1; }
    else                        { *warp_size = 4;  *factor = 1; }
}

// The device caps how many warps a block may have. max_threads_per_block is not
// in the adaptor (it is not needed anywhere else), so the portable 1024 is used
// as the block cap and the real per-multiprocessor figure does the rest -- the
// same two bounds _clip_spmm_base_num_warps applies.
int clip_num_warps(int desired, int device_index) {
    const int warp = std::max(1, adaptor::warp_size(device_index));
    const int by_block = std::max(1, 1024 / warp);
    const int by_mp = std::max(1, adaptor::max_threads_per_multiprocessor(device_index) / warp);
    const int cap = std::min({16, by_block, by_mp});
    int chosen = 1;
    for (const int candidate : {1, 2, 4, 8, 16}) {
        if (candidate <= cap && candidate <= std::max(1, desired)) chosen = candidate;
    }
    return chosen;
}

// Mirrors _resolve_spmm_base_triton_launch's CUDA branch. Kept here rather than
// read out of the Python package because the C API must not import and run the
// operator library's orchestration -- replacing that orchestration is the whole
// point of this layer.
LaunchConfig resolve_launch(flagsparseDataType_t compute_type, int64_t n_dense_cols,
                            int64_t max_row_nnz, int device_index) {
    int warp_size = 32, factor = 1;
    select_warp_and_factor(n_dense_cols, &warp_size, &factor);

    LaunchConfig cfg;
    cfg.block_n = warp_size * factor;
    cfg.block_nnz = warp_size;
    // Tuned on Moore Threads MUSA. Other backends keep the CUDA-mirrored value
    // above, which is what the comment on this function describes.
    if (musa_backend()) {
        if (n_dense_cols == 32) cfg.block_nnz = 16;
        if (n_dense_cols == 8) cfg.block_nnz = 4;
        if (n_dense_cols >= 128 &&
            (compute_type == FLAGSPARSE_R_64F || compute_type == FLAGSPARSE_C_64F)) {
            cfg.block_nnz = 16;
        }
    }


    int desired_warps;
    if (n_dense_cols <= 16)      desired_warps = 1;
    else if (n_dense_cols <= 32) desired_warps = 2;
    else if (n_dense_cols <= 64) desired_warps = 4;
    else                         desired_warps = (max_row_nnz >= 512) ? 8 : 4;
    if (cfg.block_n >= 128) desired_warps = std::max(desired_warps, 4);
    if (max_row_nnz >= 1024 && n_dense_cols > 32) desired_warps = std::max(desired_warps, 8);

    const bool wide = (compute_type == FLAGSPARSE_R_64F || compute_type == FLAGSPARSE_C_64F);
    desired_warps = std::min(desired_warps, wide ? 8 : 16);
    cfg.num_warps = clip_num_warps(desired_warps, device_index);

    if (n_dense_cols > 64 || cfg.block_n >= 128)        cfg.num_stages = 1;
    else if (wide && max_row_nnz >= 512)                cfg.num_stages = 1;
    else                                                cfg.num_stages = 2;
    return cfg;
}

// COO's rowrun route is tuned differently, and one constant matters more than
// the rest: BLOCK_NNZ. The kernel unrolls `tl.static_range(0, BLOCK_NNZ)`, so the
// body is emitted BLOCK_NNZ times regardless of how long the row actually is. The
// operator package's 30-matrix sweep landed on a flat 4; its old default of 256
// ran ~253 dead loads per useful one on a short-rowed matrix and cost roughly 7x.
// num_warps comes from the device's own warp size because the kernel vectorises
// over BLOCK_N dense columns and nothing else -- leaving Triton's default of 4
// warps idles three quarters of the threads on a 32-wide warp.
LaunchConfig resolve_coo_launch(int64_t n_dense_cols, int device_index) {
    int warp_size = 32, factor = 1;
    select_warp_and_factor(n_dense_cols, &warp_size, &factor);

    LaunchConfig cfg;
    cfg.block_n = warp_size * factor;
    cfg.block_nnz = 4;
    if (musa_backend()) {
        // MUSA needs two 32-thread warps to hide the row-run load latency.
        // Keep this profile local to the C API's MUSA backend: the other
        // backends retain the dense-column heuristic above.
        cfg.block_n = 64;
    }
    const int device_warp = std::max(1, adaptor::warp_size(device_index));
    cfg.num_warps = std::max(1, cfg.block_n / device_warp);
    // The Python path passes no num_stages, so Triton's own default applies;
    // spelling it out keeps the two front ends compiling the same kernel.
    cfg.num_stages = 3;
    return cfg;
}

// ------------------------------------------------------------ operands ---

// Row/column strides of a dense matrix, in elements of its value type.
struct DenseStrides { int64_t row = 0; int64_t col = 0; };

DenseStrides strides_of(const DnMatDescr* M) {
    return (M->order == FLAGSPARSE_ORDER_ROW) ? DenseStrides{M->ld, 1}
                                              : DenseStrides{1, M->ld};
}

bool transposes(flagsparseOperation_t op) {
    return op != FLAGSPARSE_OPERATION_NON_TRANSPOSE;
}

// alpha/beta arrive as void* under the handle's pointer mode. DEVICE mode would
// need a copy back or a kernel argument fetch; it is refused rather than
// silently dereferencing a device address on the host. Complex scalars are read
// as an interleaved pair, the way cuComplex is laid out.
flagsparseStatus_t read_scalar(flagsparseHandle_t handle, const void* p,
                               flagsparseDataType_t ctype, double* re, double* im) {
    if (p == nullptr) return FLAGSPARSE_STATUS_INVALID_VALUE;
    if (ctx(handle)->pointer_mode != FLAGSPARSE_POINTER_MODE_HOST) {
        return FLAGSPARSE_STATUS_NOT_SUPPORTED;
    }
    *im = 0.0;
    switch (ctype) {
        case FLAGSPARSE_R_16F: *re = fp16_to_double(static_cast<const uint16_t*>(p)[0]); return FLAGSPARSE_STATUS_SUCCESS;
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

// One route per format, and an algorithm id is a performance hint over the same
// result, so every id belonging to the matrix's own format is accepted. An id
// naming a DIFFERENT format is refused rather than quietly ignored -- that is a
// caller mistake worth surfacing. Both routes are deterministic, which is never
// less than what a caller asking for a non-deterministic variant expects.
bool alg_supported(flagsparseFormat_t format, flagsparseSpMMAlg_t alg) {
    if (alg == FLAGSPARSE_SPMM_ALG_DEFAULT) return true;
    if (format == FLAGSPARSE_FORMAT_CSR) {
        return alg == FLAGSPARSE_SPMM_CSR_ALG1 || alg == FLAGSPARSE_SPMM_CSR_ALG2 ||
               alg == FLAGSPARSE_SPMM_CSR_ALG3;
    }
    if (format == FLAGSPARSE_FORMAT_COO) {
        return alg == FLAGSPARSE_SPMM_COO_ALG1 || alg == FLAGSPARSE_SPMM_COO_ALG2;
    }
    if (format == FLAGSPARSE_FORMAT_CSC) return alg == FLAGSPARSE_SPMM_ALG_DEFAULT;
    return false;
}

// Which op(A) != A requests have a route (see run()):
//  * CSR float32 A^T -- atomic scatter, or the transposed-topology gather on CUDA;
//  * CSR complex64 A^T / A^H -- the CSR of A^T, its structure built in preprocess
//    and its values permuted (and conjugated) per call;
//  * CSC A^T -- a CSC matrix IS the CSR of A^T, so the plain CSR kernels run;
//  * COO float32 A^T -- the row offsets preprocess builds make it a CSR matrix,
//    which takes the CSR atomic scatter.
// A real matrix's A^H is its A^T.
bool transpose_route_exists(const SpMatDescr* A, flagsparseOperation_t opA,
                            flagsparseDataType_t computeType) {
    const bool conj = opA == FLAGSPARSE_OPERATION_CONJUGATE_TRANSPOSE;
    const bool complex = is_complex(computeType);
    switch (A->format) {
        case FLAGSPARSE_FORMAT_CSR:
            return (opA == FLAGSPARSE_OPERATION_TRANSPOSE && computeType == FLAGSPARSE_R_32F) ||
                   computeType == FLAGSPARSE_C_32F;
        case FLAGSPARSE_FORMAT_CSC: return !(conj && complex);
        case FLAGSPARSE_FORMAT_COO:
            return computeType == FLAGSPARSE_R_32F ||
                   (conj && computeType == FLAGSPARSE_C_32F);
        default: return false;
    }
}

bool csr_complex_transpose(const SpMatDescr* A, flagsparseOperation_t opA) {
    return A->format == FLAGSPARSE_FORMAT_CSR && transposes(opA) &&
           A->value_type == FLAGSPARSE_C_32F;
}

flagsparseStatus_t validate(flagsparseHandle_t handle, flagsparseOperation_t opA,
                            flagsparseOperation_t opB,
                            flagsparseConstSpMatDescr_t matA,
                            flagsparseConstDnMatDescr_t matB,
                            flagsparseConstDnMatDescr_t matC,
                            flagsparseDataType_t computeType,
                            flagsparseSpMMAlg_t alg) {
    if (handle == nullptr) return FLAGSPARSE_STATUS_NOT_INITIALIZED;
    if (matA == nullptr || matB == nullptr || matC == nullptr) {
        return FLAGSPARSE_STATUS_INVALID_VALUE;
    }
    const SpMatDescr* A = spmat(matA);
    const DnMatDescr* B = dnmat(matB);
    const DnMatDescr* C = dnmat(matC);

    if (A->value_type != computeType || B->value_type != computeType ||
        C->value_type != computeType) {
        // Mixed precision is a cuSPARSE feature this build does not have;
        // report it rather than computing in the wrong type.
        return FLAGSPARSE_STATUS_NOT_SUPPORTED;
    }
    if (A->format != FLAGSPARSE_FORMAT_CSR && A->format != FLAGSPARSE_FORMAT_COO &&
        A->format != FLAGSPARSE_FORMAT_CSC) {
        return FLAGSPARSE_STATUS_NOT_SUPPORTED;
    }
    if (A->idx_base != FLAGSPARSE_INDEX_BASE_ZERO) return FLAGSPARSE_STATUS_NOT_SUPPORTED;
    if (!alg_supported(A->format, alg)) return FLAGSPARSE_STATUS_NOT_SUPPORTED;
    // COO segment bounds and the value index are int32 inside the kernel.
    if (A->format == FLAGSPARSE_FORMAT_COO && A->nnz > static_cast<int64_t>(INT32_MAX)) {
        return FLAGSPARSE_STATUS_NOT_SUPPORTED;
    }

    if (transposes(opA) && !transpose_route_exists(A, opA, computeType)) {
        return FLAGSPARSE_STATUS_NOT_SUPPORTED;
    }
    // op(B) = B^T is free (strides swap), but conj(B) would have to negate the
    // imaginary part inside the kernel.
    if (opB == FLAGSPARSE_OPERATION_CONJUGATE_TRANSPOSE) {
        return FLAGSPARSE_STATUS_NOT_SUPPORTED;
    }
    if (opB != FLAGSPARSE_OPERATION_NON_TRANSPOSE &&
        opB != FLAGSPARSE_OPERATION_TRANSPOSE) {
        return FLAGSPARSE_STATUS_INVALID_VALUE;
    }

    const flagsparseDataType_t component = component_dtype(computeType);
    if (triton_dtype(component)[0] == '\0') return FLAGSPARSE_STATUS_NOT_SUPPORTED;
    // fp16/bf16 would need a compute-precision copy of both dense operands, the
    // way the Python path casts to fp32 first. Not wired up.
    if (component != FLAGSPARSE_R_32F && component != FLAGSPARSE_R_64F &&
        component != FLAGSPARSE_R_16F) {
        return FLAGSPARSE_STATUS_NOT_SUPPORTED;
    }
    if (triton_index_dtype(A->indices_type)[0] == '\0' ||
        triton_index_dtype(A->offsets_type)[0] == '\0') {
        return FLAGSPARSE_STATUS_NOT_SUPPORTED;
    }

    const int64_t m = transposes(opA) ? A->cols : A->rows;
    const int64_t k = transposes(opA) ? A->rows : A->cols;
    const int64_t n = C->cols;
    const int64_t b_rows = transposes(opB) ? B->cols : B->rows;
    const int64_t b_cols = transposes(opB) ? B->rows : B->cols;
    if (C->rows != m || b_rows != k || b_cols != n) return FLAGSPARSE_STATUS_INVALID_VALUE;
    return FLAGSPARSE_STATUS_SUCCESS;
}

// ------------------------------------------------------- mixed precision ---

// The mixed kernels take narrow A/B buffers and write a widened C buffer. They
// intentionally have no alpha/beta parameters, matching mixed_spmx.py's public
// functions, so this path only accepts the identity scaling combination.
bool mixed_narrow_wide_pair(flagsparseDataType_t input_type,
                            flagsparseDataType_t output_type, bool* acc_is_i32) {
    if (input_type == FLAGSPARSE_R_8I) {
        if (output_type == FLAGSPARSE_R_32I) { *acc_is_i32 = true; return true; }
        if (output_type == FLAGSPARSE_R_32F) { *acc_is_i32 = false; return true; }
        return false;
    }
    if (input_type == FLAGSPARSE_R_16F || input_type == FLAGSPARSE_R_16BF) {
        *acc_is_i32 = false;
        return output_type == FLAGSPARSE_R_32F;
    }
    return false;
}

bool is_mixed_request(flagsparseOperation_t opA, flagsparseConstSpMatDescr_t matA,
                      flagsparseConstDnMatDescr_t matB, flagsparseConstDnMatDescr_t matC,
                      bool* acc_is_i32) {
    if (matA == nullptr || matB == nullptr || matC == nullptr) return false;
    const SpMatDescr* A = spmat(matA);
    if ((A->format != FLAGSPARSE_FORMAT_CSR && A->format != FLAGSPARSE_FORMAT_COO) ||
        transposes(opA)) {
        return false;
    }
    const DnMatDescr* B = dnmat(matB);
    const DnMatDescr* C = dnmat(matC);
    if (B->value_type != A->value_type) return false;
    return mixed_narrow_wide_pair(A->value_type, C->value_type, acc_is_i32);
}

flagsparseStatus_t validate_mixed(flagsparseHandle_t handle, flagsparseOperation_t opA,
                                  flagsparseOperation_t opB,
                                  flagsparseConstSpMatDescr_t matA,
                                  flagsparseConstDnMatDescr_t matB,
                                  flagsparseConstDnMatDescr_t matC,
                                  flagsparseDataType_t computeType,
                                  flagsparseSpMMAlg_t alg) {
    if (handle == nullptr) return FLAGSPARSE_STATUS_NOT_INITIALIZED;
    if (matA == nullptr || matB == nullptr || matC == nullptr) {
        return FLAGSPARSE_STATUS_INVALID_VALUE;
    }
    const SpMatDescr* A = spmat(matA);
    const DnMatDescr* B = dnmat(matB);
    const DnMatDescr* C = dnmat(matC);
    bool unused = false;
    if (!mixed_narrow_wide_pair(A->value_type, C->value_type, &unused) ||
        B->value_type != A->value_type || computeType != C->value_type) {
        return FLAGSPARSE_STATUS_NOT_SUPPORTED;
    }
    if ((A->format != FLAGSPARSE_FORMAT_CSR && A->format != FLAGSPARSE_FORMAT_COO) ||
        transposes(opA) || A->idx_base != FLAGSPARSE_INDEX_BASE_ZERO ||
        !alg_supported(A->format, alg)) {
        return FLAGSPARSE_STATUS_NOT_SUPPORTED;
    }
    if (opB == FLAGSPARSE_OPERATION_CONJUGATE_TRANSPOSE) {
        return FLAGSPARSE_STATUS_NOT_SUPPORTED;
    }
    if (opB != FLAGSPARSE_OPERATION_NON_TRANSPOSE &&
        opB != FLAGSPARSE_OPERATION_TRANSPOSE) {
        return FLAGSPARSE_STATUS_INVALID_VALUE;
    }
    if (triton_index_dtype(A->indices_type)[0] == '\0' ||
        (A->format == FLAGSPARSE_FORMAT_CSR &&
         triton_index_dtype(A->offsets_type)[0] == '\0')) {
        return FLAGSPARSE_STATUS_NOT_SUPPORTED;
    }
    if (A->nnz > static_cast<int64_t>(INT32_MAX)) {
        return FLAGSPARSE_STATUS_NOT_SUPPORTED;
    }

    const int64_t b_rows = transposes(opB) ? B->cols : B->rows;
    const int64_t b_cols = transposes(opB) ? B->rows : B->cols;
    if (C->rows != A->rows || b_rows != A->cols || b_cols != C->cols) {
        return FLAGSPARSE_STATUS_INVALID_VALUE;
    }
    return FLAGSPARSE_STATUS_SUCCESS;
}

bool is_identity_alpha_beta(flagsparseHandle_t handle, flagsparseDataType_t computeType,
                            const void* alpha, const void* beta) {
    if (alpha == nullptr || beta == nullptr ||
        ctx(handle)->pointer_mode != FLAGSPARSE_POINTER_MODE_HOST) {
        return false;
    }
    if (computeType == FLAGSPARSE_R_32I) {
        const std::int32_t one = 1, zero = 0;
        return std::memcmp(alpha, &one, sizeof(one)) == 0 &&
               std::memcmp(beta, &zero, sizeof(zero)) == 0;
    }
    if (computeType == FLAGSPARSE_R_32F) {
        const float one = 1.0f, zero = 0.0f;
        return std::memcmp(alpha, &one, sizeof(one)) == 0 &&
               std::memcmp(beta, &zero, sizeof(zero)) == 0;
    }
    if (computeType == FLAGSPARSE_R_16F) {
        const std::uint16_t one = double_to_fp16(1.0), zero = double_to_fp16(0.0);
        return std::memcmp(alpha, &one, sizeof(one)) == 0 &&
               std::memcmp(beta, &zero, sizeof(zero)) == 0;
    }
    if (computeType == FLAGSPARSE_C_32F) {
        const float one[2] = {1.0f, 0.0f}, zero[2] = {0.0f, 0.0f};
        return std::memcmp(alpha, one, sizeof(one)) == 0 &&
               std::memcmp(beta, zero, sizeof(zero)) == 0;
    }
    return false;
}

int mixed_block_n(int64_t n) {
    int block = 16;
    while (block < n && block < 128) block *= 2;
    return block;
}

DenseStrides mixed_strides_of(const DnMatDescr* M) {
    return (M->order == FLAGSPARSE_ORDER_ROW) ? DenseStrides{M->ld, 1}
                                              : DenseStrides{1, M->ld};
}

flagsparseStatus_t run_csr_mixed(flagsparseHandle_t handle, const SpMatDescr* A,
                                 flagsparseOperation_t opB, const DnMatDescr* B,
                                 DnMatDescr* C, bool acc_is_i32) {
    if (A->rows == 0 || C->cols == 0) return FLAGSPARSE_STATUS_SUCCESS;
    const char* it = triton_index_dtype(A->indices_type);
    const char* ot = triton_index_dtype(A->offsets_type);
    const char* xt = triton_dtype(A->value_type);
    const char* yt = triton_dtype(C->value_type);
    const DenseStrides bs = mixed_strides_of(B);
    const DenseStrides cs = mixed_strides_of(C);
    const int64_t stride_bk = transposes(opB) ? bs.col : bs.row;
    const int64_t stride_bn = transposes(opB) ? bs.row : bs.col;
    const int block_n = mixed_block_n(C->cols);

    std::string sig;
    sig.reserve(160);
    sig += "*"; sig += yt; sig += ":16,";  // C
    sig += "*"; sig += xt; sig += ":16,";  // data
    sig += "*"; sig += it; sig += ":16,";  // cols
    sig += "*"; sig += ot; sig += ":16,";  // indptr
    sig += "*"; sig += xt; sig += ":16,";  // B
    sig += "i32,i64,i64,i64,i64,";
    sig += std::to_string(block_n);

    std::vector<jit::Arg> args;
    args.reserve(10);
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(C->values)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(A->values)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(A->indices)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(A->offsets)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(B->values)));
    args.push_back(jit::Arg::i(static_cast<std::int32_t>(C->cols)));
    args.push_back(jit::Arg::i64v(stride_bk));
    args.push_back(jit::Arg::i64v(stride_bn));
    args.push_back(jit::Arg::i64v(cs.row));
    args.push_back(jit::Arg::i64v(cs.col));

    std::string err;
    const flagsparseStatus_t st = jit::launch(
        jit::codegen_module("mixed_spmx.py"),
        acc_is_i32 ? "csr_spmm_mixed_i32acc" : "csr_spmm_mixed_f32acc", sig,
        ctx(handle)->stream, A->rows, (C->cols + block_n - 1) / block_n, 1,
        /*num_warps=*/2, /*num_stages=*/3, args, &err);
    if (st != FLAGSPARSE_STATUS_SUCCESS) ctx(handle)->last_error = err;
    return st;
}

// ------------------------------------------- mixed precision, scattered ---
//
// The narrow-input products a row-owned kernel cannot write: CSR with op(A) =
// A^T, and CSC with op(A) = A (the CSR of A^T, transposed). Both scatter
// C[col, :] += v * B[row, :] through mixed_spmx.py's _csr_spmm_trans_atomic_kernel
// into a zeroed float32 C. alpha = 1, beta = 0 only, like the other mixed routes.

bool is_mixed_scatter_request(flagsparseOperation_t opA, flagsparseConstSpMatDescr_t matA,
                              flagsparseConstDnMatDescr_t matB,
                              flagsparseConstDnMatDescr_t matC) {
    if (matA == nullptr || matB == nullptr || matC == nullptr) return false;
    const SpMatDescr* A = spmat(matA);
    const DnMatDescr* B = dnmat(matB);
    const DnMatDescr* C = dnmat(matC);
    const bool narrow = A->value_type == FLAGSPARSE_R_16F || A->value_type == FLAGSPARSE_R_16BF ||
                        A->value_type == FLAGSPARSE_R_8I;
    if (!narrow || B->value_type != A->value_type || C->value_type != FLAGSPARSE_R_32F) {
        return false;
    }
    return (A->format == FLAGSPARSE_FORMAT_CSR && transposes(opA)) ||
           (A->format == FLAGSPARSE_FORMAT_CSC && !transposes(opA));
}

flagsparseStatus_t validate_mixed_scatter(flagsparseHandle_t handle,
                                          flagsparseOperation_t opA, flagsparseOperation_t opB,
                                          flagsparseConstSpMatDescr_t matA,
                                          flagsparseConstDnMatDescr_t matB,
                                          flagsparseConstDnMatDescr_t matC,
                                          flagsparseDataType_t computeType,
                                          flagsparseSpMMAlg_t alg) {
    if (handle == nullptr) return FLAGSPARSE_STATUS_NOT_INITIALIZED;
    const SpMatDescr* A = spmat(matA);
    const DnMatDescr* B = dnmat(matB);
    const DnMatDescr* C = dnmat(matC);
    if (computeType != C->value_type || A->idx_base != FLAGSPARSE_INDEX_BASE_ZERO ||
        !alg_supported(A->format, alg) || A->nnz > static_cast<int64_t>(INT32_MAX) ||
        triton_index_dtype(A->indices_type)[0] == '\0' ||
        triton_index_dtype(A->offsets_type)[0] == '\0') {
        return FLAGSPARSE_STATUS_NOT_SUPPORTED;
    }
    if (opB != FLAGSPARSE_OPERATION_NON_TRANSPOSE && opB != FLAGSPARSE_OPERATION_TRANSPOSE) {
        return FLAGSPARSE_STATUS_NOT_SUPPORTED;
    }
    const int64_t m = transposes(opA) ? A->cols : A->rows;
    const int64_t k = transposes(opA) ? A->rows : A->cols;
    const int64_t b_rows = transposes(opB) ? B->cols : B->rows;
    const int64_t b_cols = transposes(opB) ? B->rows : B->cols;
    if (C->rows != m || b_rows != k || b_cols != C->cols) return FLAGSPARSE_STATUS_INVALID_VALUE;
    return FLAGSPARSE_STATUS_SUCCESS;
}

flagsparseStatus_t run_mixed_scatter(flagsparseHandle_t handle, const SpMatDescr* A,
                                     flagsparseOperation_t opB, const DnMatDescr* B,
                                     DnMatDescr* C) {
    const std::size_t storage = static_cast<std::size_t>(
        C->order == FLAGSPARSE_ORDER_ROW ? C->rows * C->ld : C->cols * C->ld);
    if (adaptor::memset_device(reinterpret_cast<adaptor::DevicePtr>(C->values), 0,
                               storage * dtype_size(C->value_type)) != FLAGSPARSE_STATUS_SUCCESS) {
        return FLAGSPARSE_STATUS_EXECUTION_FAILED;
    }
    if (A->nnz == 0 || C->cols == 0) return FLAGSPARSE_STATUS_SUCCESS;
    // The pointer array walks CSR rows, or CSC columns -- the rows of A^T.
    const int64_t n_major = A->format == FLAGSPARSE_FORMAT_CSC ? A->cols : A->rows;
    const char* it = triton_index_dtype(A->indices_type);
    const char* ot = triton_index_dtype(A->offsets_type);
    const char* xt = triton_dtype(A->value_type);
    const DenseStrides bs = mixed_strides_of(B);
    const DenseStrides cs = mixed_strides_of(C);
    const int block_n = mixed_block_n(C->cols);
    const int rows_per = std::max(1, 128 / block_n);

    std::string sig = std::string("*fp32:16,*") + xt + ":16,*" + it + ":16,*" + ot + ":16,*" +
                      xt + ":16,i32,i32,i64,i64,i64,i64," + std::to_string(rows_per) + "," +
                      std::to_string(block_n);
    std::vector<jit::Arg> args;
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(C->values)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(A->values)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(A->indices)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(A->offsets)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(B->values)));
    args.push_back(jit::Arg::i(static_cast<std::int32_t>(n_major)));
    args.push_back(jit::Arg::i(static_cast<std::int32_t>(C->cols)));
    args.push_back(jit::Arg::i64v(transposes(opB) ? bs.col : bs.row));
    args.push_back(jit::Arg::i64v(transposes(opB) ? bs.row : bs.col));
    args.push_back(jit::Arg::i64v(cs.row));
    args.push_back(jit::Arg::i64v(cs.col));
    std::string err;
    const flagsparseStatus_t st = jit::launch(
        jit::codegen_module("mixed_spmx.py"), "csr_spmm_trans_f32acc", sig, ctx(handle)->stream,
        (n_major + rows_per - 1) / rows_per, (C->cols + block_n - 1) / block_n, 1,
        /*num_warps=*/4, /*num_stages=*/2, args, &err);
    if (st != FLAGSPARSE_STATUS_SUCCESS) ctx(handle)->last_error = err;
    return st;
}

flagsparseStatus_t run_coo_mixed(flagsparseHandle_t handle, const SpMatDescr* A,
                                 flagsparseOperation_t opB, const DnMatDescr* B,
                                 DnMatDescr* C, bool acc_is_i32) {
    const std::size_t storage_elems = static_cast<std::size_t>(
        C->order == FLAGSPARSE_ORDER_ROW ? C->rows * C->ld : C->cols * C->ld);
    if (adaptor::memset_device(reinterpret_cast<adaptor::DevicePtr>(C->values), 0,
                               storage_elems * dtype_size(C->value_type)) !=
        FLAGSPARSE_STATUS_SUCCESS) {
        return FLAGSPARSE_STATUS_EXECUTION_FAILED;
    }
    if (A->nnz == 0 || C->cols == 0) return FLAGSPARSE_STATUS_SUCCESS;

    const char* it = triton_index_dtype(A->indices_type);
    const char* xt = triton_dtype(A->value_type);
    const char* yt = triton_dtype(C->value_type);
    const DenseStrides bs = mixed_strides_of(B);
    const DenseStrides cs = mixed_strides_of(C);
    const int64_t stride_bk = transposes(opB) ? bs.col : bs.row;
    const int64_t stride_bn = transposes(opB) ? bs.row : bs.col;
    // Batch the INT8 COO entries for the narrow MUSA output. This keeps the
    // scatter path usable with unsorted rows and requires no preprocessing.
    const bool batched = musa_backend() && A->value_type == FLAGSPARSE_R_8I &&
        !acc_is_i32 && C->cols == 8;
    const int block_n = batched ? 8 : mixed_block_n(C->cols);
    const int block_nnz = batched ? 32 : 1;

    std::string sig;
    sig.reserve(176);
    sig += "*"; sig += yt; sig += ":16,";  // C accumulator
    sig += "*"; sig += xt; sig += ":16,";  // data
    sig += "*"; sig += it; sig += ":16,";  // rows
    sig += "*"; sig += it; sig += ":16,";  // cols
    sig += "*"; sig += xt; sig += ":16,";  // B
    sig += "i32,i32,i64,i64,i64,i64,";
    sig += std::to_string(block_n);
    if (batched) sig += "," + std::to_string(block_nnz);

    std::vector<jit::Arg> args;
    args.reserve(11);
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(C->values)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(A->values)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(A->row_ind)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(A->indices)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(B->values)));
    args.push_back(jit::Arg::i(static_cast<std::int32_t>(A->nnz)));
    args.push_back(jit::Arg::i(static_cast<std::int32_t>(C->cols)));
    args.push_back(jit::Arg::i64v(stride_bk));
    args.push_back(jit::Arg::i64v(stride_bn));
    args.push_back(jit::Arg::i64v(cs.row));
    args.push_back(jit::Arg::i64v(cs.col));

    std::string err;
    const flagsparseStatus_t st = jit::launch(
        jit::codegen_module("mixed_spmx.py"),
        batched ? "_coo_spmm_mixed_batched_f32"
                : (acc_is_i32 ? "coo_spmm_mixed_i32acc" : "coo_spmm_mixed_f32acc"), sig,
        ctx(handle)->stream, (A->nnz + block_nnz - 1) / block_nnz,
        (C->cols + block_n - 1) / block_n, 1,
        /*num_warps=*/batched ? 4 : 2, /*num_stages=*/batched ? 1 : 3, args, &err);
    if (st != FLAGSPARSE_STATUS_SUCCESS) ctx(handle)->last_error = err;
    return st;
}

// --------------------------------------------------------------- launch ---

// Everything the two formats agree on, resolved once.
struct Operands {
    bool complex_op = false;
    bool acc_is_fp64 = false;
    bool acc_is_fp16 = false;
    bool has_beta = false;
    double alpha_re = 1.0, alpha_im = 0.0, beta_re = 0.0, beta_im = 0.0;
    int64_t m = 0, n = 0;
    int64_t stride_bk = 0, stride_bn = 0, stride_cm = 0, stride_cn = 0;
    const char* vt = "";
};

flagsparseStatus_t resolve_operands(flagsparseHandle_t handle, flagsparseOperation_t opB,
                                    const void* alpha, const SpMatDescr* A,
                                    const DnMatDescr* B, const void* beta,
                                    const DnMatDescr* C,
                                    flagsparseDataType_t computeType, Operands* out) {
    if (flagsparseStatus_t s =
            read_scalar(handle, alpha, computeType, &out->alpha_re, &out->alpha_im)) {
        return s;
    }
    if (flagsparseStatus_t s =
            read_scalar(handle, beta, computeType, &out->beta_re, &out->beta_im)) {
        return s;
    }
    out->m = A->rows;
    out->n = C->cols;
    out->complex_op = is_complex(computeType);
    const flagsparseDataType_t component = component_dtype(computeType);
    out->acc_is_fp64 = (component == FLAGSPARSE_R_64F);
    out->acc_is_fp16 = (component == FLAGSPARSE_R_16F);
    out->has_beta = (out->beta_re != 0.0 || out->beta_im != 0.0);
    out->vt = triton_dtype(component);

    // Complex buffers are interleaved real/imag pairs of the component dtype, so
    // every stride doubles when counted in components and the step from a real
    // part to its imaginary part is 1.
    const int64_t unit = out->complex_op ? 2 : 1;
    const DenseStrides bs = strides_of(B);
    const DenseStrides cs = strides_of(C);
    out->stride_bk = (transposes(opB) ? bs.col : bs.row) * unit;
    out->stride_bn = (transposes(opB) ? bs.row : bs.col) * unit;
    out->stride_cm = cs.row * unit;
    out->stride_cn = cs.col * unit;
    return FLAGSPARSE_STATUS_SUCCESS;
}

// Pointer alignment ":16" is Triton's promise that the buffer is 16-byte aligned;
// every allocation we accept comes from a device allocator that guarantees at
// least that. Strides are i64 so a large leading dimension cannot overflow the
// index arithmetic inside the kernel.
void append_dense_signature(const Operands& ops, std::string* sig) {
    *sig += ops.vt; *sig += ",";                          // alpha (re)
    if (ops.complex_op) { *sig += ops.vt; *sig += ","; }  // alpha_im
    *sig += ops.vt; *sig += ",";                          // beta (re)
    if (ops.complex_op) { *sig += ops.vt; *sig += ","; }  // beta_im
    *sig += "i32,";                                       // n_rows / n_segs
    *sig += "i32,";                                       // n_dense_cols
    *sig += "i64,i64,";                                   // stride_bk, stride_bn
    if (ops.complex_op) *sig += "i64,";                    // stride_br
    *sig += "i64,i64,";                                   // stride_cm, stride_cn
    if (ops.complex_op) *sig += "i64,";                    // stride_cr
}

void append_dense_args(const Operands& ops, int64_t leading_extent,
                       std::vector<jit::Arg>* args) {
    const auto push_scalar = [&](double v) {
        if (ops.acc_is_fp64) args->push_back(jit::Arg::d(v));
        else if (ops.acc_is_fp16) args->push_back(jit::Arg::h(double_to_fp16(v)));
        else                 args->push_back(jit::Arg::f(static_cast<float>(v)));
    };
    push_scalar(ops.alpha_re);
    if (ops.complex_op) push_scalar(ops.alpha_im);
    push_scalar(ops.beta_re);
    if (ops.complex_op) push_scalar(ops.beta_im);

    args->push_back(jit::Arg::i(static_cast<std::int32_t>(leading_extent)));
    args->push_back(jit::Arg::i(static_cast<std::int32_t>(ops.n)));
    args->push_back(jit::Arg::i64v(ops.stride_bk));
    args->push_back(jit::Arg::i64v(ops.stride_bn));
    if (ops.complex_op) args->push_back(jit::Arg::i64v(1));   // stride_br
    args->push_back(jit::Arg::i64v(ops.stride_cm));
    args->push_back(jit::Arg::i64v(ops.stride_cn));
    if (ops.complex_op) args->push_back(jit::Arg::i64v(1));   // stride_cr
}

flagsparseStatus_t run_csc_route(flagsparseHandle_t handle, SpMatDescr* A,
                              const DnMatDescr* B, DnMatDescr* C,
                              const Operands& ops) {
    int64_t max_col_nnz = 0;
    if (flagsparseStatus_t s = ensure_max_row_nnz(A, &max_col_nnz)) return s;
    const int block_n = mixed_block_n(C->cols);
    constexpr int block_nnz = 32;
    const int64_t segments = std::max<int64_t>(1, (max_col_nnz + block_nnz - 1) / block_nnz);
    const bool complex = ops.complex_op;
    const std::size_t storage = static_cast<std::size_t>(
        C->order == FLAGSPARSE_ORDER_ROW ? C->rows * C->ld : C->cols * C->ld);
    if (adaptor::memset_device(reinterpret_cast<adaptor::DevicePtr>(C->values), 0,
                               storage * dtype_size(C->value_type)) != FLAGSPARSE_STATUS_SUCCESS) {
        return FLAGSPARSE_STATUS_EXECUTION_FAILED;
    }
    if (A->nnz == 0 || C->cols == 0) return FLAGSPARSE_STATUS_SUCCESS;
    const char* it = triton_index_dtype(A->indices_type);
    const char* ot = triton_index_dtype(A->offsets_type);
    std::string sig;
    sig += "*"; sig += ops.vt; sig += ":16,*"; sig += it; sig += ":16,*";
    sig += ot; sig += ":16,*"; sig += ops.vt; sig += ":16,*"; sig += ops.vt; sig += ":16,";
    sig += "i32,i32,i64,i64,";
    if (complex) sig += "i64,";
    sig += "i64,i64,";
    if (complex) sig += "i64,";
    sig += std::to_string(block_n) + "," + std::to_string(block_nnz) + ",";
    std::vector<jit::Arg> args;
    args.reserve(12);
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(A->values)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(A->indices)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(A->offsets)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(B->values)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(C->values)));
    args.push_back(jit::Arg::i(static_cast<std::int32_t>(A->cols)));
    args.push_back(jit::Arg::i(static_cast<std::int32_t>(C->cols)));
    args.push_back(jit::Arg::i64v(ops.stride_bk)); args.push_back(jit::Arg::i64v(ops.stride_bn));
    if (complex) args.push_back(jit::Arg::i64v(1));
    args.push_back(jit::Arg::i64v(ops.stride_cm)); args.push_back(jit::Arg::i64v(ops.stride_cn));
    if (complex) args.push_back(jit::Arg::i64v(1));
    for (int64_t seg = 0; seg < segments; ++seg) {
        std::string err;
        const flagsparseStatus_t st = jit::launch(
            jit::codegen_module("spmm_csc.py"),
            complex ? "_spmm_csc_non_complex_kernel" : "_spmm_csc_non_real_kernel",
            sig + std::to_string(seg), ctx(handle)->stream, A->cols,
            (C->cols + block_n - 1) / block_n, 1, 4, 2, args, &err);
        if (st != FLAGSPARSE_STATUS_SUCCESS) { ctx(handle)->last_error = err; return st; }
    }
    return FLAGSPARSE_STATUS_SUCCESS;
}

flagsparseStatus_t run_csr(flagsparseHandle_t handle, SpMatDescr* A, const DnMatDescr* B,
                           DnMatDescr* C, flagsparseDataType_t computeType,
                           const Operands& ops) {
    (void)C;
    int64_t max_row_nnz = 0;
    if (flagsparseStatus_t s = ensure_max_row_nnz(A, &max_row_nnz)) return s;
    const LaunchConfig cfg =
        resolve_launch(computeType, ops.n, max_row_nnz, ctx(handle)->device_index);
    // MUSA-only, for the same reason as the launch overrides above: this kernel
    // and its 1-warp launch were measured there and nowhere else.
    const bool batched8 =
        musa_backend() && !ops.complex_op && ops.n == 8 && max_row_nnz <= 256;
    const int batch_rows = ops.acc_is_fp64 ? 16 : 32;

    const char* it = triton_index_dtype(A->indices_type);
    const char* ot = triton_index_dtype(A->offsets_type);

    std::string sig;
    sig.reserve(192);
    sig += "*"; sig += ops.vt; sig += ":16,";   // data
    sig += "*"; sig += it; sig += ":16,";       // indices
    sig += "*"; sig += ot; sig += ":16,";       // indptr
    sig += "*"; sig += ops.vt; sig += ":16,";   // B
    sig += "*"; sig += ops.vt; sig += ":16,";   // C
    append_dense_signature(ops, &sig);
    if (batched8) {
        sig += std::to_string(batch_rows) + ",";
        sig += ops.acc_is_fp64 ? "True," : "False,";
        sig += ops.has_beta ? "True," : "False,";
        // Each operand's row/column contribution is bounded separately, so
        // their sum fits int32 as well. Large strided views keep int64 math.
        const bool narrow = A->nnz <= INT32_MAX - 128 && ops.m <= INT32_MAX - 128 &&
            ops.stride_bk <= INT32_MAX / (2 * std::max<int64_t>(1, A->cols)) &&
            ops.stride_bn <= INT32_MAX / (2 * std::max<int64_t>(1, ops.n)) &&
            ops.stride_cm <= INT32_MAX / (2 * std::max<int64_t>(1, ops.m)) &&
            ops.stride_cn <= INT32_MAX / (2 * std::max<int64_t>(1, ops.n));
        sig += narrow ? "False" : "True";
        sig += ops.acc_is_fp64 ? ",1" : ",4";
    } else {
        sig += std::to_string(cfg.block_n) + ",";
        sig += std::to_string(cfg.block_nnz) + ",";
        sig += ops.acc_is_fp64 ? "True," : "False,";     // ACC_IS_FP64
        // ACCURACY selects the blocked dot-product accumulation. The Python path
        // leaves it off by default and so does this one: turning it on here would
        // make the C API's result differ from the operator library's for the same
        // input, which is a worse surprise than the extra rounding.
        if (!ops.complex_op) sig += "False,";            // ACCURACY
        sig += ops.has_beta ? "True" : "False";          // HAS_BETA
    }

    std::vector<jit::Arg> args;
    args.reserve(18);
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(A->values)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(A->indices)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(A->offsets)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(B->values)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(C->values)));
    append_dense_args(ops, ops.m, &args);

    const int64_t grid_n = (ops.n + cfg.block_n - 1) / cfg.block_n;
    std::string err;
    const flagsparseStatus_t st = jit::launch(
        jit::codegen_module("spmm_csr.py"),
        ops.complex_op ? "spmm_csr_complex"
                       : (batched8 ? "spmm_csr_batched8_real" : "spmm_csr_real"), sig,
        ctx(handle)->stream, batched8 ? (ops.m + batch_rows - 1) / batch_rows : ops.m,
        grid_n, 1, batched8 ? 4 : cfg.num_warps, batched8 ? 1 : cfg.num_stages,
        args, &err);
    if (st != FLAGSPARSE_STATUS_SUCCESS) ctx(handle)->last_error = err;
    return st;
}

size_t transpose_ptr_count(const SpMatDescr* A) {
    return static_cast<size_t>((A->cols + 2) / 2 * 2);
}

size_t transpose_nnz_count(const SpMatDescr* A) {
    return static_cast<size_t>((A->nnz + 1) / 2 * 2);
}

bool transpose_gather_available(const SpMatDescr* A) {
    return A->format == FLAGSPARSE_FORMAT_CSR && A->value_type == FLAGSPARSE_R_32F &&
        std::strcmp(flagsparseGetBackendName(), "cuda") == 0;
}

// The row offsets (16-byte aligned) precede the transposed gather topology.
bool coo_transpose_gather(const SpMatDescr* A, flagsparseOperation_t opA, int64_t n) {
    return A->format == FLAGSPARSE_FORMAT_COO && transposes(opA) &&
        ((A->value_type == FLAGSPARSE_R_32F &&
          (std::strcmp(flagsparseGetBackendName(), "cuda") == 0 || musa_backend())) ||
         (musa_backend() && A->value_type == FLAGSPARSE_C_32F && n == 8 && gather_i32(A)));
}

size_t coo_offsets_bytes(const SpMatDescr* A) {
    return (static_cast<size_t>(A->rows + 1) * sizeof(std::int32_t) + 15) / 16 * 16;
}

SpMatDescr coo_csr_view(const SpMatDescr* A, void* offsets) {
    SpMatDescr T = *A;
    T.format = FLAGSPARSE_FORMAT_CSR;
    T.offsets = offsets;
    T.offsets_type = FLAGSPARSE_INDEX_32I;
    return T;
}

flagsparseStatus_t prepare_transpose_topology(SpMatDescr* A, void* buffer) {
    if (buffer == nullptr) return FLAGSPARSE_STATUS_INVALID_VALUE;
    const size_t os = index_size(A->offsets_type), is = index_size(A->indices_type);
    std::vector<unsigned char> offsets(static_cast<size_t>(A->rows + 1) * os);
    std::vector<unsigned char> indices(static_cast<size_t>(A->nnz) * is);
    if (auto s = adaptor::memcpy_d2h(offsets.data(), reinterpret_cast<adaptor::DevicePtr>(A->offsets), offsets.size())) return s;
    if (!indices.empty()) {
        if (auto s = adaptor::memcpy_d2h(indices.data(), reinterpret_cast<adaptor::DevicePtr>(A->indices), indices.size())) return s;
    }
    auto at = [](const std::vector<unsigned char>& v, size_t size, int64_t pos) -> int64_t {
        return size == 4 ? reinterpret_cast<const int32_t*>(v.data())[pos]
                         : reinterpret_cast<const int64_t*>(v.data())[pos];
    };
    const size_t pc = transpose_ptr_count(A), nc = transpose_nnz_count(A);
    std::vector<int64_t> topology(pc + 2 * nc, 0);
    auto* ptr = topology.data();
    auto* order = ptr + pc;
    auto* rows = order + nc;
    for (int64_t p = 0; p < A->nnz; ++p) {
        const int64_t col = at(indices, is, p);
        if (col < 0 || col >= A->cols) return FLAGSPARSE_STATUS_INVALID_VALUE;
        ++ptr[col + 1];
    }
    int64_t longest = 0;
    for (int64_t c = 0; c < A->cols; ++c) longest = std::max<int64_t>(longest, ptr[c + 1]);
    for (int64_t c = 0; c < A->cols; ++c) ptr[c + 1] += ptr[c];
    std::vector<int64_t> cursor(ptr, ptr + A->cols);
    if (at(offsets, os, 0) != 0 || at(offsets, os, A->rows) != A->nnz) return FLAGSPARSE_STATUS_INVALID_VALUE;
    for (int64_t r = 0; r < A->rows; ++r) {
        const int64_t begin = at(offsets, os, r), end = at(offsets, os, r + 1);
        if (begin < 0 || end < begin || end > A->nnz) return FLAGSPARSE_STATUS_INVALID_VALUE;
        for (int64_t p = begin; p < end; ++p) {
            const int64_t dst = cursor[at(indices, is, p)]++;
            order[dst] = p;
            rows[dst] = r;
        }
    }
    if (auto s = adaptor::memcpy_h2d(reinterpret_cast<adaptor::DevicePtr>(buffer), topology.data(), topology.size() * sizeof(int64_t))) return s;
    A->spmm_transpose_buffer = buffer;
    A->transpose_max_row_nnz = longest;
    return FLAGSPARSE_STATUS_SUCCESS;
}

size_t transpose_topology_bytes(const SpMatDescr* A) {
    return (transpose_ptr_count(A) + 2 * transpose_nnz_count(A)) * sizeof(int64_t);
}

// Builds the COO's row offsets and, on its gather route, the transposed topology
// of that CSR view -- remembered on A, since the view is a temporary.
flagsparseStatus_t prepare_coo_transpose(SpMatDescr* A, flagsparseOperation_t opA,
                                         int64_t n, void* buffer) {
    if (A->coo_offsets_buffer != buffer) {
        if (flagsparseStatus_t s = build_coo_row_offsets(A, buffer)) return s;
    }
    const bool complex = transposes(opA) && A->value_type == FLAGSPARSE_C_32F;
    const bool gather = coo_transpose_gather(A, opA, n);
    if (!complex && !gather) return FLAGSPARSE_STATUS_SUCCESS;
    void* topology = static_cast<unsigned char*>(buffer) + coo_offsets_bytes(A);
    const bool musa_gather = gather && musa_backend();
    void*& prepared = musa_gather ? A->sparse_gather_buffer : A->spmm_transpose_buffer;
    if (prepared == topology) return FLAGSPARSE_STATUS_SUCCESS;
    SpMatDescr T = coo_csr_view(A, buffer);
    if (musa_gather) {
        if (flagsparseStatus_t s = prepare_sparse_gather(&T, topology)) return s;
        A->sparse_gather_buffer = topology;
        A->spmm_transpose_buffer = nullptr;
        A->transpose_max_row_nnz = T.transpose_max_row_nnz;
        return FLAGSPARSE_STATUS_SUCCESS;
    }
    if (flagsparseStatus_t s = prepare_transpose_topology(&T, topology)) return s;
    A->spmm_transpose_buffer = topology;
    A->sparse_gather_buffer = nullptr;
    A->transpose_max_row_nnz = T.transpose_max_row_nnz;
    return FLAGSPARSE_STATUS_SUCCESS;
}

// The CSR descriptor of A^T over a transposed topology in `buffer` and the
// permuted values that follow it (a multiple of 16 bytes in, since both counts
// are rounded up to even). B and C are untouched: only op(A) changes shape.
SpMatDescr transposed_view(const SpMatDescr* A, void* buffer, void* values) {
    SpMatDescr T = *A;
    auto* ptr = static_cast<int64_t*>(buffer);
    T.format = FLAGSPARSE_FORMAT_CSR;
    T.rows = A->cols;
    T.cols = A->rows;
    T.offsets = ptr;
    T.indices = ptr + transpose_ptr_count(A) + transpose_nnz_count(A);
    T.values = values;
    T.offsets_type = T.indices_type = FLAGSPARSE_INDEX_64I;
    T.max_row_nnz = A->transpose_max_row_nnz;
    T.spmm_transpose_buffer = nullptr;
    return T;
}

// op(A) = A^T / A^H for a complex64 CSR A: refresh the permuted (conjugated)
// values, then the plain complex CSR kernel runs on the CSR of A^T -- no atomics,
// which complex values would need two of per product.
flagsparseStatus_t run_csr_transpose_permuted(flagsparseHandle_t handle,
                                              flagsparseOperation_t opA, SpMatDescr* A,
                                              const DnMatDescr* B, DnMatDescr* C,
                                              flagsparseDataType_t computeType,
                                              Operands ops, void* buffer) {
    if (buffer == nullptr) {
        ctx(handle)->last_error =
            "a complex SpMM with op(A) = A^T or A^H needs the externalBuffer reported by "
            "flagsparseSpMM_bufferSize; it holds the transposed structure";
        return FLAGSPARSE_STATUS_INVALID_VALUE;
    }
    if (A->spmm_transpose_buffer != buffer) {
        if (auto s = prepare_transpose_topology(A, buffer)) return s;
    }
    void* values = static_cast<unsigned char*>(buffer) + transpose_topology_bytes(A);
    if (A->nnz > 0) {
        constexpr int kBlock = 1024;
        const auto* order = static_cast<int64_t*>(buffer) + transpose_ptr_count(A);
        std::string sig = "*fp32:16,*i64:16,*fp32:16,i32," + std::to_string(kBlock) + ",True,";
        sig += opA == FLAGSPARSE_OPERATION_CONJUGATE_TRANSPOSE ? "True" : "False";
        std::vector<jit::Arg> args;
        args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(A->values)));
        args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(order)));
        args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(values)));
        args.push_back(jit::Arg::i(static_cast<std::int32_t>(A->nnz)));
        std::string err;
        const auto st = jit::launch(jit::codegen_module("_dense.py"), "_permute_values_kernel",
                                    sig, ctx(handle)->stream, (A->nnz + kBlock - 1) / kBlock, 1, 1,
                                    4, 2, args, &err);
        if (st != FLAGSPARSE_STATUS_SUCCESS) { ctx(handle)->last_error = err; return st; }
    }
    SpMatDescr T = transposed_view(A, buffer, values);
    ops.m = T.rows;
    return run_csr(handle, &T, B, C, computeType, ops);
}

flagsparseStatus_t run_csr_transpose_gather(flagsparseHandle_t handle, SpMatDescr* A,
                                          const DnMatDescr* B, DnMatDescr* C,
                                          const Operands& ops, void* buffer) {
    if (A->spmm_transpose_buffer != buffer) {
        if (auto s = prepare_transpose_topology(A, buffer)) return s;
    }
    const int bn = std::min(64, mixed_block_n(C->cols));
    const int r = A->nnz / std::max<int64_t>(A->cols, 1) <= 4 ? 8 : 4;
    const int k = r == 8 ? 8 : 16;
    auto* ptr = static_cast<int64_t*>(buffer);
    auto* order = ptr + transpose_ptr_count(A);
    auto* rows = order + transpose_nnz_count(A);
    std::string sig = "*fp32:16,*i64:16,*i64:16,*i64:16,*fp32:16,*fp32:16,fp32,fp32,i32,i32,i64,i64,i64,i64,";
    sig += std::to_string(r) + "," + std::to_string(k) + "," + std::to_string(bn);
    std::vector<jit::Arg> args;
    for (void* p : {A->values, static_cast<void*>(ptr), static_cast<void*>(order),
                   static_cast<void*>(rows), B->values, C->values})
        args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(p)));
    args.push_back(jit::Arg::f(static_cast<float>(ops.alpha_re)));
    args.push_back(jit::Arg::f(static_cast<float>(ops.beta_re)));
    args.push_back(jit::Arg::i(static_cast<int32_t>(A->cols)));
    args.push_back(jit::Arg::i(static_cast<int32_t>(C->cols)));
    for (int64_t stride : {ops.stride_bk, ops.stride_bn, ops.stride_cm, ops.stride_cn})
        args.push_back(jit::Arg::i64v(stride));
    std::string err;
    const auto status = jit::launch(jit::codegen_module("spmm_transpose.py"),
        "spmm_csr_transpose_gather_f32", sig, ctx(handle)->stream,
        (A->cols + r - 1) / r, (C->cols + bn - 1) / bn, 1, 4, 2, args, &err);
    if (status != FLAGSPARSE_STATUS_SUCCESS) ctx(handle)->last_error = err;
    return status;
}

// CSR transpose has no output-row owner: every source row can contribute to
// many output rows.  Apply beta in a dense prologue, then scatter each source
// row's nonzeros into C with f32 atomics.
flagsparseStatus_t run_csr_transpose_atomic(flagsparseHandle_t handle,
                                            SpMatDescr* A, const DnMatDescr* B,
                                            DnMatDescr* C, const Operands& ops) {
    int64_t max_row_nnz = 0;
    if (flagsparseStatus_t s = ensure_max_row_nnz(A, &max_row_nnz)) return s;
    if (flagsparseStatus_t s = scale_dense(
            handle, C->values, FLAGSPARSE_R_32F, false, C->rows, C->cols,
            ops.stride_cm, ops.stride_cn, ops.beta_re, 0.0)) {
        return s;
    }
    if (A->nnz == 0 || C->cols == 0) return FLAGSPARSE_STATUS_SUCCESS;

    constexpr int block_nnz = 32;
    const int block_n = std::max(1, std::min(128, mixed_block_n(C->cols)));
    // Search source rows only when a rectangular row/segment grid wastes work.
    const bool balanced = max_row_nnz > 64 &&
        max_row_nnz > 4 * (A->nnz / std::max<int64_t>(A->rows, 1) + 1);
    const int64_t segments = std::max<int64_t>(1, (max_row_nnz + block_nnz - 1) / block_nnz);
    const char* it = triton_index_dtype(A->indices_type);
    const char* ot = triton_index_dtype(A->offsets_type);
    if (it[0] == '\0' || ot[0] == '\0') return FLAGSPARSE_STATUS_NOT_SUPPORTED;

    std::string sig;
    sig.reserve(176);
    sig += "*"; sig += triton_dtype(A->value_type); sig += ":16,"; // values
    sig += "*"; sig += it; sig += ":16,";                         // cols
    sig += "*"; sig += ot; sig += ":16,";                         // indptr
    sig += "*"; sig += triton_dtype(B->value_type); sig += ":16,"; // B
    sig += "*"; sig += triton_dtype(C->value_type); sig += ":16,"; // C
    sig += triton_dtype(C->value_type); sig += ",";                // alpha
    sig += "i32,i64,i32,i64,i64,i64,i64,";
    sig += std::to_string(block_n) + "," + std::to_string(block_nnz);
    sig += balanced ? ",True" : ",False";

    std::vector<jit::Arg> args;
    args.reserve(13);
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(A->values)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(A->indices)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(A->offsets)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(B->values)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(C->values)));
    args.push_back(jit::Arg::f(static_cast<float>(ops.alpha_re)));
    args.push_back(jit::Arg::i(static_cast<std::int32_t>(A->rows)));
    args.push_back(jit::Arg::i64v(A->nnz));
    args.push_back(jit::Arg::i(static_cast<std::int32_t>(C->cols)));
    args.push_back(jit::Arg::i64v(ops.stride_bk));
    args.push_back(jit::Arg::i64v(ops.stride_bn));
    args.push_back(jit::Arg::i64v(ops.stride_cm));
    args.push_back(jit::Arg::i64v(ops.stride_cn));

    std::string err;
    const flagsparseStatus_t st = jit::launch(
        jit::codegen_module("spmm_transpose.py"),
        "spmm_csr_transpose_atomic_f32", sig, ctx(handle)->stream,
        balanced ? (A->nnz + block_nnz - 1) / block_nnz : A->rows,
        (C->cols + block_n - 1) / block_n, balanced ? 1 : segments,
        /*num_warps=*/4, /*num_stages=*/2, args, &err);
    if (st != FLAGSPARSE_STATUS_SUCCESS) ctx(handle)->last_error = err;
    return st;
}

flagsparseStatus_t run_coo(flagsparseHandle_t handle, SpMatDescr* A, const DnMatDescr* B,
                           DnMatDescr* C, const Operands& ops, void* externalBuffer) {
    // The row-offsets array is scratch the CALLER owns, sized by
    // flagsparseSpMM_bufferSize. Allocating it behind the caller's back would be
    // the one place in this library that touches the device allocator, and it
    // would hide a per-matrix cost inside a timed solve.
    if (externalBuffer == nullptr) {
        ctx(handle)->last_error =
            "SpMM on a COO matrix needs the externalBuffer reported by "
            "flagsparseSpMM_bufferSize; it holds the row-offsets array.";
        return FLAGSPARSE_STATUS_INVALID_VALUE;
    }
    if (A->coo_offsets_buffer != externalBuffer) {
        if (flagsparseStatus_t s = build_coo_row_offsets(A, externalBuffer)) return s;
    }

    // Row-sorted COO preprocess already provides a CSR indptr and longest row.
    // Reuse MUSA's batched eight-column kernel without copying values/indices;
    // run_csr keeps its existing long-row fallback and dense stride handling.
    if (musa_backend() && A->value_type == FLAGSPARSE_R_32F && ops.n == 8) {
        SpMatDescr T = coo_csr_view(A, externalBuffer);
        return run_csr(handle, &T, B, C, FLAGSPARSE_R_32F, ops);
    }

    const LaunchConfig cfg = resolve_coo_launch(ops.n, ctx(handle)->device_index);
    const char* it = triton_index_dtype(A->indices_type);

    std::string sig;
    sig.reserve(208);
    sig += "*"; sig += ops.vt; sig += ":16,";   // data
    sig += "*"; sig += it; sig += ":16,";       // row indices
    sig += "*"; sig += it; sig += ":16,";       // col indices
    sig += "*"; sig += ops.vt; sig += ":16,";   // B
    sig += "*"; sig += ops.vt; sig += ":16,";   // C
    sig += "*i32:16,";                          // seg_starts (always i32)
    append_dense_signature(ops, &sig);
    sig += std::to_string(cfg.block_n) + ",";
    sig += std::to_string(cfg.block_nnz) + ",";
    sig += ops.acc_is_fp64 ? "True," : "False,";   // ACC_IS_FP64
    // SEG_IS_ROW: one segment per ROW, not per run of equal row ids. That is what
    // makes an empty row still run and pick up beta * C.
    sig += "True,";                                // SEG_IS_ROW
    sig += ops.has_beta ? "True" : "False";        // HAS_BETA

    std::vector<jit::Arg> args;
    args.reserve(20);
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(A->values)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(A->row_ind)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(A->indices)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(B->values)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(C->values)));
    args.push_back(jit::Arg::ptr(reinterpret_cast<adaptor::DevicePtr>(externalBuffer)));
    // n_segs == n_rows under SEG_IS_ROW.
    append_dense_args(ops, ops.m, &args);

    const int64_t grid_n = (ops.n + cfg.block_n - 1) / cfg.block_n;
    std::string err;
    const flagsparseStatus_t st = jit::launch(
        jit::codegen_module("spmm_coo.py"),
        ops.complex_op ? "spmm_coo_complex" : "spmm_coo_real", sig,
        ctx(handle)->stream, ops.m, grid_n, 1, cfg.num_warps, cfg.num_stages, args, &err);
    if (st != FLAGSPARSE_STATUS_SUCCESS) ctx(handle)->last_error = err;
    return st;
}

flagsparseStatus_t run(flagsparseHandle_t handle, flagsparseOperation_t opA,
                       flagsparseOperation_t opB,
                       const void* alpha, flagsparseConstSpMatDescr_t matA,
                       flagsparseConstDnMatDescr_t matB, const void* beta,
                       flagsparseDnMatDescr_t matC, flagsparseDataType_t computeType,
                       void* externalBuffer) {
    auto* A = const_cast<SpMatDescr*>(spmat(matA));
    const DnMatDescr* B = dnmat(matB);
    DnMatDescr* C = dnmat(matC);

    Operands ops;
    if (flagsparseStatus_t s =
            resolve_operands(handle, opB, alpha, A, B, beta, C, computeType, &ops)) {
        return s;
    }
    if (ops.m == 0 || ops.n == 0) return FLAGSPARSE_STATUS_SUCCESS;
    if (musa_gather_type(A)) {
        // CSC's gather route computes A @ B; its A^T goes through the CSR view below.
        const bool indirect = (A->format == FLAGSPARSE_FORMAT_CSC && !transposes(opA)) ||
            (A->format == FLAGSPARSE_FORMAT_CSR && transposes(opA));
        const bool direct = A->format == FLAGSPARSE_FORMAT_CSR &&
            !transposes(opA) && ops.complex_op && ops.n == 8;
        const bool csc_transpose = A->format == FLAGSPARSE_FORMAT_CSC &&
            transposes(opA) && ops.n == 8 && A->idx_base == FLAGSPARSE_INDEX_BASE_ZERO;
        if ((indirect && externalBuffer) || direct || csc_transpose)
            return launch_sparse_gather(handle, A, B->values, C->values,
                C->rows, ops.n, ops.stride_bk, ops.stride_bn, ops.stride_cm, ops.stride_cn,
                ops.alpha_re, ops.alpha_im, ops.beta_re, ops.beta_im,
                opA == FLAGSPARSE_OPERATION_CONJUGATE_TRANSPOSE, externalBuffer, indirect);
    }

    if (transposes(opA) && A->format == FLAGSPARSE_FORMAT_CSC) {
        // A CSC matrix's arrays are the CSR of A^T, as they stand.
        int64_t longest = 0;
        if (flagsparseStatus_t s = ensure_max_row_nnz(A, &longest)) return s;
        SpMatDescr T = *A;
        T.format = FLAGSPARSE_FORMAT_CSR;
        T.rows = A->cols;
        T.cols = A->rows;
        T.max_row_nnz = longest;
        ops.m = T.rows;
        return run_csr(handle, &T, B, C, computeType, ops);
    }
    if (transposes(opA) && A->format == FLAGSPARSE_FORMAT_COO) {
        // A row-sorted COO plus the offsets preprocess builds is a CSR matrix.
        if (externalBuffer == nullptr) {
            ctx(handle)->last_error =
                "SpMM on a COO matrix needs the externalBuffer reported by "
                "flagsparseSpMM_bufferSize; it holds the row-offsets array.";
            return FLAGSPARSE_STATUS_INVALID_VALUE;
        }
        if (flagsparseStatus_t s = prepare_coo_transpose(A, opA, ops.n, externalBuffer)) return s;
        SpMatDescr T = coo_csr_view(A, externalBuffer);
        if (coo_transpose_gather(A, opA, ops.n)) {
            if (musa_backend()) {
                return launch_sparse_gather(handle, &T, B->values, C->values,
                    C->rows, ops.n, ops.stride_bk, ops.stride_bn, ops.stride_cm, ops.stride_cn,
                    ops.alpha_re, ops.alpha_im, ops.beta_re, ops.beta_im,
                    opA == FLAGSPARSE_OPERATION_CONJUGATE_TRANSPOSE, A->sparse_gather_buffer,
                    true, ops.complex_op);
            }
            return run_csr_transpose_gather(handle, &T, B, C, ops, A->spmm_transpose_buffer);
        }
        if (csr_complex_transpose(&T, opA)) {
            // The row offsets precede the cached topology and live conjugated values.
            return run_csr_transpose_permuted(handle, opA, &T, B, C, computeType, ops,
                                              A->spmm_transpose_buffer);
        }
        return run_csr_transpose_atomic(handle, &T, B, C, ops);
    }
    if (csr_complex_transpose(A, opA)) {
        return run_csr_transpose_permuted(handle, opA, A, B, C, computeType, ops,
                                          externalBuffer);
    }
    return (A->format == FLAGSPARSE_FORMAT_COO)
               ? run_coo(handle, A, B, C, ops, externalBuffer)
               : (A->format == FLAGSPARSE_FORMAT_CSC
                      ? run_csc_route(handle, A, B, C, ops)
                      : (transposes(opA)
                             ? (externalBuffer && transpose_gather_available(A)
                                    ? run_csr_transpose_gather(handle, A, B, C, ops, externalBuffer)
                                    : run_csr_transpose_atomic(handle, A, B, C, ops))
                             : run_csr(handle, A, B, C, computeType, ops)));
}

}  // namespace

extern "C" {

flagsparseStatus_t flagsparseSpMM_bufferSize(
    flagsparseHandle_t handle, flagsparseOperation_t opA, flagsparseOperation_t opB,
    const void* alpha, flagsparseConstSpMatDescr_t matA, flagsparseConstDnMatDescr_t matB,
    const void* beta, flagsparseDnMatDescr_t matC, flagsparseDataType_t computeType,
    flagsparseSpMMAlg_t alg, size_t* bufferSize) {
    (void)alpha; (void)beta;
    if (bufferSize == nullptr) return FLAGSPARSE_STATUS_INVALID_VALUE;
    *bufferSize = 0;
    return guard(handle, [&]() -> flagsparseStatus_t {
        bool acc_is_i32 = false;
        if (is_mixed_scatter_request(opA, matA, matB, matC)) {
            return validate_mixed_scatter(handle, opA, opB, matA, matB, matC, computeType, alg);
        }
        if (is_mixed_request(opA, matA, matB, matC, &acc_is_i32)) {
            return validate_mixed(handle, opA, opB, matA, matB, matC, computeType, alg);
        }
        if (flagsparseStatus_t s =
                validate(handle, opA, opB, matA, matB, matC, computeType, alg)) {
            return s;
        }
        // CSR needs no scratch: its indptr already is the row-offsets array. COO
        // has to be given one, so the caller allocates rows + 1 int32 and passes
        // it to preprocess and to every solve.
        const SpMatDescr* A = spmat(matA);
        if (musa_gather_type(A) &&
            ((A->format == FLAGSPARSE_FORMAT_CSC && !transposes(opA)) ||
             (A->format == FLAGSPARSE_FORMAT_CSR && transposes(opA)))) {
            *bufferSize = gather_bytes(A);
            return FLAGSPARSE_STATUS_SUCCESS;
        }
        if (csr_complex_transpose(A, opA)) {
            *bufferSize = transpose_topology_bytes(A) +
                          static_cast<size_t>(A->nnz) * dtype_size(A->value_type);
            return FLAGSPARSE_STATUS_SUCCESS;
        }
        if (transposes(opA) && transpose_gather_available(A)) {
            *bufferSize = (transpose_ptr_count(A) + 2 * transpose_nnz_count(A)) * sizeof(int64_t);
        }
        if (A->format == FLAGSPARSE_FORMAT_COO) {
            const bool gather = coo_transpose_gather(A, opA, dnmat(matC)->cols);
            if (musa_backend() && gather) {
                SpMatDescr T = coo_csr_view(A, nullptr);
                *bufferSize = coo_offsets_bytes(A) + gather_bytes(&T);
                return FLAGSPARSE_STATUS_SUCCESS;
            }
            if (transposes(opA) && A->value_type == FLAGSPARSE_C_32F) {
                *bufferSize = coo_offsets_bytes(A) + transpose_topology_bytes(A) +
                              static_cast<size_t>(A->nnz) * dtype_size(A->value_type);
                return FLAGSPARSE_STATUS_SUCCESS;
            }
            *bufferSize = gather
                ? coo_offsets_bytes(A) + transpose_topology_bytes(A)
                : static_cast<size_t>(A->rows + 1) * sizeof(std::int32_t);
        }
        return FLAGSPARSE_STATUS_SUCCESS;
    });
}

flagsparseStatus_t flagsparseSpMM_preprocess(
    flagsparseHandle_t handle, flagsparseOperation_t opA, flagsparseOperation_t opB,
    const void* alpha, flagsparseConstSpMatDescr_t matA, flagsparseConstDnMatDescr_t matB,
    const void* beta, flagsparseDnMatDescr_t matC, flagsparseDataType_t computeType,
    flagsparseSpMMAlg_t alg, void* externalBuffer) {
    (void)alpha; (void)beta;
    return guard(handle, [&]() -> flagsparseStatus_t {
        bool acc_is_i32 = false;
        if (is_mixed_scatter_request(opA, matA, matB, matC)) {
            return validate_mixed_scatter(handle, opA, opB, matA, matB, matC, computeType, alg);
        }
        if (is_mixed_request(opA, matA, matB, matC, &acc_is_i32)) {
            return validate_mixed(handle, opA, opB, matA, matB, matC, computeType, alg);
        }
        if (flagsparseStatus_t s =
                validate(handle, opA, opB, matA, matB, matC, computeType, alg)) {
            return s;
        }
        // Pay the index readback here so the timed solve does not -- this is what
        // a preprocess step is for. For CSR it only tunes the launch; for COO it
        // builds the row-offsets array the kernel cannot run without, which is
        // also where a COO that is not sorted by row gets rejected.
        auto* A = const_cast<SpMatDescr*>(spmat(matA));
        if (musa_gather_type(A) && externalBuffer &&
            ((A->format == FLAGSPARSE_FORMAT_CSC && !transposes(opA)) ||
             (A->format == FLAGSPARSE_FORMAT_CSR && transposes(opA))))
            return prepare_sparse_gather(A, externalBuffer);
        if ((csr_complex_transpose(A, opA) ||
             (transposes(opA) && transpose_gather_available(A))) && externalBuffer)
            return prepare_transpose_topology(A, externalBuffer);
        if (A->format == FLAGSPARSE_FORMAT_COO) {
            if (A->rows == 0) return FLAGSPARSE_STATUS_SUCCESS;
            if (externalBuffer == nullptr) return FLAGSPARSE_STATUS_INVALID_VALUE;
            if (transposes(opA)) {
                return prepare_coo_transpose(A, opA, dnmat(matC)->cols, externalBuffer);
            }
            return build_coo_row_offsets(A, externalBuffer);
        }
        int64_t unused = 0;
        return ensure_max_row_nnz(A, &unused);
    });
}

flagsparseStatus_t flagsparseSpMM(
    flagsparseHandle_t handle, flagsparseOperation_t opA, flagsparseOperation_t opB,
    const void* alpha, flagsparseConstSpMatDescr_t matA, flagsparseConstDnMatDescr_t matB,
    const void* beta, flagsparseDnMatDescr_t matC, flagsparseDataType_t computeType,
    flagsparseSpMMAlg_t alg, void* externalBuffer) {
    return guard(handle, [&]() -> flagsparseStatus_t {
        bool acc_is_i32 = false;
        if (is_mixed_scatter_request(opA, matA, matB, matC)) {
            if (flagsparseStatus_t s = validate_mixed_scatter(
                    handle, opA, opB, matA, matB, matC, computeType, alg)) {
                return s;
            }
            if (!is_identity_alpha_beta(handle, computeType, alpha, beta)) {
                return FLAGSPARSE_STATUS_NOT_SUPPORTED;
            }
            return run_mixed_scatter(handle, spmat(matA), opB, dnmat(matB), dnmat(matC));
        }
        if (is_mixed_request(opA, matA, matB, matC, &acc_is_i32)) {
            if (flagsparseStatus_t s =
                    validate_mixed(handle, opA, opB, matA, matB, matC, computeType, alg)) {
                return s;
            }
            if (!is_identity_alpha_beta(handle, computeType, alpha, beta)) {
                return FLAGSPARSE_STATUS_NOT_SUPPORTED;
            }
            const SpMatDescr* A = spmat(matA);
            const DnMatDescr* B = dnmat(matB);
            DnMatDescr* C = dnmat(matC);
            return A->format == FLAGSPARSE_FORMAT_COO
                       ? run_coo_mixed(handle, A, opB, B, C, acc_is_i32)
                       : run_csr_mixed(handle, A, opB, B, C, acc_is_i32);
        }
        if (flagsparseStatus_t s =
                validate(handle, opA, opB, matA, matB, matC, computeType, alg)) {
            return s;
        }
        if (spmat(matA)->format == FLAGSPARSE_FORMAT_CSC &&
            !is_identity_alpha_beta(handle, computeType, alpha, beta)) {
            return FLAGSPARSE_STATUS_NOT_SUPPORTED;
        }
        return run(handle, opA, opB, alpha, matA, matB, beta, matC, computeType,
                   externalBuffer);
    });
}

}  // extern "C"
