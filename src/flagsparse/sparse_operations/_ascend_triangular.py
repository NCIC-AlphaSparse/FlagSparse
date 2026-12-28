"""Dependency-ordered CSR triangular solve for Ascend."""

import torch
import triton
import triton.language as tl


@triton.jit
def _solve(values, columns, indptr, rhs, solution, rows, rhs_cols, rhs_offset,
           alpha_real, alpha_imag, diag_eps, BLOCK: tl.constexpr, LOWER: tl.constexpr,
           UNIT: tl.constexpr, SAFE_DIV: tl.constexpr, COMPLEX: tl.constexpr, INDEX: tl.constexpr,
           NEG_DATA: tl.constexpr, NEG_RHS: tl.constexpr):
    rhs_col = tl.program_id(0).to(INDEX) + rhs_offset
    lanes = tl.arange(0, BLOCK).to(INDEX)
    components: tl.constexpr = 2 if COMPLEX else 1
    for row_number in range(rows):
        row = row_number.to(INDEX) if LOWER else rows - row_number.to(INDEX) - 1
        begin = tl.load(indptr + row).to(INDEX)
        end = tl.load(indptr + row + 1).to(INDEX)
        dot = tl.full((BLOCK,), 0, tl.float32)
        dot_imag = tl.full((BLOCK,), 0, tl.float32)
        diag_entry = end
        for start in range(begin, end, BLOCK):
            entries = start + lanes
            cols = tl.load(columns + entries, entries < end, -1).to(INDEX)
            earlier = cols < row if LOWER else cols > row
            active = (entries < end) & (cols >= 0) & (cols < rows) & earlier
            stored = solution + components * (cols * rhs_cols + rhs_col)
            vals = tl.load(values + components * entries, active, 0)
            if NEG_DATA:
                vals = -vals
            previous = tl.load(stored, active, 0)
            if COMPLEX:
                vals_imag = tl.load(values + 2 * entries + 1, active, 0)
                if NEG_DATA:
                    vals_imag = -vals_imag
                previous_imag = tl.load(stored + 1, active, 0)
                dot += vals * previous - vals_imag * previous_imag
                dot_imag += vals * previous_imag + vals_imag * previous
            else:
                dot += vals * previous
            if not UNIT:
                diag_entry = tl.minimum(diag_entry, tl.min(tl.where(cols == row, entries, end), 0))
        position = components * (row * rhs_cols + rhs_col)
        rhs_real = tl.load(rhs + position)
        if NEG_RHS:
            rhs_real = -rhs_real
        acc = rhs_real * alpha_real - tl.sum(dot, 0)
        if COMPLEX:
            rhs_imag = tl.load(rhs + position + 1)
            if NEG_RHS:
                rhs_imag = -rhs_imag
            acc -= rhs_imag * alpha_imag
            acc_imag = rhs_imag * alpha_real + rhs_real * alpha_imag - tl.sum(dot_imag, 0)
        if not UNIT:
            diag = tl.load(values + components * diag_entry, diag_entry != end, 1)
            if NEG_DATA:
                diag = -diag
            if COMPLEX:
                diag_imag = tl.load(values + 2 * diag_entry + 1, diag_entry != end, 0)
                if NEG_DATA:
                    diag_imag = -diag_imag
                scale = tl.maximum(tl.abs(diag), tl.abs(diag_imag))
                if SAFE_DIV:
                    is_small = (scale < diag_eps) & (
                        diag * diag + diag_imag * diag_imag < diag_eps * diag_eps
                    )
                    diag = tl.where(is_small, 1, diag)
                    diag_imag = tl.where(is_small, 0, diag_imag)
                    scale = tl.where(is_small, 1, scale)
                diag /= scale
                diag_imag /= scale
                denominator = diag * diag + diag_imag * diag_imag
                acc /= scale
                acc_imag /= scale
                solved_real = (acc * diag + acc_imag * diag_imag) / denominator
                solved_imag = (acc_imag * diag - acc * diag_imag) / denominator
                acc = tl.where(diag_entry != end, solved_real, 0)
                acc_imag = tl.where(diag_entry != end, solved_imag, 0)
            else:
                if SAFE_DIV:
                    diag = tl.where(tl.abs(diag) < diag_eps, 1, diag)
                acc = tl.where(diag_entry != end, acc / diag, 0)
        tl.store(solution + position, acc)
        if COMPLEX:
            tl.store(solution + position + 1, acc_imag)


def can_run(data, rhs, n_rows):
    return (data.dtype == rhs.dtype and data.dtype in (torch.float32, torch.complex64)
            and data.device.type == "npu" and rhs.device == data.device)


def _wide(data, rhs, n_rows):
    return max(data.numel(), rhs.numel(), n_rows) >= (2**30 if data.is_complex() else 2**31) - 32


def run(data, indices, indptr, rhs, n_rows, *, lower, unit_diagonal, alpha=1.0, diag_eps=None):
    rhs_cols = rhs.shape[1] if rhs.ndim == 2 else 1
    output = torch.empty(rhs.shape, dtype=rhs.dtype, device=rhs.device)
    if n_rows and rhs_cols:
        data_negative, rhs_negative = data.is_neg(), rhs.is_neg()
        if data_negative:
            data = data.as_strided(data.shape, data.stride(), data.storage_offset())
            torch._C._set_neg(data, False)
        if rhs_negative:
            rhs = rhs.as_strided(rhs.shape, rhs.stride(), rhs.storage_offset())
            torch._C._set_neg(rhs, False)
        data, indices, indptr, rhs = (tensor.contiguous() for tensor in (data, indices, indptr, rhs))
        complex_values = data.is_complex()
        index_type = tl.int64 if _wide(data, rhs, n_rows) else tl.int32
        target = output
        alpha_value = complex(alpha)
        if complex_values:
            data, rhs, target = (torch.view_as_real(tensor.resolve_conj()) for tensor in (data, rhs, output))
        for start in range(0, rhs_cols, 65535):
            _solve[(min(rhs_cols - start, 65535),)](
                data, indices, indptr, rhs, target, n_rows, rhs_cols, start, alpha_value.real, alpha_value.imag,
                float(diag_eps or 0.0), BLOCK=32, LOWER=lower, UNIT=unit_diagonal,
                SAFE_DIV=diag_eps is not None, COMPLEX=complex_values, INDEX=index_type,
                NEG_DATA=data_negative, NEG_RHS=rhs_negative,
            )
    return output
