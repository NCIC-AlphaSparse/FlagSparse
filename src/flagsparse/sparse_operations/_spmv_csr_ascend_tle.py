import torch
import triton
import triton.language as tl
import triton.experimental.tle as tle


@triton.jit
def _short_fp32_kernel(
    values_ptr,
    indices_ptr,
    indptr_ptr,
    x_ptr,
    y_ptr,
    n_rows,
    BLOCK: tl.constexpr,
    BATCH: tl.constexpr,
    STAGES: tl.constexpr,
):
    row_base = tl.program_id(0) * BATCH
    offsets = tl.arange(0, BLOCK)
    values_ub = tle.dsa.alloc(
        [BLOCK], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB
    )
    for batch_row in tle.dsa.pipeline(0, BATCH, num_stages=STAGES):
        row = row_base + batch_row
        if row < n_rows:
            start = tl.load(indptr_ptr + row).to(tl.int32)
            end = tl.load(indptr_ptr + row + 1).to(tl.int32)
            length = end - start
            tle.dsa.copy(values_ptr + start + offsets, values_ub, [length])
            values = tle.dsa.to_tensor(values_ub)
            columns = tl.load(indices_ptr + start + offsets, offsets < length, other=0)
            vector = tl.load(x_ptr + columns, offsets < length, other=0.0)
            tl.store(y_ptr + row, tl.sum(values * vector, 0))


def run_short_fp32(prepared, x, out=None):
    n_rows = prepared.n_rows
    if out is None:
        out = torch.empty((n_rows,), dtype=torch.float32, device=prepared.data.device)
    block = max(1, triton.next_power_of_2(prepared.max_row_nnz))
    batch = 64
    _short_fp32_kernel[(triton.cdiv(n_rows, batch),)](
        prepared.data,
        prepared.kernel_indices,
        prepared.kernel_indptr,
        x,
        out,
        n_rows,
        BLOCK=block,
        BATCH=batch,
        STAGES=2,
        num_warps=4,
    )
    return out
