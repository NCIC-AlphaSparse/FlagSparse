# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MACA sparse-vector kernels; cached topology never freezes numerical inputs."""

import torch
import triton
import triton.language as tl

from ._rocm_sparse_cache import TensorPlanCache

_AXPBY_INDEX_CACHE = TensorPlanCache()


@triton.jit
def _spvv_small(OUT, X, IDX, Y, NNZ, BLOCK: tl.constexpr):
    pos = tl.arange(0, BLOCK)
    valid = pos < NNZ
    idx = tl.load(IDX + pos, valid, 0)
    x = tl.load(X + pos, valid, 0.).to(tl.float32)
    y = tl.load(Y + idx, valid, 0.).to(tl.float32)
    tl.store(OUT, tl.sum(x * y, 0))


def spvv_small(values, indices, y):
    """Reduce small half/integer sparse dots in one MACA Triton launch."""
    nnz = values.numel()
    block = max(64, triton.next_power_of_2(nnz))
    result = torch.empty((), dtype=torch.float32, device=y.device)
    _spvv_small[(1,)](
        result, values, indices.contiguous(), y, nnz, block, num_warps=4
    )
    return result


@triton.jit
def _inverse(OWNER, INDICES, NNZ, N, BLOCK: tl.constexpr):
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = tl.load(INDICES + pos, pos < NNZ, -1)
    tl.store(OWNER + row, pos, (pos < NNZ) & (row >= 0) & (row < N))


@triton.jit
def _axpby_complex(Y, V, OWNER, N, AR, AI, BR, BI,
                    COMPLEX_ALPHA: tl.constexpr, COMPLEX_BETA: tl.constexpr,
                    BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    parts = tl.arange(0, 2)
    valid = row < N
    pos = tl.load(OWNER + row, valid, -1)
    values = tl.load(V + 2 * pos[:, None] + parts[None, :],
                     (valid & (pos >= 0))[:, None], 0.)
    previous = tl.load(Y + 2 * row[:, None] + parts[None, :], valid[:, None], 0.)
    xr, xi = tl.split(values)
    yr, yi = tl.split(previous)
    update_real = AR * xr
    update_imag = AR * xi
    if COMPLEX_ALPHA:
        update_real -= AI * xi
        update_imag += AI * xr
    # Missing sparse entries have no alpha contribution, even for NaN/Inf alpha.
    real = BR * yr + tl.where(pos >= 0, update_real, 0.)
    imag = BR * yi + tl.where(pos >= 0, update_imag, 0.)
    if COMPLEX_BETA:
        real -= BI * yi
        imag += BI * yr
    result = tl.join(real, imag)
    tl.store(Y + 2 * row[:, None] + parts[None, :], result, valid[:, None])


@triton.jit
def _axpby_real(Y, V, OWNER, N, AR, BR, COMPUTE: tl.constexpr,
                BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = row < N
    pos = tl.load(OWNER + row, valid, -1)
    value = tl.load(V + pos, valid & (pos >= 0), 0).to(COMPUTE)
    previous = tl.load(Y + row, valid, 0).to(COMPUTE)
    update = tl.where(pos >= 0, AR * value, 0.)
    tl.store(Y + row, BR * previous + update, valid)


def axpby_complex(values, indices, y, ar, ai, br, bi):
    """One writer per dense element, using the API's unique-index contract.

    Sizes stay runtime arguments: a constexpr length recompiles for every new y.
    """
    n = y.numel()
    if not n or (not values.numel() and (br, bi) == (1., 0.)):
        return
    owner = _AXPBY_INDEX_CACHE.get((indices,), (n,))
    if owner is None:
        owner = torch.full((n,), -1, dtype=torch.int32, device=y.device)
        nnz = indices.numel()
        if nnz:
            _inverse[(triton.cdiv(nnz, 256),)](
                owner, indices.contiguous(), nnz, n, 256, num_warps=4)
        _AXPBY_INDEX_CACHE.put((indices,), (n,), owner)
    _axpby_complex[(triton.cdiv(n, 512),)](
        torch.view_as_real(y), torch.view_as_real(values), owner, n,
        ar, ai, br, bi, ai != 0., bi != 0., 512, num_warps=4)


def axpby_real(values, indices, y, alpha, beta):
    """Fuse dense scaling and sparse updates into one launch for unique indices."""
    n = y.numel()
    if not n or (not values.numel() and beta == 1.):
        return
    owner = _AXPBY_INDEX_CACHE.get((indices,), (n,))
    if owner is None:
        owner = torch.full((n,), -1, dtype=torch.int32, device=y.device)
        nnz = indices.numel()
        if nnz:
            _inverse[(triton.cdiv(nnz, 256),)](
                owner, indices.contiguous(), nnz, n, 256, num_warps=4)
        _AXPBY_INDEX_CACHE.put((indices,), (n,), owner)
    compute = tl.float32
    block = 1024
    _axpby_real[(triton.cdiv(n, block),)](
        y, values, owner, n, alpha, beta, compute, block, num_warps=4)
