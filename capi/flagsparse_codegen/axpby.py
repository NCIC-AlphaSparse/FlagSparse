# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Sparse AXPBY kernels for the C API: float16 and float32 through the real
kernels (accumulating in float32), complex64 through the complex ones."""

import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import _bootstrap  # noqa: F401,E402

import triton
import triton.language as tl

from flagsparse.sparse_operations.vector_ops import (  # noqa: E402,F401
    _axpy_complex_kernel,
    _axpy_real_kernel,
    _scale_complex_kernel,
    _scale_real_kernel,
)


@triton.jit
def axpby_complex_small(
    y_ptr, x_ptr, idx_ptr, size, nnz, alpha_re, alpha_im, beta_re, beta_im,
    BLOCK: tl.constexpr,
):
    lane = tl.arange(0, BLOCK)
    indices = tl.load(idx_ptr + lane, lane < nnz, other=-1)
    # Each output lane owns its write, including positions absent from sparse X.
    match = (lane[:, None] == indices[None, :]) & (lane[None, :] < nnz)
    position = tl.max(tl.where(match, lane[None, :], -1), axis=1)
    has_x = (lane < size) & (position >= 0)
    xr = tl.load(x_ptr + 2 * position, has_x, other=0.0)
    xi = tl.load(x_ptr + 2 * position + 1, has_x, other=0.0)
    yr = tl.load(y_ptr + 2 * lane, lane < size, other=0.0)
    yi = tl.load(y_ptr + 2 * lane + 1, lane < size, other=0.0)
    scaled_re = beta_re * yr - beta_im * yi
    scaled_im = beta_re * yi + beta_im * yr
    out_re = tl.where(has_x, scaled_re + alpha_re * xr - alpha_im * xi, scaled_re)
    out_im = tl.where(has_x, scaled_im + alpha_re * xi + alpha_im * xr, scaled_im)
    tl.store(y_ptr + 2 * lane, out_re, lane < size)
    tl.store(y_ptr + 2 * lane + 1, out_im, lane < size)


@triton.jit
def axpby_scale_f16(y_ptr, n, beta, BLOCK: tl.constexpr):
    _scale_real_kernel(y_ptr, n, beta, COMPUTE=tl.float32, BLOCK=BLOCK)


@triton.jit
def axpby_add_f16(y_ptr, x_ptr, idx_ptr, nnz, alpha, BLOCK: tl.constexpr):
    _axpy_real_kernel(y_ptr, x_ptr, idx_ptr, nnz, alpha,
                      COMPUTE=tl.float32, BLOCK=BLOCK)


@triton.jit
def axpby_scale_f32(y_ptr, n, beta, BLOCK: tl.constexpr):
    _scale_real_kernel(y_ptr, n, beta, COMPUTE=tl.float32, BLOCK=BLOCK)


@triton.jit
def axpby_add_f32(y_ptr, x_ptr, idx_ptr, nnz, alpha, BLOCK: tl.constexpr):
    _axpy_real_kernel(y_ptr, x_ptr, idx_ptr, nnz, alpha,
                      COMPUTE=tl.float32, BLOCK=BLOCK)
