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

"""mcSPARSE SpSV reference for the FP32/int32 lower-triangular benchmark."""

import ctypes
import os
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from pathlib import Path

import torch

# MACA SDK headers mcsparse/common/mcsp_types.h and common/mc_library_types.h.
_NON_TRANSPOSE = 0
_FILL_MODE_LOWER = 0
_DIAG_TYPE_NON_UNIT = 0
_INDEX_BASE_ZERO = 0
_R_32F = 0
_SPSV_ALG_DEFAULT = 0
_INDEX_32I = 2
_SPMAT_FILL_MODE, _SPMAT_DIAG_TYPE = 0, 1

_ptr = ctypes.c_void_p
_out = ctypes.POINTER(_ptr)
_int = ctypes.c_int
_i64 = ctypes.c_int64
_size = ctypes.c_size_t
_spsv_args = (_ptr, _int, _ptr, _ptr, _ptr, _ptr, _int, _int, _ptr)


@lru_cache(maxsize=1)
def _library():
    try:
        lib = ctypes.CDLL("libmcsparse.so")
    except OSError:
        path = Path(os.environ.get("MACA_PATH", "/opt/maca")) / "lib/libmcsparse.so"
        lib = ctypes.CDLL(str(path))

    signatures = {
        "Create": (_out,),
        "Destroy": (_ptr,),
        "SetStream": (_ptr, _ptr),
        "CreateCsr": (_out, _i64, _i64, _i64, _ptr, _ptr, _ptr, _int, _int, _int, _int),
        "CreateCoo": (_out, _i64, _i64, _i64, _ptr, _ptr, _ptr, _int, _int, _int),
        "DestroySpMat": (_ptr,),
        "SpMatSetAttribute": (_ptr, _int, _ptr, _size),
        "CreateDnVec": (_out, _i64, _ptr, _int),
        "DestroyDnVec": (_ptr,),
        "SpSV_createDescr": (_out,),
        "SpSV_destroyDescr": (_ptr,),
        "SpSV_bufferSize": (*_spsv_args, ctypes.POINTER(_size)),
        "SpSV_analysis": (*_spsv_args, _ptr),
        "SpSV_solve": _spsv_args,
    }
    for suffix, argtypes in signatures.items():
        function = getattr(lib, f"mcsparse{suffix}")
        function.argtypes = argtypes
        function.restype = _int
    lib.mcsparseGetErrorName.argtypes = (_int,)
    lib.mcsparseGetErrorName.restype = ctypes.c_char_p
    return lib


def _check(lib, suffix, *args):
    status = getattr(lib, f"mcsparse{suffix}")(*args)
    if status:
        name = lib.mcsparseGetErrorName(status)
        raise RuntimeError(f"mcsparse{suffix} returned {name.decode() if name else status}")


def _descriptor(lib, stack, create, destroy, *args):
    handle = _ptr()
    _check(lib, create, ctypes.byref(handle), *args)
    stack.callback(getattr(lib, f"mcsparse{destroy}"), handle)
    return handle


@contextmanager
def spsv_calls(values, row_indices, col_indices, shape, rhs, *, fmt):
    """Yield fresh analysis and solve calls on PyTorch's current MACA stream."""
    lib = _library()
    values, row_indices, col_indices, rhs = (
        tensor.contiguous() for tensor in (values, row_indices, col_indices, rhs)
    )
    result = torch.empty_like(rhs)
    alpha = ctypes.c_float(1.0)
    with torch.cuda.device(rhs.device), ExitStack() as stack:
        handle = _descriptor(lib, stack, "Create", "Destroy")
        stream = torch.cuda.current_stream(rhs.device)
        _check(lib, "SetStream", handle, stream.cuda_stream)
        mat_args = (
            *shape,
            values.numel(),
            row_indices.data_ptr(),
            col_indices.data_ptr(),
            values.data_ptr(),
            _INDEX_32I,
        )
        if fmt == "CSR":
            mat_args += (_INDEX_32I,)
        matrix = _descriptor(
            lib,
            stack,
            f"Create{fmt.title()}",
            "DestroySpMat",
            *mat_args,
            _INDEX_BASE_ZERO,
            _R_32F,
        )
        for attribute, value in (
            (_SPMAT_FILL_MODE, _FILL_MODE_LOWER),
            (_SPMAT_DIAG_TYPE, _DIAG_TYPE_NON_UNIT),
        ):
            _check(
                lib,
                "SpMatSetAttribute",
                matrix,
                attribute,
                ctypes.byref(_int(value)),
                ctypes.sizeof(_int),
            )
        rhs_desc, result_desc = (
            _descriptor(
                lib, stack, "CreateDnVec", "DestroyDnVec",
                tensor.numel(), tensor.data_ptr(), _R_32F,
            )
            for tensor in (rhs, result)
        )
        args = (
            handle,
            _NON_TRANSPOSE,
            ctypes.byref(alpha),
            matrix,
            rhs_desc,
            result_desc,
            _R_32F,
            _SPSV_ALG_DEFAULT,
        )

        @contextmanager
        def analyze():
            with ExitStack() as analysis_stack:
                descr = _descriptor(
                    lib, analysis_stack, "SpSV_createDescr", "SpSV_destroyDescr"
                )
                size = _size()
                _check(lib, "SpSV_bufferSize", *args, descr, ctypes.byref(size))
                workspace = torch.empty(size.value, device=rhs.device, dtype=torch.uint8)
                try:
                    _check(lib, "SpSV_analysis", *args, descr, workspace.data_ptr())
                    yield descr
                finally:
                    stream.synchronize()

        def solve(descr):
            _check(lib, "SpSV_solve", *args, descr)
            return result

        yield analyze, solve
