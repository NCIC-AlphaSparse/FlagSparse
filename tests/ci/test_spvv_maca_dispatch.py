# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MACA SpVV dtype/size scope and deterministic reduction routing."""

import importlib

import pytest

torch = pytest.importorskip("torch")
vector = importlib.import_module("flagsparse.sparse_operations.vector_ops")
maca_vector = importlib.import_module("flagsparse.sparse_operations._vector_maca")


@pytest.mark.parametrize("maca", [False, True])
@pytest.mark.parametrize(
    "dtype,out_dtype",
    [
        (torch.complex64, None),
        (torch.complex128, None),
        (torch.float32, None),
        (torch.float64, None),
        (torch.float16, None),
        (torch.int8, None),
        (torch.int8, torch.float32),
    ],
)
@pytest.mark.parametrize("op", ["non", "conj"])
def test_backend_and_dtype_scope(monkeypatch, maca, dtype, out_dtype, op):
    monkeypatch.setattr(vector, "_is_mthreads_runtime", lambda: False)
    monkeypatch.setattr(vector, "_is_maca_runtime", lambda: maca)
    monkeypatch.setattr(vector, "_is_rocm_runtime", lambda: False)
    monkeypatch.setattr(vector, "_is_ascend_runtime", lambda: False)
    monkeypatch.setattr(vector, "_is_iluvatar_runtime", lambda: False)
    monkeypatch.setattr(vector, "_backend_name", lambda: "maca" if maca else "other")
    monkeypatch.setattr(vector, "_is_accel_tensor", lambda tensor: True)
    calls = []

    class Kernel:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: calls.append("generic")

    monkeypatch.setattr(vector, "_spvv_complex_kernel", Kernel())
    monkeypatch.setattr(vector, "_spvv_real_kernel", Kernel())

    def small(values, indices, y):
        calls.append("small")
        return torch.zeros((), dtype=torch.float32)

    monkeypatch.setattr(maca_vector, "spvv_small", small)
    values = torch.tensor([1, 2], dtype=dtype)
    if dtype.is_complex:
        values[0] = 1 + 2j
    result = vector.flagsparse_spvv(
        values,
        torch.tensor([2, 0], dtype=torch.int32),
        torch.tensor([1, 2, 3], dtype=dtype),
        op=op,
        validate=False,
        out_dtype=out_dtype,
    )
    if maca and dtype in (torch.float32, torch.complex64):
        assert calls == []
        expected = 5
        if dtype.is_complex:
            expected += -6j if op == "conj" else 6j
        torch.testing.assert_close(result, torch.tensor(expected, dtype=dtype))
    elif maca and (dtype == torch.float16 or out_dtype == torch.float32):
        assert calls == ["small"]
    else:
        assert calls == ["generic"]


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.complex64, torch.float16, torch.int8]
)
@pytest.mark.parametrize("nnz", [4096, 4097, 65536, 65537])
@pytest.mark.parametrize("deterministic", [False, True])
def test_size_and_determinism_gate(monkeypatch, dtype, nnz, deterministic):
    monkeypatch.setattr(vector, "_backend_name", lambda: "maca")
    monkeypatch.setattr(vector, "_is_mthreads_runtime", lambda: False)
    monkeypatch.setattr(vector, "_is_maca_runtime", lambda: True)
    monkeypatch.setattr(vector, "_is_rocm_runtime", lambda: False)
    monkeypatch.setattr(vector, "_is_ascend_runtime", lambda: False)
    monkeypatch.setattr(vector, "_is_accel_tensor", lambda tensor: True)
    monkeypatch.setattr(
        torch, "are_deterministic_algorithms_enabled", lambda: deterministic
    )

    class GenericReached(Exception):
        pass

    def real_dtype(dtype):
        raise GenericReached

    monkeypatch.setattr(vector, "_real_dtype", real_dtype)
    marker = torch.zeros((), dtype=torch.float32)
    monkeypatch.setattr(maca_vector, "spvv_small", lambda *args: marker)
    values = torch.ones(nnz, dtype=dtype)
    indices = torch.arange(nnz, dtype=torch.int32)
    out_dtype = torch.float32 if dtype == torch.int8 else None

    def run():
        return vector.flagsparse_spvv(
            values, indices, values, validate=False, out_dtype=out_dtype
        )

    if nnz > 65536:
        with pytest.raises(GenericReached):
            run()
    elif nnz <= 4096 and dtype in (torch.float16, torch.int8):
        assert run() is marker
    else:
        expected_dtype = torch.complex64 if dtype.is_complex else torch.float32
        torch.testing.assert_close(run(), torch.tensor(nnz, dtype=expected_dtype))
