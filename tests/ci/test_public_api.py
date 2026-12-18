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

"""CPU-only checks for the public package surface."""

from types import SimpleNamespace

import pytest

import flagsparse

EXPECTED_TOP_LEVEL = {
    "flagsparse_gather",
    "flagsparse_scatter",
    "flagsparse_spmv_csr",
    "flagsparse_spmv_csr_run",
    "list_spmv_csr_algorithms",
    "get_spmv_csr_algorithm_spec",
    "flagsparse_spmv_coo",
    "flagsparse_spmv_csc",
    "flagsparse_spmv_bsr",
    "prepare_spmv_csc",
    "prepare_spmv_bsr",
    "flagsparse_spmm_csr",
    "flagsparse_spmm_coo",
    "flagsparse_spmm_bsr",
    "flagsparse_spmm_bell",
    "flagsparse_spmm_csc",
    "prepare_spmm_bsr_route",
    "prepare_spmm_bell_route",
    "prepare_spmm_csc_route",
    "flagsparse_spgemm_csr",
    "flagsparse_sddmm_csr",
    "flagsparse_spsv_csr",
    "flagsparse_spsv_coo",
    "flagsparse_spsv_sell",
    "flagsparse_spsv_analysis_sell",
    "flagsparse_spsv_solve_sell",
    "flagsparse_spsm_csr",
    "flagsparse_spsm_coo",
    "create_csr_matrix",
    "create_coo_matrix",
    "read_mtx_file",
}


def test_public_surface_exposes_core_entry_points():
    exported = set(dir(flagsparse))
    assert EXPECTED_TOP_LEVEL <= exported
    assert EXPECTED_TOP_LEVEL <= set(flagsparse.__all__)


def test_optest_runtime_metadata_is_discoverable():
    assert {"vendor_name", "device"} <= set(dir(flagsparse))


@pytest.mark.parametrize(
    "backend,vendor,device",
    [
        ("cuda", "nvidia", "cuda"),
        ("metax", "metax", "cuda"),
        ("mthreads", "mthreads", "musa"),
        ("ascend", "ascend", "npu"),
        ("xpu", "kunlunxin", "cuda"),
        ("gcu", "enflame", "gcu"),
        ("iluvatar", "iluvatar", "cuda"),
    ],
)
def test_optest_runtime_metadata(monkeypatch, backend, vendor, device):
    pytest.importorskip("torch")
    pytest.importorskip("triton")
    from flagsparse.sparse_operations import _common as runtime

    # The wrapper can set these module attributes explicitly; exercise the
    # package's own lazy metadata regardless of test execution order.
    monkeypatch.delitem(vars(flagsparse), "vendor_name", raising=False)
    monkeypatch.delitem(vars(flagsparse), "device", raising=False)
    monkeypatch.setattr(runtime, "_backend_name", lambda: backend)
    monkeypatch.setattr(runtime, "_accel_device_type", lambda: device)
    monkeypatch.setattr(runtime, "_accel_fallback_reason", lambda: None)
    assert flagsparse.vendor_name == vendor
    assert flagsparse.device == device


@pytest.mark.parametrize(
    "has_dcu_node,device_name,vendor",
    [
        (True, "gfx936", "hygon"),
        (False, "Hygon DCU BW1000", "hygon"),
        (False, "AMD Instinct MI300X", "amd"),
    ],
)
def test_optest_rocm_vendor_metadata(monkeypatch, has_dcu_node, device_name, vendor):
    pytest.importorskip("torch")
    pytest.importorskip("triton")
    from flagsparse.sparse_operations import _common as runtime

    monkeypatch.setattr(runtime, "_backend_name", lambda: "rocm")
    monkeypatch.setattr(
        runtime,
        "os",
        SimpleNamespace(path=SimpleNamespace(exists=lambda path: has_dcu_node)),
    )
    monkeypatch.setattr(
        runtime.torch.cuda, "get_device_name", lambda index: device_name
    )
    assert runtime._optest_vendor_name() == vendor


def test_optest_metadata_does_not_report_a_fallback_device(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("triton")
    from flagsparse.sparse_operations import _common as runtime

    monkeypatch.delitem(vars(flagsparse), "vendor_name", raising=False)
    monkeypatch.delitem(vars(flagsparse), "device", raising=False)
    monkeypatch.setattr(
        runtime, "_accel_fallback_reason", lambda: "vendor runtime unavailable"
    )
    for name in ("vendor_name", "device"):
        with pytest.raises(RuntimeError, match="vendor runtime unavailable"):
            getattr(flagsparse, name)
