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

"""Checks for the benchmark framework policy."""

import json
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = PROJECT_ROOT / "benchmark"
BENCHMARK_CONFTEST = BENCHMARK_DIR / "conftest.py"


def _read(path):
    return (BENCHMARK_DIR / path).read_text(encoding="utf-8")


def test_performance_utils_defines_required_metrics_and_flow():
    text = _read("performance_utils.py")
    for snippet in [
        "DEFAULT_METRICS",
        '"latency_base"',
        '"latency"',
        '"speedup"',
        "statistics.median",
        "synchronize",
        "two_level_average_speedup",
        "warmup",
        "iterations",
    ]:
        assert snippet in text


def test_benchmark_shapes_are_centralized():
    assert (BENCHMARK_DIR / "attri_util.py").is_file()
    assert (BENCHMARK_DIR / "core_shapes.yaml").is_file()


def test_summary_for_plot_entrypoint_exists():
    text = _read("summary_for_plot.py")
    assert "two_level_average_speedup" in text
    assert "result_file" in text


def test_benchmark_pytest_json_record_plugin_exists():
    shared = (PROJECT_ROOT / "conftest.py").read_text(encoding="utf-8")
    benchmark = BENCHMARK_CONFTEST.read_text(encoding="utf-8")
    assert '"--record"' in shared
    assert '"--output"' in shared
    assert "def record_benchmark" in benchmark
    assert "pytest_terminal_summary" in benchmark
    assert "benchmark_result.json" in benchmark


def test_core_benchmark_covers_only_delivery_parents(monkeypatch):
    import run_flagsparse_pytest as runner
    from benchmark import test_sparse_perf as benchmark
    from tools.delivery_variants import load_delivery_variants

    variants = load_delivery_variants()
    parents = list(dict.fromkeys(variant["operator"] for variant in variants))
    manifest = PROJECT_ROOT / "conf/operators.yaml"
    assert len(variants) == 108 and len(parents) == 17
    monkeypatch.setattr(benchmark, "DELIVERY_DIR", None)
    cases = benchmark._benchmark_cases()
    assert [case.values[0] for case in cases] == parents
    assert all(case.values[0] in {mark.name for mark in case.marks} for case in cases)
    assert set(parents) == set(benchmark.CORE_ARGS)
    assert set(parents) <= set(runner.PERFORMANCE_COMMANDS)
    assert {item["id"] for item in runner.load_operator_catalog(manifest)} == set(
        parents
    )
    manual = {"spmm_bell", "alpha_spmm_alg1", "spsv_sell"}
    catalog = {
        item["id"]
        for item in runner.load_operator_catalog(manifest, include_manual=True)
    }
    assert manual <= catalog - set(parents)
    assert manual <= set(
        runner.read_operator_metadata(
            project_root=PROJECT_ROOT, operators_yaml=str(manifest)
        )
    )

    # The fallback parser must enforce the same active registry, including
    # when a standalone runner is used without PyYAML.
    monkeypatch.setattr(runner, "yaml", None)
    assert {item["id"] for item in runner.load_operator_catalog(manifest)} == set(
        parents
    )
    assert {
        item["id"]
        for item in runner.load_operator_catalog(manifest, include_manual=True)
    } == catalog

    monkeypatch.setattr(benchmark, "DELIVERY_DIR", "delivery")
    assert [case.values[0] for case in benchmark._benchmark_cases()] == parents


@pytest.mark.parametrize(
    "backend,op,measured",
    [
        ("cuda", "scatter", True),
        ("cuda", "spmm_coo", True),
        ("ascend", "spvv", True),
        ("ascend", "scatter", True),
        ("xpu", "spmv_csr", True),
        ("xpu", "axpby", False),
        ("gcu", "gather", False),
    ],
)
def test_core_benchmark_uses_measured_backend_routes(
    monkeypatch, tmp_path, backend, op, measured
):
    from benchmark import test_sparse_perf as benchmark

    monkeypatch.setenv("FLAGSPARSE_BACKEND", backend)
    if not measured:
        with pytest.raises(
            pytest.skip.Exception, match="No measured performance baseline"
        ):
            benchmark._core_command(op, backend, tmp_path)
        return
    template, matrix, args = benchmark._core_command(op, backend, tmp_path)
    if backend == "ascend" and op == "scatter":
        assert matrix.is_file()
        assert args == ["--dtypes", "float32", "--q4-variants", ""]
    elif op in {"scatter", "spvv"}:
        assert matrix is None
        assert "--cases" in args
    else:
        assert matrix.is_file()
        assert "--synthetic" not in template


def test_core_benchmark_rejects_empty_failed_and_missing_reference_results():
    from benchmark import test_sparse_perf as benchmark

    with pytest.raises(pytest.fail.Exception, match="emitted no case records"):
        benchmark._core_details("scatter", [], "cuda")
    row = {
        "shape_detail": "case",
        "status": "FAIL",
        "latency": 0.1,
        "latency_base": 0.2,
        "speedup": 2.0,
    }
    details = [{"dtype": "float32", "result": [row]}]
    with pytest.raises(pytest.fail.Exception, match="returned FAIL"):
        benchmark._core_details("scatter", details, "cuda")
    row.update(status="PASS", latency_base=None, speedup=None)
    with pytest.raises(pytest.skip.Exception, match="No comparable measured"):
        benchmark._core_details("scatter", details, "cuda")


def test_musa_core_benchmark_runs_only_selected_variants(monkeypatch, tmp_path):
    import run_flagsparse_split_delivery as split
    from benchmark import test_sparse_perf as benchmark
    from tools.delivery_variants import load_delivery_variants

    variants = {v["id"] for v in load_delivery_variants()}
    assert set(benchmark.MUSA_CORE_CAPI_VARIANTS.values()) <= variants
    assert set(benchmark.CORE_ARGS) - set(benchmark.MUSA_CORE_CAPI_VARIANTS) == {
        "spmv_sell"
    }
    monkeypatch.setattr(benchmark, "_MUSA_CORE_CAPI_SUMMARY", None)
    monkeypatch.setattr(benchmark, "_MUSA_CORE_CAPI_ERROR", None)
    calls = []

    def build(args):
        calls.append("build")
        return 0

    def measure(args, output, *, variant_ids):
        calls.append(variant_ids)
        output.mkdir(parents=True)
        performance = {
            "status": "Passed",
            "data": {
                "fp32": {
                    "details": {"wave": {"gems": 0.1, "base": 0.2, "speedup": 2.0}}
                }
            },
        }
        (output / "summary.json").write_text(
            json.dumps(
                {"result": {v: {"performance": performance} for v in variant_ids}}
            )
        )
        return 0

    monkeypatch.setattr(split, "configure_and_build_capi", build)
    monkeypatch.setattr(split, "run_capi_benchmark", measure)
    assert (
        benchmark._musa_core_capi_details("spmv_sell", tmp_path, {"spmv_sell"}) is None
    )
    assert calls == []
    details = benchmark._musa_core_capi_details("scatter", tmp_path, {"scatter"})
    assert calls == ["build", ["scatter_f32_int"]]
    assert details[0]["result"][0]["speedup"] == 2.0
    assert details[0]["result"][0]["baseline"] == "muSPARSE 1.5.1"
    summary = benchmark._MUSA_CORE_CAPI_SUMMARY
    summary["result"]["scatter_f32_int"]["performance"]["status"] = "Failed"
    with pytest.raises(pytest.fail.Exception, match="returned Failed"):
        benchmark._musa_core_capi_details("scatter", tmp_path, {"scatter"})
    assert calls == ["build", ["scatter_f32_int"]]


def test_spgemm_csv_is_written_incrementally():
    # A rocSPARSE csrgemm page fault on DCU aborts the process with SIGABRT,
    # which no Python handler can intercept.  SpGEMM used to buffer every row
    # until the sweep ended, so the crash left an empty CSV and discarded the
    # matrices that had already succeeded.  Rows must reach disk per matrix.
    source = (PROJECT_ROOT / "tests" / "test_spgemm.py").read_text(encoding="utf-8")
    export = source.split("def run_all_dtypes_export_csv(", 1)[1].split("\ndef ", 1)[0]
    assert "on_entry=_emit" in export, "per-matrix CSV callback is not wired up"
    assert "handle.flush()" in source and "os.fsync(handle.fileno())" in source
    # the batch must not be buffered into a list that is only written at the end
    assert "rows.append(" not in export


def test_spgemm_records_the_item_in_flight_for_crash_attribution():
    source = (PROJECT_ROOT / "tests" / "test_spgemm.py").read_text(encoding="utf-8")
    assert "def _record_spgemm_inflight(" in source
    assert "def _clear_spgemm_inflight(" in source
    export = source.split("def run_all_dtypes_export_csv(", 1)[1].split("\ndef ", 1)[0]
    # written before the work starts, cleared only after a clean finish
    assert "_record_spgemm_inflight(" in export
    assert "_clear_spgemm_inflight(csv_path)" in export


def test_spgemm_matrix_worker_cli_is_registered():
    source = (PROJECT_ROOT / "tests" / "test_spgemm.py").read_text(encoding="utf-8")
    assert '"--_matrix-worker"' in source
    assert "if args._matrix_worker:" in source
    assert "_run_matrix_worker(args)" in source


@pytest.mark.parametrize(
    "backend", ["cuda", "rocm", "metax", "mthreads", "ascend", "iluvatar", "xpu", "gcu"]
)
def test_batch4_delivery_routes(monkeypatch, backend):
    import run_flagsparse_pytest as runner

    monkeypatch.setenv("FLAGSPARSE_BACKEND", backend)
    for op in ("spsv_csr", "spsv_coo"):
        assert runner._uses_generic_benchmark_script(op, delivery_only=True)
        assert runner.DELIVERY_BENCHMARK_ARGS[op] == (
            "--value-dtypes",
            "float32",
            "--index-dtypes",
            "int32",
            "--ops",
            "non",
        )
    for op in ("spmv_csc", "spmv_csr", "spmm_coo", "spmm_csr", "spmm_csc", "sddmm_csr"):
        if backend == "ascend":
            assert "--q4-variants" in runner.ASCEND_PERFORMANCE_COMMANDS[op]
        else:
            assert runner._uses_generic_benchmark_script(op, delivery_only=True)
        if backend in ("xpu", "gcu"):
            assert not runner._uses_generic_benchmark_script(op)


def test_spsv_delivery_records_both_latencies():
    import run_flagsparse_pytest as runner

    row = {
        "value_dtype": "float32",
        "FlagSparse_ms": "2.5",
        "CuPy/cuSPARSE_ms": "5",
        "FlagSparse_vs_CuPy/cuSPARSE_speedup": "2",
    }
    data = runner._flaggems_perf_data([row])
    detail = next(iter(data["float32"]["details"].values()))
    assert (detail["gems"], detail["base"], detail["speedup"]) == (2.5, 5, 2)
