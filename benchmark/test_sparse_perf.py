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

"""Core performance cases run by FlagOS optest."""

import json
import math
import os
import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest

from run_flagsparse_pytest import (
    ASCEND_PYTORCH_PERFORMANCE_OPS,
    DELIVERY_BENCHMARK_ARGS,
    PERFORMANCE_COMMANDS,
    PROBE_ONLY_BACKENDS,
    XPU_BASELINE_OPS,
    _detail_shape,
    _performance_row_status_is_usable,
    _uses_generic_benchmark_script,
    run_performance,
)
from tools.delivery_variants import load_delivery_variants

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORE_MATRIX = PROJECT_ROOT / "tests" / "data" / "wave.mtx"
MUSA_CORE_CAPI_VARIANTS = {
    "gather": "gather_f32_int",
    "scatter": "scatter_f32_int",
    "spmv_csr": "spmv_csr_f32_int_non",
    "spmv_coo": "spmv_coo_f32_int_non",
    "spmm_csr": "spmm_csr_f32_int_non_non_row",
    "spmm_coo": "spmm_coo_f32_int_non_non_row",
    "sddmm_csr": "sddmm_csr_f32_int_non_non_row",
    "axpby": "axpby_f32_int",
    "spvv": "spvv_f32_int_non",
    "spmv_csc": "spmv_csc_f32_int_non",
    "spmm_csc": "spmm_csc_f32_int_non_non_row",
    "spgemm_csr": "spgemm_csr_f32_int_non_non",
    "gemvi": "gemvi_f32_int_non",
    "spsv_csr": "spsv_csr_f32_int_non",
    "spsv_coo": "spsv_coo_f32_int_non",
    "geam_csr": "geam_csr_f32_int",
}
_MUSA_CORE_CAPI_SUMMARY = None
_MUSA_CORE_CAPI_ERROR = None
_FP32 = ["--dtypes", "float32"]
_FP32_INT32 = [*_FP32, "--index-dtypes", "int32"]
_FP32_NON = [*_FP32_INT32, "--ops", "non"]
_INDEX_CASE = [
    "--cases",
    "32768:1024",
    "--value-dtypes",
    "float32",
    "--index-dtypes",
    "int32",
]
_VECTOR_CASE = ["--cases", "32768:1024", "--value-dtypes", "float32"]
CORE_ARGS = {
    "gather": _INDEX_CASE,
    "scatter": _INDEX_CASE,
    "axpby": _VECTOR_CASE,
    "spvv": _VECTOR_CASE,
    "gemvi": ["--cases", "512:512:128", "--variants", "float32:non"],
    "spsv_csr": list(DELIVERY_BENCHMARK_ARGS["spsv_csr"]),
    "spsv_coo": list(DELIVERY_BENCHMARK_ARGS["spsv_coo"]),
    "geam_csr": [],
    "spmv_csr": _FP32_NON,
    "spmv_coo": _FP32_NON,
    "spmv_csc": _FP32_NON,
    "spmv_sell": _FP32,
    "spmm_csr": _FP32_NON,
    "spmm_coo": [
        *_FP32_INT32,
        "--op",
        "non",
        "--skip-api-checks",
        "--skip-coo-coverage",
    ],
    "spmm_csc": _FP32_NON,
    "spgemm_csr": [*_FP32, "--skip-api-checks"],
    "sddmm_csr": ["--dtype", "float32", "--k", "32", "--skip-api-checks"],
}

pytestmark = pytest.mark.performance
DELIVERY_DIR = os.environ.get("FLAGSPARSE_OPTEST_DELIVERY_DIR")


def _benchmark_cases():
    parents = dict.fromkeys(variant["operator"] for variant in load_delivery_variants())
    if DELIVERY_DIR:
        return [pytest.param(op, marks=getattr(pytest.mark, op)) for op in parents]
    aliases = {"spmv_csr": pytest.mark.spmv_perf, "spmm_csr": pytest.mark.spmm_perf}
    cases = []
    for op in parents:
        marks = [getattr(pytest.mark, op)]
        if op in aliases:
            marks.append(aliases[op])
        cases.append(pytest.param(op, marks=marks))
    return cases


def _core_matrix(tmp_path):
    """A bounded, reproducible square matrix with a nonzero diagonal (512 x 512)."""
    n = 512
    path = tmp_path / "core_512.mtx"
    with path.open("w", encoding="ascii") as handle:
        handle.write(
            f"%%MatrixMarket matrix coordinate real general\n{n} {n} {8 * n}\n"
        )
        for row in range(n):
            for offset in (0, -1, -2, -7, 1, 2, 7, 16):
                value = 4.0 if offset == 0 else 0.125
                handle.write(f"{row + 1} {(row + offset) % n + 1} {value}\n")
    return path


def _core_command(op, backend, tmp_path):
    """Use each backend's measured route and a small matrix or synthetic case."""
    template = PERFORMANCE_COMMANDS[op]
    generic = _uses_generic_benchmark_script(op)
    if not generic and (
        backend in PROBE_ONLY_BACKENDS
        or (backend == "xpu" and op not in XPU_BASELINE_OPS)
        or (
            backend == "ascend"
            and op not in ASCEND_PYTORCH_PERFORMANCE_OPS
        )
    ):
        pytest.skip(
            f"No measured performance baseline is configured for {op} on {backend}"
        )
    if generic:
        benchmark_input = None
        if "{input}" in template:
            scaled_sell = (
                backend == "mthreads"
                and op == "spmv_sell"
                and json.loads(
                    os.environ.get("FLAGSPARSE_OPTEST_SCALED_BASELINE", "null")
                )
            )
            benchmark_input = (
                CORE_MATRIX
                if op in ("spmv_csr", "spmm_csr") or scaled_sell
                else _core_matrix(tmp_path)
            )
        return template, benchmark_input, list(CORE_ARGS[op])
    # The device-specific measured scripts use different flags and always take
    # a matrix file in their command template, including gather and scatter.
    args = list(_FP32)
    if backend == "ascend":
        args.extend(("--q4-variants", ""))
    matrix = CORE_MATRIX if op in ("spmv_csr", "spmm_csr") else _core_matrix(tmp_path)
    return template, matrix, args


def _positive(value):
    return isinstance(value, (float, int)) and math.isfinite(value) and value > 0


def _core_details(op, details, backend):
    """Record only successful, comparable measurements in the standard entry."""
    if not any(group["result"] for group in details):
        pytest.fail(f"{op} benchmark emitted no case records")
    result = []
    for group in details:
        seen = set()
        rows = []
        for index, row in enumerate(group["result"]):
            status = str(row.get("status") or row.get("matrix_status") or "").upper()
            if status in {"FAIL", "FAILED", "ERROR", "MISMATCH", "TRITON_COMPILE"}:
                pytest.fail(
                    f"{op} benchmark case {row['shape_detail']} returned {status}"
                )
            if not _performance_row_status_is_usable(row):
                continue
            if not all(
                _positive(row.get(key))
                for key in ("latency", "latency_base", "speedup")
            ):
                continue
            row["shape_detail"] = _detail_shape(row, index, seen)
            rows.append(row)
        if rows:
            recorded = {**group, "result": rows}
            if len(rows) < len(group["result"]):
                recorded["native_baseline_skip_reason"] = (
                    "Some core cases lack a valid local performance comparison"
                )
            result.append(recorded)
    if not result:
        pytest.skip(
            f"No comparable measured performance baseline for {op} on {backend}"
        )
    return result


def _musa_core_capi_details(op, tmp_path, selected_ops):
    """Measure the selected core C API variants once and return one parent's rows."""
    variant_id = MUSA_CORE_CAPI_VARIANTS.get(op)
    if variant_id is None:
        return None
    global _MUSA_CORE_CAPI_SUMMARY, _MUSA_CORE_CAPI_ERROR
    if _MUSA_CORE_CAPI_SUMMARY is None and _MUSA_CORE_CAPI_ERROR is None:
        from run_flagsparse_split_delivery import (
            configure_and_build_capi,
            run_capi_benchmark,
        )

        output_dir = tmp_path.parent / "musa_core_capi"
        matrix_dir = output_dir / "matrices"
        bench_dir = output_dir / "capi_performance"
        matrix_dir.mkdir(parents=True, exist_ok=True)
        wave_link = matrix_dir / CORE_MATRIX.name
        if not wave_link.exists():
            wave_link.symlink_to(CORE_MATRIX.resolve())
        args = SimpleNamespace(
            backend="mthreads",
            capi_build_dir="capi/build",
            skip_capi_build=False,
            musa_home=os.environ.get("MUSA_HOME"),
            timeout=max(3600, int(os.environ.get("FLAGSPARSE_OPTEST_TIMEOUT", "0"))),
            benchmark_input=str(matrix_dir),
            gpus=os.environ.get("FLAGSPARSE_OPTEST_GPUS")
            or os.environ.get("MUSA_VISIBLE_DEVICES", "0"),
            strict=False,
        )
        try:
            status = configure_and_build_capi(args)
            if status:
                _MUSA_CORE_CAPI_ERROR = f"C API configure/build exited {status}"
            else:
                status = run_capi_benchmark(
                    args,
                    bench_dir,
                    variant_ids=[
                        variant
                        for parent, variant in MUSA_CORE_CAPI_VARIANTS.items()
                        if parent in selected_ops
                    ],
                )
                if status:
                    _MUSA_CORE_CAPI_ERROR = f"C API core benchmark exited {status}"
                else:
                    _MUSA_CORE_CAPI_SUMMARY = json.loads(
                        (bench_dir / "summary.json").read_text(encoding="utf-8")
                    )
        except (Exception, SystemExit) as exc:
            _MUSA_CORE_CAPI_ERROR = f"C API core benchmark failed: {exc}"

    if _MUSA_CORE_CAPI_ERROR:
        pytest.fail(_MUSA_CORE_CAPI_ERROR)

    entry = (_MUSA_CORE_CAPI_SUMMARY.get("result") or {}).get(variant_id) or {}
    performance = entry.get("performance") or {}
    status = performance.get("status")
    if status in ("NoBaseline", "Skipped"):
        return None
    if status != "Passed":
        pytest.fail(
            f"MUSA C API core variant {variant_id} returned {status or 'no result'}"
        )

    details = []
    for dtype, group in (performance.get("data") or {}).items():
        rows = []
        for shape, case in (group.get("details") or {}).items():
            latency = case.get("gems")
            baseline = case.get("base")
            speedup = case.get("speedup")
            if not all(_positive(value) for value in (latency, baseline, speedup)):
                continue
            rows.append(
                {
                    "shape_detail": shape,
                    "latency": latency,
                    "latency_base": baseline,
                    "speedup": speedup,
                    "baseline": "muSPARSE 1.5.1",
                    "status": "PASS",
                    "variant": variant_id,
                }
            )
        if rows:
            details.append({"dtype": dtype, "result": rows})
    return details or None


@pytest.mark.parametrize("op", _benchmark_cases())
def test_core_performance(op, tmp_path, record_benchmark, monkeypatch, request):
    import run_flagsparse_pytest as runner
    from flagsparse.sparse_operations import _common as runtime

    if not runtime._accel_module().is_available():
        pytest.skip("An accelerator is required for FlagSparse performance tests")
    if not DELIVERY_DIR and (fallback := runtime._accel_fallback_reason()):
        pytest.skip(fallback)
    backend = runtime._backend_name()
    monkeypatch.setenv("FLAGSPARSE_BACKEND", backend)
    monkeypatch.setattr(
        runner,
        "_SCALED_BASELINE",
        json.loads(os.environ.get("FLAGSPARSE_OPTEST_SCALED_BASELINE", "null")),
    )
    if backend == "mthreads" and not DELIVERY_DIR:
        selected_ops = {
            item.callspec.params["op"]
            for item in request.session.items
            if getattr(item, "function", None) is test_core_performance
        }
        details = _musa_core_capi_details(op, tmp_path, selected_ops)
        if details:
            record_benchmark(details)
            return
        if op != "spmv_sell" or not runner._SCALED_BASELINE:
            pytest.skip(
                f"No matching MUSA C API core variant and muSPARSE baseline for {op}"
            )
    if DELIVERY_DIR:
        template = PERFORMANCE_COMMANDS[op]
        benchmark_input = Path(os.environ["FLAGSPARSE_OPTEST_BENCHMARK_INPUT"])
        extra_args = (
            list(DELIVERY_BENCHMARK_ARGS.get(op, ()))
            if _uses_generic_benchmark_script(op, delivery_only=True)
            else []
        )
        if backend == "iluvatar":
            from run_flagsparse_delivery import PROFILES

            for setting in PROFILES[backend].op_benchmark_args:
                operator, _, arguments = setting.partition("=")
                if operator == op:
                    extra_args.extend(shlex.split(arguments))
        timeout = int(os.environ.get("FLAGSPARSE_OPTEST_MATRIX_TIMEOUT", "0"))
    else:
        monkeypatch.setenv("FLAGSPARSE_OPTEST_CORE_ONLY", "1")
        template, benchmark_input, extra_args = _core_command(op, backend, tmp_path)
        timeout = 300
    result = run_performance(
        project_root=PROJECT_ROOT,
        op=op,
        gpu_id=None,
        template=template,
        op_dir=tmp_path,
        benchmark_input=benchmark_input,
        warmup=5,
        iters=20,
        extra_args=extra_args,
        timeout=timeout,
        delivery_only=bool(DELIVERY_DIR),
    )
    if DELIVERY_DIR:
        (Path(DELIVERY_DIR) / f"{op}.json").write_text(
            json.dumps(result, default=str), encoding="utf-8"
        )
    status = result["status"].upper()
    if status in {"SKIP", "SKIPPED", "NOT_CONFIGURED"}:
        pytest.skip(result.get("reason") or f"{op} is unavailable on {backend}")
    if status not in {"PASS", "PASSED"} or result.get("csv_parse_error"):
        logs = "\n".join(
            path.read_text(errors="replace")[-3000:]
            for path in tmp_path.glob("performance_*.log")
        )
        pytest.fail(
            f"{op} benchmark returned {status}: {result.get('csv_parse_error', '')}\n{logs}"
        )

    raw_report = json.loads((tmp_path / "performance_result.json").read_text())
    details = raw_report[op]["details"]
    if not DELIVERY_DIR:
        record_benchmark(_core_details(op, details, backend))
        return
    for group in details:
        for row in group["result"]:
            if variant := row.get("variant"):
                row["shape_detail"] += f"|variant={variant}"
            if row["speedup"] is None:
                group["native_baseline_skip_reason"] = (
                    "Some cases lack a local baseline"
                )
    assert any(
        row["latency"] is not None and row["latency"] > 0
        for group in details
        for row in group["result"]
    ), f"{op} recorded no measurements"
    record_benchmark(details)
