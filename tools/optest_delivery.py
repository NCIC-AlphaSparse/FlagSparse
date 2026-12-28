# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Schedule delivery parents with optest and report their individual variants.

MUSA keeps optest's accuracy and Python fallback measurements, then overlays
the existing C API/muSPARSE delivery results using the split runner's baseline
priority.
"""

import json
import os
from contextlib import nullcontext
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from run_flagsparse_pytest import (
    ASCEND_ACCURACY_OPS,
    ASCEND_PER_MATRIX_PERFORMANCE_OPS,
    TIMEOUT_RETURN_CODE,
    _delivery_results,
    _flag_gems_dtype,
    _flaggems_perf_data,
    _operator_summary,
    run_accuracy,
)
from tools.delivery_variants import (
    load_delivery_matrices,
    load_delivery_variants,
    select_delivery_matrices,
)


def _read_parent_results(output_dir, parents, delivery_dir):
    for op, parent in parents.items():
        accuracy = dict(parent["accuracy"])
        if accuracy_file := accuracy.get("data_file"):
            accuracy["result_path"] = str(output_dir / accuracy_file)
        performance = parent["performance"]
        if (phase_file := delivery_dir / f"{op}.json").is_file():
            performance = json.loads(phase_file.read_text(encoding="utf-8"))
            performance["data_file"] = parent["performance"].get("data_file")
            if os.environ.get("FLAGSPARSE_BACKEND", "").strip().lower() == "ascend":
                for key, name in (
                    ("data_path", "performance.csv"),
                    ("stdout_log_path", "benchmark_stdout.log"),
                    ("stderr_log_path", "benchmark_stderr.log"),
                ):
                    source = performance.get(key)
                    if source and Path(source).is_file():
                        destination = output_dir / op / name
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        copyfile(source, destination)
                        performance[key] = str(destination)
        yield {"operator": op, "accuracy": accuracy, "performance": performance}


def _write_delivery_summary(
    optest, variants, delivery_dir, *, validate_performance=True
):
    output_dir = optest.CFG.output_dir
    summary_path = output_dir / "summary.json"
    parent_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    parents = parent_summary["result"]
    (output_dir / "parent_summary.json").write_text(
        json.dumps(parent_summary, indent=2), encoding="utf-8"
    )
    results = {}
    projected = _delivery_results(
        list(_read_parent_results(output_dir, parents, delivery_dir)), variants=variants
    )
    for variant in projected:
        entry = _operator_summary(variant)
        for phase in ("accuracy", "performance"):
            parent_phase = parents.get(variant["variant"]["operator"], {}).get(
                phase, {}
            )
            if entry[phase]["status"] == "NotFound" and parent_phase.get("status") in {
                "Timeout",
                "Error",
            }:
                entry[phase]["status"] = parent_phase["status"]
                entry[phase]["exit_code"] = parent_phase["exit_code"]
            if reason := variant[phase].get("reason"):
                entry[phase]["reason"] = reason
        performance = variant["performance"]
        entry["performance"].setdefault("data", {})
        if records := performance.get("records"):
            # Keep missing baselines null and give each delivered case its shape.
            selected_dtypes = performance.get("data", {})
            entry["performance"]["data"] = {
                _flag_gems_dtype(dtype): data
                for dtype, data in _flaggems_perf_data(records).items()
                if _flag_gems_dtype(dtype) in selected_dtypes
            }
        results[variant["operator"]] = entry

    summary = dict(parent_summary, result=results, total_ops=len(results))
    if scaled_baseline := json.loads(
        os.environ.get("FLAGSPARSE_OPTEST_SCALED_BASELINE", "null")
    ):
        summary["scaled_baseline"] = scaled_baseline
    for phase in ("accuracy", "performance"):
        summary[f"{phase}_counts"] = optest.count_op_statuses(results, phase)
    pending = summary_path.with_suffix(".tmp")
    pending.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pending.replace(summary_path)
    print(
        f"Delivery report: {len(results)} variants from {len(parents)} parent operators",
        flush=True,
    )

    failed = []
    for op, entry in results.items():
        accuracy, performance = entry["accuracy"], entry["performance"]
        measured = any(
            case.get("gems") is not None and case["gems"] > 0
            for dtype in performance["data"].values()
            for case in dtype["details"].values()
        )
        accuracy_failed = (
            accuracy["status"] != "Passed"
            or not accuracy["passed"]
            or accuracy["exit_code"]
        )
        performance_failed = validate_performance and (
            performance["status"] != "Passed"
            or performance["exit_code"]
            or not measured
        )
        if accuracy_failed or performance_failed:
            failed.append(op)
    if failed:
        print(
            f"Incomplete delivery results ({len(failed)}): {', '.join(failed)}",
            flush=True,
        )
    return int(bool(failed))


def _mthreads_capi_performance(optest, output_dir, benchmark_input):
    """Replace MUSA's Python speedups with the split runner's C API results."""
    from run_flagsparse_split_delivery import (
        configure_and_build_capi,
        merge_summaries,
        run_capi_benchmark,
    )

    root = Path(optest.ROOT)
    output_dir = Path(output_dir).resolve()
    benchmark_input = root / (benchmark_input or "tests/data")
    benchmark_dir = output_dir / "capi_performance"
    baseline = json.loads(
        os.environ.get("FLAGSPARSE_OPTEST_SCALED_BASELINE", "null")
    )
    args = SimpleNamespace(
        backend="mthreads",
        capi_build_dir="capi/build",
        skip_capi_build=False,
        musa_home=os.environ.get("MUSA_HOME"),
        # The established MUSA delivery profile gives each CTest family up to
        # 3600 seconds. Optest's default subprocess timeout is shorter.
        timeout=max(3600, int(optest.CFG.timeout)),
        benchmark_input=str(benchmark_input),
        gpus=str(optest.OPTS.gpus),
        strict=False,
    )

    print(
        "[optest/mthreads] building the C API and measuring delivery variants "
        "against muSPARSE",
        flush=True,
    )
    try:
        build_status = configure_and_build_capi(args)
    except SystemExit as exc:
        build_status = exc.code if isinstance(exc.code, int) else 1
    if build_status:
        _mark_capi_performance_error(
            optest,
            output_dir,
            f"C API configure/build exited {build_status}",
            build_status,
        )
        return build_status

    try:
        performance_status = run_capi_benchmark(
            args,
            benchmark_dir,
            variant_ids=[variant["id"] for variant in optest.CFG.delivery_variants],
        )
    except SystemExit as exc:
        performance_status = exc.code if isinstance(exc.code, int) else 1
    capi_summary = benchmark_dir / "summary.json"
    python_summary = output_dir / "summary.json"
    if not capi_summary.is_file():
        print(
            f"[optest/mthreads] C API summary was not produced at {capi_summary}",
            flush=True,
        )
        _mark_capi_performance_error(
            optest,
            output_dir,
            "C API benchmark did not produce a summary",
            performance_status or 1,
        )
        return performance_status or 1

    # Optest's HTML generator reads the environment fields directly under env.
    summary = json.loads(python_summary.read_text(encoding="utf-8"))
    with TemporaryDirectory(prefix="flagsparse-mthreads-merge-", dir=output_dir) as temp:
        merged_path = Path(temp) / "summary.json"
        merge_summaries(
            python_summary,
            capi_summary,
            merged_path,
            h800_reference=(baseline or {}).get("reference"),
            h800_card=(baseline or {}).get("card"),
            publish_reports=False,
        )
        merged = json.loads(merged_path.read_text(encoding="utf-8"))

    results = merged["result"]
    summary["result"] = results
    summary["sources"] = merged["sources"]
    summary["capi_performance_env"] = merged["env"]["capi_performance"]
    for entry in results.values():
        for performance_key in ("performance", "capi_performance"):
            performance = entry.get(performance_key)
            if not isinstance(performance, dict):
                continue
            source = performance.get("source", "capi")
            data_file = performance.get("data_file")
            if data_file and source == "capi":
                performance["data_file"] = str(Path("capi_performance") / data_file)
    summary["total_ops"] = len(results)
    summary["accuracy_counts"] = optest.count_op_statuses(results, "accuracy")
    summary["performance_counts"] = optest.count_op_statuses(results, "performance")
    if baseline:
        summary["scaled_baseline"] = baseline
    temporary = python_summary.with_suffix(".tmp")
    temporary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    temporary.replace(python_summary)

    incomplete = []
    for variant_id, entry in results.items():
        accuracy = entry.get("accuracy") or {}
        performance = entry.get("performance") or {}
        data = performance.get("data") or {}
        measured = any(
            isinstance(case, dict)
            and isinstance(case.get("gems"), (int, float))
            and case["gems"] > 0
            for dtype in data.values()
            for case in (dtype.get("details") or {}).values()
        )
        if (
            accuracy.get("status") != "Passed"
            or not accuracy.get("passed")
            or accuracy.get("exit_code")
            or performance.get("status") not in {"Passed", "NoBaseline"}
            or performance.get("exit_code")
            or not measured
        ):
            incomplete.append(variant_id)
    if incomplete:
        print(
            f"[optest/mthreads] incomplete delivery variants ({len(incomplete)}): "
            + ", ".join(incomplete),
            flush=True,
        )
    return performance_status or int(bool(incomplete))


def _mark_capi_performance_error(optest, output_dir, reason, exit_code):
    """Keep the report explicit when C API performance could not be collected."""
    summary_path = Path(output_dir) / "summary.json"
    if not summary_path.is_file():
        return
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for entry in (summary.get("result") or {}).values():
        entry["python_performance"] = entry.get("performance", {})
        entry["performance"] = {
            "status": "Error",
            "exit_code": exit_code,
            "duration": 0,
            "data": {},
            "reason": reason,
        }
    results = summary.get("result") or {}
    summary["performance_counts"] = optest.count_op_statuses(results, "performance")
    temporary = summary_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    temporary.replace(summary_path)


def _ascend_accuracy_adapter(optest):
    """Run native Ascend probes with Optest's scheduling and reporting."""
    default_accuracy = optest.run_accuracy_q

    def accuracy(gpu_id, op):
        if op not in ASCEND_ACCURACY_OPS:
            return default_accuracy(gpu_id, op)

        op_dir = optest.CFG.output_dir / op
        op_dir.mkdir(parents=True, exist_ok=True)
        phase = run_accuracy(
            project_root=optest.ROOT,
            op=op,
            gpu_id=gpu_id,
            marker=optest.op_marker(op),
            mode="quick" if optest.CFG.quick else "normal",
            op_dir=op_dir,
            extra_pytest_args=[],
            timeout=optest.CFG.timeout,
            delivery_only=True,
        )
        result_file = op_dir / "accuracy_result.json"
        timed_out = (
            phase["returncode"] == TIMEOUT_RETURN_CODE or phase["status"] == "TIMEOUT"
        )
        if timed_out or not result_file.is_file():
            result = {
                "status": "Timeout" if timed_out else "Error",
                "total": 0,
                "passed": 0,
                "failed": 0,
                "skipped": 0,
                "errors": int(not timed_out),
            }
            data_file = None
        else:
            result = optest.parse_accuracy_data(result_file)
            data_file = str(result_file.relative_to(optest.CFG.output_dir))
        return dict(
            result,
            exit_code=optest.TIMEOUT if timed_out else phase["returncode"],
            duration=phase["duration"],
            data_file=data_file,
        )

    return patch.object(optest, "run_accuracy_q", accuracy)


def _ascend_benchmark_timeout_adapter(optest):
    """Apply Optest's timeout per matrix for Ascend's matrix-isolated benchmarks."""
    run_cmd = optest.run_cmd

    def run_with_matrix_timeout(op, cmd, **kwargs):
        if (
            kwargs.get("flavor") == "performance"
            and op in ASCEND_PER_MATRIX_PERFORMANCE_OPS
        ):
            matrix_dir = Path(os.environ["FLAGSPARSE_OPTEST_BENCHMARK_INPUT"])
            matrix_count = sum(1 for _ in matrix_dir.glob("*.mtx"))
            timeout = kwargs["timeout"]
            if matrix_count and timeout > 0:
                kwargs["env"] = dict(
                    kwargs["env"], FLAGSPARSE_OPTEST_MATRIX_TIMEOUT=str(timeout)
                )
                kwargs["timeout"] = matrix_count * (timeout + 30) + 120
        return run_cmd(op, cmd, **kwargs)

    return patch.object(optest, "run_cmd", run_with_matrix_timeout)


def run_delivery(optest, benchmark_input):
    """Use optest's selectors for variants and its subprocesses for parents."""
    selected = []
    select_ops = optest.get_ops_to_test

    with TemporaryDirectory(prefix="flagsparse-optest-delivery-") as temp:
        delivery_dir = Path(temp)

        def select_parent_ops():
            root = optest.ROOT
            manifest = root / "conf" / "operators.yaml"
            variants = {
                variant["id"]: variant for variant in load_delivery_variants(manifest)
            }
            catalog = {op["id"]: op for op in optest.get_ops_from_inventory()}
            delivery_catalog = [
                dict(catalog[variant["operator"]], id=variant["id"])
                for variant in variants.values()
            ]
            with patch.object(
                optest, "get_ops_from_inventory", return_value=delivery_catalog
            ):
                ids = select_ops()
            unknown = set(ids) - variants.keys()
            if unknown:
                raise optest.OperatorSelectionError(
                    f"Unknown delivery variant IDs: {', '.join(sorted(unknown))}"
                )
            selected.extend(variants[op] for op in ids)
            parents = list(dict.fromkeys(variant["operator"] for variant in selected))
            optest.CFG.all_op_ids = set(catalog)
            optest.CFG.skip_cpu_tests = [
                op for op in parents if "NoCPU" in catalog[op]["labels"]
            ]

            source = root / (benchmark_input or "tests/data")
            if not source.exists():
                raise optest.OperatorSelectionError(
                    f"Benchmark input does not exist: {source}"
                )
            input_path, note = select_delivery_matrices(
                source, delivery_dir / "matrices", load_delivery_matrices(manifest)
            )
            print(
                f"Scheduling {len(selected)} delivery variants through {len(parents)} parents",
                flush=True,
            )
            print(
                f"Delivery matrix input: {input_path}" + (f" ({note})" if note else ""),
                flush=True,
            )
            os.environ.update(
                FLAGSPARSE_OPTEST_DELIVERY_DIR=str(delivery_dir),
                FLAGSPARSE_OPTEST_BENCHMARK_INPUT=str(input_path),
            )
            optest.CFG.delivery_variants = list(selected)
            if (
                ascend
                and input_path.is_dir()
                and set(parents) & ASCEND_PER_MATRIX_PERFORMANCE_OPS
            ):
                print(
                    f"Ascend matrix-isolated benchmarks: {optest.CFG.timeout}s per matrix",
                    flush=True,
                )
            return parents

        ascend = os.environ.get("FLAGSPARSE_BACKEND") == "ascend"
        mthreads = os.environ.get("FLAGSPARSE_BACKEND") == "mthreads"
        with (
            patch.dict(os.environ),
            patch.object(optest, "get_ops_to_test", select_parent_ops),
            _ascend_accuracy_adapter(optest) if ascend else nullcontext(),
            _ascend_benchmark_timeout_adapter(optest) if ascend else nullcontext(),
        ):
            status = optest.main()
        if status:
            return status
        summary_status = _write_delivery_summary(
            optest,
            selected,
            delivery_dir,
            validate_performance=not mthreads,
        )
        if mthreads:
            # C API performance is authoritative on MUSA. The Python benchmark
            # output remains available as a fallback for variants the C API
            # cannot measure, matching run_flagsparse_split_delivery.py.
            return _mthreads_capi_performance(
                optest, optest.CFG.output_dir, benchmark_input
            )
        return summary_status
