#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Run the delivery report (the variants in conf/operators.yaml) with accuracy
from pytest and performance from the C API.

Why split: on a backend with no Python-side vendor sparse library -- MUSA is
the first case, torch.sparse has no working matmul there, see
docs/MUSA.md section 3 -- run_flagsparse_pytest.py's own ``--phase
performance`` has nothing to compute a speedup against; every row's baseline
column is empty by construction (see
flagsparse.sparse_operations._common._mthreads_vendor_sparse_library()).  The
C API side has its own vendor baseline
(capi/ctest/baseline/<backend>/baseline.cpp, muSPARSE on MUSA) and its own
delivery projection (capi/tools/write_summary.py, same summary.json schema),
so performance is more honest to source there instead.  Accuracy stays on the
Python side: it is the larger, more exercised suite (see
modified/<BACKEND>.md) and already defaults to a CPU/SciPy reference on
non-CUDA backends
(flagsparse.sparse_operations._common._use_scipy_accuracy_reference()).

Flag names match run_flagsparse_pytest.py wherever the same concept applies
(--mode, --gpus, --results-dir, --benchmark-input, --timeout, --strict), so a
runbook written against one transfers to the other.  ``--benchmark-warmup``/
``--benchmark-iters`` are deliberately NOT exposed here: the C API benchmark
harness hardcodes its own warmup/iters (capi/ctest/common.hpp: kWarmup=10,
kIters=100) with no env/CLI override, so a flag that implied control over it
would be misleading.

This always runs the full delivery set on both sides (no --ops/--delivery-only):
narrowing one side without the other would produce a report where the two halves
cover different variants, and prompt.md's rule against trimming the delivery list
to dodge a failing operator applies here too. "The full delivery set" is the
registry's, on both sides: the pytest half runs the registry's parent operators
(--delivery-only), and the C API half runs only the benchmark binaries that own a
delivery variant (capi/tools/gen_variants.py's benchmark_families), restricted by
FLAGSPARSE_BENCH_VARIANTS to the entries tagged with a delivery variant id, each
measured once in the configuration its id names. SpSV runs only its two FP32
non-transposed variants. SpSM remains excluded. A delivery variant this C API does not implement still gets a row, saying
not_supported, instead of being silently absent.

Run from the repository root:

    python3 run_flagsparse_split_delivery.py \\
        --mode normal --benchmark-input /root/gcx/matrix \\
        --timeout 3600 --results-dir pytest_results_mthreads_split_20260917

Produces, same as run_flagsparse_pytest.py's own delivery run:
    <results-dir>/summary.json              accuracy only, from pytest
    <capi-bench-out>/summary.json           performance only, from the C API
    <results-dir>/summary_split.json        merged: accuracy from the first,
                                             performance from the second

A variant the C API did not measure at all (no row, or only not_supported rows)
takes the Python half's performance instead, marked ``source: python`` -- see
fill_unmeasured_from_python. The Python half measures performance only under
--h800-reference, so without it those variants stay NotFound.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

from tools.delivery_variants import (
    cleanup_delivery_matrices,
    load_delivery_variants,
    select_delivery_matrices,
)

PROJECT_ROOT = Path(__file__).resolve().parent
CAPI_SRC_DIR = PROJECT_ROOT / "capi"

# The pytest side's FLAGSPARSE_BACKEND env var and the C API's -DBACKEND=
# cmake cache variable (capi/CMakeLists.txt:23) spell the same backend
# differently -- see capi/ctest/CMakeLists.txt's FLAGSPARSE_CTEST_PROFILE
# table for the authoritative pairing. Extend this when adding a backend here.
CAPI_BACKEND_BY_PYTEST_BACKEND = {
    "mthreads": "MUSA",
    "rocm": "ROCM",
    "metax": "MACA",
    "cuda": "CUDA",
    "ascend": "NPU",
    "xpu": "XPU",
    "iluvatar": "IX",
}

# The variable each backend's runtime reads to pick the C API's device: the
# runtime's own name (MUSA_VISIBLE_DEVICES for the MUSA runtime, not yet checked
# with more than one card on the S5000). Any other backend keeps whatever the
# caller exported.
CAPI_DEVICE_MASK_BY_PYTEST_BACKEND = {
    "mthreads": "MUSA_VISIBLE_DEVICES",
    "cuda": "CUDA_VISIBLE_DEVICES",
    "iluvatar": "CUDA_VISIBLE_DEVICES",
}


def capi_device_env(backend: str, gpus: str) -> dict[str, str]:
    """The device mask for the C API half: the FIRST card of --gpus.

    ctest runs the benchmark families one after another in one build tree, so the
    C API half uses a single card; the pytest half spreads its operators over all
    of --gpus. Without this the C API ran on device 0 whatever --gpus said, i.e.
    on a card the caller had not asked for.
    """
    first = next((item.strip() for item in gpus.split(",") if item.strip()), "0")
    key = CAPI_DEVICE_MASK_BY_PYTEST_BACKEND.get(backend)
    return {key: first} if key else {}


# --h800-reference: the card each backend's C API run is rescaled to (the keys of
# tools/baseline_bound.py's VENDOR_BANDWIDTH_GBS). --vendor-card overrides it.
H800_CARD_BY_PYTEST_BACKEND = {
    "mthreads": "musa-s5000",
    "rocm": "dcu-bw1000",
    "metax": "maca-c550",
    "ascend": "ascend-910b",
    "iluvatar": "iluvatar-biv150",
}


def log(message: str) -> None:
    print(f"[run_flagsparse_split_delivery] {message}", flush=True)


def run(cmd: list[str], *, env: dict[str, str] | None = None, check: bool = False) -> int:
    log("+ " + " ".join(str(part) for part in cmd))
    proc = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env)
    if proc.returncode != 0:
        log(f"exit code {proc.returncode}")
        if check:
            raise SystemExit(proc.returncode)
    return proc.returncode


def run_pytest_accuracy(args: argparse.Namespace, results_dir: Path) -> int:
    """Delivery-variant accuracy via run_flagsparse_pytest.py; SciPy reference on
    non-CUDA backends is that script's own default, not something this
    wrapper sets."""
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "run_flagsparse_pytest.py"),
        "--phase", "both" if args.h800_reference else "accuracy",
        "--mode", args.mode,
        "--delivery-only",
        "--gpus", args.gpus,
        "--results-dir", str(results_dir),
    ]
    if args.h800_reference:
        # The Python half also measures FlagSparse, in the SAME harness and sizes as
        # the H800 reference (q4 bench N/K=32, the vector ops' synthetic sizes), so a
        # variant the vendor library cannot measure gets a like-for-like scaled
        # baseline -- the C API's own sizes (SpMM n=8 on MUSA, SDDMM k=16/64) have
        # no H800 counterpart. See merge_summaries for which half wins.
        cmd += [
            "--benchmark-input", str(args.benchmark_input),
            "--h800-reference", str(args.h800_reference),
        ]
        if args.h800_card:
            cmd += ["--vendor-card", args.h800_card]
    if args.timeout:
        cmd += ["--timeout", str(args.timeout)]
    if args.strict:
        cmd.append("--strict")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    env["FLAGSPARSE_BACKEND"] = args.backend
    return run(cmd, env=env)


def configure_and_build_capi(args: argparse.Namespace) -> int:
    if args.skip_capi_build:
        log(f"--skip-capi-build: not touching {args.capi_build_dir}")
        return 0
    capi_backend = CAPI_BACKEND_BY_PYTEST_BACKEND.get(args.backend, args.backend.upper())
    cmake_cmd = [
        "cmake", "-S", str(CAPI_SRC_DIR), "-B", str(PROJECT_ROOT / args.capi_build_dir),
        "-G", "Ninja",
        f"-DBACKEND={capi_backend}",
        "-DCMAKE_BUILD_TYPE=Release",
    ]
    if args.musa_home:
        cmake_cmd.append(f"-DMUSA_HOME={args.musa_home}")
    # 900s (the CMake default) is enough for the synthetic corpus but not for
    # --benchmark-input pointed at a real matrix directory; see
    # capi/ctest/CMakeLists.txt's FLAGSPARSE_CTEST_TIMEOUT and
    # modified/MUSA.md section 10. --timeout 0 (disabled) leaves the cached
    # default alone rather than passing a literal 0 through to ctest.
    if args.timeout:
        cmake_cmd.append(f"-DFLAGSPARSE_CTEST_TIMEOUT={args.timeout}")
    rc = run(cmake_cmd, check=True)
    if rc != 0:
        return rc
    return run(["cmake", "--build", str(PROJECT_ROOT / args.capi_build_dir), "-j"], check=True)


def delivery_ctest_regex(variant_ids=None) -> tuple[str, list[str]]:
    """The `ctest -R` pattern for the benchmark binaries that carry delivery
    variants, and the families it names.

    ctest names its cases `<phase>.<family>` (capi/ctest/CMakeLists.txt), so
    `benchmark` alone -- what this ran before -- launched every family, delivered
    or not. The families come from the same manifest, through the same function,
    that generates the variant registry the benchmarks sweep
    (capi/tools/gen_variants.py), so the two cannot disagree about which family
    owns which operator.
    """
    import importlib.util

    import yaml

    spec = importlib.util.spec_from_file_location(
        "_capi_gen_variants", CAPI_SRC_DIR / "tools" / "gen_variants.py"
    )
    gen_variants = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen_variants)
    manifest = yaml.safe_load(
        (CAPI_SRC_DIR / "conf" / "operators.yaml").read_text(encoding="utf-8")
    )
    families = gen_variants.benchmark_families(manifest, "delivery")
    if variant_ids is not None:
        selected = set(variant_ids)
        registered = {v["id"]: v for v in load_delivery_variants()}
        unknown = selected - registered.keys()
        if unknown:
            raise SystemExit(
                "unknown delivery variant ids: " + ", ".join(sorted(unknown))
            )
        selected_ops = {
            registered[variant_id]["operator"].split("_", 1)[0]
            for variant_id in selected
        }
        families = sorted(set(families) & selected_ops)
    if not families:
        raise SystemExit(
            "capi/conf/operators.yaml marks no operator `reporting: delivery`"
        )
    return r"^benchmark\.(" + "|".join(families) + r")$", families


def run_capi_benchmark(
    args: argparse.Namespace, bench_out: Path, *, variant_ids=None
) -> int:
    """Delivery-variant performance via `ctest -R benchmark.<family>`, vendor baseline
    (muSPARSE on MUSA -- capi/ctest/baseline/<backend>/baseline.cpp), then
    project onto the delivery list the same way capi/docs/MUSA.md's own
    recipe does (tools/write_summary.py + tools/check_manifest.py)."""
    bench_out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    delivery_matrix_dir = bench_out.resolve().parent / "delivery_matrices"
    matrix_dir, note = select_delivery_matrices(
        Path(args.benchmark_input).resolve(), delivery_matrix_dir
    )
    print(
        f"delivery matrices: {matrix_dir}"
        if note is None
        else f"delivery matrix filter NOT applied: {note}",
        flush=True,
    )
    env["FLAGSPARSE_MATRIX_DIR"] = str(matrix_dir)
    env["FLAGSPARSE_BENCH_OUT"] = str(bench_out.resolve())
    device_env = capi_device_env(args.backend, args.gpus)
    env.update(device_env)
    for key, value in device_env.items():
        print(f"C API device: {key}={value} (first card of --gpus {args.gpus})", flush=True)
    # Only the entries tagged with a delivery variant id run, each in the exact
    # configuration its id names; the ordinary per-dtype sweep rows would measure
    # the same kernels a second time under the benchmark's default layout/op.
    selected_variants = (
        [variant["id"] for variant in load_delivery_variants()]
        if variant_ids is None
        else list(dict.fromkeys(variant_ids))
    )
    env["FLAGSPARSE_BENCH_VARIANTS"] = ",".join(selected_variants)
    pattern, families = delivery_ctest_regex(selected_variants)
    print(f"ctest: running the delivery benchmark families {families}", flush=True)
    rc = run(
        ["ctest", "--test-dir", str(PROJECT_ROOT / args.capi_build_dir),
         "-R", pattern, "--output-on-failure"],
        env=env,
    )
    if args.backend == "mthreads":
        from tools.musa_pytorch_baseline import VARIANTS

        if VARIANTS.keys() & set(selected_variants):
            run([sys.executable, "-m", "tools.musa_pytorch_baseline",
                 str(bench_out.resolve()), str(matrix_dir)], env=env)
    run([sys.executable, str(CAPI_SRC_DIR / "tools" / "write_summary.py"),
         "--bench-dir", str(bench_out), "--out", str(bench_out)])
    all_variants = {variant["id"] for variant in load_delivery_variants()}
    if set(selected_variants) == all_variants:
        check_manifest_cmd = [
            sys.executable, str(CAPI_SRC_DIR / "tools" / "check_manifest.py"),
            "--bench-dir", str(bench_out),
            # Only the delivery families were launched (delivery_ctest_regex), so the
            # retained variants of the others have no rows by design.
            "--scope", "delivery",
        ]
        if args.strict:
            check_manifest_cmd.append("--strict")
        run(check_manifest_cmd)
    else:
        log(
            f"selected {len(selected_variants)} delivery variants; "
            "full-manifest coverage check skipped"
        )
        summary_path = bench_out / "summary.json"
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            result = summary.get("result") or {}
            summary["result"] = {
                variant_id: result[variant_id]
                for variant_id in selected_variants
                if variant_id in result
            }
            summary_path.write_text(
                json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
            )
    # Only ours to remove when the filter actually built it; otherwise matrix_dir
    # is the caller's own corpus directory.
    if note is None:
        cleanup_delivery_matrices(delivery_matrix_dir)
    return rc



# Mirrors run_flagsparse_pytest.write_summary()'s header list so the merged CSV
# keeps the same columns a single-runner delivery produces.
_SUMMARY_CSV_HEADERS = (
    "operator", "gpu", "phase", "status", "configured", "passed", "failed",
    "skipped", "errors", "total", "exit_code", "returncode", "duration",
    "duration_sec", "row_count", "speedup", "data_file", "log_path",
    "stdout_log_path", "stderr_log_path", "data_path", "reason", "command",
)

def _has_speedup(performance: object) -> bool:
    data = performance.get("data") if isinstance(performance, dict) else None
    return isinstance(data, dict) and any(
        isinstance(d, dict) and (d.get("speedup") or 0) > 0 for d in data.values()
    )


# Python-side performance statuses that are not a measurement either.
_UNMEASURED_PERFORMANCE = ("NotFound", "NOT_CONFIGURED")


def _capi_did_not_measure(performance: object) -> bool:
    """The C API has no timing for this variant at all.

    ``NotFound``: no benchmark row (capi/tools/write_summary.py writes it for every
    registered variant the run never reached, e.g. a ``capi: false`` one).
    ``Skipped`` with no per-matrix details: rows exist, but none ran -- all
    ``not_supported`` -- since write_summary.py fills ``details`` from ``ok`` rows only.
    A ``Skipped`` entry with details was measured and is left alone.
    """
    if not isinstance(performance, dict):
        return False
    status = performance.get("status")
    if status in _UNMEASURED_PERFORMANCE:
        return True
    if status != "Skipped":
        return False
    data = performance.get("data")
    return not (
        isinstance(data, dict)
        and any(isinstance(d, dict) and d.get("details") for d in data.values())
    )


def fill_unmeasured_from_python(merged_result: dict, py_result: dict | None) -> dict:
    """A variant the C API did not measure takes the Python half's performance.

    The C API implements only the ``capi: true`` variants, so every other one used
    to read ``NotFound`` in the merged report even when the Python half (which
    measures performance under --h800-reference) had timed it -- 24 of the 40
    batch-3 variants on MUSA. Any real Python measurement is taken, with or
    without a speedup and whatever its status: a FAIL or a row without a baseline
    says more than "not found". Marked ``source: python``; the C API entry is kept
    under ``capi_performance``. Returns {"python": n, "missing": [ids]}.
    """
    counts = {"python": 0, "missing": []}
    for variant_id, entry in merged_result.items():
        performance = entry.get("performance")
        if not _capi_did_not_measure(performance):
            continue
        py_perf = ((py_result or {}).get(variant_id) or {}).get("performance")
        if (
            isinstance(py_perf, dict)
            and py_perf.get("status")
            and py_perf.get("status") not in _UNMEASURED_PERFORMANCE
        ):
            entry["capi_performance"] = performance
            entry["performance"] = dict(py_perf, source="python")
            counts["python"] += 1
        else:
            counts["missing"].append(variant_id)
    return counts


def apply_h800_scaled_baseline(
    merged_result: dict, reference: str, card: str, py_result: dict | None = None
) -> dict:
    """Fill the C API ``NoBaseline`` variants; a vendor-measured variant is never touched.

    In order of preference:
    1. the C API's own vendor baseline (muSPARSE ...) -- untouched;
    2. the Python half's performance for that variant, when it has a speedup (run
       with --h800-reference it is against the H800 time of the SAME harness and
       sizes) -- the C API entry is replaced and kept under ``capi_performance``;
    3. the C API's time against the H800 time of the same variant + matrix
       (baseline_bound.scaled_capi_performance; only SpMV-type sizes match).
    Returns {"python": n, "capi": n, "missing": [ids]}.
    """
    from tools import baseline_bound

    index = baseline_bound._reference_by_variant(reference)
    counts = {"python": 0, "capi": 0, "missing": []}
    for variant_id, entry in merged_result.items():
        performance = entry.get("performance")
        if not isinstance(performance, dict) or performance.get("status") != "NoBaseline":
            continue
        py_perf = ((py_result or {}).get(variant_id) or {}).get("performance")
        if _has_speedup(py_perf) and str(py_perf.get("status")) == "Passed":
            entry["capi_performance"] = performance
            entry["performance"] = dict(py_perf, source="python")
            counts["python"] += 1
        elif baseline_bound.scaled_capi_performance(
            variant_id, performance, reference, card, _index=index
        ):
            performance["source"] = "capi"
            counts["capi"] += 1
        else:
            counts["missing"].append(variant_id)
    return counts


def merge_summaries(
    py_summary_path: Path,
    capi_summary_path: Path,
    out_path: Path,
    *,
    h800_reference: str | None = None,
    h800_card: str | None = None,
    publish_reports: bool = True,
) -> None:
    """One summary.json: accuracy from the pytest run, performance from the
    C API run.

    Deliberately NOT the C API's own per-row accuracy (the host-fp64 check
    that gates whether a benchmark row counts toward its speedup --
    capi/ctest/common.cpp's write_accuracy_json()/BenchReport::add(), "The
    gate: a speedup is written only over an answer we checked and believed").
    That is a correctness gate internal to the C API's timing methodology,
    not the delivery accuracy result. Both files share one schema
    (capi/tools/write_summary.py's docstring: "the SAME schema FlagSparse's
    Python runner emits"), so the merge is a shallow per-variant overlay.

    Set publish_reports=False when the caller publishes its own report format.
    """
    if not py_summary_path.exists():
        log(f"no {py_summary_path}; skipping merge (pytest accuracy phase produced nothing)")
        return
    if not capi_summary_path.exists():
        log(f"no {capi_summary_path}; skipping merge (C API performance phase produced nothing)")
        return
    py_summary = json.loads(py_summary_path.read_text(encoding="utf-8"))
    capi_summary = json.loads(capi_summary_path.read_text(encoding="utf-8"))
    py_result = py_summary.get("result", {})
    capi_result = capi_summary.get("result", {})

    merged_result: dict[str, object] = {}
    for variant_id in sorted(set(py_result) | set(capi_result)):
        capi_entry = capi_result.get(variant_id) or {}
        py_entry = py_result.get(variant_id) or {}
        entry = copy.deepcopy(capi_entry)
        # Every entry gets both keys regardless of which side(s) had the variant:
        # a variant missing from the C API run (e.g. its benchmark crashed before
        # writing any row) must still report performance: NOT_CONFIGURED rather
        # than silently dropping the key, or a consumer indexing entry["performance"]
        # breaks on exactly the variants most worth flagging.
        entry["accuracy"] = py_entry.get("accuracy") or entry.get("accuracy") or {"status": "NOT_CONFIGURED"}
        entry.setdefault("performance", {"status": "NOT_CONFIGURED"})
        entry.setdefault("customized", py_entry.get("customized", capi_entry.get("customized", True)))
        entry.setdefault("labels", py_entry.get("labels") or capi_entry.get("labels") or [])
        merged_result[variant_id] = entry

    # Before the H800 step, which only touches NoBaseline entries: a variant filled
    # here carries the Python half's own status and baseline from then on.
    unmeasured = fill_unmeasured_from_python(merged_result, py_result)
    if unmeasured["python"] or unmeasured["missing"]:
        log(f"variants the C API did not measure: filled from the Python half="
            f"{unmeasured['python']}, still unmeasured={len(unmeasured['missing'])} "
            f"{unmeasured['missing']}")

    if h800_reference and h800_card:
        counts = apply_h800_scaled_baseline(
            merged_result, h800_reference, h800_card, py_result
        )
        log(f"--h800-reference ({h800_card}): NoBaseline variants filled from the "
            f"Python half={counts['python']}, from the C API time={counts['capi']}, "
            f"still without a baseline={len(counts['missing'])} {counts['missing']} "
            "(estimates, marked baseline=h800_scaled)")

    merged = {
        "timestamp": capi_summary.get("timestamp") or py_summary.get("timestamp"),
        "env": {"pytest_accuracy": py_summary.get("env"), "capi_performance": capi_summary.get("env")},
        "result": merged_result,
        "sources": {"accuracy": str(py_summary_path), "performance": str(capi_summary_path)},
    }
    out_path.write_text(json.dumps(merged, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    if publish_reports:
        _publish_merged_reports(merged, py_summary_path)

    total = len(merged_result)
    acc_pass = sum(1 for e in merged_result.values() if e.get("accuracy", {}).get("status") == "Passed")
    perf_pass = sum(1 for e in merged_result.values() if e.get("performance", {}).get("status") == "Passed")
    perf_nobase = sum(1 for e in merged_result.values() if e.get("performance", {}).get("status") == "NoBaseline")
    log(f"wrote {out_path}: {total} variants, accuracy Passed={acc_pass}, performance Passed={perf_pass}, "
        f"NoBaseline={perf_nobase} (ran and passed, no vendor baseline to compare)")



def _publish_merged_reports(merged: dict, py_summary_path: Path) -> None:
    """Rewrite the results dir's own reports from the merged data.

    The pytest phase writes summary.json / summary.csv / summary.xlsx /
    result.html while the performance half does not exist yet, so every one of
    them reports performance as NotFound -- including result.html, which is the
    artifact most people actually open.  summary_split.json alone does not help
    them: nothing regenerates the HTML from it.  So overwrite the results dir's
    reports here, from the merged variants, once both halves are in.

    Failure is non-fatal: summary_split.json is already written and is the
    authoritative merge, so a missing openpyxl or a renamed helper must not sink
    a delivery run that otherwise finished.
    """
    try:
        import run_flagsparse_pytest as runner
    except Exception as exc:  # pragma: no cover - import-environment dependent
        log(f"could not import the runner to regenerate reports: {exc}")
        return

    results_dir = py_summary_path.parent
    # write_summary() cannot be reused: it re-projects onto the delivery registry
    # keyed by PARENT operator, and these entries are already per-variant.
    ordered = [
        {"operator": variant_id, **entry}
        for variant_id, entry in sorted(merged["result"].items())
    ]
    env_info = (merged.get("env") or {}).get("pytest_accuracy") or {}
    written = []
    try:
        py_summary_path.write_text(
            json.dumps(merged, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        written.append(py_summary_path.name)

        rows = runner._phase_rows(ordered)
        csv_path = results_dir / "summary.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=_SUMMARY_CSV_HEADERS)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: row.get(k, "") for k in _SUMMARY_CSV_HEADERS})
        written.append(csv_path.name)

        runner.write_result_html(ordered, results_dir, env_info)
        written.append("result.html")
    except Exception as exc:  # pragma: no cover - defensive
        log(f"regenerating reports failed after {written or 'nothing'}: {exc}")
        return
    log(f"regenerated from the merge: {', '.join(written)}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--backend", default="mthreads",
        help="FLAGSPARSE_BACKEND value for the pytest side (default: mthreads). "
             "Mapped to the C API -DBACKEND= value via an internal table.",
    )
    parser.add_argument("--mode", default="quick", choices=("quick", "normal"),
                         help="Same as run_flagsparse_pytest.py --mode; pytest side only.")
    parser.add_argument("--gpus", default="0",
                         help="Same as run_flagsparse_pytest.py --gpus for the pytest side "
                              "(operators spread over the cards); the C API side runs on "
                              "the first card.")
    parser.add_argument("--results-dir", default=None,
                         help="pytest accuracy results dir (default: pytest_results_<backend>_split_accuracy).")
    parser.add_argument(
        "--benchmark-input", default="tests/data",
        help="Matrix file or directory. Same default and same caveat as "
             "run_flagsparse_pytest.py: not passing this falls back to the 3 "
             "tiny matrices under tests/data. Feeds FLAGSPARSE_MATRIX_DIR for "
             "the C API benchmark.",
    )
    parser.add_argument(
        "--timeout", type=int, default=0,
        help="Per-phase timeout in seconds; 0 disables (same meaning as "
             "run_flagsparse_pytest.py --timeout). Applied to both the pytest "
             "--timeout and the C API's -DFLAGSPARSE_CTEST_TIMEOUT.",
    )
    parser.add_argument("--strict", action="store_true",
                         help="Same as run_flagsparse_pytest.py --strict; passed to both sides.")
    parser.add_argument("--capi-build-dir", default="capi/build",
                         help="Relative to the repo root (default: capi/build).")
    parser.add_argument("--capi-bench-out", default=None,
                         help="Default: capi/build/bench_<backend>_split.")
    parser.add_argument("--musa-home", default=None,
                         help="Overrides MUSA_HOME for the C API cmake configure step.")
    parser.add_argument("--skip-capi-build", action="store_true",
                         help="Reuse the existing --capi-build-dir instead of reconfiguring/rebuilding.")
    parser.add_argument("--skip-accuracy", action="store_true", help="Skip the pytest accuracy phase.")
    parser.add_argument("--skip-performance", action="store_true", help="Skip the C API performance phase.")
    parser.add_argument("--out", default=None,
                         help="Merged summary.json path (default: <results-dir>/summary_split.json).")
    parser.add_argument(
        "--h800-reference", nargs="?", default=None,
        const=str(PROJECT_ROOT / "conf" / "h800_reference.json"),
        help="For variants the vendor library cannot measure (NoBaseline), compare "
             "against the same variant+matrix's H800 cuSPARSE time rescaled to this "
             "card by memory bandwidth. With no value: the bundled "
             "conf/h800_reference.json. Variants with a vendor baseline are untouched.",
    )
    parser.add_argument(
        "--vendor-card", default=None,
        help="Card for --h800-reference (default: from --backend, e.g. mthreads -> musa-s5000).",
    )
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    args.h800_card = args.vendor_card or H800_CARD_BY_PYTEST_BACKEND.get(args.backend)
    if args.h800_reference and not args.h800_card:
        log(f"--h800-reference: no card known for backend {args.backend!r}; "
            "pass --vendor-card")
        return 2

    results_dir = Path(args.results_dir) if args.results_dir else Path(
        f"pytest_results_{args.backend}_split_accuracy"
    )
    bench_out = Path(args.capi_bench_out) if args.capi_bench_out else Path(
        f"capi/build/bench_{args.backend}_split"
    )

    accuracy_rc = 0
    if args.skip_accuracy:
        log("--skip-accuracy: not running the pytest phase")
    else:
        accuracy_rc = run_pytest_accuracy(args, results_dir)

    performance_rc = 0
    if args.skip_performance:
        log("--skip-performance: not running the C API phase")
    else:
        build_rc = configure_and_build_capi(args)
        if build_rc != 0:
            return build_rc
        performance_rc = run_capi_benchmark(args, bench_out)

    if not args.skip_accuracy and not args.skip_performance:
        out_path = Path(args.out) if args.out else results_dir / "summary_split.json"
        card = args.h800_card
        merge_summaries(
            results_dir / "summary.json",
            bench_out / "summary.json",
            out_path,
            h800_reference=args.h800_reference,
            h800_card=card,
        )

    if accuracy_rc != 0:
        log(f"pytest accuracy phase exited {accuracy_rc}")
    if performance_rc != 0:
        log(f"C API performance phase exited {performance_rc}")
    return accuracy_rc or performance_rc


if __name__ == "__main__":
    raise SystemExit(main())
