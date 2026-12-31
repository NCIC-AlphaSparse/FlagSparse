# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Time local PyTorch compositions for delivery rows without a muSPARSE baseline."""

import argparse
import json
import math
import os
from pathlib import Path
from statistics import mean
from time import perf_counter


VARIANTS = {
    "spmv_csc_i8f32_int_non": ("int8", "float32"),
    "spmv_csr_f16_int_trans": ("float16", "float16"),
    "spmm_coo_i8f32_int_non_non_row": ("int8", "float32"),
    "spmm_csr_i8i32_int_non_trans_row": ("int8", "int32"),
    "spmm_csr_f16f32_int_non_trans_row": ("float16", "float32"),
}
BASELINE = "pytorch_musa_composed"


def _eligible(row):
    return (
        row.get("corpus") == "real"
        and row.get("status") == "ok"
        and row.get("accuracy") in {"pass", "pass_relaxed"}
        and row.get("baseline_status") != "ok"
        and not row.get("baseline_ms")
        and not row.get("speedup")
        and math.isfinite(row.get("median_ms") or 0)
        and row["median_ms"] > 0
    )


def _measure(row, matrix, config, np, torch):
    variant = row["variant"]
    input_dtype, output_dtype = VARIANTS[variant]
    transpose_a = variant.endswith("_int_trans")
    transpose_b = variant.endswith("_int_non_trans_row")
    width = int(row.get("n", 1))
    rows, cols = matrix.shape
    if (rows, cols, matrix.nnz) != (row["rows"], row["cols"], row["nnz"]):
        raise ValueError("MatrixMarket data does not match the C API benchmark row")

    # Match C API sweep.hpp (unit_scaled, upload_as, dense_pattern) and the
    # SpMM benchmark's B packing. Both paths see the same quantized operands.
    sparse = matrix.tocsc() if row["format"] == "csc" else matrix
    values = sparse.data
    rhs_rows = rows if transpose_a else cols
    pattern = 0.5 + 0.25 * (np.arange(rhs_rows * width) % 7)
    rhs = pattern.reshape(width, rhs_rows).T
    if input_dtype == "int8":
        values = np.copysign(np.floor(np.abs(values) + 0.5), values).astype(np.int8)
        rhs = np.floor(rhs + 0.5).astype(np.int8)
    else:
        scale = max(1.0, float(np.max(np.abs(values), initial=0)))
        values = (values / scale).astype(np.float32).astype(np.float16)
        rhs = rhs.astype(np.float16)

    coo = sparse.tocoo()
    source, target = (coo.row, coo.col) if transpose_a else (coo.col, coo.row)
    device = torch.device("musa:0")
    values_gpu = torch.from_numpy(values).to(device)
    source_gpu = torch.from_numpy(source.astype(np.int64)).to(device)
    target_gpu = torch.from_numpy(target.astype(np.int64)).to(device)
    packed_rhs = np.ascontiguousarray(rhs.T if transpose_b else rhs)
    rhs_gpu = torch.from_numpy(packed_rhs).to(device)
    accum_dtype = torch.int32 if output_dtype == "int32" else torch.float32
    out_dtype = getattr(torch, output_dtype)
    shape = (cols if transpose_a else rows, width)
    result = torch.empty(shape, dtype=accum_dtype, device=device)
    output = result if out_dtype == accum_dtype else torch.empty_like(result, dtype=out_dtype)

    def calculate():
        b = rhs_gpu.T if transpose_b else rhs_gpu
        result.zero_()
        values = values_gpu.to(accum_dtype)
        if width == 1:
            gathered = b[:, 0].index_select(0, source_gpu).to(accum_dtype)
            result[:, 0].index_add_(0, target_gpu, values * gathered)
        else:
            gathered = b.index_select(0, source_gpu).to(accum_dtype)
            result.index_add_(0, target_gpu, values[:, None] * gathered)
        if output is not result:
            output.copy_(result)

    reference_matrix = sparse.astype(np.float64, copy=True)
    reference_matrix.data = values.astype(np.float64)
    if transpose_a:
        reference_matrix = reference_matrix.T
    reference = reference_matrix @ rhs.astype(np.float64)
    if output_dtype == "int32":
        reference = reference.astype(np.int64).astype(np.int32)
    elif output_dtype == "float16":
        reference = reference.astype(np.float16)

    calculate()
    actual = output.cpu().numpy().astype(np.float64)
    reference = reference.astype(np.float64, copy=False)
    if not np.isfinite(actual).all() or not np.isfinite(reference).all():
        raise ValueError("PyTorch result or reference contains non-finite values")
    error = np.abs(actual - reference)
    rtol, atol = (1e-2, 1e-3) if output_dtype == "float16" else (1e-5, 1e-6)
    error_ratio = float(np.max(error / (atol + rtol * np.abs(reference)), initial=0))
    if error_ratio > 1 or (output_dtype == "int32" and np.any(error)):
        raise ValueError(f"PyTorch result failed its CPU reference check (ratio {error_ratio:.6g})")

    for _ in range(config["warmup"]):
        calculate()
    torch.musa.synchronize()
    samples = []
    for _ in range(config["iters"]):
        start = perf_counter()
        calculate()
        torch.musa.synchronize()
        samples.append((perf_counter() - start) * 1e3)
    samples.sort()
    return samples[len(samples) // 2], error_ratio


def fill_baselines(bench_dir, matrix_dir):
    paths = [bench_dir / f"{family}_benchmark.json" for family in ("spmv", "spmm")]
    docs = {path: json.loads(path.read_text()) for path in paths if path.is_file()}
    selected = os.environ.get("FLAGSPARSE_BENCH_VARIANTS")
    variants = VARIANTS.keys() & set(selected.split(",")) if selected else VARIANTS.keys()
    pending = {}
    for path, doc in docs.items():
        if doc.get("env", {}).get("backend") != "musa":
            continue
        for row in doc["result"]:
            if row.get("variant") in variants and _eligible(row):
                pending.setdefault(row["matrix"], []).append((path, row))
    if not pending:
        return

    import numpy as np
    from scipy.io import mmread
    import torch
    import torch_musa  # noqa: F401 -- registers the MUSA backend

    changed = set()
    for matrix_name, cases in pending.items():
        try:
            matrix = mmread(matrix_dir / f"{matrix_name}.mtx").tocsr()
            matrix.sort_indices()
        except (OSError, ValueError) as exc:
            print(f"[PyTorch MUSA] {matrix_name}: {exc}", flush=True)
            continue
        for path, row in cases:
            case = f"{row['variant']} / {matrix_name}"
            try:
                elapsed, error_ratio = _measure(row, matrix, docs[path]["config"], np, torch)
                if not math.isfinite(elapsed) or elapsed <= 0:
                    raise ValueError("PyTorch returned an invalid elapsed time")
            except (RuntimeError, ValueError) as exc:
                print(f"[PyTorch MUSA] {case}: {exc}", flush=True)
                continue
            row["vendor_baseline"] = {
                key: row.get(f"baseline_{key}") for key in ("status", "detail")
            }
            row["vendor_baseline"]["name"] = row["baseline"]
            row.pop("baseline_detail", None)
            row.update(
                baseline=BASELINE,
                baseline_status="ok",
                baseline_accuracy="pass",
                baseline_error_ratio=error_ratio,
                baseline_ms=elapsed,
                speedup=elapsed / row["median_ms"],
                baseline_method="PyTorch index_select, multiply and index_add_",
                baseline_timing_scope="operator call; index preparation excluded",
            )
            changed.add(path)
            print(f"[PyTorch MUSA] {case}: {elapsed:.6f} ms, {row['speedup']:.4f}x", flush=True)

    for path in changed:
        doc = docs[path]
        measured = [row for row in doc["result"] if row.get("speedup")]
        doc["summary"].update(
            baseline=", ".join(sorted({row["baseline"] for row in measured})),
            speedup_matrices=len(measured),
            speedup_arithmetic_mean=mean(row["speedup"] for row in measured),
        )
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(doc, indent=2) + "\n")
        temporary.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bench_dir", type=Path)
    parser.add_argument("matrix_dir", type=Path)
    args = parser.parse_args()
    fill_baselines(args.bench_dir, args.matrix_dir)
