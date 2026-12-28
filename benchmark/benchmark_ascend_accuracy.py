"""Ascend accuracy probe using SciPy/NumPy references."""
from __future__ import annotations
import argparse, importlib, json, sys, types, zlib
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from benchmark_ascend import Case, run

DEFAULT_ACCURACY_DTYPES = 'float16,float32,float64'
GATHER_SCATTER_ACCURACY_DTYPES = 'float16,float32,float64,complex64,complex128,int8'


def _run_q4_variants(names):
    import torch

    class MarkShim:
        def __getattr__(self, _name):
            return lambda *args, **kwargs: lambda function: function

    class PytestShim(types.ModuleType):
        mark = MarkShim()

        @staticmethod
        def param(*args, **kwargs):
            return args

    previous_pytest = sys.modules.get("pytest")
    sys.modules["pytest"] = PytestShim("pytest")
    try:
        cases = importlib.import_module("tests.pytest.test_q4_variants_accuracy")
    finally:
        if previous_pytest is None:
            sys.modules.pop("pytest", None)
        else:
            sys.modules["pytest"] = previous_pytest

    selected = {
        name: (builder, dtype)
        for name, _marker, builder, dtype in cases.VARIANTS
        if name in names
    }
    unknown = sorted(set(names) - set(selected))
    if unknown:
        raise ValueError(f"unknown q4 variant(s): {', '.join(unknown)}")

    payload = {}
    for name in names:
        builder, dtype = selected[name]
        for shape in cases.SHAPES:
            shape_id = "x".join(map(str, shape))
            nodeid = (
                "tests/pytest/test_q4_variants_accuracy.py::"
                f"test_q4_variant_matches_cpu_golden[{name}-{shape_id}]"
            )
            try:
                gen = torch.Generator().manual_seed(zlib.crc32(name.encode()))
                result, reference, expected = builder(dtype, shape, gen)
                cases._check(result, reference, expected)
                test_result, reason = "passed", None
            except Exception as exc:
                test_result = "failed"
                reason = f"{type(exc).__name__}: {exc}"
            payload[nodeid] = {
                "params": {"variant": name, "shape": shape_id},
                "result": test_result,
                "reason": reason,
                "opname": [name],
            }
    return payload


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--op', required=True)
    p.add_argument('--device', type=int, default=0)
    p.add_argument('--output', required=True)
    # Complex variants are probed only for gather/scatter; unsupported index
    # kernels become explicit capability skips rather than missing rows.
    p.add_argument('--dtypes', default=None)
    p.add_argument('--q4-variants', default='')
    args = p.parse_args()
    default_dtypes = (
        GATHER_SCATTER_ACCURACY_DTYPES
        if args.op in ('gather', 'scatter')
        else DEFAULT_ACCURACY_DTYPES
    )
    dtype_names = [x.strip() for x in (args.dtypes or default_dtypes).split(',') if x.strip()]
    q4_variants = [item.strip() for item in args.q4_variants.split(',') if item.strip()]
    if q4_variants:
        import torch

        torch.npu.set_device(args.device)
        payload = _run_q4_variants(q4_variants)
    else:
        payload = {}
    for dtype in dtype_names:
        items = run(
            Case(64, 96, 256, 16, dtype),
            0,
            1,
            device_id=args.device,
            op=args.op,
            accuracy_only=True,
        )
        item = next((x for x in items if x.get('op') == args.op and x.get('dtype') == dtype), None)
        key = f'{args.op}[{dtype}]'
        if item is None:
            payload[key] = {'result': 'failed', 'reason': 'operator record was not produced'}
            continue
        err = (item.get('scipy_max_abs_error') or {}).get('flagsparse')
        status = str(item.get('status') or '')
        if status.upper() == 'SKIP' and err is None:
            payload[key] = {
                'params': {'dtype': dtype},
                'result': 'skipped',
                'reason': item.get('reason') or 'Ascend capability unavailable',
                'opname': [args.op],
            }
            continue
        passed = err is not None
        if passed:
            tol = 2e-2 if dtype in ('float16', 'bfloat16', 'float32') else 1e-8
            passed = float(err) <= tol
        payload[key] = {
            'params': {'dtype': dtype, 'scipy_max_abs_err': err},
            'result': 'passed' if passed else 'failed',
            'reason': (
                None
                if passed
                else item.get('reason')
                or status
                or f'SciPy max abs error {err} exceeds tolerance'
            ),
            'opname': [args.op],
        }
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == '__main__':
    main()
