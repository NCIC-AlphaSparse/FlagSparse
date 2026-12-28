import importlib

import pytest
import torch

from flagsparse import (
    flagsparse_gather,
    flagsparse_geam_csr,
    flagsparse_gemvi,
    flagsparse_scatter,
    flagsparse_sddmm_csr,
    flagsparse_spmm_coo,
    flagsparse_spmm_csc,
    flagsparse_spmm_csr,
    flagsparse_spmm_csr_run,
    flagsparse_spmv_coo,
    flagsparse_spmv_csc,
    flagsparse_spmv_sell,
    flagsparse_spsm_csr,
    flagsparse_spsv_csr,
    prepare_sddmm_csr,
    prepare_spmm_coo_route,
    prepare_spmm_csc_route,
    prepare_spmm_csr_route,
    prepare_spmv_coo,
    prepare_spmv_csc,
    prepare_spmv_sell,
)
from flagsparse.sparse_operations import _ascend_spmx, _ascend_triangular
from flagsparse.sparse_operations._common import _is_ascend_runtime
from flagsparse.sparse_operations.spmv_sell import csr_to_sell
from .accuracy_utils import accelerator_available


pytestmark = pytest.mark.skipif(
    not (_is_ascend_runtime() and accelerator_available()), reason="requires Ascend"
)


@pytest.mark.parametrize("dtype,operation", [
    (torch.float32, "non"), (torch.float32, "trans"), (torch.complex64, "conj"),
])
@pytest.mark.parametrize("fmt", ["coo", "csc", "csr"])
@pytest.mark.parametrize("prepared", [False, True])
def test_spmm_triton(fmt, dtype, operation, prepared, monkeypatch):
    from flagsparse.sparse_operations import _ascend_spmm_rows

    rng = torch.Generator().manual_seed(13)
    matrix = torch.randn(31, 25, dtype=dtype, generator=rng)
    matrix[torch.rand(matrix.shape, generator=rng) < 0.85] = 0
    matrix[1::9] = 0
    matrix[:, 1::7] = 0
    rhs = torch.randn(37, 25 if operation == "non" else 31, dtype=dtype, generator=rng).t()
    expected = (matrix if operation == "non" else matrix.mH) @ rhs
    if fmt == "csr":
        sparse = matrix.to_sparse_csr()
        args = sparse.values(), sparse.col_indices().int(), sparse.crow_indices()
        prepare, run = prepare_spmm_csr_route, flagsparse_spmm_csr
    elif fmt == "csc":
        sparse = matrix.to_sparse_csc()
        args = sparse.values(), sparse.row_indices().int(), sparse.ccol_indices()
        prepare, run = prepare_spmm_csc_route, flagsparse_spmm_csc
    else:
        sparse = matrix.to_sparse().coalesce()
        args = sparse.values(), *sparse.indices().int().unbind()
        prepare, run = prepare_spmm_coo_route, flagsparse_spmm_coo
    args = tuple(tensor.npu() for tensor in args)
    calls = []
    use_rows = dtype == torch.float32 and (fmt != "csr" or operation == "non" or prepared)
    module, route = (_ascend_spmm_rows, "run_rows") if use_rows else (_ascend_spmx, "run")
    original = getattr(module, route)

    def track(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(module, route, track)
    if prepared:
        plan = prepare(*args, matrix.shape, op=operation)
        fn = getattr(importlib.import_module(f"flagsparse.sparse_operations.spmm_{fmt}"),
                     f"flagsparse_spmm_{fmt}_run")
        result = fn(plan, rhs.npu())
    else:
        result = run(*args, rhs.npu(), matrix.shape, op=operation)
    assert calls == [True]
    torch.testing.assert_close(result.cpu(), expected, rtol=2e-5, atol=2e-5)


def test_csr_spmm_triton_row_grid_stride():
    n_rows, n_cols, n_rhs = 65539, 13, 32
    row_lengths = torch.arange(n_rows).remainder(9)
    row_lengths[-1] = n_cols
    ptr = torch.cat((torch.zeros(1, dtype=torch.int64), row_lengths.cumsum(0)))
    row_ids = torch.repeat_interleave(torch.arange(n_rows), row_lengths)
    columns = (torch.arange(row_ids.numel()) - ptr[row_ids]).int()
    values = torch.arange(row_ids.numel()).remainder(33).float() / 32
    rhs = torch.arange(n_cols * n_rhs).reshape(n_cols, n_rhs).remainder(17).float() / 16
    expected = torch.zeros(n_rows, n_rhs)
    expected.index_add_(0, row_ids, values[:, None] * rhs[columns])
    result, meta = flagsparse_spmm_csr(values.npu(), columns.npu(), ptr.npu(), rhs.npu(),
                                      (n_rows, n_cols), return_meta=True)
    assert meta["execution_path"] == "triton"
    assert meta["implementation"] == "ascend_spmm_rows"
    torch.testing.assert_close(result.cpu(), expected)


@pytest.mark.parametrize("layout", ["contiguous", "strided", "negative"])
def test_ascend_csr_row_ids_are_expanded_by_triton(layout, monkeypatch):
    from flagsparse.sparse_operations import _common

    def forbid(*args, **kwargs):
        pytest.fail("Ascend CSR row-id expansion used repeat_interleave")

    monkeypatch.setattr(torch, "repeat_interleave", forbid)
    values = [0, 2, 2, 5] if layout == "contiguous" else [0, 9, 2, 9, 2, 9, 5, 9]
    if layout == "negative":
        values = [-value for value in values]
    indptr = torch.tensor(values, dtype=torch.int64, device="npu")
    if layout != "contiguous":
        indptr = indptr[::2]
    if layout == "negative":
        indptr = torch._neg_view(indptr)
    rows = _common._csr_row_ids_torch(indptr, 3, cache=False)
    torch.testing.assert_close(rows.cpu(), torch.tensor([0, 0, 2, 2, 2], dtype=torch.int64))


@pytest.mark.parametrize("count", [0, 1, 8, 9])
def test_ascend_spmm_row_pointer_uses_triton(count, monkeypatch):
    from flagsparse.sparse_operations import _ascend_spmm_rows

    def forbid(*args, **kwargs):
        pytest.fail("Ascend SpMM used torch.searchsorted")

    rows = torch.tensor([1, 1, 1, 3, 3, 5, 5, 5, 7], dtype=torch.int64)[:count]
    storage = torch.empty(count * 2, dtype=torch.int64)
    storage[::2] = rows
    expected = torch.searchsorted(rows, torch.arange(10), out_int32=True)
    monkeypatch.setattr(torch, "searchsorted", forbid)
    actual = _ascend_spmm_rows.row_pointer(storage.npu()[::2], 9)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("fmt", ["csr", "coo", "csc"])
def test_spmm_rows_duplicates_and_live_values(fmt):
    rows = torch.tensor([0, 0, 0, 3, 4], dtype=torch.int32)
    cols = torch.tensor([1, 1, 2, 0, 3], dtype=torch.int32)
    shape = (6, 4)
    values = torch.tensor([1., 2., -3., 4., 5.])
    coo_order = torch.tensor([3, 1, 0, 4, 2])
    rhs = torch.randn((4, 33), generator=torch.Generator().manual_seed(123)).npu()[:, 1:]
    output = torch.empty((32, 6), device="npu").t()
    if fmt == "csr":
        data = values.npu()
        ptr = torch.tensor([0, 3, 3, 3, 4, 5, 5], dtype=torch.int32).npu()
        plan = prepare_spmm_csr_route(data, cols.npu(), ptr, shape)
        run = lambda: flagsparse_spmm_csr_run(
            plan, rhs, dense_layout="col", out=output, return_meta=True,
        )
    elif fmt == "csc":
        csc_order = cols.argsort(stable=True)
        data = values[csc_order].npu()
        ptr = torch.tensor([0, 1, 3, 4, 5], dtype=torch.int32).npu()
        plan = prepare_spmm_csc_route(data, rows[csc_order].npu(), ptr, shape)
        run = lambda: flagsparse_spmm_csc(prepared=plan, B=rhs, out=output, return_meta=True)
    else:
        data = values[coo_order].npu()
        row = rows[coo_order].npu().long()
        col = cols[coo_order].npu().long()
        run = lambda: flagsparse_spmm_coo(data, row, col, rhs, shape, out=output, return_meta=True)

    golden = torch.zeros(shape)
    golden.index_put_((rows.long(), cols.long()), values, accumulate=True)
    rhs_cpu = rhs.cpu()
    for scale in (1, 2):
        result, meta = run()
        assert result is output
        assert meta["implementation"] == "ascend_spmm_rows"
        torch.testing.assert_close(result.cpu(), scale * (golden @ rhs_cpu))
        data.mul_(2)

    if fmt == "csc":
        ptr[1] = 0
        golden[3, 0] = 0
        golden[3, 1] = 4
    elif fmt == "coo":
        row[0] = 2
        golden[3, 0] = 0
        golden[2, 0] = 4
    else:
        return
    result, _ = run()
    torch.testing.assert_close(result.cpu(), 4 * (golden @ rhs_cpu))


@pytest.mark.parametrize("fmt", ["coo", "csc"])
def test_spmm_prepared_topology_retained_across_plans(fmt, monkeypatch):
    from flagsparse.sparse_operations import _ascend_spmm_rows

    shape = (3, 2)
    rhs = torch.randn(shape[1], 32).npu()
    plans = []
    for idx in range(6):
        data = torch.tensor([float(idx + 1)], device="npu")
        row = torch.tensor([idx % shape[0]], dtype=torch.int32, device="npu")
        if fmt == "coo":
            col = torch.tensor([0], dtype=torch.int32, device="npu")
            plans.append(prepare_spmm_coo_route(data, row, col, shape))
        else:
            ptr = torch.tensor([0, 1, 1], dtype=torch.int32, device="npu")
            plans.append(prepare_spmm_csc_route(data, row, ptr, shape))

    def unexpected_rebuild(*args, **kwargs):
        pytest.fail("a live prepared plan rebuilt its unchanged topology")

    monkeypatch.setattr(_ascend_spmm_rows, "_coordinate_topology", unexpected_rebuild)
    module = importlib.import_module(f"flagsparse.sparse_operations.spmm_{fmt}")
    result = getattr(module, f"flagsparse_spmm_{fmt}_run")(plans[0], rhs)
    expected = torch.zeros(shape[0], rhs.shape[1])
    expected[0] = rhs.cpu()[0]
    torch.testing.assert_close(result.cpu(), expected)


@pytest.mark.parametrize("fmt", ["csr", "coo", "csc"])
def test_ascend_mixed_spmm_int32_is_exact(fmt, monkeypatch):
    from flagsparse.sparse_operations import _ascend_spmm_rows, mixed_spmx

    repeat = 1100
    values = torch.cat((torch.full((repeat,), 127, dtype=torch.int8), torch.ones(1, dtype=torch.int8))).npu()
    shape = (3, 2)
    rows = torch.zeros(values.numel(), device="npu", dtype=torch.int32)
    cols = rows.clone()
    cols[-1] = 1
    rhs = torch.tensor([[127, -127], [1, -1]], dtype=torch.int8).npu().t().contiguous().t()
    if fmt == "csr":
        ptr = torch.tensor([0, repeat + 1, repeat + 1, repeat + 1], dtype=torch.int64).npu()
        pattern = (cols, ptr)
    elif fmt == "csc":
        ptr = torch.tensor([0, repeat, repeat + 1], dtype=torch.int64).npu()
        pattern = (rows, ptr)
    else:
        pattern = (rows, cols)
    prepare = getattr(mixed_spmx, f"prepare_spmm_{fmt}_mixed")
    run = getattr(mixed_spmx, f"spmm_{fmt}_mixed_prepared")
    plan = prepare(values, *pattern, shape)
    original = _ascend_spmm_rows.run_rows
    calls = []

    def track(*args, **kwargs):
        calls.append(kwargs["acc_dtype"])
        return original(*args, **kwargs)

    monkeypatch.setattr(_ascend_spmm_rows, "run_rows", track)
    out = torch.empty(2, 3, device="npu", dtype=torch.int32).t()
    assert run(plan, rhs, out=out) is out
    answer = repeat * 127 * 127 + 1
    assert calls == [torch.int32]
    assert plan.ascend_meta["execution_path"] == "triton"
    torch.testing.assert_close(out.cpu(), torch.tensor([[answer, -answer], [0, 0], [0, 0]], dtype=torch.int32))


@pytest.mark.parametrize("fmt", ["csr", "coo"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("prepared", [False, True])
def test_ascend_native_half_spmm_uses_rows(fmt, dtype, prepared):
    data = torch.tensor([2, -3, 4], dtype=dtype).npu()
    col = torch.tensor([0, 1, 1], dtype=torch.int32).npu()
    row = torch.tensor([0, 0, 2], dtype=torch.int32).npu()
    ptr = torch.tensor([0, 2, 2, 3], dtype=torch.int32).npu()
    rhs_cpu = torch.arange(18).reshape(9, 2).t().to(dtype)
    rhs = rhs_cpu.npu()
    shape = (3, 2)
    if fmt == "csr":
        if prepared:
            result, meta = flagsparse_spmm_csr_run(
                prepare_spmm_csr_route(data, col, ptr, shape), rhs, return_meta=True,
            )
        else:
            result, meta = flagsparse_spmm_csr(data, col, ptr, rhs, shape, return_meta=True)
    elif prepared:
        from flagsparse import flagsparse_spmm_coo_run

        result, meta = flagsparse_spmm_coo_run(
            prepare_spmm_coo_route(data, row, col, shape), rhs, return_meta=True,
        )
    else:
        result, meta = flagsparse_spmm_coo(data, row, col, rhs, shape, return_meta=True)
    expected = torch.tensor([[2, -3], [0, 0], [0, 4]], dtype=torch.float32) @ rhs_cpu.float()
    assert meta["implementation"] == "ascend_spmm_rows"
    torch.testing.assert_close(result.cpu(), expected.to(dtype), rtol=0, atol=0)


def test_ascend_half_spmm_rhs_crosses_tile_group():
    data = torch.tensor([2, -3, 4], dtype=torch.float16)
    columns = torch.tensor([0, 1, 1], dtype=torch.int64)
    indptr = torch.tensor([0, 2, 2, 3], dtype=torch.int64)
    rhs = torch.arange(2 * 4097).reshape(2, 4097).remainder(17).to(data.dtype)
    expected = torch.tensor([[2, -3], [0, 0], [0, 4]], dtype=torch.float32) @ rhs.float()
    result, meta = flagsparse_spmm_csr(
        data.npu(), columns.npu(), indptr.npu(), rhs.npu(), (3, 2), return_meta=True,
    )
    assert meta["implementation"] == "ascend_spmm_rows"
    torch.testing.assert_close(result.cpu(), expected.half(), rtol=0, atol=0)


@pytest.mark.parametrize("fmt", ["csr", "coo", "csc", "sell"])
@pytest.mark.parametrize("dtype,out_dtype", [
    (torch.float16, torch.float32), (torch.bfloat16, torch.bfloat16), (torch.int8, torch.int32),
])
def test_ascend_mixed_spmv_dispatch(fmt, dtype, out_dtype, monkeypatch):
    from flagsparse.sparse_operations import _ascend_mixed

    shape = (4, 3)
    ptr = torch.tensor([0, 2, 2, 3, 3], dtype=torch.int32)
    cols = torch.tensor([0, 0, 2], dtype=torch.int32)
    values = torch.tensor([1, 2, -5], dtype=dtype)
    vector = torch.tensor([2, 0, -3], dtype=dtype).npu()
    calls = []
    module, name = (_ascend_spmx, "run_sell") if fmt == "sell" else (_ascend_mixed, "_run")
    original = getattr(module, name)

    def track(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(module, name, track)
    if fmt == "sell":
        payload = csr_to_sell(values, cols, ptr, shape[0], 4)
        prepared = prepare_spmv_sell(*(tensor.npu() for tensor in payload), shape, slice_size=4,
                                    out_dtype=out_dtype)
        result = flagsparse_spmv_sell(prepared=prepared, x=vector)
    elif fmt == "csc":
        rows = torch.tensor([0, 0, 2], dtype=torch.int64).npu()
        csc_ptr = torch.tensor([0, 2, 2, 3], dtype=torch.int32).npu()
        result = flagsparse_spmv_csc(values.npu(), rows, csc_ptr, vector, shape, out_dtype=out_dtype)
    elif fmt == "coo":
        rows = torch.tensor([0, 0, 2], dtype=torch.int64).npu()
        result = flagsparse_spmv_coo(values.npu(), rows, cols.npu(), vector, shape, out_dtype=out_dtype)
    else:
        from flagsparse import flagsparse_spmv_csr

        result = flagsparse_spmv_csr(values.npu(), cols.npu(), ptr.npu(), vector, shape, out_dtype=out_dtype)
    assert calls == [True]
    torch.testing.assert_close(result.cpu(), torch.tensor([6, 0, 15, 0], dtype=out_dtype))


def test_ascend_mixed_spmv_permuted_values_refresh():
    from flagsparse.sparse_operations import _ascend_mixed

    values = torch.arange(20, dtype=torch.float16).npu()[::2]
    rows = torch.tensor([2] + [0] * 9, dtype=torch.int32).npu()
    columns = torch.zeros_like(rows)
    vector = torch.tensor([2], dtype=torch.float16).npu()
    for increment in (0, 1):
        values.add_(increment)
        result = _ascend_mixed.coordinate(
            values, rows, columns, vector, 17, acc_dtype=torch.float32,
            result_dtype=torch.float32, fast_spmv=True,
        )
        expected = torch.zeros(17)
        expected[0] = 180 + 18 * increment
        expected[2] = 2 * increment
        torch.testing.assert_close(result.cpu(), expected)


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128, torch.int8])
def test_ascend_index_copy_strided_duplicates(dtype, monkeypatch):
    from flagsparse.sparse_operations import _ascend_index_copy

    source_cpu = torch.arange(16, dtype=torch.float64).to(dtype)
    if dtype.is_complex:
        source_cpu += source_cpu.flip(0) * 1j
    if dtype in (torch.float64, torch.complex128):
        source_cpu[2] += 2.0**-40
    source = source_cpu.npu()[::2]
    indices = torch.tensor([1, -1, 3, -1, 1, -1], dtype=torch.int64).npu()[::2]
    out = torch.empty(6, dtype=dtype, device="npu")[::2]
    target = torch.full((16,), 9, dtype=dtype, device="npu")[::2]
    calls = []
    original = _ascend_index_copy._launch

    def track(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(_ascend_index_copy, "_launch", track)
    assert flagsparse_gather(source, indices, out=out) is out
    torch.testing.assert_close(out.cpu(), source_cpu[[2, 6, 2]], rtol=0, atol=0)
    flagsparse_scatter(target, indices, source[:3], reset_output=True)
    expected = torch.zeros(8, dtype=dtype)
    expected[1], expected[3] = source_cpu[4], source_cpu[2]
    torch.testing.assert_close(target.cpu(), expected, rtol=0, atol=0)
    assert calls == [True, True]
    with pytest.raises(IndexError, match="out of range"):
        flagsparse_gather(source, torch.tensor([-1], dtype=torch.int32).npu())


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_ascend_index_copy_updates_cached_indices(index_dtype):
    source = torch.tensor([11, 22, 33, 44], device="npu", dtype=torch.float32)
    indices = torch.tensor([2, 2, 1], device="npu", dtype=index_dtype)
    result = torch.empty(3, device="npu")
    target = torch.empty_like(source)
    for _ in range(2):
        flagsparse_gather(source, indices, out=result)
        flagsparse_scatter(target, indices, source[:3])
        assert result.cpu().tolist() == [33, 33, 22]
        assert target.cpu().tolist() == [0, 33, 22, 0]

    with torch.npu.stream(torch.npu.Stream()):
        indices[:2].fill_(0)
        source.add_(1)
        flagsparse_gather(source, indices, out=result)
        flagsparse_scatter(target, indices, source[:3])
        assert result.cpu().tolist() == [12, 12, 23]
        assert target.cpu().tolist() == [23, 34, 0, 0]

    indices[-1] = 2**32 if index_dtype == torch.int64 else -1
    with pytest.raises(IndexError, match="out of range"):
        flagsparse_gather(source, indices, out=result)
    with pytest.raises(IndexError, match="out of range"):
        flagsparse_scatter(target, indices, source[:3])
    assert target.cpu().tolist() == [23, 34, 0, 0]


def test_ascend_index_copy_aliases_and_reset():
    base = torch.tensor([1, 2, 3, 4], dtype=torch.int8, device="npu")
    indices = torch.tensor([3, 0, 3, 2], dtype=torch.int32, device="npu")
    assert flagsparse_gather(base, indices, out=base) is base
    assert base.cpu().tolist() == [4, 1, 4, 3]
    flagsparse_scatter(base, indices, base, reset_output=False)
    assert base.cpu().tolist() == [1, 1, 3, 4]
    flagsparse_scatter(base, indices, base, reset_output=True)
    assert base.cpu().tolist() == [1, 0, 4, 3]


def test_ascend_index_copy_inference_indices_do_not_reuse_validation():
    source = torch.tensor([11, 22], dtype=torch.float32, device="npu")
    with torch.inference_mode():
        indices = torch.tensor([1], dtype=torch.int64, device="npu")
        assert flagsparse_gather(source, indices).item() == 22
        indices.fill_(2)
        with pytest.raises(IndexError, match="out of range"):
            flagsparse_gather(source, indices)


@pytest.mark.parametrize("dtype,bits_dtype", [
    (torch.float16, torch.int16), (torch.bfloat16, torch.int16),
    (torch.float32, torch.int32), (torch.int8, torch.int8),
])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("size,count,kernel_name", [
    (12289, 257, "_copy_from_ub"),
    (524287, 32771, "_gather_tiled"),
])
def test_ascend_index_copy_gather_ub_preserves_bits(dtype, bits_dtype, index_dtype, size, count,
                                                  kernel_name, monkeypatch):
    from flagsparse.sparse_operations import _ascend_index_copy

    torch_generator = torch.Generator().manual_seed(109)
    info = torch.iinfo(bits_dtype)
    bits = torch.randint(info.min, info.max + 1, (size,), dtype=bits_dtype, generator=torch_generator)
    host_indices = torch.randint(size, (count,), dtype=index_dtype, generator=torch_generator)
    source = bits.npu().view(dtype)
    indices = host_indices.npu()
    output = torch.empty(indices.numel(), dtype=dtype, device="npu")
    calls = []
    launch = _ascend_index_copy._run_kernel
    if kernel_name == "_gather_tiled" and _ascend_index_copy._TLE_PIPELINE_AVAILABLE:
        kernel_name = "_gather_tle_pipeline"

    def track(kernel, *args):
        calls.append(kernel)
        return launch(kernel, *args)

    monkeypatch.setattr(_ascend_index_copy, "_run_kernel", track)
    assert flagsparse_gather(source, indices, out=output) is output
    torch.testing.assert_close(output.view(bits_dtype).cpu(), bits[host_indices.long()])
    with torch.npu.stream(torch.npu.Stream()):
        indices[-1] = size - 1
        host_indices[-1] = size - 1
        assert flagsparse_gather(source, indices, out=output) is output
        torch.testing.assert_close(output.view(bits_dtype).cpu(), bits[host_indices.long()])
    assert calls == [_ascend_index_copy._gather_bounds, getattr(_ascend_index_copy, kernel_name)] * 2


@pytest.mark.parametrize("size,count,lower,upper", [
    (131072, 4096, 0, 131072),
    (131072, 4111, 0, 131072),
    (524288, 16387, 0, 524288),
    (524288, 16387, 3 * 32768, 8 * 32768),
    (1048576, 65533, 0, 1048576),
])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_ascend_gather_fp32_full_tiles(size, count, lower, upper, index_dtype, monkeypatch):
    from flagsparse.sparse_operations import _ascend_index_copy

    if not _ascend_index_copy._TLE_PIPELINE_AVAILABLE:
        pytest.skip("requires the Ascend TLE pipeline")
    generator = torch.Generator().manual_seed(41)
    bits = torch.randint(-2**31, 2**31, (size,), dtype=torch.int32, generator=generator)
    host_indices = torch.randint(lower, upper, (count,), dtype=index_dtype, generator=generator)
    host_indices[:5] = torch.tensor(
        [lower, lower + 32767, lower + 32768, upper - 1, upper - 1], dtype=index_dtype
    )
    source, indices = bits.npu().view(torch.float32), host_indices.npu()
    output = torch.empty(count, dtype=source.dtype, device=source.device)
    expected = bits[host_indices.long()]
    launches = []
    launch = _ascend_index_copy._run_kernel

    def track(kernel, *args):
        launches.append(kernel)
        return launch(kernel, *args)

    monkeypatch.setattr(_ascend_index_copy, "_run_kernel", track)
    for _ in range(3):
        assert flagsparse_gather(source, indices, out=output) is output
        assert torch.equal(output.view(torch.int32).cpu(), expected)
    assert _ascend_index_copy._gather_tle_fp32 in launches

    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        host_indices[-1] = lower + 5
        indices[-1] = lower + 5
        expected = bits[host_indices.long()]
        assert flagsparse_gather(source, indices, out=output) is output
        assert torch.equal(output.view(torch.int32).cpu(), expected)

    version = output._version
    indices[-1] = 2**32 + 2 if index_dtype == torch.int64 else size
    with pytest.raises(IndexError, match="out of range"):
        flagsparse_gather(source, indices, out=output)
    assert output._version == version
    assert torch.equal(output.view(torch.int32).cpu(), expected)


@pytest.mark.parametrize("aliased", [False, True])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_ascend_gather_fp32_checked_tiles(aliased, index_dtype, monkeypatch):
    from flagsparse.sparse_operations import _ascend_index_copy

    if not _ascend_index_copy._TLE_PIPELINE_AVAILABLE:
        pytest.skip("requires the Ascend TLE pipeline")
    size, count = 491520, 16381
    generator = torch.Generator().manual_seed(37)
    bits = torch.randint(-2**31, 2**31, (size,), dtype=torch.int32, generator=generator)
    host_indices = torch.randint(size, (count,), dtype=index_dtype, generator=generator)
    source = bits.npu().view(torch.float32)
    indices = host_indices.npu()
    output = source[:count] if aliased else None
    launches = []
    launch = _ascend_index_copy._run_kernel

    def track(kernel, *args):
        launches.append(kernel)
        return launch(kernel, *args)

    monkeypatch.setattr(_ascend_index_copy, "_run_kernel", track)
    version = source._version
    invalid_indices = (-1, size)
    if index_dtype == torch.int64:
        invalid_indices += (2**32 + 2, -2**32 + 2)
    for invalid in invalid_indices:
        indices[-509:] = invalid
        launches.clear()
        with pytest.raises(IndexError, match="out of range"):
            flagsparse_gather(source, indices, out=output)
        assert launches == [_ascend_index_copy._gather_tle_fp32_checked]
        assert source._version == version
        assert torch.equal(source.view(torch.int32).cpu(), bits)

    indices[-509:] = host_indices[-509:].npu()
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        result = flagsparse_gather(source, indices, out=output)
        assert torch.equal(result.view(torch.int32).cpu(), bits[host_indices.long()])
    assert launches[1:] == ([_ascend_index_copy._gather_tle_fp32_checked, _ascend_index_copy._copy_index_vector]
                           if aliased else [_ascend_index_copy._gather_tle_fp32_checked])


@pytest.mark.parametrize("size,count", [(524288, 32771), (1048576, 65533)])
def test_ascend_gather_large_fp32_fuses_only_private_output(size, count, monkeypatch):
    from flagsparse.sparse_operations import _ascend_index_copy

    if not _ascend_index_copy._TLE_PIPELINE_AVAILABLE:
        pytest.skip("requires the Ascend TLE pipeline")
    generator = torch.Generator().manual_seed(94)
    bits = torch.randint(-2**31, 2**31, (size,), dtype=torch.int32, generator=generator)
    host_indices = torch.randint(size, (count,), dtype=torch.int64, generator=generator)
    host_indices[-3:] = torch.tensor([0, 32768, size - 1])
    source, indices = bits.npu().view(torch.float32), host_indices.npu()
    expected = bits[host_indices]
    launches = []
    launch = _ascend_index_copy._run_kernel

    def track(kernel, *args):
        launches.append(kernel)
        return launch(kernel, *args)

    monkeypatch.setattr(_ascend_index_copy, "_run_kernel", track)
    assert torch.equal(flagsparse_gather(source, indices).view(torch.int32).cpu(), expected)
    assert launches == [_ascend_index_copy._gather_tle_fp32_checked]
    launches.clear()
    assert torch.equal(flagsparse_gather(source, indices).view(torch.int32).cpu(), expected)
    assert launches == [_ascend_index_copy._gather_tle_fp32]

    indices[-1] = 2**32 + size - 1
    launches.clear()
    with pytest.raises(IndexError, match="out of range"):
        flagsparse_gather(source, indices)
    assert launches == [_ascend_index_copy._gather_tle_fp32_checked]

    output = source[:count]
    version = source._version
    launches.clear()
    with pytest.raises(IndexError, match="out of range"):
        flagsparse_gather(source, indices, out=output)
    assert launches == [_ascend_index_copy._gather_bounds]
    assert source._version == version
    assert torch.equal(source.view(torch.int32).cpu(), bits)


@pytest.mark.parametrize("invalid", [-1, 8193, 2**32 + 2])
def test_ascend_gather_tiled_bounds_leave_aliased_output_untouched(invalid, monkeypatch):
    def unexpected_torch_bounds(*args, **kwargs):
        pytest.fail("Ascend Gather should check bounds in Triton")

    monkeypatch.setattr(torch, "aminmax", unexpected_torch_bounds)
    source_cpu = torch.arange(8193, dtype=torch.float32)
    source = source_cpu.npu()
    indices = torch.arange(8193, dtype=torch.int64).npu()
    flagsparse_gather(source, indices, out=source)
    indices[-1] = invalid
    with pytest.raises(IndexError, match="out of range"):
        flagsparse_gather(source, indices, out=source)
    torch.testing.assert_close(source.cpu(), source_cpu)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.int8])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("preallocate", [False, True])
def test_ascend_gather_fuses_cold_check(dtype, index_dtype, preallocate, monkeypatch):
    from flagsparse.sparse_operations import _ascend_index_copy

    size, count = 32767, 1019
    host_values = (torch.arange(size) % 127).to(dtype)
    host_indices = (torch.arange(count, dtype=index_dtype) * 1897) % size
    source, indices = host_values.npu(), host_indices.npu()
    output = torch.empty(count, dtype=dtype, device="npu") if preallocate else None
    launches = []
    launch = _ascend_index_copy._run_kernel

    def track(kernel, *args):
        launches.append(kernel)
        return launch(kernel, *args)

    monkeypatch.setattr(_ascend_index_copy, "_run_kernel", track)
    expected = host_values[host_indices.long()]
    cold = flagsparse_gather(source, indices, out=output)
    warm = flagsparse_gather(source, indices, out=output)
    torch.testing.assert_close(cold.cpu(), expected)
    torch.testing.assert_close(warm.cpu(), expected)
    if preallocate:
        assert cold is warm is output
        version = output._version
    indices[-1] = 2**32 + 4 if index_dtype == torch.int64 else -1
    with pytest.raises(IndexError, match="out of range"):
        flagsparse_gather(source, indices, out=output)
    if preallocate:
        torch.testing.assert_close(output.cpu(), expected)
        assert output._version == version
    assert launches == [_ascend_index_copy._gather_checked_small, _ascend_index_copy._gather_contiguous,
                        _ascend_index_copy._gather_checked_small]


def test_ascend_gather_reuses_launch_with_live_buffers_and_stream(monkeypatch):
    import torch_npu
    import triton

    from flagsparse.sparse_operations import _ascend_index_copy

    if not hasattr(torch_npu._C, "_npu_getCurrentRawStreamNoWait") or not hasattr(triton, "knobs"):
        pytest.skip("requires the Torch-NPU raw stream getter and Triton launch hooks")
    size, count = 32768, 1024
    host_indices = torch.arange(count, dtype=torch.int64) * 7
    indices = host_indices.npu()
    source = torch.arange(size, dtype=torch.float32).npu()
    output = torch.empty(count, dtype=source.dtype, device=source.device)
    for _ in range(2):
        assert flagsparse_gather(source, indices, out=output) is output
    assert id(indices) in _ascend_index_copy._GATHER_LAUNCH_CACHE

    torch.npu.synchronize()
    stream = torch.npu.Stream()
    with monkeypatch.context() as patch, torch.npu.stream(stream):
        def unexpected_launch(*args, **kwargs):
            pytest.fail("expected the bound Triton gather launcher")

        patch.setattr(_ascend_index_copy, "_run_kernel", unexpected_launch)
        live_source = source + 2
        live_out = torch.empty_like(output)
        version = live_out._version
        assert flagsparse_gather(live_source, indices, out=live_out) is live_out
        assert live_out._version == version + 1
        torch.testing.assert_close(live_out.cpu(), host_indices.float() + 2)

    calls = []
    hook = calls.append
    triton.knobs.runtime.launch_enter_hook.add(hook)
    try:
        flagsparse_gather(source, indices, out=output)
    finally:
        triton.knobs.runtime.launch_enter_hook.remove(hook)
    assert len(calls) == 1
    torch.testing.assert_close(output.cpu(), host_indices.float())

    aliased_out = source[:count]
    assert flagsparse_gather(source, indices, out=aliased_out) is aliased_out
    torch.testing.assert_close(aliased_out.cpu(), host_indices.float())

    indices[-1] = 2**32 + 2
    version = output._version
    with pytest.raises(IndexError, match="out of range"):
        flagsparse_gather(source, indices, out=output)
    assert output._version == version
    torch.testing.assert_close(output.cpu(), host_indices.float())


@pytest.mark.parametrize("size", [4096, 4099])
def test_ascend_complex64_scatter_inverse_preserves_bits(size, monkeypatch):
    bits = torch.tensor([0x7FC0123480000000, -1, 0x7F80000100000001, 0x000000007F800000], dtype=torch.int64)
    values = bits.view(torch.complex64).npu()
    host_indices = torch.tensor([1, 1, 775, size - 1], dtype=torch.int64)
    indices = host_indices.npu()
    output = torch.empty(size, dtype=torch.complex64, device="npu")
    from flagsparse.sparse_operations import _ascend_index_copy

    launches = []
    launch = _ascend_index_copy._run_kernel

    def track(kernel, *args):
        launches.append(kernel)
        return launch(kernel, *args)

    monkeypatch.setattr(_ascend_index_copy, "_run_kernel", track)
    expected = torch.zeros(size, dtype=torch.int64)
    expected[host_indices[1:]] = bits[1:]
    for _ in range(3):
        flagsparse_scatter(output, indices, values, reset_output=True)
        assert torch.equal(output.view(torch.int64).cpu(), expected)
    assert launches.count(_ascend_index_copy._scatter_complex64) == 2

    indices[-1] = 2**32 + 2
    version = output._version
    with pytest.raises(IndexError, match="out of range"):
        flagsparse_scatter(output, indices, values, reset_output=True)
    assert output._version == version
    assert torch.equal(output.view(torch.int64).cpu(), expected)


def test_ascend_index_copy_int8_scatter_ub_with_ragged_sizes(monkeypatch):
    from flagsparse.sparse_operations import _ascend_index_copy

    count, size = 65529, 1048563
    host_values = torch.arange(count, dtype=torch.int32).to(torch.int8)
    host_indices = torch.arange(count, dtype=torch.int64) * 7
    host_indices[-1] = 0
    values, indices = host_values.npu(), host_indices.npu()
    output = torch.empty(size, dtype=torch.int8, device="npu")
    calls = []
    launch_ub_copy = _ascend_index_copy._launch_ub_copy

    def track(*args):
        calls.append(True)
        return launch_ub_copy(*args)

    monkeypatch.setattr(_ascend_index_copy, "_launch_ub_copy", track)
    expected = torch.zeros(size, dtype=torch.int8)
    expected[host_indices[:-1]] = host_values[:-1]
    expected[host_indices[-1]] = host_values[-1]
    flagsparse_scatter(output, indices, values)
    output.fill_(123)
    flagsparse_scatter(output, indices, values)
    torch.testing.assert_close(output.cpu(), expected)
    assert calls == [True]


@pytest.mark.parametrize("reset", [False, True])
def test_ascend_index_copy_conjugate_views_without_torch_fallback(reset, monkeypatch):
    module = importlib.import_module("flagsparse.sparse_operations.gather_scatter")
    from flagsparse.sparse_operations import _ascend_index_copy

    def forbid(*args, **kwargs):
        pytest.fail("index copy called a Torch fallback")

    monkeypatch.setattr(module, "_gather_complex_by_components", forbid)
    monkeypatch.setattr(torch, "argsort", forbid)
    monkeypatch.setattr(torch, "aminmax", forbid)
    host = torch.tensor([1+2j, 3+4j, 5+6j, 7+8j], dtype=torch.complex64)
    values = host.npu()
    select = torch.tensor([2, 1, 0, 3], dtype=torch.int64).npu()
    out = values.conj()
    assert flagsparse_gather(values, select, out=out) is out
    torch.testing.assert_close(out.cpu(), host[[2, 1, 0, 3]], atol=0, rtol=0)
    before = out.cpu()
    version = out._version
    indices = torch.tensor([1, -1, 1, -1, 2, -1], dtype=torch.int64).npu()[::2]
    flagsparse_scatter(out, indices, values[:3], reset_output=reset)
    expected = torch.zeros_like(host) if reset else before.clone()
    expected[1] = before[1].conj()
    expected[2] = before[2].conj()
    torch.testing.assert_close(out.cpu(), expected, atol=0, rtol=0)
    assert out._version == version + 1
    indices[-1] = (1 << 32) + 2
    with pytest.raises(IndexError, match="out of range"):
        flagsparse_scatter(out, indices, values[:3], reset_output=reset)
    torch.testing.assert_close(out.cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.complex64, torch.int8])
def test_ascend_index_copy_negative_views_use_triton(dtype, monkeypatch):
    from flagsparse.sparse_operations import _ascend_index_copy

    def forbid(*args, **kwargs):
        pytest.fail("negative-view index copy used Torch materialization")

    monkeypatch.setattr(torch.Tensor, "resolve_neg", forbid)
    monkeypatch.setattr(_ascend_index_copy, "_MAX_INVERSE_SIZE", 1)
    if dtype == torch.complex64:
        host = torch.tensor([1 + 2j, 3 + 4j, 5 + 6j, 7 + 8j], dtype=dtype)
    elif dtype == torch.int8:
        host = torch.tensor([1, 2, 3, 4], dtype=dtype)
    else:
        host = torch.tensor([1, 2, 3, 4], dtype=dtype)
    source = host.npu()
    negative_source = torch._neg_view(source)
    index_storage = torch.tensor([-2, -1, 0], dtype=torch.int32, device="npu")
    negative_indices = torch._neg_view(index_storage)
    output_storage = torch.empty(3, dtype=dtype, device="npu")
    negative_output = torch._neg_view(output_storage)
    result = flagsparse_gather(negative_source, negative_indices, out=negative_output)
    expected = -host[[2, 1, 0]]
    torch.testing.assert_close(result.cpu(), expected, atol=0, rtol=0)
    torch.testing.assert_close(output_storage.cpu(), -expected, atol=0, rtol=0)

    scatter_storage = torch.full((4,), 9, dtype=dtype, device="npu")
    negative_target = torch._neg_view(scatter_storage)
    scatter_index_storage = torch.tensor([-1, -1, -3], dtype=torch.int32, device="npu")
    scatter_indices = torch._neg_view(scatter_index_storage)
    flagsparse_scatter(negative_target, scatter_indices, negative_source[:3], reset_output=True)
    expected_target = torch.zeros(4, dtype=dtype)
    expected_target[1] = -host[1]
    expected_target[3] = -host[2]
    torch.testing.assert_close(negative_target.cpu(), expected_target, atol=0, rtol=0)
    assert _ascend_index_copy.can_run(source, index_storage, scatter_storage)


def test_ascend_scatter_triton_windows_resolve_collisions(monkeypatch):
    from flagsparse.sparse_operations import _ascend_index_copy

    count = 96
    capacity = 1 << 8
    output_size = 1 << 17
    slot = 19
    colliding = [
        key for key in range(output_size)
        if (((key * 2654435761) & 0xFFFFFFFF) ^ (key >> 16)) & (capacity - 1) == slot
    ][:count]
    assert len(colliding) == count
    monkeypatch.setattr(_ascend_index_copy, "_MAX_INVERSE_SIZE", 1)
    monkeypatch.setattr(_ascend_index_copy, "_SCATTER_WINDOW", 1 << 14)

    def forbid(*args, **kwargs):
        pytest.fail("large Ascend scatter used Torch sorting")

    monkeypatch.setattr(torch, "argsort", forbid)
    host_values = torch.arange(1, count + 1, dtype=torch.float32)
    host_output = torch.zeros(output_size, dtype=torch.float32)
    host_output[colliding] = host_values
    values = host_values.npu()
    indices = torch.tensor(colliding, dtype=torch.int32, device="npu")
    output = torch.empty(output_size, dtype=torch.float32, device="npu")
    flagsparse_scatter(output, indices, values, reset_output=True)
    torch.testing.assert_close(output.cpu(), host_output, rtol=0, atol=0)


@pytest.mark.parametrize("reset", [False, True])
@pytest.mark.parametrize("hash_path", [False, True])
def test_ascend_scatter_aliased_negative_conjugate_views(reset, hash_path, monkeypatch):
    from flagsparse.sparse_operations import _ascend_index_copy

    if hash_path:
        monkeypatch.setattr(_ascend_index_copy, "_MAX_INVERSE_SIZE", 1)
    host = torch.tensor([1 + 2j, 3 - 4j, 6 + 7j, 8 - 9j], dtype=torch.complex64)
    stored = host.npu()
    target = torch._neg_view(stored.conj())
    source = torch._neg_view(stored[:3])
    indices = torch.tensor([3, 0, 3], dtype=torch.int64, device="npu")
    original_version = target._version
    flagsparse_scatter(target, indices, source, reset_output=reset)
    expected = torch.zeros_like(host) if reset else -host.conj()
    expected[0] = -host[1]
    expected[3] = -host[2]
    torch.testing.assert_close(target.cpu(), expected, rtol=0, atol=0)
    assert target._version > original_version
    if reset:
        physical = torch.view_as_real(stored.cpu()[1:3])
        assert torch.signbit(physical).tolist() == [[True, False], [True, False]]


def test_ascend_scatter_window_duplicate_across_batches(monkeypatch):
    from flagsparse.sparse_operations import _ascend_index_copy

    monkeypatch.setattr(_ascend_index_copy, "_MAX_INVERSE_SIZE", 1)
    monkeypatch.setattr(_ascend_index_copy, "_SCATTER_WINDOW", 257)
    monkeypatch.setattr(_ascend_index_copy, "_SCATTER_GRID_LIMIT", 1)
    count = 513
    host_indices = torch.arange(count, dtype=torch.int64)
    host_indices[-1] = host_indices[0]
    host_values = torch.arange(1, count + 1, dtype=torch.float32)
    expected = torch.zeros(1200)
    expected[:count - 1] = host_values[:-1]
    expected[0] = host_values[-1]
    output = torch.empty(1200, device="npu")
    flagsparse_scatter(output, host_indices.npu(), host_values.npu(), reset_output=True)
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("reset", [True, False])
def test_ascend_scatter_fp16_roadnet_index_span(reset, monkeypatch):
    from flagsparse.sparse_operations import _ascend_index_copy

    def forbid_indexed_write(*args, **kwargs):
        pytest.fail("dense FP16 index span did not use contiguous writeback")

    monkeypatch.setattr(_ascend_index_copy, "_scatter_hash", forbid_indexed_write)
    monkeypatch.setattr(_ascend_index_copy, "_launch", forbid_indexed_write)
    size = 1_393_383
    host_indices = torch.arange(size, dtype=torch.int64)
    host_values = (host_indices % 61 + 1).to(torch.float16)
    indices, values = host_indices.npu(), host_values.npu()
    target = torch.full((size,), -1, dtype=torch.float16, device="npu")
    flagsparse_scatter(target, indices, values, reset_output=reset)
    torch.npu.synchronize()
    assert torch.equal(target.cpu(), host_values)

    indices[1] = 0
    target.fill_(-1)
    flagsparse_scatter(target, indices, values, reset_output=reset)
    torch.npu.synchronize()
    expected = host_values.clone()
    expected[0] = host_values[1]
    expected[1] = 0 if reset else -1
    assert torch.equal(target.cpu(), expected)


@pytest.mark.parametrize("fmt", ["coo", "csc", "sell"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_prepared_spmv_triton(fmt, dtype, monkeypatch):
    rng = torch.Generator().manual_seed(44)
    matrix = torch.randn(65, 43, dtype=dtype, generator=rng)
    matrix[::4] = 0
    rhs = torch.randn(43, dtype=dtype, generator=rng).npu()
    if fmt == "coo":
        sparse = matrix.to_sparse().coalesce()
        plan = prepare_spmv_coo(sparse.values().npu(), *sparse.indices().int().npu(), matrix.shape)
        result_fn = flagsparse_spmv_coo
    elif fmt == "csc":
        sparse = matrix.to_sparse_csc()
        plan = prepare_spmv_csc(sparse.values().npu(), sparse.row_indices().int().npu(),
                                sparse.ccol_indices().npu(), matrix.shape)
        result_fn = flagsparse_spmv_csc
    else:
        sparse = matrix.to_sparse_csr()
        args = csr_to_sell(sparse.values().clone(), sparse.col_indices().int(), sparse.crow_indices(),
                           matrix.shape[0], 4)
        plan = prepare_spmv_sell(*(tensor.npu() for tensor in args), matrix.shape, slice_size=4)
        result_fn = flagsparse_spmv_sell
    calls = []
    name = ("run_sell" if fmt == "sell" else
            f"run_spmv_{fmt}_fp32" if dtype == torch.float32 else "run")
    module = _ascend_spmx
    if fmt == "coo" and dtype == torch.complex64:
        from flagsparse.sparse_operations import _ascend_mixed

        module, name = _ascend_mixed, "complex_coordinate"
    original = getattr(module, name)

    def track(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(module, name, track)
    result = result_fn(prepared=plan, x=rhs)
    assert calls == [True]
    torch.testing.assert_close(result.cpu(), matrix @ rhs.cpu(), rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("operation", ["non", "conj"])
def test_complex_coo_spmv_refresh(operation):
    rows = torch.tensor([4, 0, 2, 0], dtype=torch.int32)
    columns = torch.tensor([1, 2, 1, 2], dtype=torch.int32)
    values = torch.tensor([1j, 2 + 3j, 4 - 5j, -1 + 2j])
    width = 3 if operation == "non" else 5
    rhs = torch.arange(2 * width).to(torch.complex64) * (1 + 2j)
    npu_values = values.npu()
    prepared = prepare_spmv_coo(
        npu_values, rows.npu(), columns.npu(), (5, 3), op=operation, sort_by_row=False,
    )
    npu_rhs = rhs.npu()[::2].conj()
    for increment in (0j, 1 + 2j):
        npu_values.add_(increment)
        matrix = torch.sparse_coo_tensor(torch.stack((rows, columns)), values + increment, (5, 3)).to_dense()
        expected = (matrix if operation == "non" else matrix.mH) @ rhs[::2].conj()
        torch.testing.assert_close(flagsparse_spmv_coo(prepared=prepared, x=npu_rhs).cpu(), expected)


@pytest.mark.parametrize("fmt,dtype,op,both_negative", [
    ("coo", torch.float32, "non", False),
    ("coo", torch.complex64, "non", True),
    ("csc", torch.float32, "non", True),
    ("csc", torch.complex64, "conj", False),
    ("sell", torch.float32, "non", True),
    ("sell", torch.complex64, "non", False),
    ("sell", torch.float16, "non", False),
    ("sell", torch.bfloat16, "non", False),
])
@pytest.mark.parametrize("prepared", [False, True])
def test_ascend_spmv_negative_views_skip_torch_fallback(fmt, dtype, op, both_negative,
                                                      prepared, monkeypatch):
    rng = torch.Generator().manual_seed(21)
    matrix = torch.randn(17, 13, dtype=dtype, generator=rng)
    matrix[::2, ::2] = 0
    rhs_host = torch.randn(matrix.shape[1 if op == "non" else 0], dtype=dtype, generator=rng)
    if fmt == "coo":
        sparse = matrix.to_sparse().coalesce()
        values, first, second = sparse.values(), *sparse.indices()
        prepare, run, kwargs = prepare_spmv_coo, flagsparse_spmv_coo, {"op": op, "sort_by_row": False}
        fallback = "_ascend_spmv_coo_index_add"
    elif fmt == "csc":
        sparse = matrix.to_sparse_csc()
        values, first, second = sparse.values(), sparse.row_indices(), sparse.ccol_indices()
        prepare, run, kwargs = prepare_spmv_csc, flagsparse_spmv_csc, {"op": op}
        fallback = "_ascend_spmv_csc_torch"
    else:
        sparse = matrix.to_sparse_csr()
        values, first, second = csr_to_sell(
            sparse.values().clone(), sparse.col_indices(), sparse.crow_indices(), matrix.shape[0], 4,
        )
        prepare, run, kwargs = prepare_spmv_sell, flagsparse_spmv_sell, {"slice_size": 4}
        fallback = "_torch_spmv_sell"

    values = torch._neg_view(values.npu())
    rhs = rhs_host.npu()
    if rhs.is_complex():
        rhs_host, rhs = rhs_host.conj(), rhs.conj()
    if both_negative:
        rhs_host, rhs = -rhs_host, torch._neg_view(rhs)
    args = (values, first.npu(), second.npu())
    expected = -(matrix if op == "non" else matrix.mH) @ rhs_host

    def forbid(*args, **kwargs):
        pytest.fail(f"{fmt} SpMV used a Torch fallback for a negative view")

    module = importlib.import_module(f"flagsparse.sparse_operations.spmv_{fmt}")
    monkeypatch.setattr(module, fallback, forbid)
    if fmt == "sell":
        monkeypatch.setattr(module, "_install_sell_call", forbid)
    monkeypatch.setattr(torch.Tensor, "resolve_neg", forbid)
    if prepared:
        plan = prepare(*args, matrix.shape, **kwargs)
        result = run(prepared=plan, x=rhs)
        if fmt == "sell":
            assert plan.ascend_meta["execution_path"] == "triton"
    else:
        result = run(*args, rhs, matrix.shape, **kwargs)
    tol = 2e-5 if dtype in (torch.float32, torch.complex64) else 3e-3
    torch.testing.assert_close(result.cpu(), expected, rtol=tol, atol=tol)


@pytest.mark.parametrize("fmt", ["coo", "csc"])
@pytest.mark.parametrize("strided", [False, True])
def test_fp32_spmv_preserves_sparse_arrays(fmt, strided):
    rng = torch.Generator().manual_seed(84)
    shape = 275, 47
    entries = 2403
    values = torch.randn(entries, generator=rng)
    rows = torch.randint(1, shape[0], (entries,), generator=rng)
    cols = torch.randint(1, shape[1] - 1, (entries,), generator=rng)
    rows[:2] = 8
    cols[:2] = 2
    vector = torch.randn(shape[1], generator=rng)
    rhs = vector.npu()

    def on_device(tensor):
        if not strided:
            return tensor.npu()
        padded = torch.empty(tensor.numel() * 2, dtype=tensor.dtype, device="npu")
        padded[::2] = tensor.npu()
        return padded[::2]

    if fmt == "csc":
        order = torch.argsort(cols, stable=True)
        values, rows, cols = values[order], rows[order], cols[order]
        ptr = torch.cat((torch.zeros(1, dtype=torch.int64), cols.bincount(minlength=shape[1]).cumsum(0)))
        host_structure = ptr
    else:
        host_structure = cols.to(torch.int32)
    device_values, device_rows, device_structure = map(on_device, (values, rows, host_structure))
    if fmt == "coo":
        plan = prepare_spmv_coo(device_values, device_rows, device_structure, shape)
        run = flagsparse_spmv_coo
        assert plan.data_non is device_values and plan.row_non is device_rows and plan.col_non is device_structure
        assert plan.seg_starts_non is None
    else:
        plan = prepare_spmv_csc(device_values, device_rows, device_structure, shape, x=rhs)
        run = flagsparse_spmv_csc
        assert plan.data is device_values and plan.kernel_indices is device_rows
        assert plan.kernel_indptr is device_structure and plan.col_ids is None and plan.ascend_state is None

    def reference():
        result = torch.zeros(shape[0])
        return result.index_add_(0, rows, values * vector[cols])

    expected = reference()
    result = run(device_values, device_rows, device_structure, rhs, shape)
    torch.testing.assert_close(result.cpu(), expected, rtol=2e-5, atol=2e-5)
    for _ in range(2):
        torch.testing.assert_close(run(prepared=plan, x=rhs).cpu(), expected, rtol=2e-5, atol=2e-5)

    device_rows[0] = 0
    device_values[0] = 2.5
    rows[0], values[0] = 0, 2.5
    if fmt == "csc":
        device_structure[1] = 1
        cols[0] = 0
    else:
        device_structure[-1] = 0
        cols[-1] = 0
    expected = reference()
    torch.testing.assert_close(run(prepared=plan, x=rhs).cpu(), expected, rtol=2e-5, atol=2e-5)

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        output = torch.empty(shape[0], device=rhs.device)
        assert run(prepared=plan, x=rhs, out=output) is output
        torch.testing.assert_close(output.cpu(), expected, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_fp32_transposed_spmv_batched(fmt, monkeypatch):
    from flagsparse import flagsparse_spmv_csr, prepare_spmv_csr
    from flagsparse.sparse_operations import _ascend_mixed

    matrix = torch.arange(95, dtype=torch.float32).reshape(19, 5).remainder(7)
    matrix[:, 2] = 0
    rhs = torch.arange(38, dtype=torch.float32)[::2]
    if fmt == "csr":
        sparse = matrix.to_sparse_csr()
        args = sparse.values(), sparse.col_indices(), sparse.crow_indices()
        prepare, run = prepare_spmv_csr, flagsparse_spmv_csr
    else:
        sparse = matrix.to_sparse_csc()
        args = sparse.values(), sparse.row_indices(), sparse.ccol_indices()
        prepare, run = prepare_spmv_csc, flagsparse_spmv_csc
    calls = []
    original = _ascend_mixed._run_spmv_rows_batched

    def track(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(_ascend_mixed, "_run_spmv_rows_batched", track)
    plan = prepare(*(tensor.npu() for tensor in args), matrix.shape, op="trans")
    rhs_npu = torch.arange(38, dtype=torch.float32, device="npu")[::2]
    result = run(prepared=plan, x=rhs_npu)
    assert calls == [True]
    torch.testing.assert_close(result.cpu(), matrix.T @ rhs)


@pytest.mark.parametrize("fmt", ["coo", "csc"])
def test_fp32_spmv_empty(fmt):
    values = torch.empty(0, dtype=torch.float32, device="npu")
    rows = torch.empty(0, dtype=torch.int64, device="npu")
    rhs = torch.ones(3, device="npu")
    if fmt == "csc":
        ptr = torch.zeros(4, dtype=torch.int64, device="npu")
        output = flagsparse_spmv_csc(values, rows, ptr, rhs, (17, 3))
    else:
        output = flagsparse_spmv_coo(values, rows, rows, rhs, (17, 3))
    torch.testing.assert_close(output.cpu(), torch.zeros(17))


@pytest.mark.parametrize("multiple_rhs", [False, True])
@pytest.mark.parametrize("lower,unit_diagonal", [(True, False), (False, True)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_triangular_triton(multiple_rhs, lower, unit_diagonal, dtype, monkeypatch):
    rng = torch.Generator().manual_seed(52)
    matrix = torch.randn(73, 73, generator=rng, dtype=dtype) / 40
    matrix = matrix.tril(-1) if lower else matrix.triu(1)
    matrix.diagonal().fill_(2 + 0.3j if dtype.is_complex else 2)
    sparse = matrix.to_sparse_csr()
    rhs = torch.randn(73, 5 if multiple_rhs else 1, generator=rng, dtype=dtype)
    alpha = 1.25 - 0.3j if dtype.is_complex else 1.25
    expected = torch.linalg.solve_triangular(matrix, alpha * rhs, upper=not lower,
                                             unitriangular=unit_diagonal)
    calls = []
    original = _ascend_triangular.run

    def track(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(_ascend_triangular, "run", track)
    func = flagsparse_spsm_csr if multiple_rhs else flagsparse_spsv_csr
    result = func(sparse.values().npu(), sparse.col_indices().int().npu(), sparse.crow_indices().int().npu(),
                  (rhs if multiple_rhs else rhs[:, 0]).npu(), matrix.shape, alpha=alpha, lower=lower,
                  unit_diagonal=unit_diagonal)
    assert calls == [True]
    torch.testing.assert_close(result.cpu().reshape_as(expected), expected, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_ascend_triangular_negative_views_use_triton(dtype, monkeypatch):
    def forbid(*args, **kwargs):
        pytest.fail("triangular solve materialized a negative view")

    monkeypatch.setattr(torch.Tensor, "resolve_neg", forbid)
    matrix = torch.tensor([[2, 0, 0], [1, 3, 0], [-1, 2, 4]], dtype=dtype)
    if dtype == torch.complex64:
        matrix[0, 0] += 0.25j
        matrix[1, 0] += 0.5j
        matrix[1, 1] -= 0.125j
    sparse = matrix.to_sparse_csr()
    values = torch._neg_view(sparse.values().npu())
    rhs_host = torch.tensor([1, 2, 3], dtype=dtype)
    if dtype == torch.complex64:
        rhs_host += torch.tensor([1j, -2j, 0.5j])
    rhs = torch._neg_view(rhs_host.npu())
    result = flagsparse_spsv_csr(
        values, sparse.col_indices().int().npu(), sparse.crow_indices().int().npu(),
        rhs, matrix.shape, lower=True,
    )
    expected = torch.linalg.solve_triangular(
        matrix, rhs_host[:, None], upper=False
    )[:, 0]
    torch.testing.assert_close(result.cpu(), expected, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("dtype,width,prepared", [
    (torch.float16, 77, True), (torch.float32, 0, False), (torch.complex64, 77, False),
])
def test_sddmm_triton(dtype, width, prepared):
    rng = torch.Generator().manual_seed(17)
    ptr = torch.tensor([0, 0, 15, 17, 42, 42, 51])
    rows = torch.repeat_interleave(torch.arange(6), ptr.diff())
    cols = torch.arange(rows.numel(), dtype=torch.int32) % 17
    values = torch.randn(rows.numel(), dtype=dtype, generator=rng)
    lhs = torch.randn(width, 6, dtype=dtype, generator=rng).t()
    rhs = torch.randn(width, 17, dtype=dtype, generator=rng).t()
    out_dtype = torch.complex64 if dtype.is_complex else torch.float32
    expected = (lhs[rows].to(out_dtype) * rhs[cols].to(out_dtype)).sum(dim=1) * 0.75 - 0.5 * values.to(out_dtype)
    pattern = dict(indices=cols.npu(), indptr=ptr.npu(), shape=(6, 17))
    if prepared:
        pattern = dict(prepared=prepare_sddmm_csr(**pattern))
    output = torch.empty(rows.numel() * 2, dtype=out_dtype, device="npu")[::2]
    result, meta = flagsparse_sddmm_csr(data=values.npu(), x=lhs.npu(), y=rhs.npu(), out=output,
                                        alpha=0.75, beta=-0.5, out_dtype=out_dtype,
                                        return_meta=True, **pattern)
    assert meta["backend"] == "triton"
    assert result is output
    torch.testing.assert_close(result.cpu(), expected, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
@pytest.mark.parametrize("prepared", [False, True])
def test_ascend_sddmm_negative_inputs_use_triton(dtype, prepared, monkeypatch):
    def forbid(*args, **kwargs):
        pytest.fail("SDDMM materialized a negative input view")

    monkeypatch.setattr(torch.Tensor, "resolve_neg", forbid)
    ptr = torch.tensor([0, 2, 3], dtype=torch.int32)
    rows = torch.tensor([0, 0, 1], dtype=torch.int64)
    cols = torch.tensor([1, 0, 2], dtype=torch.int32)
    x_host = torch.randn((2, 19), dtype=dtype, generator=torch.Generator().manual_seed(91))
    y_host = torch.randn((3, 19), dtype=dtype, generator=torch.Generator().manual_seed(92))
    data_host = torch.randn(3, dtype=dtype, generator=torch.Generator().manual_seed(93))
    pattern = dict(indices=cols.npu(), indptr=ptr.npu(), shape=(2, 3))
    if prepared:
        pattern = dict(prepared=prepare_sddmm_csr(**pattern))
    result = flagsparse_sddmm_csr(
        data=torch._neg_view(data_host.npu()),
        x=torch._neg_view(x_host.npu()), y=y_host.npu(),
        alpha=0.75, beta=0.25, **pattern,
    )
    expected = -0.75 * (x_host[rows] * y_host[cols.long()]).sum(dim=1) - 0.25 * data_host
    torch.testing.assert_close(result.cpu(), expected, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("width", [0, 19, 65])
@pytest.mark.parametrize("alias_out", [False, True])
def test_ascend_sddmm_strided_conjugate_views(width, alias_out, monkeypatch):
    ptr = torch.tensor([0, 2, 3], dtype=torch.int32).npu()
    cols = torch.tensor([1, 0, 2], dtype=torch.int64).npu()
    plan = prepare_sddmm_csr(cols, ptr, (2, 3))
    rng = torch.Generator().manual_seed(94)
    lhs = torch.randn(2, width, dtype=torch.complex64, generator=rng)
    rhs = torch.randn(3, width, dtype=torch.complex64, generator=rng)
    host_data = torch.randn(10, dtype=torch.complex64, generator=rng)
    stored = host_data.npu()
    input_data = stored[::2][:3].conj()
    out_storage = stored if alias_out else torch.full_like(stored, 12 - 2j)
    output = torch._neg_view(out_storage[2::2][:3].conj())
    expected = -0.75 * (lhs[[0, 0, 1]].conj() * rhs[[1, 0, 2]].conj()).sum(1)
    expected += 0.25 * host_data[::2][:3].conj()
    with monkeypatch.context() as patch:
        def forbid(*args, **kwargs):
            pytest.fail("SDDMM materialized or copied a view with Torch")

        for name in ("resolve_conj", "resolve_neg", "contiguous", "copy_"):
            patch.setattr(torch.Tensor, name, forbid)
        result, meta = flagsparse_sddmm_csr(
            data=input_data, prepared=plan, x=torch._neg_view(lhs.npu().conj()), y=rhs.npu().conj(),
            alpha=0.75, beta=0.25, out=output, return_meta=True,
        )
    assert result is output
    assert meta["backend"] == "triton"
    torch.testing.assert_close(result.cpu(), expected, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize("dtype,width", [(torch.float16, 0), (torch.complex64, 35), (torch.float32, 35)])
def test_sddmm_ascend_fallback_permission_stays_on_triton(prepared, dtype, width, monkeypatch):
    module = importlib.import_module("flagsparse.sparse_operations.sddmm_csr")

    def forbid(*args, **kwargs):
        pytest.fail("SDDMM used the Torch sampled dot")

    monkeypatch.setattr(module, "_ascend_sddmm_dot", forbid)
    generator = torch.Generator().manual_seed(74)
    lhs = torch.randn(width, 3, generator=generator, dtype=dtype).t()
    rhs = torch.randn(4, width, generator=generator, dtype=dtype)
    ptr = torch.tensor([0, 2, 2, 4], dtype=torch.int64)
    cols = torch.tensor([1, 3, 0, 3], dtype=torch.int64)
    rows = torch.tensor([0, 0, 2, 2])
    values = torch.randn(8, generator=generator, dtype=dtype)[::2]
    out_dtype = torch.complex64 if dtype.is_complex else torch.float32
    expected = 0.75 * (lhs[rows].to(out_dtype) * rhs[cols].to(out_dtype)).sum(1)
    expected -= 0.5 * values.to(out_dtype)
    pattern = dict(indices=cols.npu(), indptr=ptr.npu(), shape=(3, 4))
    if prepared:
        pattern = dict(prepared=prepare_sddmm_csr(**pattern))
    output = torch.empty(8, dtype=out_dtype, device="npu")[::2]
    result, elapsed, meta = flagsparse_sddmm_csr(
        data=values.contiguous().npu(), x=lhs.npu(), y=rhs.npu(), out=output,
        alpha=0.75, beta=-0.5, return_meta=True, return_time=True, allow_fallback=True, **pattern,
    )
    assert result is output and elapsed >= 0
    assert meta["backend"] == "triton" and not meta["fallback_used"]
    torch.testing.assert_close(output.cpu(), expected, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("splits", [1, 3])
@pytest.mark.parametrize("conj_inputs", [False, True])
def test_ascend_gemvi_conjugate_strided_output(splits, conj_inputs, monkeypatch):
    module = importlib.import_module("flagsparse.sparse_operations.gemvi")

    def forbid(*args, **kwargs):
        pytest.fail("GEMVI used the Torch contraction")

    monkeypatch.setattr(module, "_torch_gemvi", forbid)
    monkeypatch.setattr(module, "_split_count", lambda *args: splits)
    generator = torch.Generator().manual_seed(74)
    size = module._BLOCK_K * splits * 2
    matrix = torch.randn(7, size, generator=generator, dtype=torch.complex64)
    values = torch.randn(size * 2, generator=generator, dtype=torch.complex64)
    indices = torch.arange(size, dtype=torch.int64).roll(7)
    host_output = torch.randn(14, generator=generator, dtype=torch.complex64)
    output_storage = host_output.npu()
    output = output_storage[::2].conj()
    lhs, rhs = matrix.npu(), values.npu()[::2]
    if conj_inputs:
        lhs, rhs = lhs.conj(), rhs.conj()
        matrix, values = matrix.conj(), values.conj()
    alpha, beta = 0.5 + 0.25j, 0.25 - 0.75j
    expected = alpha * (matrix[:, indices] @ values[::2]) + beta * host_output[::2].conj()
    assert flagsparse_gemvi(lhs, rhs, indices.npu(), output, alpha=alpha, beta=beta) is output
    torch.testing.assert_close(output.cpu(), expected, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(output_storage[1::2].cpu(), host_output[1::2], rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
@pytest.mark.parametrize("splits", [1, 3])
def test_ascend_gemvi_negative_strided_views(dtype, splits, monkeypatch):
    module = importlib.import_module("flagsparse.sparse_operations.gemvi")
    monkeypatch.setattr(module, "_split_count", lambda *args: splits)
    rng = torch.Generator().manual_seed(75)
    size = 2 * module._BLOCK_K * splits
    matrix = torch.randn(7, size, dtype=dtype, generator=rng)
    values = torch.randn(size * 2, dtype=dtype, generator=rng)
    host_indices = torch.arange(size, dtype=torch.int64).roll(7)
    index_storage = torch.empty(size * 2, dtype=torch.int64)
    index_storage[::2] = -host_indices
    out_storage = torch.randn(14, dtype=dtype, generator=rng)
    lhs, rhs = torch._neg_view(matrix.npu().conj()), values.npu()[::2]
    indices = torch._neg_view(index_storage.npu()[::2])
    output = torch._neg_view(out_storage.npu()[::2].conj())
    alpha = 0.5 + 0.25j if dtype.is_complex else 0.5
    beta = 0.25 - 0.75j if dtype.is_complex else 0.25
    expected = -alpha * (matrix.conj()[:, host_indices] @ values[::2]) - beta * out_storage[::2].conj()

    def forbid(*args, **kwargs):
        pytest.fail("GEMVI materialized a strided or negative view with Torch")

    with monkeypatch.context() as patch:
        for name in ("resolve_conj", "resolve_neg", "contiguous", "copy_"):
            patch.setattr(torch.Tensor, name, forbid)
        patch.setattr(module, "_torch_gemvi", forbid)
        assert flagsparse_gemvi(lhs, rhs, indices, output, alpha=alpha, beta=beta) is output
    torch.testing.assert_close(output.cpu(), expected, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_ascend_geam_scan_crosses_grid_limit(dtype, monkeypatch):
    module = importlib.import_module("flagsparse.sparse_operations.geam_csr")
    generator = torch.Generator().manual_seed(110)
    shape = (521, 4)
    left = torch.randn(shape, generator=generator, dtype=dtype)
    right = torch.randn(shape, generator=generator, dtype=dtype)
    left[::3] = 0
    left[:, 0] = 0
    right[1::3] = 0
    right[:, 2] = 0
    left, right = left.to_sparse_csr(), right.to_sparse_csr()
    monkeypatch.setattr(module, "_ASCEND_GRID_LIMIT", 96)
    monkeypatch.setattr(module, "_ASCEND_SCAN_BLOCK", 8)

    def forbid(*args, **kwargs):
        pytest.fail("GEAM used the Torch merge")

    monkeypatch.setattr(module, "_torch_geam", forbid)
    result = flagsparse_geam_csr(
        left.values().npu(), left.col_indices().int().npu(), left.crow_indices().npu(),
        right.values().npu(), right.col_indices().int().npu(), right.crow_indices().npu(),
        shape, alpha=2.0, beta=-0.5, validate=False,
    )
    values, columns, pointers = (tensor.cpu() for tensor in result)
    dense = torch.sparse_csr_tensor(pointers, columns, values, size=shape).to_dense()
    torch.testing.assert_close(dense, 2.0 * left.to_dense() - 0.5 * right.to_dense())
