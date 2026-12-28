import numpy as np
import pytest
import torch

from flagsparse.sparse_operations import _spgemm_ascend_padded as schedule
from flagsparse.sparse_operations._common import _is_ascend_runtime
from tests.pytest.accuracy_utils import accelerator_available, accelerator_device


@pytest.fixture
def device():
    if not _is_ascend_runtime() or not accelerator_available():
        pytest.skip('requires an Ascend NPU')
    return accelerator_device()


@pytest.mark.parametrize('block', [16, 32, 64, 128, 512, 1024])
@pytest.mark.parametrize('parts', [1, 2])
@pytest.mark.parametrize('kind', ['unique', 'single', 'mixed'])
def test_scheduled_reduction_spans_padding_partial_tiles_and_output_gaps(device, block, parts, kind):
    rng = np.random.default_rng(617)
    count = 67
    tile = min(32, max(1, 1024 // block))
    keys = np.full((count, block), 2147483647., dtype=np.float32)
    products = np.full((parts, count, block), np.nan, dtype=np.float32)
    ends = np.full((count, block), block - 1, dtype=np.int32)
    spans = np.zeros((count, block), dtype=np.int32)
    selected = np.arange(count, dtype=np.int64) * 3
    output_counts = np.full(int(selected[-1]) + 2, 3, dtype=np.int64)
    references = []
    for row in range(count):
        length = (row * 7) % (block + 1) if row else block
        if kind == 'unique':
            row_keys = np.arange(length)
        elif kind == 'single':
            row_keys = np.zeros(length, dtype=np.int64)
        else:
            row_keys = np.sort(rng.integers(0, 11, length))
        values = (rng.integers(-8, 9, (parts, length)) * .125).astype(np.float32)
        last = np.flatnonzero(np.concatenate((row_keys[:-1] != row_keys[1:], [True]))) if length else []
        first = np.concatenate(([0], np.asarray(last[:-1]) + 1)).astype(np.int64) if length else []
        keys[row, :length] = row_keys
        products[:, row, :length] = values
        ends[row, :len(last)] = last
        output_counts[selected[row]] = len(last)
        for start, stop in zip(first, last):
            spans[row, start:stop + 1] = np.arange(1, stop - start + 2)
        references.append(np.add.reduceat(values, first, axis=1) if length else np.empty((parts, 0)))
    pointer = np.concatenate(([0], np.cumsum(output_counts)))
    expected = np.full((parts, int(pointer[-1])), -999., dtype=np.float32)
    for row, reference in zip(selected, references):
        expected[:, pointer[row]:pointer[row + 1]] = reference
    keys_tensor, products_tensor, ends_tensor, rows, output_pointer = [
        torch.from_numpy(array).to(device) for array in (keys, products, ends, selected, pointer)
    ]
    span_dtype = torch.uint8 if block <= 128 else torch.int16
    span_tensor = torch.full((count, block), 255, dtype=span_dtype, device=device)
    bounds = torch.full(((count + tile - 1) // tile,), -1, dtype=torch.int32, device=device)
    schedule._schedule_build[(3,)](keys_tensor, span_tensor, bounds, count, 3, block, tile, multibuffer=False)
    torch.testing.assert_close(span_tensor.cpu().int(), torch.from_numpy(spans), rtol=0, atol=0)
    expected_bounds = np.array([spans[start:start + tile].max() for start in range(0, count, tile)], dtype=np.int32)
    torch.testing.assert_close(bounds.cpu(), torch.from_numpy(expected_bounds), rtol=0, atol=0)
    compact = torch.full_like(products_tensor, float('nan'))
    output = torch.full((parts, int(pointer[-1])), -999., device=device)
    schedule._schedule_reduce[(3, parts)](span_tensor, bounds, products_tensor, ends_tensor, compact, count, 3,
                                block, tile, enable_fp_fusion=False, multibuffer=False)
    layout = torch.empty((2, count), dtype=torch.int32, device=device)
    schedule._schedule_layout[((count + 31) // 32,)](rows, output_pointer, layout, count, 32, multibuffer=False)
    torch.testing.assert_close(layout.cpu()[0], torch.from_numpy(pointer[selected].astype(np.int32)), rtol=0, atol=0)
    torch.testing.assert_close(layout.cpu()[1], torch.from_numpy(output_counts[selected].astype(np.int32)), rtol=0, atol=0)
    schedule._schedule_finish[(3,)](compact, layout, output, int(pointer[-1]), count, 3, block, parts,
                           enable_fp_fusion=False, multibuffer=False)
    torch.testing.assert_close(output.cpu(), torch.from_numpy(expected), rtol=0, atol=0)


@pytest.mark.parametrize('dtype', [np.float32, np.complex64])
def test_prepared_schedule_sparse_groups_live_values_cancellation_and_output_ownership(device, dtype):
    import scipy.sparse

    import flagsparse as fs
    from tests.pytest.spgemm_reference import structural_reference, validate

    count = 32771
    degrees = np.where(np.arange(count) % 2, 4, 8)
    degrees[-1] = 0
    pointer = np.concatenate(([0], np.cumsum(degrees)))
    columns = np.concatenate([np.arange(degree, dtype=np.int32) for degree in degrees])
    values = ((np.arange(columns.size) % 13 - 6) * .125).astype(dtype)
    second_values = np.array([1., -1., .5, -.5] * 8, dtype=dtype)
    if dtype == np.complex64:
        values += (np.arange(values.size) % 3 * .125j).astype(dtype)
        second_values += (np.arange(second_values.size) % 5 * .0625j).astype(dtype)
    first = scipy.sparse.csr_matrix((values, columns, pointer), shape=(count, 8))
    second = scipy.sparse.csr_matrix(
        (second_values, np.tile(np.array([0, 0, 1, 2], dtype=np.int32), 8), np.arange(9) * 4), shape=(8, 7),
    )

    def operand(matrix):
        return (torch.from_numpy(matrix.data.copy()).to(device),
                torch.from_numpy(matrix.indices.astype(np.int32)).to(device),
                torch.from_numpy(matrix.indptr.astype(np.int64)).to(device), matrix.shape)

    left, right = operand(first), operand(second)
    prepared = fs.prepare_spgemm_csr(*left, *right)
    schedules = prepared.ascend_plan['padded']['reduction_schedules']
    assert len(schedules) == 2 and all(item is not None for item in schedules)
    assert all(item[0].dtype == torch.uint8 for item in schedules)
    wide = np.complex128 if dtype == np.complex64 else np.float64
    golden = first.astype(wide) @ second.astype(wide)
    structure = structural_reference(first, second)
    output = fs.flagsparse_spgemm_csr(prepared=prepared)
    validate(output, golden, structure)
    snapshot = output[0].cpu().clone()
    output[1].zero_()
    output[2].zero_()
    left[0].mul_(2)
    right[0].mul_(-.5)
    repeated = fs.flagsparse_spgemm_csr(prepared=prepared)
    validate(repeated, -golden, structure)
    validate(fs.flagsparse_spgemm_csr(*left, *right), -golden, structure)
    torch.testing.assert_close(output[0].cpu(), snapshot, rtol=0, atol=0)
