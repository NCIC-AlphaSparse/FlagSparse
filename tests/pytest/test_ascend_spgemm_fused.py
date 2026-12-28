import numpy as np
import pytest
import torch

from flagsparse.sparse_operations import _spgemm_ascend_padded as fused
from flagsparse.sparse_operations._common import _is_ascend_runtime
from tests.pytest.accuracy_utils import accelerator_available, accelerator_device


@pytest.fixture
def device():
    if not _is_ascend_runtime() or not accelerator_available():
        pytest.skip('requires an Ascend NPU')
    return accelerator_device()


@pytest.mark.parametrize('width,degree,block', [(1, 4, 16), (8, 8, 64), (16, 8, 128), (16, 32, 512)])
@pytest.mark.parametrize('stride', [1, 11])
@pytest.mark.parametrize('tile', [1, 4, 16, 32])
@pytest.mark.parametrize('parts', [1, 2])
def test_fused_products_reduction_partial_tiles_sparse_fallback_and_grid_stride(
        device, width, degree, block, stride, tile, parts):
    rng = np.random.default_rng(911)
    tile = min(tile, max(1, 2048 // block), max(1, (4096 if parts == 2 else 2048) // (degree * width)))
    count, grid = 35, 3
    selected = np.arange(count, dtype=np.int64) * stride
    degrees = rng.integers(1, degree + 1, int(selected[-1]) + 1)
    pointer = np.concatenate(([0], np.cumsum(degrees)))
    first = rng.standard_normal((int(pointer[-1]), parts), dtype=np.float32)
    second = rng.standard_normal((int(pointer[-1]), parts, width), dtype=np.float32)
    positions = np.zeros((count, block), dtype=np.int32)
    lengths = np.zeros(count, dtype=np.int32)
    spans = np.zeros((count, block), dtype=np.int32)
    ends = np.zeros((count, block), dtype=np.int32)
    expected = np.zeros((parts, count, block), dtype=np.float32)
    for offset, row in enumerate(selected):
        start, stop = pointer[row:row + 2]
        work = int(rng.integers(0, min(block, (stop - start) * width) + 1))
        lengths[offset] = work
        positions[offset, :work] = rng.integers(0, (stop - start) * width, work)
        position = positions[offset, :work]
        source = start + position // width
        real = first[source, 0] * second[source, 0, position % width]
        if parts == 2:
            real = real - first[source, 1] * second[source, 1, position % width]
            imag = first[source, 0] * second[source, 1, position % width]
            imag = imag + first[source, 1] * second[source, 0, position % width]
            expected[1, offset, :work] = imag
        expected[0, offset, :work] = real
        if work:
            keys = np.sort(rng.integers(0, max(1, work // 3), work))
            beginning = np.maximum.accumulate(np.where(np.r_[True, keys[1:] != keys[:-1]], np.arange(work), 0))
            spans[offset, :work] = np.arange(work) - beginning + 1
            tails = np.flatnonzero(np.r_[keys[:-1] != keys[1:], True])
            ends[offset, :tails.size] = tails
            ends[offset, tails.size:] = work - 1
    maximum = spans.max()
    distance = 1
    while distance < maximum:
        previous = np.maximum(np.arange(block) - distance, 0)
        expected = expected + np.where(spans[None, :, :] > distance, expected[:, :, previous], np.float32(0))
        distance *= 2
    expected = np.take_along_axis(expected, ends[None, :, :], axis=2)
    spans = spans.astype(np.uint8 if block <= 128 else np.int16)
    arrays = (pointer, second, first, selected, positions, pointer[selected], pointer[selected + 1],
              lengths, spans, ends)
    tensors = [torch.from_numpy(array).to(device) for array in arrays]
    pointer_tensor, padded, left, rows, source_positions, starts, stops, work, span_tensor, end_tensor = tensors
    output = torch.full((parts, count, block), float('nan'), device=device)
    fused._fused_compute[(grid,)](
        pointer_tensor, padded, left, rows, source_positions, output, starts, stops, work,
        span_tensor, end_tensor, count, int(pointer[-1]), grid,
        width, degree, block, tile, degree * tile, parts == 2,
        enable_fp_fusion=False, multibuffer=False,
    )
    torch.testing.assert_close(output.cpu(), torch.from_numpy(expected), rtol=0, atol=0)


@pytest.mark.parametrize('dtype', [np.float32, np.complex64])
def test_fused_public_dispatch_live_values_cancellation_and_output_ownership(device, monkeypatch, dtype):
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

    launches = []
    original = fused._fused_compute

    class TrackedKernel:
        def __getitem__(self, grid):
            launches.append(grid)
            return original[grid]

    monkeypatch.setattr(fused, '_fused_compute', TrackedKernel())
    left, right = operand(first), operand(second)
    prepared = fs.prepare_spgemm_csr(*left, *right)
    wide = np.complex128 if dtype == np.complex64 else np.float64
    golden = first.astype(wide) @ second.astype(wide)
    structure = structural_reference(first, second)
    output = fs.flagsparse_spgemm_csr(prepared=prepared)
    assert bool(launches) == (dtype == np.complex64)
    validate(output, golden, structure)
    snapshot = output[0].cpu().clone()
    output[1].zero_()
    output[2].zero_()
    left[0].mul_(2)
    right[0].mul_(-.5)
    validate(fs.flagsparse_spgemm_csr(prepared=prepared), -golden, structure)
    validate(fs.flagsparse_spgemm_csr(*left, *right), -golden, structure)
    torch.testing.assert_close(output[0].cpu(), snapshot, rtol=0, atol=0)
