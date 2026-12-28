import numpy as np
import pytest
import torch

from flagsparse.sparse_operations import _spgemm_ascend_padded as batch
from flagsparse.sparse_operations._common import _is_ascend_runtime
from tests.pytest.accuracy_utils import accelerator_available, accelerator_device


@pytest.fixture
def device():
    if not _is_ascend_runtime() or not accelerator_available():
        pytest.skip('requires an Ascend NPU')
    return accelerator_device()


@pytest.mark.parametrize('width,degree,block', [(1, 4, 16), (8, 8, 64), (16, 8, 128), (1, 32, 32)])
@pytest.mark.parametrize('stride', [1, 11])
@pytest.mark.parametrize('tile', [1, 4, 16])
@pytest.mark.parametrize('factor', [1, 2])
def test_complex_products_windows_sparse_fallback_partial_tiles_and_grid_stride(
        device, width, degree, block, stride, tile, factor):
    rng = np.random.default_rng(811)
    count, grid = 35, 3
    selected = np.arange(count, dtype=np.int64) * stride
    degrees = rng.integers(1, degree + 1, int(selected[-1]) + 1)
    pointer = np.concatenate(([0], np.cumsum(degrees)))
    first = (rng.integers(-8, 9, (int(pointer[-1]), 2)) * .125).astype(np.float32)
    second = (rng.integers(-8, 9, (int(pointer[-1]), 2, width)) * .125).astype(np.float32)
    positions = np.zeros((count, block), dtype=np.int32)
    lengths = np.zeros(count, dtype=np.int32)
    expected = np.zeros((2, count, block), dtype=np.float32)
    for offset, row in enumerate(selected):
        start, stop = pointer[row:row + 2]
        work = int(rng.integers(1, min(block, (stop - start) * width) + 1))
        lengths[offset] = work
        positions[offset, :work] = rng.integers(0, (stop - start) * width, work)
        position = positions[offset, :work]
        source = start + position // width
        real_left, imag_left = first[source, 0], first[source, 1]
        real_right = second[source, 0, position % width]
        imag_right = second[source, 1, position % width]
        expected[0, offset, :work] = real_left * real_right - imag_left * imag_right
        expected[1, offset, :work] = real_left * imag_right + imag_left * real_right
    arrays = (pointer, second, first, selected, positions, pointer[selected], pointer[selected + 1], lengths)
    pointer_tensor, padded, left, rows, source_positions, starts, stops, work = [
        torch.from_numpy(array).to(device) for array in arrays
    ]
    output = torch.full((2, count, block), float('nan'), device=device)
    batch._complex_batch_products[(grid,)](pointer_tensor, padded, left, rows, source_positions, output, starts, stops, work,
                            count, int(pointer[-1]), grid, width, degree, block, tile, degree * tile * factor,
                            enable_fp_fusion=False, multibuffer=False)
    torch.testing.assert_close(output.cpu(), torch.from_numpy(expected), rtol=0, atol=0)
