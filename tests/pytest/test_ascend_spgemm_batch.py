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


@pytest.mark.parametrize('width', [16, 32])
@pytest.mark.parametrize('count', [1, 513, 32771])
def test_batched_row_gather_repeated_indices_partial_tiles_and_grid_stride(device, width, count):
    from flagsparse.sparse_operations._spgemm_ascend_padded import _select_rows

    generator = torch.Generator().manual_seed(331)
    source = torch.randn((257, width), generator=generator).to(device)
    indices = torch.randint(257, (count,), generator=generator, dtype=torch.int32).to(device)
    output = torch.full((count, width), float('nan'), device=device)
    _select_rows[(3,)](source, indices, output, count, 3, width, 8192 // width, multibuffer=False)
    torch.testing.assert_close(output.cpu(), source.cpu().index_select(0, indices.cpu().long()), rtol=0, atol=0)


@pytest.mark.parametrize('width,degree,block', [(1, 4, 16), (8, 8, 64), (16, 8, 128), (1, 32, 32)])
@pytest.mark.parametrize('stride', [1, 11])
def test_batched_products_contiguous_windows_and_sparse_fallback(device, width, degree, block, stride):
    rng = np.random.default_rng(73)
    count, tile, grid = 35, 4, 3
    selected = np.arange(count, dtype=np.int64) * stride
    degrees = rng.integers(1, degree + 1, int(selected[-1]) + 1)
    pointer = np.concatenate(([0], np.cumsum(degrees)))
    first = (rng.integers(-8, 9, int(pointer[-1])) * .125).astype(np.float32)
    second = (rng.integers(-8, 9, (int(pointer[-1]), width)) * .125).astype(np.float32)
    positions = np.zeros((count, block), dtype=np.int32)
    lengths = np.zeros(count, dtype=np.int64)
    expected = np.zeros((count, block), dtype=np.float32)
    for offset, row in enumerate(selected):
        start, stop = pointer[row:row + 2]
        work = int(rng.integers(1, min(block, (stop - start) * width) + 1))
        lengths[offset] = work
        positions[offset, :work] = rng.integers(0, (stop - start) * width, work)
        position = positions[offset, :work]
        expected[offset, :work] = first[start + position // width] * second[start + position // width, position % width]
    arrays = (pointer, second, first, selected, positions, pointer[selected], pointer[selected + 1], lengths)
    tensors = [torch.from_numpy(array).to(device) for array in arrays]
    pointer_tensor, padded, left, rows, source_positions, starts, stops, work = tensors
    output = torch.full((count, block), float('nan'), device=device)
    batch._batch_products[(grid,)](pointer_tensor, padded, left, rows, source_positions, output, starts, stops, work,
                            count, first.size, grid, width, degree, block, tile, degree * tile * 2,
                            enable_fp_fusion=False, multibuffer=False)
    torch.testing.assert_close(output.cpu(), torch.from_numpy(expected), rtol=0, atol=0)


@pytest.mark.parametrize('block', [16, 32, 64, 128])
@pytest.mark.parametrize('count', [1, 67])
@pytest.mark.parametrize('segments', ['unique', 'single', 'mixed'])
def test_bounded_reduction_segment_limits_padding_and_grid_stride(device, block, count, segments):
    rng = np.random.default_rng(187)
    keys = np.full((count, block), 2147483647., dtype=np.float32)
    products = np.full((count, block), np.nan, dtype=np.float32)
    ends = np.full((count, block), block - 1, dtype=np.int32)
    counts = np.zeros(count, dtype=np.int64)
    expected = np.zeros((count, block), dtype=np.float32)
    for row in range(count):
        length = row % (block + 1)
        if row == 0:
            length = block
        if segments == 'unique':
            row_keys = np.arange(length)
        elif segments == 'single':
            row_keys = np.zeros(length, dtype=np.int64)
        else:
            row_keys = np.sort(rng.integers(0, 7, length))
        values = (rng.integers(-8, 9, length) * .125).astype(np.float32)
        last = np.flatnonzero(np.concatenate((row_keys[:-1] != row_keys[1:], [True]))) if length else []
        counts[row] = len(last)
        keys[row, :length] = row_keys
        products[row, :length] = values
        ends[row, :len(last)] = last
        if length:
            expected[row, :len(last)] = np.add.reduceat(values, np.concatenate(([0], np.asarray(last[:-1]) + 1)))
    keys_tensor, products_tensor, ends_tensor, counts_tensor = [
        torch.from_numpy(array).to(device) for array in (keys, products, ends, counts)
    ]
    compact = torch.full((count, block), float('nan'), device=device)
    tile, grid = min(32, 1024 // block), 3
    batch._batch_reduce_bounded[(grid,)](keys_tensor, products_tensor, ends_tensor, counts_tensor, compact,
                                  count, grid, block, tile, enable_fp_fusion=False, multibuffer=False)
    valid = torch.from_numpy(np.arange(block)[None, :] < counts[:, None])
    torch.testing.assert_close(compact.cpu()[valid], torch.from_numpy(expected)[valid], rtol=0, atol=0)


def test_bounded_reduction_prepared_live_values_and_owned_output(device):
    import scipy.sparse

    import flagsparse as fs
    from tests.pytest.spgemm_reference import structural_reference, validate

    count = 32771
    pointer = np.minimum(np.arange(count + 1) * 4, (count - 1) * 4)
    columns = np.tile(np.arange(4, dtype=np.int32), count - 1)
    values = ((np.arange(columns.size) % 13 - 6) * .125).astype(np.float32)
    first = scipy.sparse.csr_matrix((values, columns, pointer), shape=(count, 4))
    second = scipy.sparse.csr_matrix(
        (np.array([1., -1., .5, -.5] * 4, dtype=np.float32),
         np.tile(np.arange(4, dtype=np.int32) % 3, 4), np.arange(5) * 4), shape=(4, 7),
    )

    def operand(matrix):
        return (torch.from_numpy(matrix.data.copy()).to(device),
                torch.from_numpy(matrix.indices.astype(np.int32)).to(device),
                torch.from_numpy(matrix.indptr.astype(np.int64)).to(device), matrix.shape)

    left, right = operand(first), operand(second)
    prepared = fs.prepare_spgemm_csr(*left, *right)
    assert any(counts is not None for counts in prepared.ascend_plan['padded']['reduction_counts'])
    structure = structural_reference(first, second)
    golden = first.astype(np.float64) @ second.astype(np.float64)
    output = fs.flagsparse_spgemm_csr(prepared=prepared)
    validate(output, golden, structure)
    snapshot = output[0].cpu().clone()
    output[1].zero_()
    output[2].zero_()
    left[0].mul_(2)
    right[0].mul_(-.5)
    repeated = fs.flagsparse_spgemm_csr(prepared=prepared)
    validate(repeated, -golden, structure)
    torch.testing.assert_close(output[0].cpu(), snapshot, rtol=0, atol=0)


@pytest.mark.parametrize('block', [16, 64, 256])
@pytest.mark.parametrize('count', [1, 67])
def test_batched_reduction_irregular_segments_partial_tiles_and_output_gaps(device, block, count):
    rng = np.random.default_rng(79)
    keys = np.full((count, block), 2147483647., dtype=np.float32)
    products = np.zeros((count, block), dtype=np.float32)
    ends = np.full((count, block), block - 1, dtype=np.int32)
    selected = np.arange(count, dtype=np.int64) * 3
    output_counts = np.full(int(selected[-1]) + 2, 2, dtype=np.int64)
    references = []
    for offset, row in enumerate(selected):
        length = int(rng.integers(1, block + 1))
        row_keys = np.sort(rng.integers(0, 11, length))
        values = (rng.integers(-8, 9, length) * .125).astype(np.float32)
        last = np.flatnonzero(np.concatenate((row_keys[:-1] != row_keys[1:], [True])))
        keys[offset, :length] = row_keys
        products[offset, :length] = values
        ends[offset, :last.size] = last
        output_counts[row] = last.size
        references.append(np.add.reduceat(values, np.concatenate(([0], last[:-1] + 1))))
    pointer = np.concatenate(([0], np.cumsum(output_counts)))
    expected = np.full(int(pointer[-1]), -999., dtype=np.float32)
    for row, reference in zip(selected, references):
        expected[pointer[row]:pointer[row + 1]] = reference
    keys_tensor, products_tensor, ends_tensor, rows, output_pointer = [
        torch.from_numpy(array).to(device) for array in (keys, products, ends, selected, pointer)
    ]
    compact = torch.full((count, block), float('nan'), device=device)
    output = torch.full((int(pointer[-1]),), -999., device=device)
    tile, grid = min(32, max(1, 1024 // block)), 3
    batch._batch_reduce_rows[(grid,)](keys_tensor, products_tensor, ends_tensor, compact, count, grid,
                                block, tile, enable_fp_fusion=False, multibuffer=False)
    batch._batch_finish[(grid,)](compact, rows, output_pointer, output, count, grid, block,
                           enable_fp_fusion=False, multibuffer=False)
    torch.testing.assert_close(output.cpu(), torch.from_numpy(expected), rtol=0, atol=0)
