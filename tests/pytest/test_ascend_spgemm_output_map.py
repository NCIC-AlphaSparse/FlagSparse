import numpy as np
import pytest
import torch

from flagsparse.sparse_operations import _spgemm_ascend_padded as output_map
from flagsparse.sparse_operations._common import _is_ascend_runtime
from tests.pytest.accuracy_utils import accelerator_available, accelerator_device


@pytest.fixture
def device():
    if not _is_ascend_runtime() or not accelerator_available():
        pytest.skip('requires an Ascend NPU')
    return accelerator_device()


@pytest.mark.parametrize('parts', [1, 2])
def test_output_map_mixed_groups_empty_rows_fallback_and_partial_tiles(device, parts):
    count = 65539
    rows = np.arange(0, count, 2, dtype=np.int64)
    counts = np.arange(count, dtype=np.int64) % 17
    pointer = np.concatenate(([0], np.cumsum(counts)))
    selected = torch.from_numpy(rows).to(device)
    output_pointer = torch.from_numpy(pointer).to(device)
    groups = [(selected, 16), (torch.tensor([1], device=device), 32)]
    plan = output_map._prepare_output_map(groups, [True, True], output_pointer, count, parts == 2, 8192)
    assert plan is not None and plan['offsets'] == [0, None]
    total = int(pointer[-1])
    expected = plan['fallback_base'] + np.arange(total * parts) // parts + np.arange(total * parts) % parts * total
    for offset, row in enumerate(rows):
        for part in range(parts):
            destination = np.arange(pointer[row], pointer[row + 1]) * parts + part
            expected[destination] = offset * 16 + np.arange(counts[row]) + part * rows.size * 16
    torch.testing.assert_close(plan['mapping'].cpu(), torch.from_numpy(expected.astype(np.int32)), rtol=0, atol=0)
    buffer = torch.arange(plan['buffer_size'], dtype=torch.float32, device=device)
    gathered = torch.index_select(buffer, 0, plan['mapping'])
    torch.testing.assert_close(gathered.cpu(), torch.from_numpy(expected.astype(np.float32)), rtol=0, atol=0)
    assert output_map._prepare_output_map(groups, [True, True], output_pointer, 65535, parts == 2, 8192) is None
    assert output_map._prepare_output_map(groups, [None, None], output_pointer, count, parts == 2, 8192) is None


@pytest.mark.parametrize('dtype', [np.float32, np.complex64])
def test_output_map_spgemm_live_values_output_ownership_and_full_call(device, dtype):
    import scipy.sparse

    import flagsparse as fs
    from tests.pytest.spgemm_reference import structural_reference, validate

    count = 65539
    degrees = np.where(np.arange(count) % 13, 2, 0)
    pointer = np.concatenate(([0], np.cumsum(degrees)))
    columns = np.tile(np.arange(2, dtype=np.int32), int(np.count_nonzero(degrees)))
    values = ((np.arange(columns.size) % 13 - 6) * .125).astype(dtype)
    second_values = np.array([1., -1., .5, -.5] * 2, dtype=dtype)
    if dtype == np.complex64:
        values += (np.arange(values.size) % 3 * .125j).astype(dtype)
        second_values += (np.arange(second_values.size) % 5 * .0625j).astype(dtype)
    first = scipy.sparse.csr_matrix((values, columns, pointer), shape=(count, 2))
    second = scipy.sparse.csr_matrix(
        (second_values, np.array([0, 0, 1, 2] * 2, dtype=np.int32), np.arange(3) * 4), shape=(2, 7),
    )

    def operand(matrix):
        return (torch.from_numpy(matrix.data.copy()).to(device),
                torch.from_numpy(matrix.indices.astype(np.int32)).to(device),
                torch.from_numpy(matrix.indptr.astype(np.int64)).to(device), matrix.shape)

    left, right = operand(first), operand(second)
    prepared = fs.prepare_spgemm_csr(*left, *right)
    assert prepared.ascend_plan['padded']['output_map'] is not None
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
    validate(fs.flagsparse_spgemm_csr(prepared=prepared), -golden, structure)
    validate(fs.flagsparse_spgemm_csr(*left, *right), -golden, structure)
    torch.testing.assert_close(output[0].cpu(), snapshot, rtol=0, atol=0)


@pytest.mark.parametrize('parts', [1, 2])
def test_output_map_rejects_small_groups_covering_few_output_elements(device, parts):
    count = 65539
    counts = np.where(np.arange(count) % 2, 32, 1)
    pointer = torch.from_numpy(np.concatenate(([0], np.cumsum(counts)))).to(device)
    selected = torch.arange(0, count, 2, dtype=torch.int64, device=device)
    groups = [(selected, 16)]
    assert output_map._prepare_output_map(groups, [True], pointer, count, parts == 2, 8192) is None


@pytest.mark.parametrize('parts', [1, 2])
def test_output_map_initialization_preserves_integer_indices_above_float32_exact_range(device, parts):
    count, base, block = 2**23 + 1025, 2**25 + 7, 1024
    mapping = torch.empty(count * parts, dtype=torch.int32, device=device)
    output_map._initialize_output_map[((count * parts + block - 1) // block,)](mapping, count, base, parts, block,
                                                                  multibuffer=False)
    positions = np.arange(count * parts, dtype=np.int64)
    expected = (base + positions // parts + positions % parts * count).astype(np.int32)
    torch.testing.assert_close(mapping.cpu(), torch.from_numpy(expected), rtol=0, atol=0)
