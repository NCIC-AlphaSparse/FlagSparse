import numpy as np
import pytest
import scipy.sparse
import torch

import flagsparse as fs
from tests.pytest.test_ascend_spgemm_padded import device
from tests.pytest.spgemm_reference import structural_reference, validate


@pytest.mark.parametrize('dtype', [np.float32, np.complex64])
@pytest.mark.parametrize('width', [1, 8, 16])
def test_window_spgemm_sparse_groups_live_values_and_output_ownership(device, dtype, width):
    rows = 32771
    degrees = np.where(np.arange(rows) % 2, 32, 1)
    degrees[-1] = 0
    pointer = np.concatenate(([0], np.cumsum(degrees)))
    first_columns = np.concatenate([np.arange(degree, dtype=np.int32) for degree in degrees])
    first_values = ((np.arange(first_columns.size) % 7 - 3) * .125).astype(dtype)
    second_values = ((np.arange(32 * width) % 11 - 5) * .0625).astype(dtype)
    if dtype == np.complex64:
        first_values += (np.arange(first_values.size) % 3 * .125j).astype(dtype)
        second_values += (np.arange(second_values.size) % 5 * .0625j).astype(dtype)
    first = scipy.sparse.csr_matrix((first_values, first_columns, pointer), shape=(rows, 32))
    second = scipy.sparse.csr_matrix(
        (second_values, np.tile(np.arange(width) % 5, 32), np.arange(33) * width), shape=(32, 19),
    )

    def operand(matrix):
        return (torch.from_numpy(matrix.data.copy()).to(device),
                torch.from_numpy(matrix.indices.astype(np.int32)).to(device),
                torch.from_numpy(matrix.indptr.astype(np.int64)).to(device), matrix.shape)

    left, right = operand(first), operand(second)
    prepared = fs.prepare_spgemm_csr(*left, *right)
    structure = structural_reference(first, second)
    wide = np.complex128 if dtype == np.complex64 else np.float64
    output = fs.flagsparse_spgemm_csr(prepared=prepared)
    validate(output, first.astype(wide) @ second.astype(wide), structure)
    snapshot = output[0].cpu().clone()
    output[1].zero_()
    output[2].zero_()
    left[0].mul_(2)
    right[0].mul_(-.5)
    repeated = fs.flagsparse_spgemm_csr(prepared=prepared)
    validate(repeated, -(first.astype(wide) @ second.astype(wide)), structure)
    torch.testing.assert_close(output[0].cpu(), snapshot, rtol=0, atol=0)
