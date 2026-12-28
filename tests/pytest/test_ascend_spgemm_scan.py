import pytest
import torch

from flagsparse.sparse_operations import _spgemm_ascend_padded as scan
from flagsparse.sparse_operations._common import _is_ascend_runtime
from tests.pytest.accuracy_utils import accelerator_available, accelerator_device


@pytest.fixture
def device():
    if not _is_ascend_runtime() or not accelerator_available():
        pytest.skip('requires an Ascend NPU')
    return accelerator_device()


@pytest.mark.parametrize('size', [0, 1, 4095, 4096, 4097, 8193, 524287, 524288, 1048579])
@pytest.mark.parametrize('force_hierarchical', [False, True])
def test_prefix_sum_partial_blocks_and_signed_values(device, monkeypatch, size, force_hierarchical):
    if force_hierarchical:
        monkeypatch.setattr(scan, 'SCAN_THRESHOLD', 0)
    generator = torch.Generator().manual_seed(317)
    values = torch.randint(-8, 9, (size,), generator=generator, dtype=torch.int32)
    expected = torch.cat((torch.zeros(1, dtype=torch.int32), values.cumsum(0, dtype=torch.int32)))
    scratch = []
    actual = scan.prefix_sum(values.to(device), scratch)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize('dtype', [torch.int32, torch.int64])
def test_prefix_sum_strided_and_wide_integer_fallback(device, monkeypatch, dtype):
    monkeypatch.setattr(scan, 'SCAN_THRESHOLD', 0)
    values = torch.arange(8194, dtype=dtype, device=device)[::2]
    scratch = []
    actual = scan.prefix_sum(values, scratch)
    expected = torch.cat((torch.zeros(1, dtype=dtype), values.cpu().cumsum(0, dtype=dtype)))
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


def test_prefix_sum_recursive_totals_persistent_grid_and_buffer_lifetime(device, monkeypatch):
    monkeypatch.setattr(scan, 'SCAN_BLOCK', 128)
    monkeypatch.setattr(scan, 'SCAN_THRESHOLD', 0)
    size = 128 * 8192 + 7
    values = (torch.arange(size, dtype=torch.int32) % 9).to(device)
    scratch = []
    first = scan.prefix_sum(values, scratch)
    second = scan.prefix_sum(values + 1, scratch)
    expected = torch.cat((torch.zeros(1, dtype=torch.int32), values.cpu().cumsum(0, dtype=torch.int32)))
    torch.testing.assert_close(first.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(second.cpu(), expected + torch.arange(size + 1, dtype=torch.int32), rtol=0, atol=0)
