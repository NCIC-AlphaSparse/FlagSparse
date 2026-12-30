from pathlib import Path

import pytest


@pytest.fixture
def baseline(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    import ascend_spsv_baseline

    return ascend_spsv_baseline


def test_independent_rows_and_multiple_dependencies(baseline):
    import torch

    matrix = torch.tensor(
        [
            [2.0, 0.0, 0.0, 0.0],
            [3.0, 4.0, 0.0, 0.0],
            [0.0, 0.0, 5.0, 0.0],
            [1.0, -2.0, 3.0, 6.0],
        ]
    )
    rows, columns = matrix.nonzero(as_tuple=True)
    offsets = torch.tensor([0, 1, 3, 4, 8])
    plan = baseline.analyze(matrix[rows, columns], columns, offsets)
    for rhs in (torch.arange(4).float(), torch.ones(4)):
        original = rhs.clone()
        result = baseline.solve(plan, rhs)
        torch.testing.assert_close(matrix @ result, original)
        torch.testing.assert_close(rhs, original)


def test_missing_diagonal_is_not_a_baseline(baseline):
    import torch

    with pytest.raises(ValueError, match="diagonal"):
        baseline.analyze(torch.ones(2), torch.tensor([0, 0]), torch.tensor([0, 1, 2]))
