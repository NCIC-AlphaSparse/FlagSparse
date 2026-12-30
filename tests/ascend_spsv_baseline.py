"""Independent PyTorch level solve for canonical lower triangular SpSV inputs."""

import numpy as np
import torch


def analyze(values, columns, offsets):
    pointers = offsets.cpu().numpy().astype(np.int64, copy=False)
    cols = columns.cpu().numpy()
    size = len(pointers) - 1
    diagonal = pointers[1:] - 1
    if np.any(np.diff(pointers) < 1) or not np.array_equal(
        cols[diagonal], np.arange(size)
    ):
        raise ValueError("SpSV requires a diagonal in every sorted lower triangular row")

    dependencies = cols.tolist()
    levels = []
    start = 0
    for end in diagonal.tolist():
        parents = map(levels.__getitem__, dependencies[start:end])
        levels.append(1 + max(parents, default=-1))
        start = end + 1
    levels = np.asarray(levels, dtype=np.int64)
    order = np.argsort(levels, kind="stable")
    widths = np.bincount(levels)
    row_bounds = np.cumsum(widths)
    counts = np.diff(pointers)[order] - 1
    ends = np.cumsum(counts)
    edge_bounds = ends[row_bounds - 1]
    positions = np.arange(counts.sum()) + np.repeat(diagonal[order] - ends, counts)
    local_rows = np.arange(size) - np.repeat(row_bounds - widths, widths)

    def device_index(array):
        return torch.as_tensor(array, device=values.device, dtype=torch.long)

    return (
        device_index(order),
        values.index_select(0, device_index(diagonal[order])),
        device_index(np.repeat(local_rows, counts)),
        columns.index_select(0, device_index(positions)),
        values.index_select(0, device_index(positions)),
        list(zip(row_bounds.tolist(), edge_bounds.tolist())),
    )


def solve(plan, rhs):
    rows, diagonal, destinations, sources, weights, bounds = plan
    result = torch.empty_like(rhs)
    ordered_rhs = rhs.index_select(0, rows)
    start = edge_start = 0
    for end, edge_end in bounds:
        current = ordered_rhs[start:end]
        if edge_end > edge_start:
            edges = slice(edge_start, edge_end)
            products = weights[edges] * result.index_select(0, sources[edges])
            current.index_add_(0, destinations[edges], products, alpha=-1)
        result.index_copy_(0, rows[start:end], current / diagonal[start:end])
        start, edge_start = end, edge_end
    return result
