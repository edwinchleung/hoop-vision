"""Classic dynamic time warping for 1D motion curves."""

from __future__ import annotations

from collections.abc import Sequence


def dtw_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """Return the accumulated absolute-difference DTW cost of two sequences."""
    left, right = _as_floats(a), _as_floats(b)
    return _cost_matrix(left, right)[-1][-1]


def dtw_path(a: Sequence[float], b: Sequence[float]) -> list[tuple[int, int]]:
    """Return the DTW alignment path from (0, 0) to the last indices."""
    left, right = _as_floats(a), _as_floats(b)
    cost = _cost_matrix(left, right)
    i = len(left) - 1
    j = len(right) - 1
    path = [(i, j)]
    while i > 0 or j > 0:
        i, j = _previous_cell(cost, i, j)
        path.append((i, j))
    path.reverse()
    return path


def _as_floats(values: Sequence[float]) -> list[float]:
    series = [float(value) for value in values]
    if not series:
        raise ValueError("DTW sequences must be non-empty")
    return series


def _cost_matrix(left: list[float], right: list[float]) -> list[list[float]]:
    rows = len(left)
    cols = len(right)
    cost = [[0.0] * cols for _ in range(rows)]
    cost[0][0] = abs(left[0] - right[0])
    for i in range(1, rows):
        cost[i][0] = cost[i - 1][0] + abs(left[i] - right[0])
    for j in range(1, cols):
        cost[0][j] = cost[0][j - 1] + abs(left[0] - right[j])
    for i in range(1, rows):
        for j in range(1, cols):
            local = abs(left[i] - right[j])
            cost[i][j] = local + min(cost[i - 1][j], cost[i][j - 1], cost[i - 1][j - 1])
    return cost


def _previous_cell(cost: list[list[float]], i: int, j: int) -> tuple[int, int]:
    if i == 0:
        return 0, j - 1
    if j == 0:
        return i - 1, 0
    diagonal = cost[i - 1][j - 1]
    vertical = cost[i - 1][j]
    horizontal = cost[i][j - 1]
    best = min(diagonal, vertical, horizontal)
    if diagonal == best:
        return i - 1, j - 1
    if vertical == best:
        return i - 1, j
    return i, j - 1
