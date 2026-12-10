"""Unit tests for exact TSPLIB EUC_2D integer distance calculations."""

from __future__ import annotations

import numpy as np

from src.cvrp.distance import build_distance_matrix, compute_route_distance, euc_2d_distance


def test_euc_2d_rounding_rule() -> None:
    # sqrt(1^2 + 1^2) = 1.4142 -> floor(1.4142 + 0.5) = 1
    assert euc_2d_distance(0, 0, 1, 1) == 1
    # sqrt(2^2 + 3^2) = sqrt(13) = 3.60555 -> floor(3.60555 + 0.5) = 4
    assert euc_2d_distance(0, 0, 2, 3) == 4
    # Exact tie at .5: distance = 0.5 -> floor(0.5 + 0.5) = 1
    assert euc_2d_distance(0, 0, 0.5, 0) == 1
    # Exact integer: 3-4-5 triangle
    assert euc_2d_distance(0, 0, 3, 4) == 5


def test_route_distance_sums_integer_edges_including_depot_legs() -> None:
    coords = {1: (0.0, 0.0), 2: (1.0, 1.0), 3: (2.0, 2.0)}
    # d(1,2)=1, d(2,3)=1, d(3,1)=floor(sqrt(8)+0.5)=floor(2.8284+0.5)=3 => sum=5
    # Note: floating-point sum would be 1.4142 + 1.4142 + 2.8284 = 5.6568 -> 6 (different!)
    assert compute_route_distance([1, 2, 3, 1], coords) == 5


def test_distance_matrix_matches_scalar_euc_2d() -> None:
    coords = {1: (10.0, 20.0), 2: (13.0, 24.0), 3: (15.0, 22.0)}
    ids = [1, 2, 3]
    mat = build_distance_matrix(ids, coords)
    assert mat.dtype == np.int64
    for i, ni in enumerate(ids):
        for j, nj in enumerate(ids):
            expected = 0 if i == j else euc_2d_distance(*coords[ni], *coords[nj])
            assert int(mat[i, j]) == expected
