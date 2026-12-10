"""Exact TSPLIB EUC_2D integer distance calculation helpers."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np


def euc_2d_distance(x1: float, y1: float, x2: float, y2: float) -> int:
    """Compute exact TSPLIB EUC_2D integer distance between two points.

    Formula: floor(sqrt((x1 - x2)^2 + (y1 - y2)^2) + 0.5)
    """
    dx = x1 - x2
    dy = y1 - y2
    return int(math.floor(math.sqrt(dx * dx + dy * dy) + 0.5))


def compute_route_distance(
    route: Sequence[int],
    coords: Mapping[int, tuple[float, float]],
) -> int:
    """Compute exact integer route distance by summing every consecutive edge."""
    if len(route) < 2:
        return 0
    total = 0
    for idx in range(len(route) - 1):
        x1, y1 = coords[route[idx]]
        x2, y2 = coords[route[idx + 1]]
        total += euc_2d_distance(x1, y1, x2, y2)
    return total


def build_distance_matrix(
    ordered_node_ids: Sequence[int],
    coords: Mapping[int, tuple[float, float]],
) -> np.ndarray:
    """Build symmetric N x N integer EUC_2D distance matrix in index order."""
    xy = np.array([coords[nid] for nid in ordered_node_ids], dtype=np.float64)
    dx = xy[:, 0:1] - xy[:, 0:1].T
    dy = xy[:, 1:2] - xy[:, 1:2].T
    dist = np.floor(np.sqrt(dx * dx + dy * dy) + 0.5).astype(np.int64)
    np.fill_diagonal(dist, 0)
    return dist
