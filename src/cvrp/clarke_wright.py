"""Parallel Clarke-Wright Savings Algorithm implemented from scratch for CVRP."""

from __future__ import annotations

import time
from typing import Optional

import numpy as np


def parallel_clarke_wright(
    dist: np.ndarray,
    demands: np.ndarray,
    capacity: int,
    deadline: float,
    lam: float = 1.0,
    noise_scale: float = 0.0,
    rng: Optional[np.random.Generator] = None,
    allow_nonpositive_for_fleet: bool = False,
    target_max_routes: Optional[int] = None,
) -> tuple[list[list[int]], int, int]:
    """Construct feasible CVRP routes using the Parallel Clarke-Wright Savings variant.

    Node index 0 is the depot; indices 1..n are customers.

    Steps:
    1. Initialize each customer i in {1..n} on its own single-customer route [i].
    2. Compute pairwise savings s(i, j) = d(0, i) + d(0, j) - lam * d(i, j).
    3. Sort eligible savings pairs in descending order.
    4. Greedily merge distinct routes when i and j are valid route endpoints and
       combined load <= capacity, reversing route orientation when needed to join
       endpoints without creating duplicates or disconnected paths.
    5. Terminate when all eligible pairs are processed or the monotonic deadline hits.

    Returns:
        (routes_idx, total_distance, merges_performed)
    """
    n = len(demands) - 1
    if n <= 0:
        return [], 0, 0

    # 1. Individual route per customer
    routes: dict[int, list[int]] = {i: [i] for i in range(1, n + 1)}
    route_loads: dict[int, int] = {i: int(demands[i]) for i in range(1, n + 1)}
    cust_to_route: list[int] = list(range(n + 1))

    if n == 1:
        total_dist = int(dist[0, 1] + dist[1, 0])
        return [[1]], total_dist, 0

    # 2. Vectorized pairwise savings matrix for customers 1..n
    d0 = dist[0, 1:].astype(np.float64)
    d_ij = dist[1:, 1:].astype(np.float64)
    iu, ju = np.triu_indices(n, k=1)
    savings = d0[iu] + d0[ju] - lam * d_ij[iu, ju]

    if noise_scale > 0.0 and rng is not None:
        perturbation = rng.uniform(1.0 - noise_scale, 1.0 + noise_scale, size=savings.shape)
        savings = savings * perturbation

    if not allow_nonpositive_for_fleet:
        mask = savings > 0.0
        iu = iu[mask]
        ju = ju[mask]
        savings = savings[mask]

    # 3. Sort descending
    order = np.argsort(-savings, kind="mergesort")
    sorted_u = iu[order] + 1  # convert 0-based customer idx to 1-based node idx
    sorted_v = ju[order] + 1
    sorted_s = savings[order]

    merges = 0
    active_routes = n

    # 4. Parallel merging of feasible endpoints
    for idx in range(len(order)):
        if (idx & 2047) == 0 and time.monotonic() >= deadline:
            break

        if not allow_nonpositive_for_fleet and sorted_s[idx] <= 0.0:
            break
        if allow_nonpositive_for_fleet and sorted_s[idx] <= 0.0:
            if target_max_routes is None or active_routes <= target_max_routes:
                break

        u = int(sorted_u[idx])
        v = int(sorted_v[idx])

        ru = cust_to_route[u]
        rv = cust_to_route[v]
        if ru == rv:
            continue

        if route_loads[ru] + route_loads[rv] > capacity:
            continue

        list_u = routes[ru]
        list_v = routes[rv]

        u_is_front = list_u[0] == u
        u_is_back = list_u[-1] == u
        if not (u_is_front or u_is_back):
            continue

        v_is_front = list_v[0] == v
        v_is_back = list_v[-1] == v
        if not (v_is_front or v_is_back):
            continue

        # Join endpoints cleanly: orient list_u so u is at the end, list_v so v is at the start
        if u_is_front and not u_is_back:
            list_u.reverse()
        if v_is_back and not v_is_front:
            list_v.reverse()

        list_u.extend(list_v)
        route_loads[ru] += route_loads[rv]
        for c in list_v:
            cust_to_route[c] = ru

        del routes[rv]
        del route_loads[rv]
        merges += 1
        active_routes -= 1

    final_routes = [r for r in routes.values() if r]
    total_dist = 0
    for r in final_routes:
        total_dist += int(dist[0, r[0]]) + int(dist[r[-1], 0])
        for k in range(len(r) - 1):
            total_dist += int(dist[r[k], r[k + 1]])

    return final_routes, total_dist, merges
