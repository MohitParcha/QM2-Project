"""Clarke-Wright Savings construction variants (Parallel, Parametric, Sequential)."""

from __future__ import annotations

import time
from typing import Optional

import numpy as np


def _compute_routes_cost_py(routes: list[list[int]], dist_py: list[list[int]]) -> int:
    """Compute exact integer distance for index routes with implicit depot 0."""
    total = 0
    d0 = dist_py[0]
    for r in routes:
        if not r:
            continue
        total += d0[r[0]] + dist_py[r[-1]][0]
        for k in range(len(r) - 1):
            total += dist_py[r[k]][r[k + 1]]
    return total


def parallel_clarke_wright(
    dist: np.ndarray,
    dist_py: list[list[int]],
    demands: np.ndarray,
    capacity: int,
    deadline: float,
    lam: float = 1.0,
    mu: float = 0.0,
    noise_scale: float = 0.0,
    rng: Optional[np.random.Generator] = None,
    allow_nonpositive_for_fleet: bool = False,
    target_max_routes: Optional[int] = None,
) -> tuple[list[list[int]], int, int]:
    """Construct feasible CVRP routes using Parallel Parametric Clarke-Wright Savings.

    Savings formula (Gaskell / Paessens):
        s(i, j) = d(0, i) + d(0, j) - lam * d(i, j) + mu * |d(0, i) - d(0, j)|

    Every customer starts in an individual route; eligible pairs are sorted descending
    and merged when endpoints and capacity constraints hold.
    """
    n = len(demands) - 1
    if n <= 0:
        return [], 0, 0
    if n == 1:
        return [[1]], dist_py[0][1] + dist_py[1][0], 0

    routes: dict[int, list[int]] = {i: [i] for i in range(1, n + 1)}
    route_loads: dict[int, int] = {i: int(demands[i]) for i in range(1, n + 1)}
    cust_to_route: list[int] = list(range(n + 1))

    d0 = dist[0, 1:].astype(np.float64)
    d_ij = dist[1:, 1:].astype(np.float64)
    iu, ju = np.triu_indices(n, k=1)

    savings = d0[iu] + d0[ju] - lam * d_ij[iu, ju]
    if mu != 0.0:
        savings = savings + mu * np.abs(d0[iu] - d0[ju])

    if noise_scale > 0.0 and rng is not None:
        perturbation = rng.uniform(1.0 - noise_scale, 1.0 + noise_scale, size=savings.shape)
        savings = savings * perturbation

    if not allow_nonpositive_for_fleet:
        mask = savings > 0.0
        iu = iu[mask]
        ju = ju[mask]
        savings = savings[mask]

    order = np.argsort(-savings, kind="mergesort")
    sorted_u = (iu[order] + 1).tolist()
    sorted_v = (ju[order] + 1).tolist()
    sorted_s = savings[order].tolist()

    merges = 0
    active_routes = n

    for idx in range(len(sorted_u)):
        if (idx & 4095) == 0 and time.monotonic() >= deadline:
            break

        s_val = sorted_s[idx]
        if not allow_nonpositive_for_fleet and s_val <= 0.0:
            break
        if allow_nonpositive_for_fleet and s_val <= 0.0:
            if target_max_routes is None or active_routes <= target_max_routes:
                break

        u = sorted_u[idx]
        v = sorted_v[idx]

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
    return final_routes, _compute_routes_cost_py(final_routes, dist_py), merges


def sequential_clarke_wright(
    dist: np.ndarray,
    dist_py: list[list[int]],
    demands: np.ndarray,
    capacity: int,
    deadline: float,
    lam: float = 1.0,
    mu: float = 0.0,
    seed_mode: str = "farthest",
) -> tuple[list[list[int]], int, int]:
    """Construct feasible CVRP routes using Sequential Clarke-Wright Savings.

    Builds one route at a time by starting from an unrouted seed customer and
    extending its head or tail with the highest-savings eligible customer until
    capacity is reached or no positive saving remains.
    """
    n = len(demands) - 1
    if n <= 0:
        return [], 0, 0
    if n == 1:
        return [[1]], dist_py[0][1] + dist_py[1][0], 0

    d0 = dist[0, 1:].astype(np.float64)
    d_ij = dist[1:, 1:].astype(np.float64)
    s_mat = d0[:, None] + d0[None, :] - lam * d_ij
    if mu != 0.0:
        s_mat = s_mat + mu * np.abs(d0[:, None] - d0[None, :])
    np.fill_diagonal(s_mat, -1e18)
    s_py = s_mat.tolist()

    dem_py = demands.tolist()
    unrouted = set(range(1, n + 1))

    if seed_mode == "largest_demand":
        seed_order = sorted(range(1, n + 1), key=lambda c: (-dem_py[c], -dist_py[0][c]))
    else:
        seed_order = sorted(range(1, n + 1), key=lambda c: (-dist_py[0][c], -dem_py[c]))

    routes: list[list[int]] = []
    merges = 0
    seed_idx = 0

    while unrouted and time.monotonic() < deadline:
        while seed_idx < len(seed_order) and seed_order[seed_idx] not in unrouted:
            seed_idx += 1
        if seed_idx >= len(seed_order):
            break

        start_c = seed_order[seed_idx]
        unrouted.remove(start_c)
        route = [start_c]
        load = dem_py[start_c]

        while unrouted:
            head = route[0]
            tail = route[-1]
            rem_cap = capacity - load
            best_s = 0.0
            best_c = -1
            attach_front = False

            row_head = s_py[head - 1]
            row_tail = s_py[tail - 1]
            for c in unrouted:
                if dem_py[c] > rem_cap:
                    continue
                sh = row_head[c - 1]
                if sh > best_s:
                    best_s = sh
                    best_c = c
                    attach_front = True
                st = row_tail[c - 1]
                if st > best_s:
                    best_s = st
                    best_c = c
                    attach_front = False

            if best_c == -1:
                break
            unrouted.remove(best_c)
            load += dem_py[best_c]
            if attach_front:
                route.insert(0, best_c)
            else:
                route.append(best_c)
            merges += 1

        routes.append(route)

    # Safety fallback if deadline interrupted mid-construction
    if unrouted:
        for c in sorted(unrouted):
            routes.append([c])

    return routes, _compute_routes_cost_py(routes, dist_py), merges
