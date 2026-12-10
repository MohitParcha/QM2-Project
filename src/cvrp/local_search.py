"""Local search operators and ruin-and-recreate diversification for CVRP."""

from __future__ import annotations

import time
from typing import Optional

import numpy as np


def compute_route_cost(route: list[int], dist: np.ndarray) -> int:
    """Compute exact integer distance of a single route (with implicit depot 0)."""
    if not route:
        return 0
    cost = int(dist[0, route[0]]) + int(dist[route[-1], 0])
    for k in range(len(route) - 1):
        cost += int(dist[route[k], route[k + 1]])
    return cost


def compute_solution_cost(routes: list[list[int]], dist: np.ndarray) -> int:
    """Compute exact integer total distance of a list of routes."""
    return sum(compute_route_cost(r, dist) for r in routes if r)


def build_granular_neighbors(dist: np.ndarray, k: int = 35) -> list[list[int]]:
    """Precompute nearest k customer indices (1..n) for every node 0..n."""
    n_total = dist.shape[0]
    k_eff = min(k, max(0, n_total - 2))
    neighbors: list[list[int]] = [[] for _ in range(n_total)]
    for i in range(n_total):
        row = dist[i, 1:]
        order = np.argsort(row, kind="quicksort")
        nbrs = []
        for idx in order:
            c = int(idx) + 1
            if c != i:
                nbrs.append(c)
                if len(nbrs) >= k_eff:
                    break
        neighbors[i] = nbrs
    return neighbors


def _intra_2opt_route(route: list[int], dist: np.ndarray) -> tuple[bool, int]:
    """Apply first-improvement intra-route 2-opt until local optimum on one route."""
    m = len(route)
    if m < 2:
        return False, 0

    improved_any = False
    total_delta = 0
    improved = True
    while improved:
        improved = False
        for i in range(m - 1):
            a = 0 if i == 0 else route[i - 1]
            b = route[i]
            ab = int(dist[a, b])
            for j in range(i + 1, m):
                c = route[j]
                d = 0 if j == m - 1 else route[j + 1]
                delta = int(dist[a, c]) + int(dist[b, d]) - ab - int(dist[c, d])
                if delta < 0:
                    route[i : j + 1] = reversed(route[i : j + 1])
                    total_delta += delta
                    improved = True
                    improved_any = True
                    break
            if improved:
                break
    return improved_any, total_delta


def _intra_or_opt_route(route: list[int], dist: np.ndarray) -> tuple[bool, int]:
    """Relocate chains of length 1, 2, or 3 within the same route."""
    m = len(route)
    if m < 3:
        return False, 0

    improved_any = False
    total_delta = 0
    improved = True
    while improved:
        improved = False
        for chain_len in (1, 2, 3):
            if m <= chain_len + 1:
                continue
            for i in range(m - chain_len + 1):
                a = 0 if i == 0 else route[i - 1]
                first = route[i]
                last = route[i + chain_len - 1]
                b = 0 if i + chain_len == m else route[i + chain_len]
                rem_delta = int(dist[a, b]) - int(dist[a, first]) - int(dist[last, b])

                for j in range(m + 1):
                    if i <= j <= i + chain_len:
                        continue
                    p = 0 if j == 0 else route[j - 1]
                    q = 0 if j == m else route[j]
                    ins_delta = int(dist[p, first]) + int(dist[last, q]) - int(dist[p, q])
                    delta = rem_delta + ins_delta
                    if delta < 0:
                        chain = route[i : i + chain_len]
                        if j > i:
                            new_route = route[:i] + route[i + chain_len : j] + chain + route[j:]
                        else:
                            new_route = route[:j] + chain + route[j:i] + route[i + chain_len :]
                        route[:] = new_route
                        total_delta += delta
                        improved = True
                        improved_any = True
                        break
                if improved:
                    break
            if improved:
                break
    return improved_any, total_delta


def improve_solution(
    routes: list[list[int]],
    dist: np.ndarray,
    demands: np.ndarray,
    capacity: int,
    neighbors: list[list[int]],
    deadline: float,
    rng: Optional[np.random.Generator] = None,
) -> tuple[list[list[int]], int, int]:
    """Run Variable Neighborhood Descent with don't-look-bit pruning.

    Operators: intra-route 2-opt, intra-route Or-opt, granular inter-route
    Relocate (1-0), Swap (1-1), and 2-opt*. Every move preserves feasibility
    and strictly reduces exact integer EUC_2D distance.
    """
    routes = [list(r) for r in routes if r]
    loads = [sum(int(demands[c]) for c in r) for r in routes]
    moves_accepted = 0

    n = len(demands) - 1
    cust_route = [0] * (n + 1)
    cust_pos = [0] * (n + 1)

    def rebuild_positions(route_indices: Optional[list[int]] = None) -> None:
        targets = range(len(routes)) if route_indices is None else route_indices
        for r_idx in targets:
            r = routes[r_idx]
            for pos, c in enumerate(r):
                cust_route[c] = r_idx
                cust_pos[c] = pos

    def build_prefix_loads(r_idx: int) -> list[int]:
        pl = [0]
        acc = 0
        for c in routes[r_idx]:
            acc += int(demands[c])
            pl.append(acc)
        return pl

    # Initial intra-route polish
    for r in routes:
        if time.monotonic() >= deadline:
            break
        ok1, _ = _intra_2opt_route(r, dist)
        ok2, _ = _intra_or_opt_route(r, dist)
        if ok1 or ok2:
            moves_accepted += 1

    rebuild_positions()
    prefix_loads = [build_prefix_loads(r_idx) for r_idx in range(len(routes))]

    # Don't-look bits: skip customers whose neighborhoods were exhausted without change
    dlb_rel = [False] * (n + 1)
    dlb_swp = [False] * (n + 1)
    dlb_2os = [False] * (n + 1)

    def reactivate_route_nodes(r_idx: int) -> None:
        for node in routes[r_idx]:
            dlb_rel[node] = False
            dlb_swp[node] = False
            dlb_2os[node] = False

    customer_order = list(range(1, n + 1))
    dirty_routes: set[int] = set()

    outer_improved = True
    while outer_improved and time.monotonic() < deadline:
        outer_improved = False
        if rng is not None:
            rng.shuffle(customer_order)

        # 1. Inter-route Relocate (1-0) using granular neighbors
        for u in customer_order:
            if time.monotonic() >= deadline:
                break
            if dlb_rel[u]:
                continue
            r1 = cust_route[u]
            pos1 = cust_pos[u]
            route1 = routes[r1]
            if not route1:
                continue

            dem_u = int(demands[u])
            a = 0 if pos1 == 0 else route1[pos1 - 1]
            b = 0 if pos1 == len(route1) - 1 else route1[pos1 + 1]
            rem_delta = int(dist[a, b]) - int(dist[a, u]) - int(dist[u, b])

            best_delta = 0
            best_target: Optional[tuple[int, int]] = None
            seen_positions: set[tuple[int, int]] = set()

            for v in neighbors[u]:
                r2 = cust_route[v]
                if r2 == r1 or loads[r2] + dem_u > capacity:
                    continue
                pos2 = cust_pos[v]
                route2 = routes[r2]
                for ins_pos in (pos2, pos2 + 1):
                    key = (r2, ins_pos)
                    if key in seen_positions:
                        continue
                    seen_positions.add(key)
                    p = 0 if ins_pos == 0 else route2[ins_pos - 1]
                    q = 0 if ins_pos == len(route2) else route2[ins_pos]
                    delta = rem_delta + int(dist[p, u]) + int(dist[u, q]) - int(dist[p, q])
                    if delta < best_delta:
                        best_delta = delta
                        best_target = key

            if best_target is not None:
                r2, ins_pos = best_target
                route1.pop(pos1)
                routes[r2].insert(ins_pos, u)
                loads[r1] -= dem_u
                loads[r2] += dem_u
                _intra_2opt_route(routes[r1], dist)
                _intra_2opt_route(routes[r2], dist)
                rebuild_positions([r1, r2])
                prefix_loads[r1] = build_prefix_loads(r1)
                prefix_loads[r2] = build_prefix_loads(r2)
                reactivate_route_nodes(r1)
                reactivate_route_nodes(r2)
                dirty_routes.add(r1)
                dirty_routes.add(r2)
                moves_accepted += 1
                outer_improved = True
            else:
                dlb_rel[u] = True

        if time.monotonic() >= deadline:
            break

        # 2. Inter-route Swap (1-1) using granular neighbors
        for u in customer_order:
            if time.monotonic() >= deadline:
                break
            if dlb_swp[u]:
                continue
            r1 = cust_route[u]
            pos1 = cust_pos[u]
            route1 = routes[r1]
            dem_u = int(demands[u])
            a1 = 0 if pos1 == 0 else route1[pos1 - 1]
            b1 = 0 if pos1 == len(route1) - 1 else route1[pos1 + 1]
            old_u_edges = int(dist[a1, u]) + int(dist[u, b1])

            best_delta = 0
            best_v: Optional[int] = None

            for v in neighbors[u]:
                r2 = cust_route[v]
                if r2 == r1:
                    continue
                dem_v = int(demands[v])
                if loads[r1] - dem_u + dem_v > capacity or loads[r2] - dem_v + dem_u > capacity:
                    continue
                pos2 = cust_pos[v]
                route2 = routes[r2]
                a2 = 0 if pos2 == 0 else route2[pos2 - 1]
                b2 = 0 if pos2 == len(route2) - 1 else route2[pos2 + 1]
                delta = (
                    int(dist[a1, v]) + int(dist[v, b1]) - old_u_edges
                    + int(dist[a2, u]) + int(dist[u, b2]) - int(dist[a2, v]) - int(dist[v, b2])
                )
                if delta < best_delta:
                    best_delta = delta
                    best_v = v

            if best_v is not None:
                v = best_v
                r2 = cust_route[v]
                pos2 = cust_pos[v]
                dem_v = int(demands[v])
                routes[r1][pos1], routes[r2][pos2] = v, u
                loads[r1] += dem_v - dem_u
                loads[r2] += dem_u - dem_v
                _intra_2opt_route(routes[r1], dist)
                _intra_2opt_route(routes[r2], dist)
                rebuild_positions([r1, r2])
                prefix_loads[r1] = build_prefix_loads(r1)
                prefix_loads[r2] = build_prefix_loads(r2)
                reactivate_route_nodes(r1)
                reactivate_route_nodes(r2)
                dirty_routes.add(r1)
                dirty_routes.add(r2)
                moves_accepted += 1
                outer_improved = True
            else:
                dlb_swp[u] = True

        if time.monotonic() >= deadline:
            break

        # 3. Inter-route 2-opt* (tail exchange & reverse cross-exchange)
        for u in customer_order:
            if time.monotonic() >= deadline:
                break
            if dlb_2os[u]:
                continue
            r1 = cust_route[u]
            route1 = routes[r1]
            if not route1:
                continue
            i = cust_pos[u]
            next1 = 0 if i + 1 == len(route1) else route1[i + 1]
            load_p1 = prefix_loads[r1][i + 1]
            load_s1 = loads[r1] - load_p1

            moved_2opt_star = False
            for v in neighbors[u]:
                r2 = cust_route[v]
                if r2 == r1 or not routes[r2]:
                    continue
                route2 = routes[r2]
                j = cust_pos[v]

                for j_split in (j - 1, j):
                    prev2 = 0 if j_split < 0 else route2[j_split]
                    next2 = 0 if j_split + 1 >= len(route2) else route2[j_split + 1]
                    load_p2 = prefix_loads[r2][j_split + 1]
                    load_s2 = loads[r2] - load_p2

                    if load_p1 + load_s2 <= capacity and load_p2 + load_s1 <= capacity:
                        delta1 = (
                            int(dist[u, next2]) + int(dist[prev2, next1])
                            - int(dist[u, next1]) - int(dist[prev2, next2])
                        )
                        if delta1 < 0:
                            routes[r1] = route1[: i + 1] + route2[j_split + 1 :]
                            routes[r2] = route2[: j_split + 1] + route1[i + 1 :]
                            loads[r1] = load_p1 + load_s2
                            loads[r2] = load_p2 + load_s1
                            _intra_2opt_route(routes[r1], dist)
                            _intra_2opt_route(routes[r2], dist)
                            rebuild_positions([r1, r2])
                            prefix_loads[r1] = build_prefix_loads(r1)
                            prefix_loads[r2] = build_prefix_loads(r2)
                            reactivate_route_nodes(r1)
                            reactivate_route_nodes(r2)
                            dirty_routes.add(r1)
                            dirty_routes.add(r2)
                            moves_accepted += 1
                            outer_improved = True
                            moved_2opt_star = True
                            break

                    if load_p1 + load_p2 <= capacity and load_s1 + load_s2 <= capacity:
                        delta2 = (
                            int(dist[u, prev2]) + int(dist[next1, next2])
                            - int(dist[u, next1]) - int(dist[prev2, next2])
                        )
                        if delta2 < 0:
                            routes[r1] = route1[: i + 1] + list(reversed(route2[: j_split + 1]))
                            routes[r2] = list(reversed(route1[i + 1 :])) + route2[j_split + 1 :]
                            loads[r1] = load_p1 + load_p2
                            loads[r2] = load_s1 + load_s2
                            _intra_2opt_route(routes[r1], dist)
                            _intra_2opt_route(routes[r2], dist)
                            rebuild_positions([r1, r2])
                            prefix_loads[r1] = build_prefix_loads(r1)
                            prefix_loads[r2] = build_prefix_loads(r2)
                            reactivate_route_nodes(r1)
                            reactivate_route_nodes(r2)
                            dirty_routes.add(r1)
                            dirty_routes.add(r2)
                            moves_accepted += 1
                            outer_improved = True
                            moved_2opt_star = True
                            break
                if moved_2opt_star:
                    break

            if not moved_2opt_star:
                dlb_2os[u] = True

        # Polish only dirty routes with Or-opt, then prune empty routes if any
        if dirty_routes and time.monotonic() < deadline:
            for r_idx in list(dirty_routes):
                if time.monotonic() >= deadline:
                    break
                if routes[r_idx]:
                    ok_or, _ = _intra_or_opt_route(routes[r_idx], dist)
                    if ok_or:
                        moves_accepted += 1
                        reactivate_route_nodes(r_idx)
                        outer_improved = True
            dirty_routes.clear()
            if any(not r for r in routes):
                routes = [r for r in routes if r]
                loads = [sum(int(demands[c]) for c in r) for r in routes]
                prefix_loads = [build_prefix_loads(r_idx) for r_idx in range(len(routes))]
            rebuild_positions()

    clean_routes = [r for r in routes if r]
    return clean_routes, compute_solution_cost(clean_routes, dist), moves_accepted


def ruin_and_recreate(
    routes: list[list[int]],
    dist: np.ndarray,
    demands: np.ndarray,
    capacity: int,
    neighbors: list[list[int]],
    rng: np.random.Generator,
    deadline: float,
    max_routes_allowed: Optional[int] = None,
) -> list[list[int]]:
    """Perturb a solution via radial or string ruin followed by regret-2 / cheapest insertion."""
    routes = [list(r) for r in routes if r]
    if not routes:
        return routes

    n = len(demands) - 1
    num_remove = int(rng.integers(max(6, n // 25), max(12, min(42, n // 6)) + 1))
    num_remove = min(num_remove, n)

    removed_set: set[int] = set()
    # Alternate between radial cluster removal and multi-route string removal
    if float(rng.random()) < 0.5:
        seed_cust = int(rng.integers(1, n + 1))
        removed_set.add(seed_cust)
        for nbr in neighbors[seed_cust]:
            if len(removed_set) >= num_remove:
                break
            removed_set.add(nbr)
    else:
        # String removal across adjacent routes near a seed customer
        seed_cust = int(rng.integers(1, n + 1))
        cust_r = {}
        for r_idx, r in enumerate(routes):
            for pos, c in enumerate(r):
                cust_r[c] = (r_idx, pos)
        visited_routes: set[int] = set()
        candidates = [seed_cust, *neighbors[seed_cust]]
        for c in candidates:
            if len(removed_set) >= num_remove:
                break
            r_idx, pos = cust_r[c]
            if r_idx in visited_routes:
                continue
            visited_routes.add(r_idx)
            r = routes[r_idx]
            seg_len = min(len(r), int(rng.integers(2, min(8, max(2, len(r))) + 1)))
            start = max(0, min(len(r) - seg_len, pos - seg_len // 2))
            for k in range(start, start + seg_len):
                removed_set.add(r[k])
                if len(removed_set) >= num_remove:
                    break

    if len(removed_set) < num_remove:
        seed_cust = next(iter(removed_set))
        order = np.argsort(dist[seed_cust, 1:])
        for idx in order:
            removed_set.add(int(idx) + 1)
            if len(removed_set) >= num_remove:
                break

    new_routes: list[list[int]] = []
    for r in routes:
        filtered = [c for c in r if c not in removed_set]
        if filtered:
            new_routes.append(filtered)

    loads = [sum(int(demands[c]) for c in r) for r in new_routes]
    unassigned = list(removed_set)
    rng.shuffle(unassigned)

    noise_level = float(rng.choice([0.0, 0.0, 0.02, 0.05]))

    while unassigned and time.monotonic() < deadline:
        best_c: Optional[int] = None
        best_score = -1e18
        best_choice: Optional[tuple[int, int]] = None

        candidates = unassigned if len(unassigned) <= 25 else unassigned[:25]

        for c in candidates:
            dem_c = int(demands[c])
            best1_cost = float("inf")
            best1_loc: Optional[tuple[int, int]] = None
            best2_cost = float("inf")

            for r_idx, r in enumerate(new_routes):
                if loads[r_idx] + dem_c > capacity:
                    continue
                for pos in range(len(r) + 1):
                    p = 0 if pos == 0 else r[pos - 1]
                    q = 0 if pos == len(r) else r[pos]
                    delta = float(dist[p, c] + dist[c, q] - dist[p, q])
                    if noise_level > 0.0:
                        delta *= float(rng.uniform(1.0 - noise_level, 1.0 + noise_level))
                    if delta < best1_cost:
                        best2_cost = best1_cost
                        best1_cost = delta
                        best1_loc = (r_idx, pos)
                    elif delta < best2_cost:
                        best2_cost = delta

            new_route_cost = float(dist[0, c] + dist[c, 0])
            if max_routes_allowed is None or len(new_routes) < max_routes_allowed:
                if best1_loc is None:
                    best1_cost = new_route_cost
                    best1_loc = (-1, 0)
                    best2_cost = new_route_cost * 1.5
                elif new_route_cost < best2_cost:
                    best2_cost = new_route_cost

            if best1_loc is None:
                best1_cost = new_route_cost
                best1_loc = (-1, 0)
                best2_cost = new_route_cost

            regret = best2_cost - best1_cost
            score = regret - 0.1 * best1_cost
            if score > best_score:
                best_score = score
                best_c = c
                best_choice = best1_loc

        if best_c is None or best_choice is None:
            break

        unassigned.remove(best_c)
        r_idx, pos = best_choice
        if r_idx == -1:
            new_routes.append([best_c])
            loads.append(int(demands[best_c]))
        else:
            new_routes[r_idx].insert(pos, best_c)
            loads[r_idx] += int(demands[best_c])

    if unassigned:
        for c in unassigned:
            placed = False
            dem_c = int(demands[c])
            for r_idx, r in enumerate(new_routes):
                if loads[r_idx] + dem_c <= capacity:
                    r.append(c)
                    loads[r_idx] += dem_c
                    placed = True
                    break
            if not placed:
                new_routes.append([c])
                loads.append(dem_c)

    return new_routes


def try_reduce_routes(
    routes: list[list[int]],
    dist: np.ndarray,
    demands: np.ndarray,
    capacity: int,
    max_routes: int,
    deadline: float,
) -> list[list[int]]:
    """Attempt to consolidate smallest routes into others to satisfy a fleet limit."""
    routes = [list(r) for r in routes if r]
    if len(routes) <= max_routes:
        return routes

    routes.sort(key=lambda r: (sum(int(demands[c]) for c in r), len(r)))

    while len(routes) > max_routes and time.monotonic() < deadline:
        victim = routes.pop(0)
        loads = [sum(int(demands[c]) for c in r) for r in routes]
        leftover: list[int] = []

        for c in sorted(victim, key=lambda x: -int(demands[x])):
            dem_c = int(demands[c])
            best_delta = float("inf")
            best_loc: Optional[tuple[int, int]] = None
            for r_idx, r in enumerate(routes):
                if loads[r_idx] + dem_c <= capacity:
                    for pos in range(len(r) + 1):
                        p = 0 if pos == 0 else r[pos - 1]
                        q = 0 if pos == len(r) else r[pos]
                        delta = int(dist[p, c] + dist[c, q] - dist[p, q])
                        if delta < best_delta:
                            best_delta = delta
                            best_loc = (r_idx, pos)
            if best_loc is not None:
                r_idx, pos = best_loc
                routes[r_idx].insert(pos, c)
                loads[r_idx] += dem_c
            else:
                leftover.append(c)

        if leftover:
            routes.append(leftover)
            break
        routes.sort(key=lambda r: (sum(int(demands[c]) for c in r), len(r)))

    return routes
