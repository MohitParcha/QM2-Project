"""High-speed CVRP local search (VND with DLB) and SISRs ruin-and-recreate."""

from __future__ import annotations

import time
from typing import Optional

import numpy as np


def compute_route_cost(route: list[int], dist_py: list[list[int]]) -> int:
    """Compute exact integer distance of one route (implicit depot 0 at both ends)."""
    if not route:
        return 0
    d0 = dist_py[0]
    cost = d0[route[0]] + dist_py[route[-1]][0]
    for k in range(len(route) - 1):
        cost += dist_py[route[k]][route[k + 1]]
    return cost


def compute_solution_cost(routes: list[list[int]], dist_py: list[list[int]]) -> int:
    """Compute exact integer total distance across all non-empty routes."""
    return sum(compute_route_cost(r, dist_py) for r in routes if r)


def build_granular_neighbors(dist: np.ndarray, k: int = 40) -> list[list[int]]:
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


def _intra_2opt_route(route: list[int], dist_py: list[list[int]]) -> tuple[bool, int]:
    """Apply first-improvement intra-route 2-opt until local optimum."""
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
            da = dist_py[a]
            db = dist_py[b]
            ab = da[b]
            for j in range(i + 1, m):
                c = route[j]
                d = 0 if j == m - 1 else route[j + 1]
                delta = da[c] + db[d] - ab - dist_py[c][d]
                if delta < 0:
                    route[i : j + 1] = reversed(route[i : j + 1])
                    total_delta += delta
                    improved = True
                    improved_any = True
                    break
            if improved:
                break
    return improved_any, total_delta


def _intra_or_opt_route(route: list[int], dist_py: list[list[int]]) -> tuple[bool, int]:
    """Relocate chains of length 1, 2, or 3 within the same route (both orientations for >=2)."""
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
                rem_delta = dist_py[a][b] - dist_py[a][first] - dist_py[last][b]

                for j in range(m + 1):
                    if i <= j <= i + chain_len:
                        continue
                    p = 0 if j == 0 else route[j - 1]
                    q = 0 if j == m else route[j]
                    pq = dist_py[p][q]

                    # Forward orientation
                    ins_fwd = dist_py[p][first] + dist_py[last][q] - pq
                    best_d = rem_delta + ins_fwd
                    rev_flag = False

                    if chain_len >= 2:
                        ins_rev = dist_py[p][last] + dist_py[first][q] - pq
                        if rem_delta + ins_rev < best_d:
                            best_d = rem_delta + ins_rev
                            rev_flag = True

                    if best_d < 0:
                        chain = route[i : i + chain_len]
                        if rev_flag:
                            chain.reverse()
                        if j > i:
                            route[:] = route[:i] + route[i + chain_len : j] + chain + route[j:]
                        else:
                            route[:] = route[:j] + chain + route[j:i] + route[i + chain_len :]
                        total_delta += best_d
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
    dist_py: list[list[int]],
    demands_py: list[int],
    capacity: int,
    neighbors: list[list[int]],
    deadline: float,
    rng: Optional[np.random.Generator] = None,
    intensify: bool = True,
) -> tuple[list[list[int]], int, int]:
    """Variable Neighborhood Descent using fast Python list lookups & Don't-Look Bits.

    Neighborhoods:
    - Intra-route 2-opt and Or-opt(1,2,3)
    - Inter-route Relocate (1-0)
    - Inter-route Chain Relocate (2-0) (with reversal option)
    - Inter-route Swap (1-1)
    - Inter-route Exchange (2-1) (with reversal option)
    - Inter-route 2-opt* (tail exchange and cross-reversal)
    """
    routes = [list(r) for r in routes if r]
    if not routes:
        return [], 0, 0

    loads = [sum(demands_py[c] for c in r) for r in routes]
    moves_accepted = 0

    n = len(demands_py) - 1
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
            acc += demands_py[c]
            pl.append(acc)
        return pl

    # Initial intra-route polish
    for r in routes:
        ok1, _ = _intra_2opt_route(r, dist_py)
        ok2, _ = _intra_or_opt_route(r, dist_py)
        if ok1 or ok2:
            moves_accepted += 1

    rebuild_positions()
    prefix_loads = [build_prefix_loads(r_idx) for r_idx in range(len(routes))]

    dlb_10 = [False] * (n + 1)
    dlb_20 = [False] * (n + 1)
    dlb_11 = [False] * (n + 1)
    dlb_21 = [False] * (n + 1)
    dlb_2os = [False] * (n + 1)

    def reactivate_route_nodes(r_idx: int) -> None:
        for node in routes[r_idx]:
            dlb_10[node] = False
            dlb_20[node] = False
            dlb_11[node] = False
            dlb_21[node] = False
            dlb_2os[node] = False

    customer_order = list(range(1, n + 1))
    dirty_routes: set[int] = set()

    outer_improved = True
    while outer_improved and time.monotonic() < deadline:
        outer_improved = False
        if rng is not None:
            rng.shuffle(customer_order)

        # 1. Inter-route Relocate (1-0)
        for idx_u, u in enumerate(customer_order):
            if (idx_u & 63) == 0 and time.monotonic() >= deadline:
                break
            if dlb_10[u]:
                continue
            r1 = cust_route[u]
            route1 = routes[r1]
            if not route1:
                continue
            pos1 = cust_pos[u]
            dem_u = demands_py[u]
            a = 0 if pos1 == 0 else route1[pos1 - 1]
            b = 0 if pos1 == len(route1) - 1 else route1[pos1 + 1]
            du = dist_py[u]
            rem_delta = dist_py[a][b] - dist_py[a][u] - du[b]

            best_delta = 0
            best_target: Optional[tuple[int, int]] = None
            seen_pos: set[tuple[int, int]] = set()

            for v in neighbors[u]:
                r2 = cust_route[v]
                if r2 == r1 or loads[r2] + dem_u > capacity:
                    continue
                pos2 = cust_pos[v]
                route2 = routes[r2]
                len2 = len(route2)
                for ins_pos in (pos2, pos2 + 1):
                    key = (r2, ins_pos)
                    if key in seen_pos:
                        continue
                    seen_pos.add(key)
                    p = 0 if ins_pos == 0 else route2[ins_pos - 1]
                    q = 0 if ins_pos == len2 else route2[ins_pos]
                    delta = rem_delta + dist_py[p][u] + du[q] - dist_py[p][q]
                    if delta < best_delta:
                        best_delta = delta
                        best_target = key

            if best_target is not None:
                r2, ins_pos = best_target
                route1.pop(pos1)
                routes[r2].insert(ins_pos, u)
                loads[r1] -= dem_u
                loads[r2] += dem_u
                _intra_2opt_route(routes[r1], dist_py)
                _intra_2opt_route(routes[r2], dist_py)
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
                dlb_10[u] = True

        if time.monotonic() >= deadline:
            break

        # 2. Inter-route Swap (1-1)
        for idx_u, u in enumerate(customer_order):
            if (idx_u & 63) == 0 and time.monotonic() >= deadline:
                break
            if dlb_11[u]:
                continue
            r1 = cust_route[u]
            route1 = routes[r1]
            if not route1:
                continue
            pos1 = cust_pos[u]
            dem_u = demands_py[u]
            a1 = 0 if pos1 == 0 else route1[pos1 - 1]
            b1 = 0 if pos1 == len(route1) - 1 else route1[pos1 + 1]
            da1 = dist_py[a1]
            db1 = dist_py[b1]
            old_u = da1[u] + dist_py[u][b1]
            du = dist_py[u]

            best_delta = 0
            best_v: Optional[int] = None

            for v in neighbors[u]:
                r2 = cust_route[v]
                if r2 == r1:
                    continue
                dem_v = demands_py[v]
                if loads[r1] - dem_u + dem_v > capacity or loads[r2] - dem_v + dem_u > capacity:
                    continue
                pos2 = cust_pos[v]
                route2 = routes[r2]
                a2 = 0 if pos2 == 0 else route2[pos2 - 1]
                b2 = 0 if pos2 == len(route2) - 1 else route2[pos2 + 1]
                dv = dist_py[v]
                delta = (
                    da1[v] + dv[b1] - old_u
                    + dist_py[a2][u] + du[b2] - dist_py[a2][v] - dv[b2]
                )
                if delta < best_delta:
                    best_delta = delta
                    best_v = v

            if best_v is not None:
                v = best_v
                r2 = cust_route[v]
                pos2 = cust_pos[v]
                dem_v = demands_py[v]
                routes[r1][pos1], routes[r2][pos2] = v, u
                loads[r1] += dem_v - dem_u
                loads[r2] += dem_u - dem_v
                _intra_2opt_route(routes[r1], dist_py)
                _intra_2opt_route(routes[r2], dist_py)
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
                dlb_11[u] = True

        if time.monotonic() >= deadline:
            break

        # 3. Inter-route 2-opt* (tail exchange and reverse cross-exchange)
        for idx_u, u in enumerate(customer_order):
            if (idx_u & 63) == 0 and time.monotonic() >= deadline:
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
            du = dist_py[u]
            dnext1 = dist_py[next1]
            u_next1 = du[next1]

            moved_2os = False
            for v in neighbors[u]:
                r2 = cust_route[v]
                if r2 == r1 or not routes[r2]:
                    continue
                route2 = routes[r2]
                j = cust_pos[v]
                len2 = len(route2)

                for j_split in (j - 1, j):
                    prev2 = 0 if j_split < 0 else route2[j_split]
                    next2 = 0 if j_split + 1 >= len2 else route2[j_split + 1]
                    load_p2 = prefix_loads[r2][j_split + 1]
                    load_s2 = loads[r2] - load_p2
                    old_e = u_next1 + dist_py[prev2][next2]

                    if load_p1 + load_s2 <= capacity and load_p2 + load_s1 <= capacity:
                        if du[next2] + dist_py[prev2][next1] - old_e < 0:
                            routes[r1] = route1[: i + 1] + route2[j_split + 1 :]
                            routes[r2] = route2[: j_split + 1] + route1[i + 1 :]
                            loads[r1] = load_p1 + load_s2
                            loads[r2] = load_p2 + load_s1
                            _intra_2opt_route(routes[r1], dist_py)
                            _intra_2opt_route(routes[r2], dist_py)
                            rebuild_positions([r1, r2])
                            prefix_loads[r1] = build_prefix_loads(r1)
                            prefix_loads[r2] = build_prefix_loads(r2)
                            reactivate_route_nodes(r1)
                            reactivate_route_nodes(r2)
                            dirty_routes.add(r1)
                            dirty_routes.add(r2)
                            moves_accepted += 1
                            outer_improved = True
                            moved_2os = True
                            break

                    if load_p1 + load_p2 <= capacity and load_s1 + load_s2 <= capacity:
                        if du[prev2] + dnext1[next2] - old_e < 0:
                            routes[r1] = route1[: i + 1] + list(reversed(route2[: j_split + 1]))
                            routes[r2] = list(reversed(route1[i + 1 :])) + route2[j_split + 1 :]
                            loads[r1] = load_p1 + load_p2
                            loads[r2] = load_s1 + load_s2
                            _intra_2opt_route(routes[r1], dist_py)
                            _intra_2opt_route(routes[r2], dist_py)
                            rebuild_positions([r1, r2])
                            prefix_loads[r1] = build_prefix_loads(r1)
                            prefix_loads[r2] = build_prefix_loads(r2)
                            reactivate_route_nodes(r1)
                            reactivate_route_nodes(r2)
                            dirty_routes.add(r1)
                            dirty_routes.add(r2)
                            moves_accepted += 1
                            outer_improved = True
                            moved_2os = True
                            break
                if moved_2os:
                    break

            if not moved_2os:
                dlb_2os[u] = True

        # 4 & 5. Higher-order Chain Relocate (2-0) & Exchange (2-1) when intensify=True
        if intensify and time.monotonic() < deadline:
            # 4. Chain Relocate (2-0): move pair (u1, u2) to another route
            for idx_u, u1 in enumerate(customer_order):
                if (idx_u & 63) == 0 and time.monotonic() >= deadline:
                    break
                if dlb_20[u1]:
                    continue
                r1 = cust_route[u1]
                route1 = routes[r1]
                pos1 = cust_pos[u1]
                if pos1 + 1 >= len(route1):
                    continue
                u2 = route1[pos1 + 1]
                dem_pair = demands_py[u1] + demands_py[u2]
                a = 0 if pos1 == 0 else route1[pos1 - 1]
                b = 0 if pos1 + 2 >= len(route1) else route1[pos1 + 2]
                rem_delta = dist_py[a][b] - dist_py[a][u1] - dist_py[u2][b]
                du1 = dist_py[u1]
                du2 = dist_py[u2]
                edge_12 = du1[u2]  # symmetric

                best_delta = 0
                best_20: Optional[tuple[int, int, bool]] = None
                seen_pos20: set[tuple[int, int]] = set()

                for v in neighbors[u1]:
                    r2 = cust_route[v]
                    if r2 == r1 or loads[r2] + dem_pair > capacity:
                        continue
                    pos2 = cust_pos[v]
                    route2 = routes[r2]
                    len2 = len(route2)
                    for ins_pos in (pos2, pos2 + 1):
                        key = (r2, ins_pos)
                        if key in seen_pos20:
                            continue
                        seen_pos20.add(key)
                        p = 0 if ins_pos == 0 else route2[ins_pos - 1]
                        q = 0 if ins_pos == len2 else route2[ins_pos]
                        pq = dist_py[p][q]

                        d_fwd = rem_delta + dist_py[p][u1] + edge_12 + du2[q] - pq
                        if d_fwd < best_delta:
                            best_delta = d_fwd
                            best_20 = (r2, ins_pos, False)

                        d_rev = rem_delta + dist_py[p][u2] + edge_12 + du1[q] - pq
                        if d_rev < best_delta:
                            best_delta = d_rev
                            best_20 = (r2, ins_pos, True)

                if best_20 is not None:
                    r2, ins_pos, rev_pair = best_20
                    del route1[pos1 : pos1 + 2]
                    pair = [u2, u1] if rev_pair else [u1, u2]
                    routes[r2][ins_pos:ins_pos] = pair
                    loads[r1] -= dem_pair
                    loads[r2] += dem_pair
                    _intra_2opt_route(routes[r1], dist_py)
                    _intra_2opt_route(routes[r2], dist_py)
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
                    dlb_20[u1] = True

            if time.monotonic() >= deadline:
                break

            # 5. Exchange (2-1): swap adjacent pair (u1, u2) in r1 with single v in r2
            for idx_u, u1 in enumerate(customer_order):
                if (idx_u & 63) == 0 and time.monotonic() >= deadline:
                    break
                if dlb_21[u1]:
                    continue
                r1 = cust_route[u1]
                route1 = routes[r1]
                pos1 = cust_pos[u1]
                if pos1 + 1 >= len(route1):
                    continue
                u2 = route1[pos1 + 1]
                dem_pair = demands_py[u1] + demands_py[u2]
                a1 = 0 if pos1 == 0 else route1[pos1 - 1]
                b1 = 0 if pos1 + 2 >= len(route1) else route1[pos1 + 2]
                du1 = dist_py[u1]
                du2 = dist_py[u2]
                edge_12 = du1[u2]
                old_1 = dist_py[a1][u1] + edge_12 + du2[b1]

                best_delta = 0
                best_21: Optional[tuple[int, bool]] = None

                for v in neighbors[u1]:
                    r2 = cust_route[v]
                    if r2 == r1:
                        continue
                    dem_v = demands_py[v]
                    if loads[r1] - dem_pair + dem_v > capacity or loads[r2] - dem_v + dem_pair > capacity:
                        continue
                    pos2 = cust_pos[v]
                    route2 = routes[r2]
                    a2 = 0 if pos2 == 0 else route2[pos2 - 1]
                    b2 = 0 if pos2 == len(route2) - 1 else route2[pos2 + 1]
                    dv = dist_py[v]
                    d_r1 = dist_py[a1][v] + dv[b1] - old_1
                    old_2 = dist_py[a2][v] + dv[b2]

                    d_fwd = d_r1 + dist_py[a2][u1] + edge_12 + du2[b2] - old_2
                    if d_fwd < best_delta:
                        best_delta = d_fwd
                        best_21 = (v, False)

                    d_rev = d_r1 + dist_py[a2][u2] + edge_12 + du1[b2] - old_2
                    if d_rev < best_delta:
                        best_delta = d_rev
                        best_21 = (v, True)

                if best_21 is not None:
                    v, rev_pair = best_21
                    r2 = cust_route[v]
                    pos2 = cust_pos[v]
                    dem_v = demands_py[v]
                    routes[r1][pos1 : pos1 + 2] = [v]
                    routes[r2][pos2 : pos2 + 1] = [u2, u1] if rev_pair else [u1, u2]
                    loads[r1] += dem_v - dem_pair
                    loads[r2] += dem_pair - dem_v
                    _intra_2opt_route(routes[r1], dist_py)
                    _intra_2opt_route(routes[r2], dist_py)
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
                    dlb_21[u1] = True

        # Intra Or-opt polish only on modified routes
        if dirty_routes and time.monotonic() < deadline:
            for r_idx in list(dirty_routes):
                if routes[r_idx]:
                    ok_or, _ = _intra_or_opt_route(routes[r_idx], dist_py)
                    if ok_or:
                        moves_accepted += 1
                        prefix_loads[r_idx] = build_prefix_loads(r_idx)
                        reactivate_route_nodes(r_idx)
                        outer_improved = True
            dirty_routes.clear()
            if any(not r for r in routes):
                routes = [r for r in routes if r]
                loads = [sum(demands_py[c] for c in r) for r in routes]
                prefix_loads = [build_prefix_loads(r_idx) for r_idx in range(len(routes))]
            rebuild_positions()

    clean_routes = [r for r in routes if r]
    return clean_routes, compute_solution_cost(clean_routes, dist_py), moves_accepted


def sisrs_ruin_and_recreate(
    routes: list[list[int]],
    dist: np.ndarray,
    dist_py: list[list[int]],
    demands_py: list[int],
    capacity: int,
    neighbors: list[list[int]],
    rng: np.random.Generator,
    deadline: float,
    max_routes_allowed: Optional[int] = None,
) -> list[list[int]]:
    """SISRs-style string/split-string/radial ruin with cached incremental insertion.

    Removes synchronized strings across spatially neighboring routes and reinserts
    using cached incremental cheapest / Regret-2 insertion with optional blink noise.
    """
    routes = [list(r) for r in routes if r]
    if not routes:
        return routes

    n = len(demands_py) - 1
    avg_route_len = n / max(1, len(routes))
    # Adaptive ruin size: 5% to 18% of customers (capped for speed)
    min_rem = max(8, n // 20)
    max_rem = max(14, min(64, n // 5))
    target_remove = min(n, int(rng.integers(min_rem, max_rem + 1)))

    removed_set: set[int] = set()
    mode_roll = float(rng.random())

    if mode_roll < 0.65:
        # SISRs adjacent string & split-string removal across spatially nearby routes
        seed_cust = int(rng.integers(1, n + 1))
        cust_r: dict[int, tuple[int, int]] = {}
        for r_idx, r in enumerate(routes):
            for pos, c in enumerate(r):
                cust_r[c] = (r_idx, pos)

        visited_routes: set[int] = set()
        l_max = max(4, min(14, int(round(avg_route_len * 0.9))))
        for c in [seed_cust, *neighbors[seed_cust]]:
            if len(removed_set) >= target_remove:
                break
            r_idx, pos = cust_r[c]
            if r_idx in visited_routes:
                continue
            visited_routes.add(r_idx)
            r = routes[r_idx]
            r_len = len(r)
            seg_len = min(r_len, int(rng.integers(2, max(2, min(r_len, l_max)) + 1)))

            if seg_len >= 4 and r_len >= seg_len + 1 and float(rng.random()) < 0.45:
                # Split-string removal: leave 1 intact customer in the middle
                total_span = min(r_len, seg_len + 1)
                start = max(0, min(r_len - total_span, pos - total_span // 2))
                skip_pos = start + total_span // 2
                for k in range(start, start + total_span):
                    if k != skip_pos:
                        removed_set.add(r[k])
            else:
                start = max(0, min(r_len - seg_len, pos - seg_len // 2))
                for k in range(start, start + seg_len):
                    removed_set.add(r[k])
    else:
        # Radial cluster removal
        seed_cust = int(rng.integers(1, n + 1))
        removed_set.add(seed_cust)
        for nbr in neighbors[seed_cust]:
            if len(removed_set) >= target_remove:
                break
            removed_set.add(nbr)

    if len(removed_set) < target_remove:
        seed_cust = next(iter(removed_set))
        order = np.argsort(dist[seed_cust, 1:])
        for idx in order:
            removed_set.add(int(idx) + 1)
            if len(removed_set) >= target_remove:
                break

    new_routes: list[list[int]] = []
    for r in routes:
        filtered = [c for c in r if c not in removed_set]
        if filtered:
            new_routes.append(filtered)

    loads = [sum(demands_py[c] for c in r) for r in new_routes]
    unassigned = list(removed_set)

    # Diversified insertion order
    order_roll = float(rng.random())
    if order_roll < 0.45:
        rng.shuffle(unassigned)
    elif order_roll < 0.70:
        unassigned.sort(key=lambda c: -demands_py[c])
    elif order_roll < 0.85:
        unassigned.sort(key=lambda c: -dist_py[0][c])
    else:
        unassigned.sort(key=lambda c: dist_py[0][c])

    use_regret = float(rng.random()) < 0.55
    blink_rate = 0.02 if not use_regret else 0.0

    # Fast sequential blink insertion OR incremental cached Regret-2 insertion
    if not use_regret:
        for c in unassigned:
            if time.monotonic() >= deadline:
                new_routes.append([c])
                loads.append(demands_py[c])
                continue
            dem_c = demands_py[c]
            dc = dist_py[c]
            best_delta = 10**15
            best_loc: Optional[tuple[int, int]] = None

            for r_idx, r in enumerate(new_routes):
                if loads[r_idx] + dem_c > capacity:
                    continue
                r_len = len(r)
                for pos in range(r_len + 1):
                    if blink_rate > 0.0 and float(rng.random()) < blink_rate:
                        continue
                    p = 0 if pos == 0 else r[pos - 1]
                    q = 0 if pos == r_len else r[pos]
                    delta = dist_py[p][c] + dc[q] - dist_py[p][q]
                    if delta < best_delta:
                        best_delta = delta
                        best_loc = (r_idx, pos)

            if best_loc is None:
                new_routes.append([c])
                loads.append(dem_c)
            else:
                r_idx, pos = best_loc
                new_routes[r_idx].insert(pos, c)
                loads[r_idx] += dem_c
        return new_routes

    # Incremental cached Regret-2 insertion: cache best (delta, pos) per (c, r_idx)
    INF = 10**15

    def best_in_route(c: int, r: list[int]) -> tuple[int, int]:
        dc = dist_py[c]
        r_len = len(r)
        bd = INF
        bp = 0
        for pos in range(r_len + 1):
            p = 0 if pos == 0 else r[pos - 1]
            q = 0 if pos == r_len else r[pos]
            delta = dist_py[p][c] + dc[q] - dist_py[p][q]
            if delta < bd:
                bd = delta
                bp = pos
        return bd, bp

    # cache[c][r_idx] = (best_delta, best_pos)
    cache: dict[int, list[tuple[int, int]]] = {}
    for c in unassigned:
        dem_c = demands_py[c]
        row: list[tuple[int, int]] = []
        for r_idx, r in enumerate(new_routes):
            if loads[r_idx] + dem_c <= capacity:
                row.append(best_in_route(c, r))
            else:
                row.append((INF, 0))
        cache[c] = row

    unassigned_set = set(unassigned)
    while unassigned_set and time.monotonic() < deadline:
        best_c: Optional[int] = None
        best_score = -1e18
        best_choice: Optional[tuple[int, int]] = None

        for c in unassigned_set:
            dem_c = demands_py[c]
            row = cache[c]
            b1_cost = INF
            b1_loc: Optional[tuple[int, int]] = None
            b2_cost = INF

            for r_idx, (d_val, pos) in enumerate(row):
                if loads[r_idx] + dem_c > capacity:
                    continue
                if d_val < b1_cost:
                    b2_cost = b1_cost
                    b1_cost = d_val
                    b1_loc = (r_idx, pos)
                elif d_val < b2_cost:
                    b2_cost = d_val

            new_r_cost = dist_py[0][c] + dist_py[c][0]
            if max_routes_allowed is None or len(new_routes) < max_routes_allowed:
                if b1_loc is None:
                    b1_cost = new_r_cost
                    b1_loc = (-1, 0)
                    b2_cost = int(new_r_cost * 1.5)
                elif new_r_cost < b2_cost:
                    b2_cost = new_r_cost

            if b1_loc is None:
                b1_cost = new_r_cost
                b1_loc = (-1, 0)
                b2_cost = new_r_cost

            score = (b2_cost - b1_cost) - 0.1 * b1_cost
            if score > best_score:
                best_score = score
                best_c = c
                best_choice = b1_loc

        if best_c is None or best_choice is None:
            break

        unassigned_set.remove(best_c)
        r_idx, pos = best_choice
        if r_idx == -1:
            new_routes.append([best_c])
            loads.append(demands_py[best_c])
            new_r_idx = len(new_routes) - 1
            for rem_c in unassigned_set:
                if loads[new_r_idx] + demands_py[rem_c] <= capacity:
                    cache[rem_c].append(best_in_route(rem_c, new_routes[new_r_idx]))
                else:
                    cache[rem_c].append((INF, 0))
        else:
            new_routes[r_idx].insert(pos, best_c)
            loads[r_idx] += demands_py[best_c]
            # Recompute ONLY column r_idx!
            for rem_c in unassigned_set:
                if loads[r_idx] + demands_py[rem_c] <= capacity:
                    cache[rem_c][r_idx] = best_in_route(rem_c, new_routes[r_idx])
                else:
                    cache[rem_c][r_idx] = (INF, 0)

    if unassigned_set:
        for c in unassigned_set:
            placed = False
            dem_c = demands_py[c]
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
    dist_py: list[list[int]],
    demands_py: list[int],
    capacity: int,
    max_routes: int,
    deadline: float,
) -> list[list[int]]:
    """Attempt to consolidate smallest routes into others to satisfy a fleet limit."""
    routes = [list(r) for r in routes if r]
    if len(routes) <= max_routes:
        return routes

    routes.sort(key=lambda r: (sum(demands_py[c] for c in r), len(r)))

    while len(routes) > max_routes and time.monotonic() < deadline:
        victim = routes.pop(0)
        loads = [sum(demands_py[c] for c in r) for r in routes]
        leftover: list[int] = []

        for c in sorted(victim, key=lambda x: -demands_py[x]):
            dem_c = demands_py[c]
            dc = dist_py[c]
            best_delta = 10**15
            best_loc: Optional[tuple[int, int]] = None
            for r_idx, r in enumerate(routes):
                if loads[r_idx] + dem_c <= capacity:
                    r_len = len(r)
                    for pos in range(r_len + 1):
                        p = 0 if pos == 0 else r[pos - 1]
                        q = 0 if pos == r_len else r[pos]
                        delta = dist_py[p][c] + dc[q] - dist_py[p][q]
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
        routes.sort(key=lambda r: (sum(demands_py[c] for c in r), len(r)))

    return routes
