"""Time-bounded CVRP optimization orchestrator (independent of Streamlit)."""

from __future__ import annotations

import time
from typing import Callable, Optional

import numpy as np

from src.cvrp.clarke_wright import parallel_clarke_wright, sequential_clarke_wright
from src.cvrp.distance import build_distance_matrix
from src.cvrp.local_search import (
    build_granular_neighbors,
    compute_solution_cost,
    improve_solution,
    sisrs_ruin_and_recreate,
    try_reduce_routes,
)
from src.cvrp.models import CVRPInstance, SolveProgress, SolveResult
from src.cvrp.validator import validate_solution

DEFAULT_TIME_LIMIT_SECONDS: float = 30.0
DEFAULT_SEED: int = 42


def _index_routes_to_node_ids(
    index_routes: list[list[int]],
    ordered_node_ids: list[int],
    depot_id: int,
) -> tuple[tuple[int, ...], ...]:
    """Convert internal 1-based customer index routes into depot-bounded node ID tuples."""
    converted: list[tuple[int, ...]] = []
    for r in index_routes:
        if r:
            converted.append((depot_id, *(ordered_node_ids[idx] for idx in r), depot_id))
    return tuple(converted)


def solve_cvrp(
    instance: CVRPInstance,
    time_limit_seconds: float = DEFAULT_TIME_LIMIT_SECONDS,
    seed: int = DEFAULT_SEED,
    max_vehicles: Optional[int] = None,
    progress_callback: Optional[Callable[[float, int, str], None]] = None,
    telemetry_callback: Optional[Callable[[SolveProgress], None]] = None,
) -> SolveResult:
    """Solve a single-depot CVRP instance under a strict monotonic wall-clock limit.

    Starts the monotonic timer before distance-matrix construction and preprocessing,
    evaluates a multi-construction Clarke-Wright portfolio (Parallel, Parametric
    Gaskell/Paessens, Sequential, and randomized tie-breaking), and optimizes via
    VND local search (2-opt, Or-opt, Relocate 1-0, Chain 2-0, Swap 1-1, Exchange 2-1,
    2-opt*) paired with SISRs Ruin-and-Recreate, Record-to-Record acceptance, and
    an elite solution pool until the deadline approaches.
    """
    if time_limit_seconds <= 0:
        raise ValueError("time_limit_seconds must be positive.")
    if max_vehicles is not None and max_vehicles <= 0:
        raise ValueError("max_vehicles must be positive when specified.")

    start_time = time.monotonic()
    hard_deadline = start_time + time_limit_seconds
    safety_margin = min(0.30, 0.05 * time_limit_seconds)
    search_deadline = hard_deadline - safety_margin

    # Quick mathematical feasibility pre-checks
    if instance.max_customer_demand > instance.capacity:
        elapsed = time.monotonic() - start_time
        empty_val = validate_solution(instance, [], max_vehicles=max_vehicles)
        return SolveResult(
            instance_name=instance.name,
            feasible=False,
            routes=(),
            route_details=(),
            total_distance=None,
            initial_distance=None,
            initial_vehicles=0,
            vehicles_used=0,
            elapsed_seconds=elapsed,
            time_to_best_seconds=None,
            time_limit_seconds=time_limit_seconds,
            seed=seed,
            iterations=0,
            moves_accepted=0,
            restarts=0,
            validation=empty_val,
            construction_attempts=0,
            history=(),
            status_message=(
                f"Infeasible input: maximum customer demand ({instance.max_customer_demand}) "
                f"exceeds vehicle capacity ({instance.capacity})."
            ),
            max_vehicles_limit=max_vehicles,
        )

    if max_vehicles is not None and instance.total_demand > max_vehicles * instance.capacity:
        elapsed = time.monotonic() - start_time
        empty_val = validate_solution(instance, [], max_vehicles=max_vehicles)
        return SolveResult(
            instance_name=instance.name,
            feasible=False,
            routes=(),
            route_details=(),
            total_distance=None,
            initial_distance=None,
            initial_vehicles=0,
            vehicles_used=0,
            elapsed_seconds=elapsed,
            time_to_best_seconds=None,
            time_limit_seconds=time_limit_seconds,
            seed=seed,
            iterations=0,
            moves_accepted=0,
            restarts=0,
            validation=empty_val,
            construction_attempts=0,
            history=(),
            status_message=(
                f"Infeasible fleet constraint: total demand ({instance.total_demand}) exceeds "
                f"fleet capacity ({max_vehicles} * {instance.capacity} = {max_vehicles * instance.capacity})."
            ),
            max_vehicles_limit=max_vehicles,
        )

    ordered_node_ids = [instance.depot_id, *instance.customer_ids]
    demands = np.array([instance.demands[nid] for nid in ordered_node_ids], dtype=np.int64)
    demands_py = demands.tolist()

    # Preprocessing inside the monotonic budget
    dist = build_distance_matrix(ordered_node_ids, instance.coords)
    dist_py = dist.tolist()
    neighbors = build_granular_neighbors(dist, k=40)

    rng = np.random.default_rng(seed)
    history: list[tuple[float, int, str]] = []
    construction_attempts = 0
    total_iterations = 0
    total_moves = 0
    restarts = 0

    def _emit(best_d: Optional[int], init_d: Optional[int], stage: str, record_hist: bool = False) -> None:
        t_now = time.monotonic() - start_time
        if record_hist and best_d is not None:
            history.append((t_now, best_d, stage))
        if progress_callback and best_d is not None and record_hist:
            progress_callback(t_now, best_d, stage)
        if telemetry_callback:
            telemetry_callback(
                SolveProgress(
                    elapsed_seconds=t_now,
                    best_distance=best_d,
                    initial_distance=init_d,
                    construction_attempts=construction_attempts,
                    moves_accepted=total_moves,
                    iterations=total_iterations,
                    stage=stage,
                )
            )

    def _is_feasible_internal(cand_routes: list[list[int]]) -> bool:
        seen = 0
        for r in cand_routes:
            if not r:
                continue
            r_load = 0
            for c in r:
                r_load += demands_py[c]
                seen += 1
            if r_load > instance.capacity:
                return False
        return seen == len(ordered_node_ids) - 1

    def _fit_fleet(cand_routes: list[list[int]]) -> tuple[list[list[int]], int, bool]:
        if max_vehicles is not None and len(cand_routes) > max_vehicles:
            cand_routes = try_reduce_routes(
                cand_routes, dist_py, demands_py, instance.capacity, max_vehicles, search_deadline
            )
        cost = compute_solution_cost(cand_routes, dist_py)
        ok = _is_feasible_internal(cand_routes) and (max_vehicles is None or len(cand_routes) <= max_vehicles)
        return cand_routes, cost, ok

    # 1. Standard deterministic Parallel Clarke-Wright (lambda=1.0, mu=0.0)
    cw_routes, _, cw_merges = parallel_clarke_wright(
        dist=dist,
        dist_py=dist_py,
        demands=demands,
        capacity=instance.capacity,
        deadline=search_deadline,
        lam=1.0,
        mu=0.0,
        allow_nonpositive_for_fleet=max_vehicles is not None,
        target_max_routes=max_vehicles,
    )
    construction_attempts += 1
    total_moves += cw_merges
    cw_routes, initial_distance, best_ok = _fit_fleet(cw_routes)
    initial_vehicles = len(cw_routes)

    best_routes = [list(r) for r in cw_routes]
    best_dist = initial_distance
    time_to_best = time.monotonic() - start_time
    _emit(best_dist, initial_distance, "Clarke-Wright Initial", record_hist=True)

    # 2. Multi-Construction Portfolio (Parametric Parallel CW + Sequential CW + Randomized CW)
    portfolio_candidates: list[tuple[int, list[list[int]], str]] = [(best_dist, best_routes, "Parallel CW (1.0, 0.0)")]
    seen_costs: set[tuple[int, int]] = {(len(best_routes), best_dist)}

    cw_params: list[tuple[float, float, float, str]] = [
        (0.90, 0.00, 0.00, "Parametric CW (0.90, 0.00)"),
        (1.10, 0.00, 0.00, "Parametric CW (1.10, 0.00)"),
        (0.80, 0.00, 0.00, "Parametric CW (0.80, 0.00)"),
        (1.20, 0.00, 0.00, "Parametric CW (1.20, 0.00)"),
        (1.00, 0.15, 0.00, "Gaskell CW (1.00, 0.15)"),
        (1.00, 0.30, 0.00, "Gaskell CW (1.00, 0.30)"),
        (0.90, 0.20, 0.00, "Gaskell CW (0.90, 0.20)"),
        (1.15, 0.15, 0.00, "Gaskell CW (1.15, 0.15)"),
        (0.75, 0.10, 0.00, "Gaskell CW (0.75, 0.10)"),
        (1.30, 0.00, 0.00, "Parametric CW (1.30, 0.00)"),
        (1.00, 0.00, 0.03, "Randomized CW (noise=3%)"),
        (1.00, 0.10, 0.04, "Randomized Gaskell CW"),
    ]

    # Allocate at most ~12% of time budget to multi-construction & initial elite seeding
    portfolio_deadline = min(search_deadline, start_time + min(3.5, 0.12 * time_limit_seconds))

    for lam, mu, noise, label in cw_params:
        if time.monotonic() >= portfolio_deadline:
            break
        c_routes, _, merges = parallel_clarke_wright(
            dist=dist,
            dist_py=dist_py,
            demands=demands,
            capacity=instance.capacity,
            deadline=search_deadline,
            lam=lam,
            mu=mu,
            noise_scale=noise,
            rng=rng if noise > 0.0 else None,
            allow_nonpositive_for_fleet=max_vehicles is not None,
            target_max_routes=max_vehicles,
        )
        construction_attempts += 1
        total_moves += merges
        c_routes, c_dist, c_ok = _fit_fleet(c_routes)
        sig = (len(c_routes), c_dist)
        if sig not in seen_costs:
            seen_costs.add(sig)
            portfolio_candidates.append((c_dist, c_routes, label))
        if (c_ok and not best_ok) or (c_ok == best_ok and c_dist < best_dist):
            best_routes = [list(r) for r in c_routes]
            best_dist = c_dist
            best_ok = c_ok
            time_to_best = time.monotonic() - start_time
            _emit(best_dist, initial_distance, label, record_hist=True)

    # Sequential CW variants (often produce distinct route topologies)
    for seed_mode in ("farthest", "largest_demand"):
        if time.monotonic() >= portfolio_deadline:
            break
        s_routes, _, merges = sequential_clarke_wright(
            dist=dist,
            dist_py=dist_py,
            demands=demands,
            capacity=instance.capacity,
            deadline=search_deadline,
            lam=1.0,
            mu=0.1,
            seed_mode=seed_mode,
        )
        construction_attempts += 1
        total_moves += merges
        s_routes, s_dist, s_ok = _fit_fleet(s_routes)
        sig = (len(s_routes), s_dist)
        if sig not in seen_costs:
            seen_costs.add(sig)
            portfolio_candidates.append((s_dist, s_routes, f"Sequential CW ({seed_mode})"))
        if (s_ok and not best_ok) or (s_ok == best_ok and s_dist < best_dist):
            best_routes = [list(r) for r in s_routes]
            best_dist = s_dist
            best_ok = s_ok
            time_to_best = time.monotonic() - start_time
            _emit(best_dist, initial_distance, f"Sequential CW ({seed_mode})", record_hist=True)

    # Polish top 4 distinct constructions to build a diverse Elite Pool
    portfolio_candidates.sort(key=lambda item: item[0])
    elite_pool: list[tuple[int, list[list[int]]]] = []
    elite_costs: set[int] = set()

    for idx_cand, (_, cand_r, cand_label) in enumerate(portfolio_candidates[:4]):
        if time.monotonic() >= search_deadline:
            break
        total_iterations += 1
        imp_r, _, moves = improve_solution(
            cand_r,
            dist_py,
            demands_py,
            instance.capacity,
            neighbors,
            search_deadline,
            rng=None if idx_cand == 0 else rng,
            intensify=(idx_cand == 0),
        )
        total_moves += moves
        imp_r, imp_dist, imp_ok = _fit_fleet(imp_r)

        if imp_ok and imp_dist not in elite_costs:
            elite_costs.add(imp_dist)
            elite_pool.append((imp_dist, [list(r) for r in imp_r]))

        if (imp_ok and not best_ok) or (imp_ok == best_ok and imp_dist < best_dist):
            best_routes = [list(r) for r in imp_r]
            best_dist = imp_dist
            best_ok = imp_ok
            time_to_best = time.monotonic() - start_time
            _emit(best_dist, initial_distance, f"VND Local Search ({cand_label})", record_hist=True)

    # Ensure best_routes also receives full intensify=True polish
    if time.monotonic() < search_deadline:
        total_iterations += 1
        imp_r, _, moves = improve_solution(
            best_routes, dist_py, demands_py, instance.capacity, neighbors, search_deadline, rng=rng, intensify=True
        )
        total_moves += moves
        imp_r, imp_dist, imp_ok = _fit_fleet(imp_r)
        if (imp_ok and not best_ok) or (imp_ok == best_ok and imp_dist < best_dist):
            best_routes = [list(r) for r in imp_r]
            best_dist = imp_dist
            best_ok = imp_ok
            time_to_best = time.monotonic() - start_time
            _emit(best_dist, initial_distance, "Deep VND Intensification", record_hist=True)

    if not elite_pool:
        elite_pool.append((best_dist, [list(r) for r in best_routes]))
    elite_pool.sort(key=lambda item: item[0])
    elite_pool = elite_pool[:6]

    # 3. Iterated Local Search: SISRs Ruin & Recreate + VND + Record-to-Record Acceptance + Elite Pool
    current_routes = [list(r) for r in best_routes]
    stagnant_iters = 0
    last_telemetry_time = time.monotonic()

    while time.monotonic() < search_deadline:
        total_iterations += 1

        if stagnant_iters >= 6:
            restarts += 1
            if restarts % 5 == 0:
                # Fresh perturbed CW construction restart
                lam = float(rng.uniform(0.75, 1.25))
                mu = float(rng.uniform(0.0, 0.25))
                cand_routes, _, merges = parallel_clarke_wright(
                    dist=dist,
                    dist_py=dist_py,
                    demands=demands,
                    capacity=instance.capacity,
                    deadline=search_deadline,
                    lam=lam,
                    mu=mu,
                    noise_scale=0.05,
                    rng=rng,
                    allow_nonpositive_for_fleet=max_vehicles is not None,
                    target_max_routes=max_vehicles,
                )
                construction_attempts += 1
                total_moves += merges
                stage_label = "Perturbed CW Restart + VND"
            else:
                # Jump back to best or top elite solution and apply fresh SISRs perturbation
                if elite_pool and float(rng.random()) < 0.35:
                    pick_idx = int(rng.integers(0, min(3, len(elite_pool))))
                    base_r = elite_pool[pick_idx][1]
                else:
                    base_r = best_routes
                cand_routes = sisrs_ruin_and_recreate(
                    base_r,
                    dist=dist,
                    dist_py=dist_py,
                    demands_py=demands_py,
                    capacity=instance.capacity,
                    neighbors=neighbors,
                    rng=rng,
                    deadline=search_deadline,
                    max_routes_allowed=max_vehicles,
                )
                stage_label = "Elite SISRs + VND"
            stagnant_iters = 0
        else:
            cand_routes = sisrs_ruin_and_recreate(
                current_routes,
                dist=dist,
                dist_py=dist_py,
                demands_py=demands_py,
                capacity=instance.capacity,
                neighbors=neighbors,
                rng=rng,
                deadline=search_deadline,
                max_routes_allowed=max_vehicles,
            )
            stage_label = "SISRs Ruin & Recreate + VND"

        if time.monotonic() >= search_deadline:
            break

        # Fast VND (1-0, 1-1, 2-opt*) first, then deep VND (2-0, 2-1) when promising
        cand_routes, _, moves = improve_solution(
            cand_routes,
            dist_py,
            demands_py,
            instance.capacity,
            neighbors,
            search_deadline,
            rng=rng,
            intensify=False,
        )
        total_moves += moves
        cand_routes, cand_dist, cand_ok = _fit_fleet(cand_routes)

        if cand_ok and cand_dist <= best_dist * 1.008 and time.monotonic() < search_deadline:
            cand_routes, _, deep_moves = improve_solution(
                cand_routes,
                dist_py,
                demands_py,
                instance.capacity,
                neighbors,
                search_deadline,
                rng=rng,
                intensify=True,
            )
            total_moves += deep_moves
            cand_routes, cand_dist, cand_ok = _fit_fleet(cand_routes)

        better = (cand_ok and not best_ok) or (cand_ok == best_ok and cand_dist < best_dist)
        if better:
            best_routes = [list(r) for r in cand_routes]
            best_dist = cand_dist
            best_ok = cand_ok
            current_routes = [list(r) for r in cand_routes]
            stagnant_iters = 0
            time_to_best = time.monotonic() - start_time

            if cand_ok and cand_dist not in elite_costs:
                elite_costs.add(cand_dist)
                elite_pool.append((cand_dist, [list(r) for r in cand_routes]))
                elite_pool.sort(key=lambda item: item[0])
                elite_pool = elite_pool[:6]

            _emit(best_dist, initial_distance, stage_label, record_hist=True)
            last_telemetry_time = time.monotonic()
        else:
            stagnant_iters += 1
            # Tight Record-to-Record Travel (RRT): linear cooling from 0.6% down to 0.05%
            frac_elapsed = min(1.0, (time.monotonic() - start_time) / time_limit_seconds)
            rrt_tol = 0.0055 * (1.0 - frac_elapsed) + 0.0005
            if cand_ok and cand_dist <= best_dist * (1.0 + rrt_tol):
                current_routes = [list(r) for r in cand_routes]

            if time.monotonic() - last_telemetry_time >= 1.0:
                _emit(best_dist, initial_distance, stage_label, record_hist=False)
                last_telemetry_time = time.monotonic()

    # Stop optimization timer right before post-run independent validation
    optimization_elapsed = time.monotonic() - start_time

    node_routes = _index_routes_to_node_ids(best_routes, ordered_node_ids, instance.depot_id)
    validation = validate_solution(
        instance,
        node_routes,
        reported_total_distance=best_dist,
        max_vehicles=max_vehicles,
    )

    if validation.is_feasible:
        status_msg = (
            f"Feasible solution verified: total distance {validation.recalculated_total_distance:,} "
            f"across {validation.vehicles_used} vehicles."
        )
    else:
        status_msg = (
            "No feasible solution satisfying all constraints was found within the time limit. "
            "Failure to find a solution does not prove infeasibility. "
            + " | ".join(validation.errors[:3])
        )

    return SolveResult(
        instance_name=instance.name,
        feasible=validation.is_feasible,
        routes=node_routes,
        route_details=validation.recalculated_routes,
        total_distance=validation.recalculated_total_distance if validation.is_feasible else None,
        initial_distance=initial_distance,
        initial_vehicles=initial_vehicles,
        vehicles_used=validation.vehicles_used,
        elapsed_seconds=optimization_elapsed,
        time_to_best_seconds=time_to_best if validation.is_feasible else None,
        time_limit_seconds=time_limit_seconds,
        seed=seed,
        iterations=total_iterations,
        moves_accepted=total_moves,
        restarts=restarts,
        validation=validation,
        construction_attempts=construction_attempts,
        history=tuple(history),
        status_message=status_msg,
        max_vehicles_limit=max_vehicles,
    )
