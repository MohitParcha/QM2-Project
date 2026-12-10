"""Time-bounded CVRP optimization orchestrator (independent of Streamlit)."""

from __future__ import annotations

import time
from typing import Callable, Optional

import numpy as np

from src.cvrp.clarke_wright import parallel_clarke_wright
from src.cvrp.distance import build_distance_matrix
from src.cvrp.local_search import (
    build_granular_neighbors,
    compute_solution_cost,
    improve_solution,
    ruin_and_recreate,
    try_reduce_routes,
)
from src.cvrp.models import CVRPInstance, SolveResult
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
) -> SolveResult:
    """Solve a single-depot CVRP instance under a strict monotonic wall-clock limit.

    Starts the monotonic timer before distance-matrix construction and preprocessing,
    runs deterministic Parallel Clarke-Wright for the initial feasible solution, and
    iteratively improves via VND local search, ruin-and-recreate, and parametric
    restarts until the deadline approaches.
    """
    if time_limit_seconds <= 0:
        raise ValueError("time_limit_seconds must be positive.")
    if max_vehicles is not None and max_vehicles <= 0:
        raise ValueError("max_vehicles must be positive when specified.")

    start_time = time.monotonic()
    hard_deadline = start_time + time_limit_seconds
    # Reserve a tiny safety margin so complete return + validation stay cleanly <= time_limit_seconds
    safety_margin = min(0.25, 0.05 * time_limit_seconds)
    search_deadline = hard_deadline - safety_margin

    # Quick mathematical feasibility pre-checks (no solver claim of global infeasibility unless violated)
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
            history=(),
            status_message=(
                f"Infeasible fleet constraint: total demand ({instance.total_demand}) exceeds "
                f"fleet capacity ({max_vehicles} * {instance.capacity} = {max_vehicles * instance.capacity})."
            ),
            max_vehicles_limit=max_vehicles,
        )

    # Index 0 = depot, 1..n = customers
    ordered_node_ids = [instance.depot_id, *instance.customer_ids]
    demands = np.array([instance.demands[nid] for nid in ordered_node_ids], dtype=np.int64)

    # Distance matrix & preprocessing (included in the 30s budget)
    dist = build_distance_matrix(ordered_node_ids, instance.coords)
    neighbors = build_granular_neighbors(dist, k=35)

    rng = np.random.default_rng(seed)
    history: list[tuple[float, int, str]] = []

    # 1. Deterministic Parallel Clarke-Wright baseline (lambda = 1.0)
    cw_routes, cw_dist, cw_merges = parallel_clarke_wright(
        dist=dist,
        demands=demands,
        capacity=instance.capacity,
        deadline=search_deadline,
        lam=1.0,
        allow_nonpositive_for_fleet=max_vehicles is not None,
        target_max_routes=max_vehicles,
    )
    if max_vehicles is not None and len(cw_routes) > max_vehicles:
        cw_routes = try_reduce_routes(cw_routes, dist, demands, instance.capacity, max_vehicles, search_deadline)
        cw_dist = compute_solution_cost(cw_routes, dist)

    initial_distance = cw_dist
    initial_vehicles = len(cw_routes)
    t_now = time.monotonic() - start_time
    history.append((t_now, initial_distance, "Clarke-Wright Initial"))
    if progress_callback:
        progress_callback(t_now, initial_distance, "Clarke-Wright Initial")

    best_routes = [list(r) for r in cw_routes]
    best_dist = cw_dist
    best_feasible_under_fleet = max_vehicles is None or len(best_routes) <= max_vehicles
    time_to_best = t_now

    total_iterations = 0
    total_moves = cw_merges
    restarts = 0

    # 2. Improve initial Clarke-Wright solution via VND local search
    if time.monotonic() < search_deadline:
        improved_routes, improved_dist, moves = improve_solution(
            best_routes, dist, demands, instance.capacity, neighbors, search_deadline, rng=None
        )
        total_moves += moves
        total_iterations += 1
        if max_vehicles is not None and len(improved_routes) > max_vehicles:
            improved_routes = try_reduce_routes(
                improved_routes, dist, demands, instance.capacity, max_vehicles, search_deadline
            )
            improved_dist = compute_solution_cost(improved_routes, dist)

        imp_ok = max_vehicles is None or len(improved_routes) <= max_vehicles
        if (imp_ok and not best_feasible_under_fleet) or (imp_ok == best_feasible_under_fleet and improved_dist < best_dist):
            best_routes = [list(r) for r in improved_routes]
            best_dist = improved_dist
            best_feasible_under_fleet = imp_ok
            time_to_best = time.monotonic() - start_time
            history.append((time_to_best, best_dist, "Local Search (VND)"))
            if progress_callback:
                progress_callback(time_to_best, best_dist, "Local Search (VND)")

    # 3. Iterated Local Search (Ruin-and-Recreate + VND) & Parametric CW Restarts
    current_routes = [list(r) for r in best_routes]
    lambda_grid = [0.85, 1.15, 0.70, 1.30, 0.95, 1.05]
    stagnant_iters = 0

    while time.monotonic() < search_deadline:
        total_iterations += 1

        # Periodically try a parametric randomized Clarke-Wright restart
        if stagnant_iters >= 4 or (total_iterations % 6 == 0):
            lam = lambda_grid[restarts % len(lambda_grid)]
            restarts += 1
            cand_routes, _, merges = parallel_clarke_wright(
                dist=dist,
                demands=demands,
                capacity=instance.capacity,
                deadline=search_deadline,
                lam=lam,
                noise_scale=0.04,
                rng=rng,
                allow_nonpositive_for_fleet=max_vehicles is not None,
                target_max_routes=max_vehicles,
            )
            total_moves += merges
            stagnant_iters = 0
            phase_label = f"Parametric CW Restart (lambda={lam:.2f})"
        else:
            cand_routes = ruin_and_recreate(
                current_routes,
                dist=dist,
                demands=demands,
                capacity=instance.capacity,
                neighbors=neighbors,
                rng=rng,
                deadline=search_deadline,
                max_routes_allowed=max_vehicles,
            )
            phase_label = "Ruin & Recreate + VND"

        if time.monotonic() >= search_deadline:
            break

        cand_routes, cand_dist, moves = improve_solution(
            cand_routes, dist, demands, instance.capacity, neighbors, search_deadline, rng=rng
        )
        total_moves += moves

        if max_vehicles is not None and len(cand_routes) > max_vehicles:
            cand_routes = try_reduce_routes(
                cand_routes, dist, demands, instance.capacity, max_vehicles, search_deadline
            )
            cand_dist = compute_solution_cost(cand_routes, dist)

        cand_ok = max_vehicles is None or len(cand_routes) <= max_vehicles
        better = (cand_ok and not best_feasible_under_fleet) or (
            cand_ok == best_feasible_under_fleet and cand_dist < best_dist
        )

        if better:
            best_routes = [list(r) for r in cand_routes]
            best_dist = cand_dist
            best_feasible_under_fleet = cand_ok
            current_routes = [list(r) for r in cand_routes]
            stagnant_iters = 0
            time_to_best = time.monotonic() - start_time
            history.append((time_to_best, best_dist, phase_label))
            if progress_callback:
                progress_callback(time_to_best, best_dist, phase_label)
        else:
            stagnant_iters += 1
            # Occasional threshold acceptance (within 1.5%) to explore nearby basins
            if cand_ok and cand_dist <= best_dist * 1.015:
                current_routes = [list(r) for r in cand_routes]
            else:
                current_routes = [list(r) for r in best_routes]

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
        history=tuple(history),
        status_message=status_msg,
        max_vehicles_limit=max_vehicles,
    )
