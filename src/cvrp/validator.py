"""Independent CVRP solution validator against raw instance definitions."""

from __future__ import annotations

from typing import Optional, Sequence

from src.cvrp.distance import compute_route_distance
from src.cvrp.models import CVRPInstance, RouteDetails, ValidationResult


def validate_solution(
    instance: CVRPInstance,
    routes: Sequence[Sequence[int]],
    reported_total_distance: Optional[int] = None,
    max_vehicles: Optional[int] = None,
) -> ValidationResult:
    """Independently verify feasibility, customer coverage, capacity, and EUC_2D distances.

    Recalculates every edge directly from ``instance.coords`` without relying on
    any precomputed solver distance matrix.
    """
    errors: list[str] = []
    valid_nodes = set(instance.node_ids)
    expected_customers = set(instance.customer_ids)
    seen_customers: list[int] = []
    route_details: list[RouteDetails] = []
    recalculated_total = 0

    if max_vehicles is not None and len(routes) > max_vehicles:
        errors.append(
            f"Fleet limit exceeded: solution uses {len(routes)} vehicles, maximum allowed is {max_vehicles}."
        )

    for idx, raw_route in enumerate(routes, start=1):
        route = tuple(raw_route)
        if len(route) < 3:
            errors.append(
                f"Route {idx} has fewer than 3 nodes ({list(route)}); every route must start/end at depot and visit at least 1 customer."
            )
            continue

        if route[0] != instance.depot_id or route[-1] != instance.depot_id:
            errors.append(
                f"Route {idx} must start and end at depot {instance.depot_id}, got start={route[0]}, end={route[-1]}."
            )

        unknown_nodes = [nid for nid in route if nid not in valid_nodes]
        if unknown_nodes:
            errors.append(f"Route {idx} contains invalid node ID(s): {unknown_nodes}.")
            continue

        interior = route[1:-1]
        if not interior:
            errors.append(f"Route {idx} is empty (no customers visited).")
            continue

        if instance.depot_id in interior:
            errors.append(f"Route {idx} visits depot {instance.depot_id} mid-route: {list(route)}.")

        customers_in_route = [nid for nid in interior if nid != instance.depot_id]
        seen_customers.extend(customers_in_route)

        route_load = sum(instance.demands[nid] for nid in customers_in_route)
        if route_load > instance.capacity:
            errors.append(
                f"Route {idx} violates vehicle capacity: load={route_load} > capacity={instance.capacity}."
            )

        route_dist = compute_route_distance(route, instance.coords)
        recalculated_total += route_dist
        utilization = route_load / instance.capacity if instance.capacity > 0 else 0.0

        route_details.append(
            RouteDetails(
                vehicle_number=idx,
                node_sequence=route,
                customer_sequence=tuple(customers_in_route),
                distance=route_dist,
                load=route_load,
                capacity=instance.capacity,
                utilization=utilization,
                num_customers=len(customers_in_route),
            )
        )

    # Check customer coverage: exact once, no omissions, no duplicates
    counts: dict[int, int] = {}
    for cid in seen_customers:
        counts[cid] = counts.get(cid, 0) + 1

    duplicated = sorted(cid for cid, cnt in counts.items() if cnt > 1)
    if duplicated:
        errors.append(f"Duplicated customer visits ({len(duplicated)}): {duplicated[:10]}")

    omitted = sorted(expected_customers - set(counts.keys()))
    if omitted:
        errors.append(f"Omitted customers ({len(omitted)}): {omitted[:10]}")

    if reported_total_distance is not None and reported_total_distance != recalculated_total:
        errors.append(
            f"Reported total distance ({reported_total_distance}) does not match "
            f"recalculated EUC_2D total ({recalculated_total})."
        )

    return ValidationResult(
        is_feasible=len(errors) == 0,
        errors=tuple(errors),
        recalculated_total_distance=recalculated_total,
        recalculated_routes=tuple(route_details),
        customers_visited_count=len(set(seen_customers) & expected_customers),
        vehicles_used=len(route_details),
    )
