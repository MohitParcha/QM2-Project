"""What-if scenario analysis module, strictly isolated from benchmark results."""

from __future__ import annotations

from typing import Optional

from src.cvrp.models import CVRPInstance, ScenarioComparison, ScenarioConfig, SolveResult
from src.cvrp.solver import solve_cvrp


def _compute_avg_utilization(result: SolveResult) -> float:
    """Compute average capacity utilization across all used vehicles."""
    if not result.feasible or not result.route_details:
        return 0.0
    total_load = sum(r.load for r in result.route_details)
    total_cap = sum(r.capacity for r in result.route_details)
    return (total_load / total_cap) if total_cap > 0 else 0.0


def _compute_optional_cost(
    result: SolveResult,
    cost_per_distance_unit: Optional[float],
    fixed_cost_per_vehicle: Optional[float],
) -> Optional[float]:
    """Calculate estimated cost only from explicitly user-supplied unit cost assumptions."""
    if not result.feasible or result.total_distance is None:
        return None
    if cost_per_distance_unit is None and fixed_cost_per_vehicle is None:
        return None

    dist_cost = (cost_per_distance_unit or 0.0) * result.total_distance
    veh_cost = (fixed_cost_per_vehicle or 0.0) * result.vehicles_used
    return dist_cost + veh_cost


def run_scenario_analysis(
    base_instance: CVRPInstance,
    baseline_result: SolveResult,
    config: ScenarioConfig,
) -> ScenarioComparison:
    """Run an independent what-if scenario and compare it against a baseline result.

    Never mutates ``base_instance`` or ``baseline_result``.
    """
    scenario_instance = base_instance.with_capacity(config.vehicle_capacity, name_suffix=f" [{config.label}]")
    if abs(config.demand_multiplier - 1.0) > 1e-9:
        scenario_instance = scenario_instance.with_scaled_demands(config.demand_multiplier)

    scenario_result = solve_cvrp(
        scenario_instance,
        time_limit_seconds=config.time_limit_seconds,
        seed=config.seed,
        max_vehicles=config.max_vehicles,
    )

    warnings: list[str] = []
    if not scenario_result.feasible:
        warnings.append(scenario_result.status_message)
    if config.max_vehicles is not None:
        min_theoretical_vehicles = (
            (scenario_instance.total_demand + scenario_instance.capacity - 1)
            // scenario_instance.capacity
        )
        if config.max_vehicles < min_theoretical_vehicles:
            warnings.append(
                f"Theoretical minimum vehicles required is {min_theoretical_vehicles} "
                f"(total demand {scenario_instance.total_demand} / capacity {scenario_instance.capacity}), "
                f"which exceeds max fleet limit {config.max_vehicles}."
            )

    distance_delta: Optional[int] = None
    distance_pct_change: Optional[float] = None
    vehicles_delta: Optional[int] = None

    if (
        baseline_result.feasible
        and scenario_result.feasible
        and baseline_result.total_distance is not None
        and scenario_result.total_distance is not None
    ):
        distance_delta = scenario_result.total_distance - baseline_result.total_distance
        if baseline_result.total_distance > 0:
            distance_pct_change = (distance_delta / baseline_result.total_distance) * 100.0
        vehicles_delta = scenario_result.vehicles_used - baseline_result.vehicles_used

    avg_util_base = _compute_avg_utilization(baseline_result)
    avg_util_scen = _compute_avg_utilization(scenario_result)

    base_cost = _compute_optional_cost(
        baseline_result, config.cost_per_distance_unit, config.fixed_cost_per_vehicle
    )
    scen_cost = _compute_optional_cost(
        scenario_result, config.cost_per_distance_unit, config.fixed_cost_per_vehicle
    )
    cost_delta = (scen_cost - base_cost) if (base_cost is not None and scen_cost is not None) else None

    return ScenarioComparison(
        config=config,
        baseline_result=baseline_result,
        scenario_result=scenario_result,
        distance_delta=distance_delta,
        distance_pct_change=distance_pct_change,
        vehicles_delta=vehicles_delta,
        avg_utilization_baseline=avg_util_base,
        avg_utilization_scenario=avg_util_scen,
        baseline_estimated_cost=base_cost,
        scenario_estimated_cost=scen_cost,
        cost_delta=cost_delta,
        warnings=tuple(warnings),
    )
