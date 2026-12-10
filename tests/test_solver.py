"""Unit tests for the CVRP solver, determinism, deadline enforcement, and scenario engine."""

from __future__ import annotations

from src.cvrp.models import ScenarioConfig
from src.cvrp.parser import parse_vrp_text
from src.cvrp.scenarios import run_scenario_analysis
from src.cvrp.solver import solve_cvrp

SYNTHETIC_20 = """NAME : Synthetic20
TYPE : CVRP
DIMENSION : 21
EDGE_WEIGHT_TYPE : EUC_2D
CAPACITY : 30
NODE_COORD_SECTION
1 50 50
2 52 58
3 60 62
4 68 55
5 72 48
6 65 40
7 55 38
8 45 35
9 38 42
10 35 52
11 40 62
12 48 68
13 58 72
14 70 68
15 78 58
16 80 45
17 72 32
18 58 26
19 42 25
20 28 34
21 25 48
DEMAND_SECTION
1 0
2 5
3 8
4 6
5 7
6 9
7 4
8 6
9 5
10 8
11 7
12 6
13 9
14 5
15 4
16 8
17 6
18 7
19 5
20 9
21 6
DEPOT_SECTION
1
-1
EOF
"""


def test_solver_produces_feasible_reproducible_improvement() -> None:
    inst = parse_vrp_text(SYNTHETIC_20)
    res1 = solve_cvrp(inst, time_limit_seconds=1.5, seed=42)
    res2 = solve_cvrp(inst, time_limit_seconds=1.5, seed=42)

    assert res1.feasible is True
    assert res1.validation.is_feasible is True
    assert res1.elapsed_seconds <= 1.5
    assert res1.total_distance is not None
    assert res1.initial_distance is not None
    assert res1.total_distance <= res1.initial_distance
    assert res1.total_distance == res2.total_distance
    assert res1.routes == res2.routes


def test_solver_reports_infeasible_when_demand_exceeds_capacity() -> None:
    inst = parse_vrp_text(SYNTHETIC_20).with_capacity(5)
    res = solve_cvrp(inst, time_limit_seconds=1.0, seed=42)
    assert res.feasible is False
    assert res.total_distance is None


def test_scenario_analysis_keeps_baseline_immutable() -> None:
    inst = parse_vrp_text(SYNTHETIC_20)
    baseline = solve_cvrp(inst, time_limit_seconds=1.0, seed=42)
    orig_dist = baseline.total_distance
    orig_cap = inst.capacity

    comp = run_scenario_analysis(
        inst,
        baseline,
        ScenarioConfig(
            label="Larger Vehicles",
            vehicle_capacity=45,
            cost_per_distance_unit=2.0,
            fixed_cost_per_vehicle=100.0,
            time_limit_seconds=1.0,
            seed=42,
        ),
    )

    assert inst.capacity == orig_cap
    assert baseline.total_distance == orig_dist
    assert comp.scenario_result.feasible is True
    assert comp.baseline_estimated_cost is not None
    assert comp.scenario_estimated_cost is not None
    assert comp.cost_delta == comp.scenario_estimated_cost - comp.baseline_estimated_cost


def test_scenario_infeasible_fleet_limit_warns_honestly() -> None:
    inst = parse_vrp_text(SYNTHETIC_20)
    baseline = solve_cvrp(inst, time_limit_seconds=1.0, seed=42)
    comp = run_scenario_analysis(
        inst,
        baseline,
        ScenarioConfig(
            label="Impossible Fleet",
            vehicle_capacity=30,
            max_vehicles=2,  # total demand=127 > 60
            time_limit_seconds=1.0,
            seed=42,
        ),
    )
    assert comp.scenario_result.feasible is False
    assert len(comp.warnings) >= 1


def test_single_customer_instance_feasible() -> None:
    single = parse_vrp_text(
        """NAME : SingleCust
TYPE : CVRP
DIMENSION : 2
EDGE_WEIGHT_TYPE : EUC_2D
CAPACITY : 10
NODE_COORD_SECTION
1 0 0
2 3 4
DEMAND_SECTION
1 0
2 7
DEPOT_SECTION
1
-1
EOF
"""
    )
    res = solve_cvrp(single, time_limit_seconds=1.0, seed=42)
    assert res.feasible is True
    assert res.total_distance == 10
    assert res.vehicles_used == 1
    assert res.routes == ((1, 2, 1),)


def test_fresh_runs_have_no_shared_state() -> None:
    inst_a = parse_vrp_text(SYNTHETIC_20)
    inst_b = inst_a.with_capacity(35)
    res_a1 = solve_cvrp(inst_a, time_limit_seconds=0.8, seed=42)
    _ = solve_cvrp(inst_b, time_limit_seconds=0.8, seed=42)
    res_a2 = solve_cvrp(inst_a, time_limit_seconds=0.8, seed=42)
    assert res_a1.total_distance == res_a2.total_distance
    assert res_a1.routes == res_a2.routes
