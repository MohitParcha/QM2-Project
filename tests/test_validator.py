"""Unit tests for the independent CVRP solution validator."""

from __future__ import annotations

from src.cvrp.parser import parse_vrp_text
from src.cvrp.validator import validate_solution

SMALL_INSTANCE = parse_vrp_text(
    """NAME : ValidatorTest
TYPE : CVRP
DIMENSION : 4
EDGE_WEIGHT_TYPE : EUC_2D
CAPACITY : 10
NODE_COORD_SECTION
1 0 0
2 3 4
3 6 0
4 0 5
DEMAND_SECTION
1 0
2 4
3 5
4 6
DEPOT_SECTION
1
-1
EOF
"""
)


def test_validator_accepts_feasible_solution() -> None:
    # Route 1: 1->2->3->1 load=9<=10; dist = 5 + 5 + 6 = 16
    # Route 2: 1->4->1 load=6<=10; dist = 5 + 5 = 10
    res = validate_solution(SMALL_INSTANCE, [[1, 2, 3, 1], [1, 4, 1]], reported_total_distance=26)
    assert res.is_feasible is True
    assert res.recalculated_total_distance == 26
    assert res.vehicles_used == 2
    assert res.customers_visited_count == 3


def test_validator_catches_capacity_violation() -> None:
    # Route visits 2,3,4 => load=15 > 10
    res = validate_solution(SMALL_INSTANCE, [[1, 2, 3, 4, 1]])
    assert res.is_feasible is False
    assert any("capacity" in err.lower() for err in res.errors)


def test_validator_catches_omitted_and_duplicated_customers() -> None:
    res = validate_solution(SMALL_INSTANCE, [[1, 2, 2, 1], [1, 4, 1]])
    assert res.is_feasible is False
    assert any("duplicated" in err.lower() for err in res.errors)
    assert any("omitted" in err.lower() for err in res.errors)


def test_validator_catches_bad_depot_and_distance_mismatch() -> None:
    res = validate_solution(SMALL_INSTANCE, [[2, 3, 1], [1, 4, 1]], reported_total_distance=999)
    assert res.is_feasible is False
    assert any("depot" in err.lower() for err in res.errors)
    assert any("recalculated" in err.lower() for err in res.errors)
