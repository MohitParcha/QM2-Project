"""Unit tests for the TSPLIB CVRP parser."""

from __future__ import annotations

import pytest

from src.cvrp.parser import VRPParseError, parse_vrp_bytes, parse_vrp_text

SAMPLE_VRP = """NAME : TinyTest
TYPE :\tCVRP\t
DIMENSION : 4
EDGE_WEIGHT_TYPE : EUC_2D
CAPACITY : 10
NODE_COORD_SECTION
1\t0\t0
2\t3\t4
3\t6\t8
4\t0\t5
DEMAND_SECTION
1\t0
2\t4
3\t5
4\t6
DEPOT_SECTION
\t1
\t-1
EOF
"""


def test_parse_valid_vrp_text() -> None:
    inst = parse_vrp_text(SAMPLE_VRP)
    assert inst.name == "TinyTest"
    assert inst.dimension == 4
    assert inst.capacity == 10
    assert inst.depot_id == 1
    assert inst.num_customers == 3
    assert inst.total_demand == 15
    assert inst.coords[2] == (3.0, 4.0)
    assert inst.demands[4] == 6


def test_parse_valid_vrp_bytes_irrespective_of_name() -> None:
    inst = parse_vrp_bytes(SAMPLE_VRP.encode("utf-8"), fallback_name="arbitrary_name")
    assert inst.name == "TinyTest"


def test_reject_wrong_edge_weight_type() -> None:
    bad = SAMPLE_VRP.replace("EUC_2D", "GEO")
    with pytest.raises(VRPParseError, match="EDGE_WEIGHT_TYPE"):
        parse_vrp_text(bad)


def test_reject_dimension_mismatch() -> None:
    bad = SAMPLE_VRP.replace("DIMENSION : 4", "DIMENSION : 5")
    with pytest.raises(VRPParseError, match="DIMENSION"):
        parse_vrp_text(bad)


def test_reject_nonzero_depot_demand() -> None:
    bad = SAMPLE_VRP.replace("DEMAND_SECTION\n1\t0", "DEMAND_SECTION\n1\t3", 1)
    with pytest.raises(VRPParseError, match="Depot node 1 must have demand 0"):
        parse_vrp_text(bad)


def test_reject_multiple_depots() -> None:
    bad = SAMPLE_VRP.replace("\t1\n\t-1", "\t1\n\t2\n\t-1")
    with pytest.raises(VRPParseError, match="single-depot"):
        parse_vrp_text(bad)


def test_reject_empty_input() -> None:
    with pytest.raises(VRPParseError, match="empty"):
        parse_vrp_text("   \n ")
