"""Unit tests for UI table, diagnostic, export, and Plotly chart builders."""

from __future__ import annotations

import json

from src.cvrp.parser import parse_vrp_text
from src.cvrp.solver import solve_cvrp
from src.ui.plots import (
    plot_convergence_history,
    plot_instance_scatter,
    plot_route_distances,
    plot_solution_routes,
    plot_vehicle_utilization_and_distance,
)
from src.ui.tables import (
    build_nodes_preview_df,
    build_routes_csv_bytes,
    build_single_vehicle_manifest_df,
    build_summary_json_bytes,
    build_vehicle_summary_df,
    compute_route_efficiency_flags,
)
from tests.test_solver import SYNTHETIC_20


def test_ui_tables_exports_and_plots() -> None:
    inst = parse_vrp_text(SYNTHETIC_20)
    res = solve_cvrp(inst, time_limit_seconds=0.8, seed=42)
    assert res.feasible is True

    nodes_df = build_nodes_preview_df(inst)
    assert len(nodes_df) == inst.dimension

    summary_df = build_vehicle_summary_df(res)
    assert len(summary_df) == res.vehicles_used

    flags = compute_route_efficiency_flags(res)
    assert len(flags) == res.vehicles_used

    manifest_df = build_single_vehicle_manifest_df(inst, res, 1)
    assert len(manifest_df) == len(res.routes[0])

    csv_text = build_routes_csv_bytes(res).decode("utf-8")
    assert "Vehicle,Customers,Route Distance" in csv_text

    summary_json = json.loads(build_summary_json_bytes(inst, res).decode("utf-8"))
    assert summary_json["feasible"] is True
    assert summary_json["final_total_distance"] == res.total_distance

    # Verify all Plotly figure builders succeed
    assert len(plot_instance_scatter(inst).data) >= 2
    assert len(plot_solution_routes(inst, res).data) >= 2
    assert len(plot_convergence_history(res).data) == 1
    assert len(plot_vehicle_utilization_and_distance(res).data) == 1
    assert len(plot_route_distances(res).data) == 1
