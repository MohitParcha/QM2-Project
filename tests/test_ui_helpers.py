"""Unit tests for UI table, diagnostic, export, theme, and Plotly chart builders."""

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
from src.ui.theme import DARK_THEME, LIGHT_THEME, build_theme_css, get_theme_palette
from tests.test_solver import SYNTHETIC_20


def test_ui_tables_exports_and_plots_in_both_themes() -> None:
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

    for theme_name, expected in (("light", LIGHT_THEME), ("dark", DARK_THEME)):
        pal = get_theme_palette(theme_name)
        assert pal == expected
        css = build_theme_css(pal)
        assert pal.bg in css
        assert pal.surface in css

        fig_scatter = plot_instance_scatter(inst, theme=pal)
        fig_routes = plot_solution_routes(inst, res, theme=pal)
        fig_conv = plot_convergence_history(res, theme=pal)
        fig_util = plot_vehicle_utilization_and_distance(res, theme=pal)
        fig_dist = plot_route_distances(res, theme=pal)

        for fig in (fig_scatter, fig_routes, fig_conv, fig_util, fig_dist):
            assert fig.layout.paper_bgcolor == pal.surface
            assert fig.layout.plot_bgcolor == pal.surface
            assert len(fig.data) >= 1
