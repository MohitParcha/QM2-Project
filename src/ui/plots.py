"""Theme-aware interactive Plotly coordinate visualizations for CVRP analysis."""

from __future__ import annotations

from typing import Optional

import plotly.graph_objects as go

from src.cvrp.models import CVRPInstance, ScenarioComparison, SolveResult
from src.ui.theme import LIGHT_THEME, ThemePalette

# High-contrast, restrained enterprise route palette legible on both #FFFFFF and #1F2937
_ROUTE_PALETTE = [
    "#2563EB", "#0D9488", "#D97706", "#7C3AED", "#E11D48",
    "#059669", "#0284C7", "#EA580C", "#6366F1", "#DB2777",
    "#14B8A6", "#3B82F6", "#F59E0B", "#8B5CF6", "#F43F5E",
    "#10B981", "#38BDF8", "#FB923C", "#818CF8", "#EC4899",
]


def _apply_common_layout(
    fig: go.Figure,
    theme: ThemePalette,
    title: str,
    height: int,
    xaxis_title: str = "",
    yaxis_title: str = "",
) -> go.Figure:
    """Apply consistent Light/Dark surface, grid, typography, and hover styling."""
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=15, color=theme.text_primary),
            x=0.01,
            xanchor="left",
        ),
        paper_bgcolor=theme.surface,
        plot_bgcolor=theme.surface,
        font=dict(color=theme.text_primary, size=12),
        xaxis=dict(
            title=xaxis_title,
            gridcolor=theme.border,
            zerolinecolor=theme.border,
            tickfont=dict(color=theme.text_secondary),
            title_font=dict(color=theme.text_secondary),
        ),
        yaxis=dict(
            title=yaxis_title,
            gridcolor=theme.border,
            zerolinecolor=theme.border,
            tickfont=dict(color=theme.text_secondary),
            title_font=dict(color=theme.text_secondary),
        ),
        hoverlabel=dict(
            bgcolor=theme.surface_subtle,
            bordercolor=theme.border,
            font=dict(color=theme.text_primary, size=12),
        ),
        legend=dict(
            font=dict(color=theme.text_primary, size=11),
            bgcolor="rgba(0,0,0,0)",
        ),
        height=height,
        margin=dict(l=24, r=24, t=48, b=28),
    )
    return fig


def plot_instance_scatter(
    instance: CVRPInstance,
    theme: ThemePalette = LIGHT_THEME,
) -> go.Figure:
    """Plot parsed depot and customer coordinates scaled by demand."""
    cust_ids = instance.customer_ids
    cx = [instance.coords[c][0] for c in cust_ids]
    cy = [instance.coords[c][1] for c in cust_ids]
    cdem = [instance.demands[c] for c in cust_ids]
    hover = [
        f"<b>Customer {c}</b><br>Coords: ({instance.coords[c][0]:g}, {instance.coords[c][1]:g})<br>Demand: {instance.demands[c]}"
        for c in cust_ids
    ]
    dx, dy = instance.coords[instance.depot_id]

    colorscale = (
        [[0.0, "#93C5FD"], [0.5, "#3B82F6"], [1.0, "#1E40AF"]]
        if not theme.is_dark
        else [[0.0, "#38BDF8"], [0.5, "#60A5FA"], [1.0, "#93C5FD"]]
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=cx,
            y=cy,
            mode="markers",
            name="Customers",
            marker=dict(
                size=[max(6, min(14, 5 + (d / max(1, instance.max_customer_demand)) * 9)) for d in cdem],
                color=cdem,
                colorscale=colorscale,
                colorbar=dict(
                    title=dict(text="Demand", font=dict(color=theme.text_secondary)),
                    tickfont=dict(color=theme.text_secondary),
                    thickness=12,
                ),
                line=dict(width=0.6, color=theme.surface),
                opacity=0.9,
            ),
            text=hover,
            hoverinfo="text",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[dx],
            y=[dy],
            mode="markers",
            name=f"Depot ({instance.depot_id})",
            marker=dict(
                size=15,
                symbol="diamond",
                color=theme.depot_fill,
                line=dict(width=2.5, color=theme.depot_ring),
            ),
            hovertext=[f"<b>Depot (Node {instance.depot_id})</b><br>Coords: ({dx:g}, {dy:g})"],
            hoverinfo="text",
        )
    )
    _apply_common_layout(fig, theme, "Coordinate Spatial Layout", height=480, xaxis_title="X", yaxis_title="Y")
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    return fig


def plot_solution_routes(
    instance: CVRPInstance,
    result: SolveResult,
    selected_vehicles: Optional[list[int]] = None,
    show_stop_numbers: bool = False,
    theme: ThemePalette = LIGHT_THEME,
) -> go.Figure:
    """Plot theme-adapted interactive coordinate vehicle routes."""
    fig = go.Figure()

    selected_set = set(selected_vehicles) if selected_vehicles else None
    show_all = selected_set is None or len(selected_set) == 0

    if not show_all:
        cust_ids = instance.customer_ids
        fig.add_trace(
            go.Scatter(
                x=[instance.coords[c][0] for c in cust_ids],
                y=[instance.coords[c][1] for c in cust_ids],
                mode="markers",
                name="Other Customers",
                marker=dict(size=5, color=theme.map_muted_node, opacity=0.55),
                hoverinfo="skip",
            )
        )

    for rd in result.route_details:
        if not show_all and rd.vehicle_number not in selected_set:
            continue

        color = _ROUTE_PALETTE[(rd.vehicle_number - 1) % len(_ROUTE_PALETTE)]
        xs = [instance.coords[nid][0] for nid in rd.node_sequence]
        ys = [instance.coords[nid][1] for nid in rd.node_sequence]

        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                name=f"Vehicle {rd.vehicle_number} ({rd.distance:,} | {rd.utilization * 100:.0f}%)",
                legendgroup=f"v{rd.vehicle_number}",
                line=dict(color=color, width=2.4 if not show_all else 1.5),
                opacity=0.9 if not show_all else 0.76,
                hoverinfo="skip",
            )
        )

        c_xs = [instance.coords[c][0] for c in rd.customer_sequence]
        c_ys = [instance.coords[c][1] for c in rd.customer_sequence]
        c_labels = [str(idx) for idx in range(1, len(rd.customer_sequence) + 1)]
        c_hover = [
            (
                f"<b>Vehicle {rd.vehicle_number} — Stop {idx}</b><br>"
                f"Customer ID: {c}<br>"
                f"Coords: ({instance.coords[c][0]:g}, {instance.coords[c][1]:g})<br>"
                f"Demand: {instance.demands[c]}<br>"
                f"Route Load: {rd.load}/{rd.capacity} ({rd.utilization * 100:.1f}%)"
            )
            for idx, c in enumerate(rd.customer_sequence, start=1)
        ]

        fig.add_trace(
            go.Scatter(
                x=c_xs,
                y=c_ys,
                mode="markers+text" if show_stop_numbers else "markers",
                text=c_labels if show_stop_numbers else None,
                textposition="top center",
                textfont=dict(size=10, color=theme.text_primary),
                name=f"Vehicle {rd.vehicle_number} Stops",
                legendgroup=f"v{rd.vehicle_number}",
                showlegend=False,
                marker=dict(
                    size=8 if not show_all else 6,
                    color=color,
                    line=dict(width=0.8, color=theme.surface),
                ),
                hovertext=c_hover,
                hoverinfo="text",
            )
        )

    dx, dy = instance.coords[instance.depot_id]
    fig.add_trace(
        go.Scatter(
            x=[dx],
            y=[dy],
            mode="markers",
            name=f"Depot (Node {instance.depot_id})",
            marker=dict(
                size=16,
                symbol="diamond",
                color=theme.depot_fill,
                line=dict(width=2.5, color=theme.depot_ring),
            ),
            hovertext=[f"<b>Depot (Node {instance.depot_id})</b><br>Coords: ({dx:g}, {dy:g})"],
            hoverinfo="text",
        )
    )

    _apply_common_layout(
        fig,
        theme,
        "Coordinate-Based Route Map",
        height=580,
        xaxis_title="X Coordinate",
        yaxis_title="Y Coordinate",
    )
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    fig.update_layout(
        legend=dict(
            orientation="v",
            yanchor="top",
            y=1.0,
            xanchor="left",
            x=1.01,
            font=dict(color=theme.text_primary, size=11),
        )
    )
    return fig


def plot_convergence_history(
    result: SolveResult,
    theme: ThemePalette = LIGHT_THEME,
) -> go.Figure:
    """Plot improvement trajectory of best feasible distance over elapsed wall-clock time."""
    if not result.history:
        fig = go.Figure()
        return _apply_common_layout(fig, theme, "Optimization Convergence", height=340)

    times = [pt[0] for pt in result.history]
    dists = [pt[1] for pt in result.history]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=times,
            y=dists,
            mode="lines+markers",
            line=dict(color=theme.accent, width=2.4, shape="hv"),
            marker=dict(size=6, color=theme.text_primary, line=dict(width=1, color=theme.accent)),
            text=[f"{lbl}<br>Elapsed: {t:.2f}s<br>Distance: {d:,}" for t, d, lbl in result.history],
            hoverinfo="text",
            name="Best Distance",
        )
    )
    return _apply_common_layout(
        fig,
        theme,
        "Optimization Convergence Timeline",
        height=340,
        xaxis_title="Elapsed Time (s)",
        yaxis_title="Total Integer Distance",
    )


def plot_vehicle_utilization_and_distance(
    result: SolveResult,
    theme: ThemePalette = LIGHT_THEME,
) -> go.Figure:
    """Plot per-vehicle capacity utilization (%) against the 90% high-load threshold."""
    vehicles = [f"V{rd.vehicle_number}" for rd in result.route_details]
    utils = [round(rd.utilization * 100.0, 1) for rd in result.route_details]

    high_color = theme.accent
    normal_color = "#0D9488" if not theme.is_dark else "#2DD4BF"
    low_color = "#93C5FD" if not theme.is_dark else "#475569"
    colors = [high_color if u >= 90.0 else (normal_color if u >= 70.0 else low_color) for u in utils]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=vehicles,
            y=utils,
            marker_color=colors,
            name="Utilization (%)",
            hovertext=[
                f"<b>Vehicle {rd.vehicle_number}</b><br>Load: {rd.load}/{rd.capacity} ({rd.utilization * 100:.1f}%)<br>Distance: {rd.distance:,}"
                for rd in result.route_details
            ],
            hoverinfo="text",
        )
    )
    fig.add_hline(
        y=90,
        line_dash="dot",
        line_color="#EF4444",
        annotation_text="90% High-Load Threshold",
        annotation_font_color=theme.text_secondary,
    )
    _apply_common_layout(
        fig,
        theme,
        "Vehicle Capacity Utilization (%)",
        height=340,
        xaxis_title="Vehicle",
        yaxis_title="Utilization (%)",
    )
    fig.update_yaxes(range=[0, 108])
    return fig


def plot_route_distances(
    result: SolveResult,
    theme: ThemePalette = LIGHT_THEME,
) -> go.Figure:
    """Plot route distance distribution across all used vehicles."""
    vehicles = [f"V{rd.vehicle_number}" for rd in result.route_details]
    dists = [rd.distance for rd in result.route_details]
    mean_d = sum(dists) / len(dists) if dists else 0.0

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=vehicles,
            y=dists,
            marker_color=theme.accent,
            name="Route Distance",
            hovertext=[
                f"<b>Vehicle {rd.vehicle_number}</b><br>Distance: {rd.distance:,}<br>Customers: {rd.num_customers}"
                for rd in result.route_details
            ],
            hoverinfo="text",
        )
    )
    if dists:
        fig.add_hline(
            y=mean_d,
            line_dash="dash",
            line_color=theme.text_secondary,
            annotation_text=f"Mean: {mean_d:,.0f}",
            annotation_font_color=theme.text_secondary,
        )
    return _apply_common_layout(
        fig,
        theme,
        "Route Distance Distribution",
        height=340,
        xaxis_title="Vehicle",
        yaxis_title="EUC_2D Distance",
    )


def plot_scenario_comparison_bar(
    comp: ScenarioComparison,
    theme: ThemePalette = LIGHT_THEME,
) -> go.Figure:
    """Plot baseline vs. scenario distance and fleet utilization comparison."""
    fig = go.Figure(
        data=[
            go.Bar(
                name="Baseline (Benchmark)",
                x=["Total Distance", "Vehicles Used (x100)"],
                y=[comp.baseline_result.total_distance, comp.baseline_result.vehicles_used * 100],
                marker_color=theme.text_secondary,
            ),
            go.Bar(
                name=f"Scenario ({comp.config.label})",
                x=["Total Distance", "Vehicles Used (x100)"],
                y=[comp.scenario_result.total_distance, comp.scenario_result.vehicles_used * 100],
                marker_color=theme.accent,
            ),
        ]
    )
    _apply_common_layout(fig, theme, "Baseline vs. Scenario Comparison", height=330)
    fig.update_layout(
        barmode="group",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig
