"""Interactive Plotly coordinate-based visualizations for CVRP analysis."""

from __future__ import annotations

from typing import Optional

import plotly.express as px
import plotly.graph_objects as go

from src.cvrp.models import CVRPInstance, SolveResult

# Curated enterprise palette (distinct, restrained, colorblind-conscious cycle)
_ROUTE_PALETTE = [
    "#0D9488", "#2563EB", "#D97706", "#7C3AED", "#DC2626",
    "#059669", "#0284C7", "#EA580C", "#4F46E5", "#BE185D",
    "#0F766E", "#1D4ED8", "#B45309", "#6D28D9", "#B91C1C",
    "#047857", "#0369A1", "#C2410C", "#4338CA", "#9D174D",
]


def plot_instance_scatter(instance: CVRPInstance) -> go.Figure:
    """Plot parsed depot and customer coordinates scaled by demand."""
    cust_ids = instance.customer_ids
    cx = [instance.coords[c][0] for c in cust_ids]
    cy = [instance.coords[c][1] for c in cust_ids]
    cdem = [instance.demands[c] for c in cust_ids]
    hover = [
        f"Customer {c}<br>Coords: ({instance.coords[c][0]:g}, {instance.coords[c][1]:g})<br>Demand: {instance.demands[c]}"
        for c in cust_ids
    ]

    dx, dy = instance.coords[instance.depot_id]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=cx,
            y=cy,
            mode="markers",
            name="Customers",
            marker=dict(
                size=[max(6, min(16, 5 + (d / max(1, instance.max_customer_demand)) * 10)) for d in cdem],
                color=cdem,
                colorscale=[[0.0, "#93C5FD"], [0.5, "#0D9488"], [1.0, "#0F2342"]],
                colorbar=dict(title="Demand", thickness=14),
                line=dict(width=0.7, color="#FFFFFF"),
                opacity=0.88,
            ),
            text=hover,
            hoverinfo="text",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[dx],
            y=[dy],
            mode="markers+text",
            name=f"Depot ({instance.depot_id})",
            text=[f"Depot {instance.depot_id}"],
            textposition="top center",
            marker=dict(size=15, symbol="diamond", color="#DC2626", line=dict(width=2, color="#0F2342")),
            hovertext=[f"Depot ID: {instance.depot_id}<br>Coords: ({dx:g}, {dy:g})"],
            hoverinfo="text",
        )
    )
    fig.update_layout(
        title="Customer & Depot Coordinate Layout",
        xaxis_title="X Coordinate",
        yaxis_title="Y Coordinate",
        yaxis=dict(scaleanchor="x", scaleratio=1),
        template="plotly_white",
        margin=dict(l=20, r=20, t=50, b=20),
        height=520,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_solution_routes(
    instance: CVRPInstance,
    result: SolveResult,
    selected_vehicles: Optional[list[int]] = None,
    show_stop_numbers: bool = False,
) -> go.Figure:
    """Plot coordinate-based interactive vehicle routes with depot & customer details."""
    fig = go.Figure()

    selected_set = set(selected_vehicles) if selected_vehicles else None
    show_all = selected_set is None or len(selected_set) == 0

    # Faint background customers when filtering to specific routes so spatial context remains clear
    if not show_all:
        cust_ids = instance.customer_ids
        fig.add_trace(
            go.Scatter(
                x=[instance.coords[c][0] for c in cust_ids],
                y=[instance.coords[c][1] for c in cust_ids],
                mode="markers",
                name="Other Customers",
                marker=dict(size=5, color="#CBD5E1", opacity=0.6),
                hoverinfo="skip",
            )
        )

    for rd in result.route_details:
        if not show_all and rd.vehicle_number not in selected_set:
            continue

        color = _ROUTE_PALETTE[(rd.vehicle_number - 1) % len(_ROUTE_PALETTE)]
        xs = [instance.coords[nid][0] for nid in rd.node_sequence]
        ys = [instance.coords[nid][1] for nid in rd.node_sequence]

        # Line path (including depot legs)
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                name=f"V{rd.vehicle_number} (Dist {rd.distance:,}, {rd.utilization * 100:.0f}%)",
                legendgroup=f"v{rd.vehicle_number}",
                line=dict(color=color, width=2.2 if not show_all else 1.5),
                opacity=0.85 if not show_all else 0.72,
                hoverinfo="skip",
            )
        )

        # Customer stops with rich hover metadata
        c_xs = [instance.coords[c][0] for c in rd.customer_sequence]
        c_ys = [instance.coords[c][1] for c in rd.customer_sequence]
        c_labels = [str(idx) for idx in range(1, len(rd.customer_sequence) + 1)]
        c_hover = [
            (
                f"<b>Vehicle {rd.vehicle_number} — Stop #{idx}</b><br>"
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
                textfont=dict(size=10, color="#0F172A"),
                name=f"V{rd.vehicle_number} Stops",
                legendgroup=f"v{rd.vehicle_number}",
                showlegend=False,
                marker=dict(
                    size=8 if not show_all else 6.5,
                    color=color,
                    line=dict(width=0.8, color="#FFFFFF"),
                ),
                hovertext=c_hover,
                hoverinfo="text",
            )
        )

    # Depot marker on top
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
                color="#0F2342",
                line=dict(width=2.5, color="#F59E0B"),
            ),
            hovertext=[f"<b>Depot (Node {instance.depot_id})</b><br>Coords: ({dx:g}, {dy:g})"],
            hoverinfo="text",
        )
    )

    fig.update_layout(
        title="Coordinate-Based Vehicle Routing Plan",
        xaxis_title="X Coordinate",
        yaxis_title="Y Coordinate",
        yaxis=dict(scaleanchor="x", scaleratio=1),
        template="plotly_white",
        height=620,
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(
            orientation="v",
            yanchor="top",
            y=1,
            xanchor="left",
            x=1.02,
            font=dict(size=11),
        ),
    )
    return fig


def plot_convergence_history(result: SolveResult) -> go.Figure:
    """Plot improvement trajectory of best feasible distance over wall-clock time."""
    if not result.history:
        return go.Figure()

    times = [pt[0] for pt in result.history]
    dists = [pt[1] for pt in result.history]
    labels = [pt[2] for pt in result.history]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=times,
            y=dists,
            mode="lines+markers",
            line=dict(color="#0D9488", width=2.5, shape="hv"),
            marker=dict(size=7, color="#0F2342"),
            text=[f"{lbl}<br>t = {t:.2f}s<br>Distance = {d:,}" for t, d, lbl in result.history],
            hoverinfo="text",
            name="Best Feasible Distance",
        )
    )
    fig.update_layout(
        title="Optimization Convergence Timeline",
        xaxis_title="Elapsed Time (seconds)",
        yaxis_title="Total Integer EUC_2D Distance",
        template="plotly_white",
        height=360,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    return fig


def plot_vehicle_utilization_and_distance(result: SolveResult) -> go.Figure:
    """Plot per-vehicle capacity utilization (%) alongside route distance."""
    vehicles = [f"V{rd.vehicle_number}" for rd in result.route_details]
    utils = [round(rd.utilization * 100.0, 1) for rd in result.route_details]
    dists = [rd.distance for rd in result.route_details]

    colors = ["#0F2342" if u >= 90.0 else ("#0D9488" if u >= 70.0 else "#60A5FA") for u in utils]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=vehicles,
            y=utils,
            marker_color=colors,
            name="Capacity Utilization (%)",
            hovertext=[
                f"Vehicle {rd.vehicle_number}<br>Load: {rd.load}/{rd.capacity} ({rd.utilization * 100:.1f}%)<br>Distance: {rd.distance:,}"
                for rd in result.route_details
            ],
            hoverinfo="text",
        )
    )
    fig.add_hline(y=90, line_dash="dot", line_color="#DC2626", annotation_text="90% High-Load Threshold")
    fig.update_layout(
        title="Vehicle Capacity Utilization (%)",
        xaxis_title="Vehicle",
        yaxis_title="Utilization (%)",
        yaxis=dict(range=[0, 108]),
        template="plotly_white",
        height=360,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    return fig


def plot_route_distances(result: SolveResult) -> go.Figure:
    """Plot route distances with mean and outlier threshold lines."""
    vehicles = [f"V{rd.vehicle_number}" for rd in result.route_details]
    dists = [rd.distance for rd in result.route_details]
    mean_d = sum(dists) / len(dists) if dists else 0

    fig = px.bar(
        x=vehicles,
        y=dists,
        labels={"x": "Vehicle", "y": "Route Distance (EUC_2D)"},
        title="Route Distance Distribution by Vehicle",
        color_discrete_sequence=["#2563EB"],
        template="plotly_white",
    )
    if dists:
        fig.add_hline(y=mean_d, line_dash="dash", line_color="#0F2342", annotation_text=f"Mean: {mean_d:,.0f}")
    fig.update_layout(height=360, margin=dict(l=20, r=20, t=45, b=20))
    return fig
