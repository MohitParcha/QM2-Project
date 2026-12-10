"""Dataframe builders and managerial diagnostics for Streamlit views."""

from __future__ import annotations

import json
import math
from typing import Optional

import pandas as pd

from src.cvrp.distance import euc_2d_distance
from src.cvrp.models import CVRPInstance, ScenarioComparison, SolveResult


def build_nodes_preview_df(instance: CVRPInstance) -> pd.DataFrame:
    """Create a tabular preview of parsed nodes, coordinates, and demands."""
    rows = []
    for nid in instance.node_ids:
        x, y = instance.coords[nid]
        rows.append(
            {
                "Node ID": nid,
                "Role": "Depot" if nid == instance.depot_id else "Customer",
                "X": x,
                "Y": y,
                "Demand": instance.demands[nid],
            }
        )
    return pd.DataFrame(rows)


def compute_route_efficiency_flags(result: SolveResult) -> dict[int, list[str]]:
    """Identify highly loaded vehicles (>=90%) and unusually long routes (> mean + 1.5*std)."""
    flags: dict[int, list[str]] = {}
    if not result.route_details:
        return flags

    distances = [rd.distance for rd in result.route_details]
    mean_d = sum(distances) / len(distances)
    variance = sum((d - mean_d) ** 2 for d in distances) / len(distances)
    std_d = math.sqrt(variance)
    long_threshold = mean_d + 1.5 * std_d if len(distances) >= 3 and std_d > 0 else float("inf")

    for rd in result.route_details:
        route_flags: list[str] = []
        if rd.utilization >= 0.90:
            route_flags.append("High Utilization (>=90%)")
        if rd.distance > long_threshold:
            route_flags.append("Long Route Outlier")
        if not route_flags:
            route_flags.append("Normal")
        flags[rd.vehicle_number] = route_flags
    return flags


def build_vehicle_summary_df(result: SolveResult) -> pd.DataFrame:
    """Create vehicle-wise route summary DataFrame."""
    flags = compute_route_efficiency_flags(result)
    rows = []
    for rd in result.route_details:
        rows.append(
            {
                "Vehicle": rd.vehicle_number,
                "Customers": rd.num_customers,
                "Route Distance": rd.distance,
                "Route Load": rd.load,
                "Capacity": rd.capacity,
                "Utilization (%)": round(rd.utilization * 100.0, 1),
                "Status Flag": ", ".join(flags.get(rd.vehicle_number, ["Normal"])),
                "Visit Sequence": " -> ".join(str(n) for n in rd.node_sequence),
            }
        )
    return pd.DataFrame(rows)


def build_single_vehicle_manifest_df(
    instance: CVRPInstance,
    result: SolveResult,
    vehicle_number: int,
) -> pd.DataFrame:
    """Build stop-by-stop leg manifest for one selected vehicle."""
    selected = next((rd for rd in result.route_details if rd.vehicle_number == vehicle_number), None)
    if selected is None:
        return pd.DataFrame()

    rows = []
    cum_load = 0
    cum_dist = 0
    seq = selected.node_sequence
    for idx, nid in enumerate(seq):
        x, y = instance.coords[nid]
        demand = instance.demands[nid]
        leg_dist = 0
        if idx > 0:
            prev_x, prev_y = instance.coords[seq[idx - 1]]
            leg_dist = euc_2d_distance(prev_x, prev_y, x, y)
            cum_dist += leg_dist
        if idx > 0 and idx < len(seq) - 1:
            cum_load += demand
        role = "Depot (Start)" if idx == 0 else ("Depot (Return)" if idx == len(seq) - 1 else f"Stop {idx}")
        rows.append(
            {
                "Step": role,
                "Node ID": nid,
                "X": x,
                "Y": y,
                "Demand": demand,
                "Leg Distance": leg_dist,
                "Cumulative Distance": cum_dist,
                "Cumulative Load": cum_load,
                "Remaining Capacity": selected.capacity - cum_load,
            }
        )
    return pd.DataFrame(rows)


def build_routes_csv_bytes(result: SolveResult) -> bytes:
    """Serialize vehicle-wise route assignments to UTF-8 CSV bytes."""
    df = build_vehicle_summary_df(result)
    return df.to_csv(index=False).encode("utf-8")


def build_summary_json_bytes(instance: CVRPInstance, result: SolveResult) -> bytes:
    """Serialize complete optimization and validation summary to JSON bytes."""
    payload = {
        "instance_name": result.instance_name,
        "customers": instance.num_customers,
        "depot_id": instance.depot_id,
        "capacity": instance.capacity,
        "total_demand": instance.total_demand,
        "feasible": result.feasible,
        "initial_clarke_wright_distance": result.initial_distance,
        "initial_vehicles": result.initial_vehicles,
        "final_total_distance": result.total_distance,
        "vehicles_used": result.vehicles_used,
        "elapsed_seconds": round(result.elapsed_seconds, 4),
        "time_to_best_seconds": round(result.time_to_best_seconds, 4) if result.time_to_best_seconds is not None else None,
        "time_limit_seconds": result.time_limit_seconds,
        "seed": result.seed,
        "iterations": result.iterations,
        "moves_accepted": result.moves_accepted,
        "restarts": result.restarts,
        "validation_passed": result.validation.is_feasible,
        "validation_errors": list(result.validation.errors),
        "routes": [
            {
                "vehicle_number": rd.vehicle_number,
                "distance": rd.distance,
                "load": rd.load,
                "capacity": rd.capacity,
                "utilization_pct": round(rd.utilization * 100.0, 2),
                "node_sequence": list(rd.node_sequence),
            }
            for rd in result.route_details
        ],
    }
    return json.dumps(payload, indent=2).encode("utf-8")


def build_scenario_comparison_df(comp: ScenarioComparison) -> pd.DataFrame:
    """Create side-by-side comparison DataFrame for baseline vs scenario."""
    base = comp.baseline_result
    scen = comp.scenario_result
    rows = [
        {
            "Metric": "Feasibility",
            "Baseline (Benchmark)": "Feasible" if base.feasible else "Infeasible",
            f"Scenario ({comp.config.label})": "Feasible" if scen.feasible else "Infeasible",
            "Delta": "Match" if base.feasible == scen.feasible else "Changed",
        },
        {
            "Metric": "Vehicle Capacity",
            "Baseline (Benchmark)": str(base.route_details[0].capacity if base.route_details else "-"),
            f"Scenario ({comp.config.label})": str(comp.config.vehicle_capacity),
            "Delta": "-",
        },
        {
            "Metric": "Total Distance (EUC_2D)",
            "Baseline (Benchmark)": f"{base.total_distance:,}" if base.total_distance is not None else "N/A",
            f"Scenario ({comp.config.label})": f"{scen.total_distance:,}" if scen.total_distance is not None else "N/A",
            "Delta": (
                f"{comp.distance_delta:+,} ({comp.distance_pct_change:+.2f}%)"
                if comp.distance_delta is not None and comp.distance_pct_change is not None
                else "N/A"
            ),
        },
        {
            "Metric": "Vehicles Used",
            "Baseline (Benchmark)": str(base.vehicles_used) if base.feasible else "N/A",
            f"Scenario ({comp.config.label})": str(scen.vehicles_used) if scen.feasible else "N/A",
            "Delta": f"{comp.vehicles_delta:+d}" if comp.vehicles_delta is not None else "N/A",
        },
        {
            "Metric": "Avg Capacity Utilization",
            "Baseline (Benchmark)": f"{comp.avg_utilization_baseline * 100:.1f}%" if base.feasible else "N/A",
            f"Scenario ({comp.config.label})": f"{comp.avg_utilization_scenario * 100:.1f}%" if scen.feasible else "N/A",
            "Delta": (
                f"{(comp.avg_utilization_scenario - comp.avg_utilization_baseline) * 100:+.1f} pp"
                if base.feasible and scen.feasible
                else "N/A"
            ),
        },
    ]

    if comp.baseline_estimated_cost is not None or comp.scenario_estimated_cost is not None:
        rows.append(
            {
                "Metric": "Estimated Operating Cost (User Assumptions)",
                "Baseline (Benchmark)": f"{comp.baseline_estimated_cost:,.2f}" if comp.baseline_estimated_cost is not None else "N/A",
                f"Scenario ({comp.config.label})": f"{comp.scenario_estimated_cost:,.2f}" if comp.scenario_estimated_cost is not None else "N/A",
                "Delta": f"{comp.cost_delta:+,.2f}" if comp.cost_delta is not None else "N/A",
            }
        )
    return pd.DataFrame(rows)
