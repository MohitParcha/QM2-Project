"""Interactive Streamlit Decision-Support System for the Capacitated Vehicle Routing Problem."""

from __future__ import annotations

import hashlib
import math
from typing import Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.cvrp.models import CVRPInstance, ScenarioComparison, ScenarioConfig, SolveResult
from src.cvrp.parser import VRPParseError, parse_vrp_bytes
from src.cvrp.solver import DEFAULT_SEED, DEFAULT_TIME_LIMIT_SECONDS, solve_cvrp
from src.cvrp.scenarios import run_scenario_analysis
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
    build_scenario_comparison_df,
    build_single_vehicle_manifest_df,
    build_summary_json_bytes,
    build_vehicle_summary_df,
    compute_route_efficiency_flags,
)

st.set_page_config(
    page_title="RouteCore CVRP | Logistics Decision-Support System",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# Enterprise Navy / White / Teal styling
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }
    .app-hero {
        background: linear-gradient(135deg, #0F2342 0%, #17345E 100%);
        color: #FFFFFF;
        padding: 1.35rem 1.75rem;
        border-radius: 10px;
        border-left: 5px solid #0D9488;
        margin-bottom: 1.25rem;
    }
    .app-hero h1 {
        color: #FFFFFF;
        font-size: 1.55rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.01em;
    }
    .app-hero p {
        color: #CBD5E1;
        font-size: 0.94rem;
        margin: 0;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .kpi-label {
        font-size: 0.76rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.35rem;
        font-weight: 700;
        color: #0F2342;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #475569;
        margin-top: 0.2rem;
    }
    .status-pill-ok {
        display: inline-block;
        background: #CCFBF1;
        color: #0F766E;
        border: 1px solid #99F6E4;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .status-pill-warn {
        display: inline-block;
        background: #FEF3C7;
        color: #92400E;
        border: 1px solid #FDE68A;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .status-pill-err {
        display: inline-block;
        background: #FEE2E2;
        color: #991B1B;
        border: 1px solid #FECACA;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .section-banner {
        background: #F1F5F9;
        border-left: 4px solid #2563EB;
        padding: 0.75rem 1rem;
        border-radius: 6px;
        margin-bottom: 1rem;
        font-size: 0.9rem;
        color: #1E293B;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _init_session_state() -> None:
    """Ensure session-isolated keys exist."""
    defaults = {
        "file_signature": None,
        "uploaded_filename": None,
        "instance": None,
        "parse_error": None,
        "benchmark_result": None,
        "scenario_comparison": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _render_kpi_card(label: str, value: str, subtext: str = "") -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _process_upload(uploaded_file) -> None:
    """Parse uploaded .vrp bytes in memory and reset stale results when file changes."""
    if uploaded_file is None:
        return
    raw_bytes = uploaded_file.getvalue()
    sig = hashlib.sha256(raw_bytes).hexdigest() + "::" + uploaded_file.name
    if st.session_state["file_signature"] == sig:
        return

    st.session_state["file_signature"] = sig
    st.session_state["uploaded_filename"] = uploaded_file.name
    st.session_state["benchmark_result"] = None
    st.session_state["scenario_comparison"] = None

    try:
        inst = parse_vrp_bytes(raw_bytes, fallback_name=uploaded_file.name.rsplit(".", 1)[0])
        st.session_state["instance"] = inst
        st.session_state["parse_error"] = None
    except VRPParseError as exc:
        st.session_state["instance"] = None
        st.session_state["parse_error"] = str(exc)


def main() -> None:
    _init_session_state()

    # Sidebar: File upload & Benchmark Configuration
    with st.sidebar:
        st.markdown("### Input Dataset")
        uploaded = st.file_uploader(
            "Upload standard CVRP (.vrp)",
            type=["vrp"],
            help="Parsed strictly in memory and isolated to your active session.",
        )
        _process_upload(uploaded)

        if st.session_state["instance"] is not None:
            inst: CVRPInstance = st.session_state["instance"]
            st.success(f"Loaded: **{inst.name}**")
            st.caption(
                f"Customers: {inst.num_customers} | Capacity: {inst.capacity:,} | Depot ID: {inst.depot_id}"
            )
            if st.button("Clear Current Session Data", width="stretch"):
                for k in ("file_signature", "uploaded_filename", "instance", "parse_error", "benchmark_result", "scenario_comparison"):
                    st.session_state[k] = None
                st.rerun()

        st.divider()
        st.markdown("### Benchmark Defaults")
        st.caption(
            "Default benchmark mode preserves original capacity, unrestricted homogeneous fleet, "
            "and exact integer EUC_2D total distance."
        )
        time_limit = st.slider(
            "Max Optimization Time (s)",
            min_value=5.0,
            max_value=30.0,
            value=DEFAULT_TIME_LIMIT_SECONDS,
            step=1.0,
            help="Hard monotonic wall-clock limit (default: 30.0s).",
        )
        seed = st.number_input(
            "Random Seed",
            min_value=0,
            max_value=999999,
            value=DEFAULT_SEED,
            step=1,
            help="Reproducible PRNG seed (default: 42).",
        )

    # 1. Overview / Dashboard Header
    st.markdown(
        """
        <div class="app-hero">
            <h1>RouteCore CVRP — Vehicle Routing Decision-Support System</h1>
            <p>Operations Research optimization engine (Parallel Clarke–Wright Savings + VND Local Search &amp; Iterated Local Search) with independent feasibility validation and operational scenario analysis.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    instance: Optional[CVRPInstance] = st.session_state["instance"]
    result: Optional[SolveResult] = st.session_state["benchmark_result"]

    # Overview KPI Row
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        _render_kpi_card(
            "Uploaded Instance",
            instance.name if instance else "None",
            st.session_state["uploaded_filename"] or "Awaiting .vrp upload",
        )
    with c2:
        _render_kpi_card(
            "Customers",
            f"{instance.num_customers:,}" if instance else "-",
            f"Depot ID: {instance.depot_id}" if instance else "Single-depot CVRP",
        )
    with c3:
        _render_kpi_card(
            "Vehicle Capacity",
            f"{instance.capacity:,}" if instance else "-",
            f"Max demand: {instance.max_customer_demand:,}" if instance else "Homogeneous fleet",
        )
    with c4:
        _render_kpi_card(
            "Total Demand",
            f"{instance.total_demand:,}" if instance else "-",
            (
                f"Min theoretical fleet: {math.ceil(instance.total_demand / instance.capacity)}"
                if instance
                else "-"
            ),
        )
    with c5:
        if result is None:
            opt_status = "Ready" if instance else "No Data"
            opt_sub = "Run optimization" if instance else "Upload a .vrp file"
        elif result.feasible:
            opt_status = "Verified Feasible"
            opt_sub = f"Elapsed: {result.elapsed_seconds:.2f}s"
        else:
            opt_status = "Not Feasible"
            opt_sub = f"Elapsed: {result.elapsed_seconds:.2f}s"
        _render_kpi_card("Optimization Status", opt_status, opt_sub)
    with c6:
        if result and result.feasible and result.total_distance is not None:
            pct = (
                ((result.initial_distance - result.total_distance) / result.initial_distance) * 100.0
                if result.initial_distance
                else 0.0
            )
            _render_kpi_card(
                "Best Total Distance",
                f"{result.total_distance:,}",
                f"{result.vehicles_used} vehicles (-{pct:.1f}% vs CW)",
            )
        else:
            _render_kpi_card("Best Total Distance", "-", "EUC_2D integer sum")

    st.write("")

    if st.session_state["parse_error"]:
        st.error(f"Input Validation Error: {st.session_state['parse_error']}")

    # Application Sections as Clean Tabs
    tab_upload, tab_opt, tab_map, tab_perf, tab_vehicles, tab_scenario = st.tabs(
        [
            "Data Upload & Preview",
            "Route Optimization",
            "Interactive Route Map",
            "Performance Dashboard",
            "Vehicle-wise Route Analysis",
            "Scenario Analysis",
        ]
    )

    # 2. Data Upload & Preview
    with tab_upload:
        st.subheader("Data Upload & Pre-Optimization Validation")
        if instance is None:
            uploaded_main = st.file_uploader(
                "Select a TSPLIB-compatible CVRP (.vrp) file to begin",
                type=["vrp"],
                key="main_uploader",
            )
            _process_upload(uploaded_main)
            if st.session_state["instance"] is None:
                st.info(
                    "Upload a standard `CVRP` `.vrp` file with `EDGE_WEIGHT_TYPE: EUC_2D`, "
                    "`NODE_COORD_SECTION`, `DEMAND_SECTION`, and `DEPOT_SECTION`."
                )
        else:
            col_meta, col_checks = st.columns([1.2, 1.0])
            with col_meta:
                st.markdown("#### Instance Specification")
                spec_df = pd.DataFrame(
                    [
                        {"Property": "Instance Name", "Value": instance.name},
                        {"Property": "Problem Type", "Value": "CVRP (Single Depot)"},
                        {"Property": "Edge Weight Type", "Value": f"{instance.edge_weight_type} (Integer Rounded)"},
                        {"Property": "Total Nodes (Dimension)", "Value": str(instance.dimension)},
                        {"Property": "Customer Count", "Value": str(instance.num_customers)},
                        {"Property": "Depot Node ID", "Value": str(instance.depot_id)},
                        {"Property": "Vehicle Capacity", "Value": f"{instance.capacity:,}"},
                        {"Property": "Total Demand", "Value": f"{instance.total_demand:,}"},
                    ]
                )
                st.dataframe(spec_df, width="stretch", hide_index=True)

            with col_checks:
                st.markdown("#### Pre-Flight Data Checks")
                if instance.max_customer_demand > instance.capacity:
                    st.error(
                        f"Capacity check warning: Customer demand ({instance.max_customer_demand}) "
                        f"exceeds vehicle capacity ({instance.capacity}). No feasible route can serve that customer."
                    )
                else:
                    st.success("All individual customer demands fit within vehicle capacity.")
                st.success(f"All {instance.dimension} node coordinates and integer demands parsed cleanly.")
                st.info(
                    f"Theoretical lower bound on vehicles: **{math.ceil(instance.total_demand / instance.capacity)}** "
                    f"(assuming zero bin-packing waste)."
                )

            st.markdown("#### Parsed Node Coordinates & Demands Preview")
            preview_df = build_nodes_preview_df(instance)
            st.dataframe(preview_df, width="stretch", hide_index=True, height=300)
            st.plotly_chart(plot_instance_scatter(instance), width="stretch", key="upload_scatter_chart")

    # 3. Route Optimization
    with tab_opt:
        st.subheader("Benchmark Route Optimization")
        if instance is None:
            st.info("Upload and validate a `.vrp` instance first in **Data Upload & Preview** or the sidebar.")
        else:
            st.markdown(
                f"""
                <div class="section-banner">
                    <b>Benchmark Mode Active</b> — Original capacity (<b>{instance.capacity:,}</b>),
                    unrestricted homogeneous fleet, exact integer <code>EUC_2D</code> distance,
                    monotonic deadline <b>{float(time_limit):.1f}s</b>, and seed <b>{int(seed)}</b>.
                </div>
                """,
                unsafe_allow_html=True,
            )

            run_clicked = st.button("Run CVRP Optimization", type="primary", width="content")

            if run_clicked:
                with st.status("Running CVRP optimization...", expanded=True) as status_box:
                    log_area = st.empty()
                    progress_lines: list[str] = []

                    def _on_progress(t_sec: float, dist_val: int, phase: str) -> None:
                        progress_lines.append(f"`{t_sec:6.2f}s` | **{phase}** -> Total Distance: **{dist_val:,}**")
                        log_area.markdown("\n\n".join(progress_lines[-10:]))

                    solve_res = solve_cvrp(
                        instance,
                        time_limit_seconds=float(time_limit),
                        seed=int(seed),
                        max_vehicles=None,
                        progress_callback=_on_progress,
                    )
                    st.session_state["benchmark_result"] = solve_res
                    st.session_state["scenario_comparison"] = None

                    if solve_res.feasible:
                        status_box.update(
                            label=f"Optimization complete in {solve_res.elapsed_seconds:.2f}s — Verified distance: {solve_res.total_distance:,}",
                            state="complete",
                        )
                    else:
                        status_box.update(
                            label=f"Optimization finished in {solve_res.elapsed_seconds:.2f}s — No feasible solution found",
                            state="error",
                        )
                st.rerun()

            if result is not None:
                if result.feasible:
                    st.success(result.status_message)
                else:
                    st.error(result.status_message)

                b1, b2, b3, b4 = st.columns(4)
                with b1:
                    _render_kpi_card(
                        "Clarke–Wright Initial",
                        f"{result.initial_distance:,}" if result.initial_distance is not None else "-",
                        f"{result.initial_vehicles} vehicles",
                    )
                with b2:
                    _render_kpi_card(
                        "Final Improved Distance",
                        f"{result.total_distance:,}" if result.total_distance is not None else "-",
                        f"{result.vehicles_used} vehicles",
                    )
                with b3:
                    savings_abs = (
                        (result.initial_distance - result.total_distance)
                        if (result.initial_distance is not None and result.total_distance is not None)
                        else 0
                    )
                    savings_pct = (
                        (savings_abs / result.initial_distance) * 100.0
                        if result.initial_distance
                        else 0.0
                    )
                    _render_kpi_card(
                        "Improvement Over CW",
                        f"-{savings_abs:,}",
                        f"{savings_pct:.2f}% distance reduction",
                    )
                with b4:
                    _render_kpi_card(
                        "Actual Optimization Time",
                        f"{result.elapsed_seconds:.3f}s",
                        (
                            f"Best found at {result.time_to_best_seconds:.3f}s | {result.iterations} ILS iters"
                            if result.time_to_best_seconds is not None
                            else f"{result.iterations} iters"
                        ),
                    )

                st.markdown("#### Independent Solution Verification")
                if result.validation.is_feasible:
                    st.markdown(
                        f"""
                        <span class="status-pill-ok">VERIFIED FEASIBLE</span>
                        &nbsp; Checked {result.validation.customers_visited_count}/{instance.num_customers} unique customers,
                        depot {instance.depot_id} endpoints, capacity &le; {instance.capacity:,}, and exact recalculated
                        integer EUC_2D total ({result.validation.recalculated_total_distance:,}).
                        Note: Heuristic solutions do not carry a mathematical global-optimality proof.
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        '<span class="status-pill-err">VALIDATION FAILED</span>',
                        unsafe_allow_html=True,
                    )
                    for err in result.validation.errors:
                        st.error(err)

    # 4. Interactive Route Map
    with tab_map:
        st.subheader("Interactive Coordinate-Based Route Map")
        if instance is None:
            st.info("Upload a `.vrp` instance to visualize customer coordinates.")
        elif result is None or not result.feasible:
            st.info("Run optimization to visualize vehicle routes. Showing raw coordinate layout below.")
            st.plotly_chart(plot_instance_scatter(instance), width="stretch", key="map_unsolved_scatter_chart")
        else:
            ctrl1, ctrl2 = st.columns([2.5, 1.0])
            vehicle_nums = [rd.vehicle_number for rd in result.route_details]
            with ctrl1:
                selected_vehicles = st.multiselect(
                    "Filter by Vehicle(s) (leave empty to show all routes)",
                    options=vehicle_nums,
                    default=[],
                    format_func=lambda v: f"Vehicle {v}",
                )
            with ctrl2:
                show_stops = st.checkbox(
                    "Show stop sequence numbers",
                    value=bool(selected_vehicles and len(selected_vehicles) <= 3),
                    help="Recommended when inspecting 1 to 3 selected routes.",
                )

            st.plotly_chart(
                plot_solution_routes(
                    instance,
                    result,
                    selected_vehicles=selected_vehicles or None,
                    show_stop_numbers=show_stops,
                ),
                width="stretch",
                key="map_routes_chart",
            )

    # 5. Performance Dashboard
    with tab_perf:
        st.subheader("Optimization Performance Dashboard")
        if instance is None or result is None:
            st.info("Run an optimization in **Route Optimization** to populate performance metrics.")
        elif not result.feasible:
            st.warning("No feasible solution is available to report route performance metrics.")
        else:
            rds = result.route_details
            avg_dist = sum(r.distance for r in rds) / len(rds) if rds else 0.0
            max_load = max((r.load for r in rds), default=0)
            total_cap = sum(r.capacity for r in rds)
            overall_util = (instance.total_demand / total_cap) * 100.0 if total_cap > 0 else 0.0

            p1, p2, p3, p4, p5 = st.columns(5)
            with p1:
                _render_kpi_card("Total Distance", f"{result.total_distance:,}", "Integer EUC_2D sum")
            with p2:
                _render_kpi_card("Vehicles Used", f"{result.vehicles_used}", f"Initial CW: {result.initial_vehicles}")
            with p3:
                _render_kpi_card("Customers Served", f"{result.validation.customers_visited_count}/{instance.num_customers}", "100% single-visit coverage")
            with p4:
                _render_kpi_card("Avg Route Distance", f"{avg_dist:,.1f}", f"Max load: {max_load:,}/{instance.capacity:,}")
            with p5:
                _render_kpi_card("Fleet Utilization", f"{overall_util:.1f}%", f"Time: {result.elapsed_seconds:.2f}s (Feasible)")

            st.write("")
            ch1, ch2 = st.columns(2)
            with ch1:
                st.plotly_chart(plot_convergence_history(result), width="stretch", key="perf_convergence_chart")
            with ch2:
                st.plotly_chart(plot_vehicle_utilization_and_distance(result), width="stretch", key="perf_util_chart")

            st.plotly_chart(plot_route_distances(result), width="stretch", key="perf_dist_chart")

    # 6. Vehicle-wise Route Analysis
    with tab_vehicles:
        st.subheader("Vehicle-wise Route Analysis & Exports")
        if instance is None or result is None or not result.feasible:
            st.info("Run optimization to inspect vehicle-wise assignments and export reports.")
        else:
            flags = compute_route_efficiency_flags(result)
            high_util = [v for v, f_list in flags.items() if any("High Utilization" in f for f in f_list)]
            long_outliers = [v for v, f_list in flags.items() if any("Long Route Outlier" in f for f in f_list)]

            d1, d2, d3 = st.columns([1.2, 1.2, 1.0])
            with d1:
                st.info(
                    f"**Highly Loaded Vehicles (>=90%):** "
                    + (", ".join(f"V{v}" for v in high_util) if high_util else "None")
                )
            with d2:
                st.warning(
                    f"**Long Route Outliers (> mean + 1.5 SD):** "
                    + (", ".join(f"V{v}" for v in long_outliers) if long_outliers else "None")
                )
            with d3:
                dl1, dl2 = st.columns(2)
                with dl1:
                    st.download_button(
                        "Export CSV",
                        data=build_routes_csv_bytes(result),
                        file_name=f"{instance.name}_routes.csv",
                        mime="text/csv",
                        width="stretch",
                    )
                with dl2:
                    st.download_button(
                        "Export JSON",
                        data=build_summary_json_bytes(instance, result),
                        file_name=f"{instance.name}_summary.json",
                        mime="application/json",
                        width="stretch",
                    )

            summary_df = build_vehicle_summary_df(result)
            st.dataframe(summary_df, width="stretch", hide_index=True)

            st.divider()
            st.markdown("#### Individual Vehicle Route Inspector")
            selected_v = st.selectbox(
                "Select Vehicle to Inspect",
                options=[rd.vehicle_number for rd in result.route_details],
                format_func=lambda v: f"Vehicle {v}",
            )
            rd_sel = next(rd for rd in result.route_details if rd.vehicle_number == selected_v)
            st.caption(
                f"Vehicle {selected_v}: **{rd_sel.num_customers} customers** | "
                f"Distance: **{rd_sel.distance:,}** | "
                f"Load: **{rd_sel.load:,}/{rd_sel.capacity:,} ({rd_sel.utilization * 100:.1f}%)**"
            )

            v_col1, v_col2 = st.columns([1.15, 1.0])
            with v_col1:
                manifest_df = build_single_vehicle_manifest_df(instance, result, selected_v)
                st.dataframe(manifest_df, width="stretch", hide_index=True, height=430)
            with v_col2:
                st.plotly_chart(
                    plot_solution_routes(
                        instance,
                        result,
                        selected_vehicles=[selected_v],
                        show_stop_numbers=True,
                    ),
                    width="stretch",
                    key="vehicle_inspector_chart",
                )

    # 7. Scenario Analysis (Strictly Separate from Benchmark Mode)
    with tab_scenario:
        st.subheader("Operational Scenario Analysis (Separate Mode)")
        st.warning(
            "**Isolated Scenario Mode:** Results generated here reflect modified capacity, fleet limits, "
            "or user-supplied cost assumptions and are strictly separated from Benchmark Mode results."
        )
        if instance is None or result is None:
            st.info("Please upload an instance and run the **Benchmark Optimization** first so a baseline exists for comparison.")
        else:
            with st.form("scenario_form"):
                sc1, sc2, sc3 = st.columns(3)
                with sc1:
                    scen_label = st.text_input("Scenario Label", value="Capacity & Fleet Test")
                    scen_cap = st.number_input(
                        "Alternative Vehicle Capacity",
                        min_value=1,
                        max_value=1_000_000,
                        value=instance.capacity,
                        step=10,
                    )
                with sc2:
                    use_fleet_limit = st.checkbox("Enforce Maximum Fleet Size", value=False)
                    scen_max_vehicles = st.number_input(
                        "Maximum Vehicles Allowed",
                        min_value=1,
                        max_value=instance.num_customers,
                        value=max(1, result.vehicles_used if result.feasible else math.ceil(instance.total_demand / instance.capacity)),
                        step=1,
                        disabled=not use_fleet_limit,
                    )
                    scen_demand_mult = st.slider(
                        "Customer Demand Multiplier",
                        min_value=0.5,
                        max_value=1.5,
                        value=1.0,
                        step=0.05,
                    )
                with sc3:
                    include_costs = st.checkbox(
                        "Include Explicit Cost Assumptions",
                        value=False,
                        help="Optional: only computed from explicit values entered below.",
                    )
                    dist_cost = st.number_input(
                        "Cost per Distance Unit",
                        min_value=0.0,
                        value=0.0,
                        step=0.5,
                        disabled=not include_costs,
                    )
                    veh_fixed_cost = st.number_input(
                        "Fixed Cost per Vehicle",
                        min_value=0.0,
                        value=0.0,
                        step=10.0,
                        disabled=not include_costs,
                    )

                scen_time_limit = st.slider(
                    "Scenario Optimization Budget (s)",
                    min_value=3.0,
                    max_value=30.0,
                    value=min(15.0, float(time_limit)),
                    step=1.0,
                )
                run_scen = st.form_submit_button("Run Scenario Analysis", type="primary")

            if run_scen:
                config = ScenarioConfig(
                    label=scen_label.strip() or "Scenario",
                    vehicle_capacity=int(scen_cap),
                    max_vehicles=int(scen_max_vehicles) if use_fleet_limit else None,
                    demand_multiplier=float(scen_demand_mult),
                    cost_per_distance_unit=float(dist_cost) if include_costs else None,
                    fixed_cost_per_vehicle=float(veh_fixed_cost) if include_costs else None,
                    time_limit_seconds=float(scen_time_limit),
                    seed=int(seed),
                )
                with st.spinner("Running scenario optimization..."):
                    comp = run_scenario_analysis(instance, result, config)
                    st.session_state["scenario_comparison"] = comp

            comp: Optional[ScenarioComparison] = st.session_state["scenario_comparison"]
            if comp is not None:
                for w in comp.warnings:
                    st.error(f"Scenario Warning: {w}")

                if comp.scenario_result.feasible:
                    st.success(
                        f"Scenario **{comp.config.label}** feasible: distance {comp.scenario_result.total_distance:,} "
                        f"using {comp.scenario_result.vehicles_used} vehicles "
                        f"(solved in {comp.scenario_result.elapsed_seconds:.2f}s)."
                    )
                else:
                    st.error(
                        f"Scenario **{comp.config.label}** did not yield a feasible routing plan under the specified constraints."
                    )

                comp_df = build_scenario_comparison_df(comp)
                st.dataframe(comp_df, width="stretch", hide_index=True)

                if comp.scenario_result.feasible and comp.baseline_result.feasible:
                    bar_fig = go.Figure(
                        data=[
                            go.Bar(
                                name="Baseline (Benchmark)",
                                x=["Total Distance", "Vehicles Used x100"],
                                y=[comp.baseline_result.total_distance, comp.baseline_result.vehicles_used * 100],
                                marker_color="#0F2342",
                            ),
                            go.Bar(
                                name=f"Scenario ({comp.config.label})",
                                x=["Total Distance", "Vehicles Used x100"],
                                y=[comp.scenario_result.total_distance, comp.scenario_result.vehicles_used * 100],
                                marker_color="#0D9488",
                            ),
                        ]
                    )
                    bar_fig.update_layout(
                        barmode="group",
                        title="Baseline vs. Scenario Comparison",
                        template="plotly_white",
                        height=340,
                    )
                    st.plotly_chart(bar_fig, width="stretch", key="scenario_comparison_bar")

                    with st.expander("Inspect Scenario Route Map & Vehicle Table"):
                        scen_inst_vis = instance.with_capacity(comp.config.vehicle_capacity)
                        if abs(comp.config.demand_multiplier - 1.0) > 1e-9:
                            scen_inst_vis = scen_inst_vis.with_scaled_demands(comp.config.demand_multiplier)
                        st.plotly_chart(
                            plot_solution_routes(
                                scen_inst_vis,
                                comp.scenario_result,
                            ),
                            width="stretch",
                            key="scenario_route_map_chart",
                        )
                        st.dataframe(
                            build_vehicle_summary_df(comp.scenario_result),
                            width="stretch",
                            hide_index=True,
                        )


if __name__ == "__main__":
    main()
