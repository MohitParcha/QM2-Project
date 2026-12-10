"""RouteCore CVRP — Minimalist Enterprise Logistics Decision-Support System."""

from __future__ import annotations

import hashlib
import html
import math
from typing import Optional

import pandas as pd
import streamlit as st

from src.cvrp.models import CVRPInstance, ScenarioComparison, ScenarioConfig, SolveResult
from src.cvrp.parser import VRPParseError, parse_vrp_bytes
from src.cvrp.scenarios import run_scenario_analysis
from src.cvrp.solver import DEFAULT_SEED, DEFAULT_TIME_LIMIT_SECONDS, solve_cvrp
from src.ui.plots import (
    plot_convergence_history,
    plot_instance_scatter,
    plot_route_distances,
    plot_scenario_comparison_bar,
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
from src.ui.theme import ThemePalette, build_theme_css, get_theme_palette

SECTIONS = (
    "Overview",
    "Upload Data",
    "Optimize Routes",
    "Route Explorer",
    "Performance Analysis",
    "Scenario Planning",
)

st.set_page_config(
    page_title="RouteCore CVRP",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _init_session_state() -> None:
    """Initialize session-isolated state with zero theme or data leakage."""
    defaults = {
        "theme": "light",
        "dark_mode_switch": False,
        "nav_section": "Overview",
        "session_datasets": {},  # key -> {"filename": str, "instance": CVRPInstance, "result": SolveResult | None, "scenario": ScenarioComparison | None}
        "active_dataset_key": None,
        "parse_error": None,
        "time_limit": DEFAULT_TIME_LIMIT_SECONDS,
        "seed": DEFAULT_SEED,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _on_theme_toggle() -> None:
    """Persist theme switch before rerun."""
    st.session_state["theme"] = "dark" if st.session_state["dark_mode_switch"] else "light"


def _navigate_to(section: str) -> None:
    """Update active navigation section safely."""
    if section in SECTIONS:
        st.session_state["nav_section"] = section


def _get_active_entry() -> Optional[dict]:
    """Return the active session dataset dictionary, if any."""
    key = st.session_state.get("active_dataset_key")
    if not key:
        return None
    return st.session_state["session_datasets"].get(key)


def _process_upload(uploaded_file) -> None:
    """Parse uploaded .vrp bytes strictly in memory and store in the active session."""
    if uploaded_file is None:
        return

    raw_bytes = uploaded_file.getvalue()
    sig = hashlib.sha256(raw_bytes).hexdigest()[:16] + "::" + uploaded_file.name
    if sig in st.session_state["session_datasets"]:
        st.session_state["active_dataset_key"] = sig
        st.session_state["parse_error"] = None
        return

    try:
        inst = parse_vrp_bytes(raw_bytes, fallback_name=uploaded_file.name.rsplit(".", 1)[0])
        st.session_state["session_datasets"][sig] = {
            "filename": uploaded_file.name,
            "instance": inst,
            "result": None,
            "scenario": None,
        }
        st.session_state["active_dataset_key"] = sig
        st.session_state["parse_error"] = None
    except VRPParseError as exc:
        st.session_state["parse_error"] = f"{uploaded_file.name}: {exc}"


def _render_metric(label: str, value: str, subtext: str = "") -> None:
    """Render a minimal restrained KPI cell."""
    st.markdown(
        f"""
        <div class="rc-metric-box">
            <div class="rc-metric-label">{html.escape(label)}</div>
            <div class="rc-metric-val">{html.escape(value)}</div>
            <div class="rc-metric-sub">{html.escape(subtext)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_html_table(df: pd.DataFrame) -> None:
    """Render a compact, crisp, theme-consistent HTML table."""
    headers = "".join(f"<th>{html.escape(str(col))}</th>" for col in df.columns)
    rows_html = ""
    for _, row in df.iterrows():
        cells = "".join(f"<td>{html.escape(str(val))}</td>" for val in row.tolist())
        rows_html += f"<tr>{cells}</tr>"
    st.markdown(
        f'<table class="rc-table"><thead><tr>{headers}</tr></thead><tbody>{rows_html}</tbody></table>',
        unsafe_allow_html=True,
    )


def _render_header(palette: ThemePalette, active_entry: Optional[dict]) -> None:
    """Render clean SaaS top bar with dataset status and Light/Dark theme toggle."""
    dataset_label = (
        f"{active_entry['instance'].name} ({active_entry['instance'].num_customers} customers)"
        if active_entry
        else "No dataset loaded"
    )

    h_left, h_mid, h_right = st.columns([5.2, 2.5, 1.3], vertical_alignment="center")
    with h_left:
        st.markdown(
            f"""
            <div>
                <div class="rc-brand-title">RouteCore CVRP</div>
                <div class="rc-brand-sub">Vehicle Routing Decision-Support System</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with h_mid:
        st.markdown(
            f'<div style="text-align:right;"><span class="rc-dataset-chip">{html.escape(dataset_label)}</span></div>',
            unsafe_allow_html=True,
        )
    with h_right:
        st.toggle(
            "Dark mode",
            key="dark_mode_switch",
            on_change=_on_theme_toggle,
        )


def _render_overview(active_entry: Optional[dict]) -> None:
    """Section 1: Minimalist Overview screen."""
    st.markdown("### Overview")
    st.caption(
        "Upload a standard single-depot CVRP dataset, generate feasible vehicle routes under a strict 30-second budget, "
        "inspect route geometry and vehicle loads, and compare operational scenarios."
    )

    col_up, col_sel = st.columns([1.4, 1.0])
    with col_up:
        up_file = st.file_uploader(
            "Upload CVRP dataset (.vrp)",
            type=["vrp"],
            key="overview_uploader",
            help="Parsed in memory and isolated to your session.",
        )
        _process_upload(up_file)

    with col_sel:
        datasets = st.session_state["session_datasets"]
        if datasets:
            keys = list(datasets.keys())
            active_key = st.session_state["active_dataset_key"]
            idx = keys.index(active_key) if active_key in keys else 0
            chosen_key = st.selectbox(
                "Active session dataset",
                options=keys,
                index=idx,
                format_func=lambda k: f"{datasets[k]['instance'].name} — {datasets[k]['filename']}",
                key="overview_dataset_select",
            )
            if chosen_key != st.session_state["active_dataset_key"]:
                st.session_state["active_dataset_key"] = chosen_key
                st.rerun()
        else:
            st.info("No datasets uploaded in this session yet.")

    if st.session_state["parse_error"]:
        st.error(st.session_state["parse_error"])

    active_entry = _get_active_entry()
    inst: Optional[CVRPInstance] = active_entry["instance"] if active_entry else None
    res: Optional[SolveResult] = active_entry["result"] if active_entry else None

    st.write("")
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        _render_metric(
            "Customers",
            f"{inst.num_customers:,}" if inst else "—",
            f"Depot node: {inst.depot_id}" if inst else "Awaiting dataset",
        )
    with m2:
        _render_metric(
            "Total Demand",
            f"{inst.total_demand:,}" if inst else "—",
            f"Max customer demand: {inst.max_customer_demand:,}" if inst else "—",
        )
    with m3:
        _render_metric(
            "Vehicle Capacity",
            f"{inst.capacity:,}" if inst else "—",
            (
                f"Min theoretical vehicles: {math.ceil(inst.total_demand / inst.capacity)}"
                if inst
                else "Homogeneous fleet"
            ),
        )
    with m4:
        if res is None:
            status_val = "Ready to optimize" if inst else "No dataset"
            status_sub = "Open Optimize Routes" if inst else "Upload a .vrp file"
        elif res.feasible and res.total_distance is not None:
            status_val = f"Verified ({res.total_distance:,})"
            status_sub = f"{res.vehicles_used} vehicles · {res.elapsed_seconds:.2f}s"
        else:
            status_val = "Not feasible"
            status_sub = f"{res.elapsed_seconds:.2f}s elapsed"
        _render_metric("Latest Optimization", status_val, status_sub)

    st.write("")
    a1, a2, _ = st.columns([1.2, 1.2, 3.6])
    with a1:
        if inst is None:
            st.button(
                "Go to Upload Data",
                type="primary",
                width="stretch",
                on_click=_navigate_to,
                args=("Upload Data",),
            )
        else:
            st.button(
                "Optimize Routes",
                type="primary",
                width="stretch",
                on_click=_navigate_to,
                args=("Optimize Routes",),
            )
    with a2:
        if res and res.feasible:
            st.button(
                "Open Route Explorer",
                type="secondary",
                width="stretch",
                on_click=_navigate_to,
                args=("Route Explorer",),
            )
        elif inst is not None:
            st.button(
                "Inspect Data",
                type="secondary",
                width="stretch",
                on_click=_navigate_to,
                args=("Upload Data",),
            )


def _render_upload_data(palette: ThemePalette, active_entry: Optional[dict]) -> None:
    """Section 2: Upload Data & Pre-Flight Validation."""
    st.markdown("### Upload Data")
    up_file = st.file_uploader(
        "Upload standard TSPLIB CVRP (.vrp) file",
        type=["vrp"],
        key="upload_tab_uploader",
        help="Requires TYPE: CVRP, EDGE_WEIGHT_TYPE: EUC_2D, NODE_COORD_SECTION, DEMAND_SECTION, and single-depot DEPOT_SECTION.",
    )
    _process_upload(up_file)

    if st.session_state["parse_error"]:
        st.error(f"Validation failed: {st.session_state['parse_error']}")

    active_entry = _get_active_entry()
    if active_entry is None:
        st.info("Upload a `.vrp` file above to inspect coordinates, demands, and capacity feasibility.")
        return

    inst: CVRPInstance = active_entry["instance"]

    c_spec, c_check = st.columns([1.2, 1.0])
    with c_spec:
        spec_df = pd.DataFrame(
            [
                {"Attribute": "Dataset", "Value": f"{inst.name} ({active_entry['filename']})"},
                {"Attribute": "Format", "Value": f"{inst.edge_weight_type} integer edge rounding"},
                {"Attribute": "Customers / Depot", "Value": f"{inst.num_customers:,} customers · Depot {inst.depot_id}"},
                {"Attribute": "Vehicle Capacity", "Value": f"{inst.capacity:,}"},
                {"Attribute": "Total Demand", "Value": f"{inst.total_demand:,}"},
            ]
        )
        _render_html_table(spec_df)

    with c_check:
        if inst.max_customer_demand > inst.capacity:
            st.error(
                f"Capacity conflict: Customer demand {inst.max_customer_demand:,} exceeds vehicle capacity {inst.capacity:,}."
            )
        else:
            st.success(
                f"Pre-flight check passed: {inst.dimension} nodes validated; all demands fit vehicle capacity ({inst.capacity:,})."
            )
        st.caption(
            f"Theoretical lower bound: {math.ceil(inst.total_demand / inst.capacity)} vehicles."
        )
        if st.button("Proceed to Optimize Routes", type="primary", on_click=_navigate_to, args=("Optimize Routes",)):
            pass

    st.write("")
    st.plotly_chart(plot_instance_scatter(inst, theme=palette), width="stretch", key="upload_scatter_chart")

    with st.expander("Preview parsed node coordinates & demands"):
        st.dataframe(build_nodes_preview_df(inst), width="stretch", hide_index=True, height=320)


def _render_optimize_routes(active_entry: Optional[dict]) -> None:
    """Section 3: Optimize Routes."""
    st.markdown("### Optimize Routes")
    if active_entry is None:
        st.info("No dataset is currently loaded. Upload a `.vrp` file first.")
        st.button("Go to Upload Data", type="primary", on_click=_navigate_to, args=("Upload Data",))
        return

    inst: CVRPInstance = active_entry["instance"]
    res: Optional[SolveResult] = active_entry["result"]

    st.markdown(
        f"""
        <div class="rc-notice">
            <b>Active Dataset:</b> {html.escape(inst.name)} ({inst.num_customers:,} customers) &nbsp;·&nbsp;
            <b>Benchmark Settings:</b> Capacity {inst.capacity:,} · Unrestricted homogeneous fleet ·
            Exact integer EUC_2D · Max {st.session_state['time_limit']:.0f}s · Seed {int(st.session_state['seed'])}
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Benchmark run parameters", expanded=False):
        p1, p2 = st.columns(2)
        with p1:
            st.session_state["time_limit"] = st.slider(
                "Optimization time limit (seconds)",
                min_value=5.0,
                max_value=30.0,
                value=float(st.session_state["time_limit"]),
                step=1.0,
                help="Default benchmark requirement is 30.0 seconds.",
            )
        with p2:
            st.session_state["seed"] = st.number_input(
                "Random seed",
                min_value=0,
                max_value=999999,
                value=int(st.session_state["seed"]),
                step=1,
            )

    c_btn, c_next, _ = st.columns([1.2, 1.3, 3.0])
    with c_btn:
        run_clicked = st.button("Optimize Routes", type="primary", width="stretch")
    with c_next:
        if res is not None and res.feasible:
            st.button(
                "Inspect Routes",
                type="secondary",
                width="stretch",
                on_click=_navigate_to,
                args=("Route Explorer",),
            )

    if run_clicked:
        with st.status("Optimizing routes...", expanded=True) as status_box:
            progress_placeholder = st.empty()
            updates: list[str] = []

            def _on_progress(t_sec: float, dist_val: int, phase: str) -> None:
                updates.append(f"`{t_sec:5.2f}s` · {phase} → **{dist_val:,}**")
                progress_placeholder.markdown("\n\n".join(updates[-8:]))

            solve_res = solve_cvrp(
                inst,
                time_limit_seconds=float(st.session_state["time_limit"]),
                seed=int(st.session_state["seed"]),
                max_vehicles=None,
                progress_callback=_on_progress,
            )
            active_entry["result"] = solve_res
            active_entry["scenario"] = None

            if solve_res.feasible:
                status_box.update(
                    label=f"Completed in {solve_res.elapsed_seconds:.2f}s — Verified distance {solve_res.total_distance:,}",
                    state="complete",
                )
            else:
                status_box.update(
                    label=f"Finished in {solve_res.elapsed_seconds:.2f}s — No feasible solution found",
                    state="error",
                )
        st.rerun()

    if res is not None:
        st.write("")
        if res.feasible:
            st.success(res.status_message)
        else:
            st.error(res.status_message)

        r1, r2, r3, r4 = st.columns(4)
        with r1:
            _render_metric(
                "Initial CW Distance",
                f"{res.initial_distance:,}" if res.initial_distance is not None else "—",
                f"{res.initial_vehicles} vehicles",
            )
        with r2:
            _render_metric(
                "Final Distance",
                f"{res.total_distance:,}" if res.total_distance is not None else "—",
                f"{res.vehicles_used} vehicles",
            )
        with r3:
            imp_abs = (res.initial_distance - res.total_distance) if (res.initial_distance and res.total_distance) else 0
            imp_pct = (imp_abs / res.initial_distance * 100.0) if res.initial_distance else 0.0
            _render_metric("Improvement", f"-{imp_abs:,}", f"{imp_pct:.2f}% over CW baseline")
        with r4:
            _render_metric(
                "Elapsed Time",
                f"{res.elapsed_seconds:.3f}s",
                f"Best at {res.time_to_best_seconds:.3f}s" if res.time_to_best_seconds is not None else "—",
            )

        st.write("")
        if res.validation.is_feasible:
            st.markdown(
                f'<span class="rc-pill-ok">VERIFIED FEASIBLE</span> &nbsp; '
                f'<span class="rc-muted">All {res.validation.customers_visited_count}/{inst.num_customers} customers visited once, '
                f'capacity respected, exact EUC_2D total ({res.validation.recalculated_total_distance:,}) confirmed.</span>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown('<span class="rc-pill-err">VALIDATION FAILED</span>', unsafe_allow_html=True)
            for err in res.validation.errors:
                st.error(err)


def _render_route_explorer(palette: ThemePalette, active_entry: Optional[dict]) -> None:
    """Section 4: Route Explorer (Interactive Map + Vehicle Table & Inspector)."""
    st.markdown("### Route Explorer")
    if active_entry is None:
        st.info("Upload a `.vrp` dataset to explore customer locations and routes.")
        return

    inst: CVRPInstance = active_entry["instance"]
    res: Optional[SolveResult] = active_entry["result"]

    if res is None or not res.feasible:
        st.info("Run optimization in **Optimize Routes** to generate routes. Showing parsed coordinate layout below.")
        st.plotly_chart(plot_instance_scatter(inst, theme=palette), width="stretch", key="explorer_unsolved_scatter")
        return

    vehicle_nums = [rd.vehicle_number for rd in res.route_details]
    f1, f2 = st.columns([3.0, 1.2], vertical_alignment="bottom")
    with f1:
        selected_vehicles = st.multiselect(
            "Filter vehicles (empty shows all routes)",
            options=vehicle_nums,
            default=[],
            format_func=lambda v: f"Vehicle {v}",
            key="explorer_vehicle_filter",
        )
    with f2:
        show_stops = st.checkbox(
            "Show stop sequence labels",
            value=bool(selected_vehicles and len(selected_vehicles) <= 3),
            key="explorer_stop_labels",
        )

    st.plotly_chart(
        plot_solution_routes(
            inst,
            res,
            selected_vehicles=selected_vehicles or None,
            show_stop_numbers=show_stops,
            theme=palette,
        ),
        width="stretch",
        key="explorer_main_map",
    )

    st.divider()
    h_tab, dl1, dl2 = st.columns([3.0, 1.0, 1.0], vertical_alignment="center")
    with h_tab:
        st.markdown("#### Vehicle Assignments")
    with dl1:
        st.download_button(
            "Export CSV",
            data=build_routes_csv_bytes(res),
            file_name=f"{inst.name}_routes.csv",
            mime="text/csv",
            width="stretch",
        )
    with dl2:
        st.download_button(
            "Export JSON",
            data=build_summary_json_bytes(inst, res),
            file_name=f"{inst.name}_summary.json",
            mime="application/json",
            width="stretch",
        )

    flags = compute_route_efficiency_flags(res)
    high_util = [v for v, fl in flags.items() if any("High Utilization" in f for f in fl)]
    long_routes = [v for v, fl in flags.items() if any("Long Route Outlier" in f for f in fl)]
    st.caption(
        f"High utilization (>=90%): {', '.join(f'V{v}' for v in high_util) if high_util else 'None'}  ·  "
        f"Long route outliers (> mean + 1.5 SD): {', '.join(f'V{v}' for v in long_routes) if long_routes else 'None'}"
    )

    st.dataframe(build_vehicle_summary_df(res), width="stretch", hide_index=True)

    st.divider()
    st.markdown("#### Single-Vehicle Route Inspector")
    selected_v = st.selectbox(
        "Select vehicle",
        options=vehicle_nums,
        format_func=lambda v: f"Vehicle {v}",
        key="explorer_single_vehicle_select",
    )
    rd_sel = next(rd for rd in res.route_details if rd.vehicle_number == selected_v)
    st.caption(
        f"Vehicle {selected_v} · {rd_sel.num_customers} stops · "
        f"Distance: {rd_sel.distance:,} · Load: {rd_sel.load:,}/{rd_sel.capacity:,} ({rd_sel.utilization * 100:.1f}%)"
    )

    c_man, c_map = st.columns([1.2, 1.0])
    with c_man:
        st.dataframe(
            build_single_vehicle_manifest_df(inst, res, selected_v),
            width="stretch",
            hide_index=True,
            height=420,
        )
    with c_map:
        st.plotly_chart(
            plot_solution_routes(
                inst,
                res,
                selected_vehicles=[selected_v],
                show_stop_numbers=True,
                theme=palette,
            ),
            width="stretch",
            key="explorer_single_vehicle_map",
        )


def _render_performance_analysis(palette: ThemePalette, active_entry: Optional[dict]) -> None:
    """Section 5: Performance Analysis."""
    st.markdown("### Performance Analysis")
    if active_entry is None or active_entry["result"] is None:
        st.info("Run optimization in **Optimize Routes** to view performance analytics.")
        return

    inst: CVRPInstance = active_entry["instance"]
    res: SolveResult = active_entry["result"]
    if not res.feasible:
        st.warning("No feasible solution is available for performance metrics.")
        return

    rds = res.route_details
    avg_dist = sum(r.distance for r in rds) / len(rds) if rds else 0.0
    max_load = max((r.load for r in rds), default=0)
    total_cap = sum(r.capacity for r in rds)
    util_pct = (inst.total_demand / total_cap * 100.0) if total_cap > 0 else 0.0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        _render_metric("Total Distance", f"{res.total_distance:,}", "Integer EUC_2D sum")
    with k2:
        _render_metric("Vehicles Used", f"{res.vehicles_used}", f"CW baseline: {res.initial_vehicles}")
    with k3:
        _render_metric("Avg Route Distance", f"{avg_dist:,.1f}", f"Max load: {max_load:,}/{inst.capacity:,}")
    with k4:
        _render_metric("Fleet Utilization", f"{util_pct:.1f}%", f"{res.elapsed_seconds:.2f}s · Feasible")

    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(plot_convergence_history(res, theme=palette), width="stretch", key="perf_conv_chart")
    with c2:
        st.plotly_chart(
            plot_vehicle_utilization_and_distance(res, theme=palette),
            width="stretch",
            key="perf_util_chart",
        )

    st.plotly_chart(plot_route_distances(res, theme=palette), width="stretch", key="perf_dist_chart")


def _render_scenario_planning(palette: ThemePalette, active_entry: Optional[dict]) -> None:
    """Section 6: Scenario Planning (Strictly isolated from Benchmark Mode)."""
    st.markdown("### Scenario Planning")
    st.markdown(
        '<div class="rc-notice"><b>Isolated Mode:</b> Scenario evaluations test custom capacity, fleet size, '
        "demand scaling, or user-supplied cost parameters without altering benchmark results.</div>",
        unsafe_allow_html=True,
    )

    if active_entry is None or active_entry["result"] is None:
        st.info("Upload a dataset and run **Optimize Routes** first to establish a benchmark baseline.")
        return

    inst: CVRPInstance = active_entry["instance"]
    baseline: SolveResult = active_entry["result"]

    with st.form("scenario_planning_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            scen_label = st.text_input("Scenario name", value="Alternative Capacity")
            scen_cap = st.number_input(
                "Alternative vehicle capacity",
                min_value=1,
                max_value=1_000_000,
                value=inst.capacity,
                step=10,
            )
        with c2:
            use_fleet_limit = st.checkbox("Enforce maximum fleet size", value=False)
            scen_max_vehicles = st.number_input(
                "Maximum vehicles allowed",
                min_value=1,
                max_value=inst.num_customers,
                value=max(1, baseline.vehicles_used if baseline.feasible else math.ceil(inst.total_demand / inst.capacity)),
                step=1,
                disabled=not use_fleet_limit,
            )
            scen_demand_mult = st.slider(
                "Demand scaling factor",
                min_value=0.5,
                max_value=1.5,
                value=1.0,
                step=0.05,
            )
        with c3:
            include_costs = st.checkbox("Include explicit unit costs", value=False)
            dist_cost = st.number_input(
                "Cost per distance unit",
                min_value=0.0,
                value=0.0,
                step=0.5,
                disabled=not include_costs,
            )
            veh_cost = st.number_input(
                "Fixed cost per vehicle",
                min_value=0.0,
                value=0.0,
                step=10.0,
                disabled=not include_costs,
            )

        scen_time = st.slider(
            "Scenario time limit (seconds)",
            min_value=3.0,
            max_value=30.0,
            value=min(15.0, float(st.session_state["time_limit"])),
            step=1.0,
        )
        run_scen = st.form_submit_button("Run Scenario", type="primary")

    if run_scen:
        config = ScenarioConfig(
            label=scen_label.strip() or "Scenario",
            vehicle_capacity=int(scen_cap),
            max_vehicles=int(scen_max_vehicles) if use_fleet_limit else None,
            demand_multiplier=float(scen_demand_mult),
            cost_per_distance_unit=float(dist_cost) if include_costs else None,
            fixed_cost_per_vehicle=float(veh_cost) if include_costs else None,
            time_limit_seconds=float(scen_time),
            seed=int(st.session_state["seed"]),
        )
        with st.spinner("Evaluating scenario..."):
            active_entry["scenario"] = run_scenario_analysis(inst, baseline, config)

    comp: Optional[ScenarioComparison] = active_entry.get("scenario")
    if comp is not None:
        for warning in comp.warnings:
            st.error(warning)

        if comp.scenario_result.feasible:
            st.success(
                f"Scenario '{comp.config.label}' feasible: distance {comp.scenario_result.total_distance:,} "
                f"with {comp.scenario_result.vehicles_used} vehicles ({comp.scenario_result.elapsed_seconds:.2f}s)."
            )
        else:
            st.error(f"Scenario '{comp.config.label}' did not produce a feasible plan under the selected limits.")

        _render_html_table(build_scenario_comparison_df(comp))

        if comp.scenario_result.feasible and comp.baseline_result.feasible:
            st.write("")
            st.plotly_chart(
                plot_scenario_comparison_bar(comp, theme=palette),
                width="stretch",
                key="scenario_comp_bar_chart",
            )
            with st.expander("Inspect scenario routes"):
                scen_inst_vis = inst.with_capacity(comp.config.vehicle_capacity)
                if abs(comp.config.demand_multiplier - 1.0) > 1e-9:
                    scen_inst_vis = scen_inst_vis.with_scaled_demands(comp.config.demand_multiplier)
                st.plotly_chart(
                    plot_solution_routes(scen_inst_vis, comp.scenario_result, theme=palette),
                    width="stretch",
                    key="scenario_routes_map",
                )
                st.dataframe(build_vehicle_summary_df(comp.scenario_result), width="stretch", hide_index=True)


def main() -> None:
    _init_session_state()
    palette = get_theme_palette(st.session_state["theme"])
    st.markdown(build_theme_css(palette), unsafe_allow_html=True)

    active_entry = _get_active_entry()
    _render_header(palette, active_entry)

    # Clean 6-section horizontal navigation persisted across reruns
    selected_section = st.radio(
        "Navigation",
        options=list(SECTIONS),
        horizontal=True,
        key="nav_section",
        label_visibility="collapsed",
    )

    st.write("")

    if selected_section == "Overview":
        _render_overview(active_entry)
    elif selected_section == "Upload Data":
        _render_upload_data(palette, active_entry)
    elif selected_section == "Optimize Routes":
        _render_optimize_routes(active_entry)
    elif selected_section == "Route Explorer":
        _render_route_explorer(palette, active_entry)
    elif selected_section == "Performance Analysis":
        _render_performance_analysis(palette, active_entry)
    elif selected_section == "Scenario Planning":
        _render_scenario_planning(palette, active_entry)


if __name__ == "__main__":
    main()
