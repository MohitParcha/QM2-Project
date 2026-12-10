"""Comprehensive Streamlit AppTest suite covering all Part D UI workflows and session isolation."""

from __future__ import annotations

import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.cvrp.parser import VRPParseError, parse_vrp_bytes, parse_vrp_text
from tests.test_solver import SYNTHETIC_20

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_streamlit_app_full_workflow_and_scenario() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=45)
    at.run()
    assert not at.exception

    # 1. Invalid file error state renders cleanly
    at.session_state["parse_error"] = "Invalid EDGE_WEIGHT_TYPE 'GEO'"
    at.run()
    assert not at.exception
    assert any("Input Validation Error" in e.value for e in at.error)

    # 2. Valid in-memory upload state
    inst = parse_vrp_bytes(SYNTHETIC_20.encode("utf-8"), fallback_name="upload_a")
    at.session_state["parse_error"] = None
    at.session_state["instance"] = inst
    at.session_state["uploaded_filename"] = "upload_a.vrp"
    at.run()
    assert not at.exception

    # 3. Adjust time budget to 5.0s and click Run CVRP Optimization
    at.slider[0].set_value(5.0).run()
    run_btn = next((b for b in at.button if "Run CVRP Optimization" in b.label), None)
    assert run_btn is not None
    run_btn.click().run()
    assert not at.exception

    bench_res = at.session_state["benchmark_result"]
    assert bench_res is not None
    assert bench_res.feasible is True
    assert bench_res.validation.is_feasible is True

    # 4. Exercise map vehicle filter & individual vehicle inspector
    at.multiselect[0].select(1).run()
    assert not at.exception
    at.selectbox[0].select(1).run()
    assert not at.exception

    # 5. Exercise Scenario Analysis independently without altering benchmark_result
    orig_bench_dist = bench_res.total_distance
    scen_btn = next((b for b in at.button if "Run Scenario Analysis" in b.label), None)
    assert scen_btn is not None
    scen_cap_input = next((n for n in at.number_input if n.label == "Alternative Vehicle Capacity"), None)
    assert scen_cap_input is not None
    scen_cap_input.set_value(45).run()
    scen_btn = next((b for b in at.button if "Run Scenario Analysis" in b.label), None)
    scen_btn.click().run()
    assert not at.exception

    comp = at.session_state["scenario_comparison"]
    assert comp is not None
    assert comp.scenario_result.feasible is True
    assert at.session_state["benchmark_result"].total_distance == orig_bench_dist


def test_independent_user_sessions_do_not_interfere() -> None:
    session_1 = AppTest.from_file(str(APP_PATH), default_timeout=30)
    session_2 = AppTest.from_file(str(APP_PATH), default_timeout=30)

    inst1 = parse_vrp_text(SYNTHETIC_20)
    inst2 = inst1.with_capacity(60, name_suffix="_S2")

    session_1.run()
    session_2.run()

    session_1.session_state["instance"] = inst1
    session_2.session_state["instance"] = inst2

    session_1.run()
    session_2.run()

    assert session_1.session_state["instance"].capacity == 30
    assert session_2.session_state["instance"].capacity == 60
    assert not session_1.exception
    assert not session_2.exception


def test_corrupted_bytes_rejected_cleanly() -> None:
    try:
        parse_vrp_bytes(b"\xff\xfe\x00\x00INVALID", fallback_name="bad")
        assert False, "Expected VRPParseError"
    except VRPParseError:
        pass
