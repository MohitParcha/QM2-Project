"""Comprehensive Streamlit AppTest suite for all 6 sections, Light/Dark mode, and session isolation."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.cvrp.parser import VRPParseError, parse_vrp_bytes, parse_vrp_text
from tests.test_solver import SYNTHETIC_20

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_theme_persistence_and_all_six_sections() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=45)
    at.run()
    assert not at.exception
    assert at.session_state["theme"] == "light"

    # Toggle Dark mode in header
    at.toggle(key="dark_mode_switch").set_value(True).run()
    assert not at.exception
    assert at.session_state["theme"] == "dark"

    # Inject dataset into session_datasets (simulating in-memory upload)
    inst = parse_vrp_bytes(SYNTHETIC_20.encode("utf-8"), fallback_name="upload_a")
    at.session_state["session_datasets"] = {
        "sig_a::upload_a.vrp": {
            "filename": "upload_a.vrp",
            "instance": inst,
            "result": None,
            "scenario": None,
        }
    }
    at.session_state["active_dataset_key"] = "sig_a::upload_a.vrp"
    at.run()
    assert not at.exception
    assert at.session_state["theme"] == "dark"

    # Navigate to Upload Data -> verify dark theme stays intact
    at.radio(key="nav_section").set_value("Upload Data").run()
    assert not at.exception
    assert at.session_state["theme"] == "dark"

    # Navigate to Optimize Routes, set 5.0s budget, run optimization
    at.radio(key="nav_section").set_value("Optimize Routes").run()
    assert not at.exception
    at.slider[0].set_value(5.0).run()
    run_btn = next((b for b in at.button if b.label == "Optimize Routes"), None)
    assert run_btn is not None
    run_btn.click().run()
    assert not at.exception
    assert at.session_state["theme"] == "dark"

    entry = at.session_state["session_datasets"]["sig_a::upload_a.vrp"]
    assert entry["result"] is not None
    assert entry["result"].feasible is True
    orig_dist = entry["result"].total_distance

    # Navigate to Route Explorer & exercise vehicle filter + single-vehicle inspector
    at.radio(key="nav_section").set_value("Route Explorer").run()
    assert not at.exception
    at.multiselect(key="explorer_vehicle_filter").select(1).run()
    at.selectbox(key="explorer_single_vehicle_select").select(1).run()
    assert not at.exception
    assert at.session_state["theme"] == "dark"

    # Navigate to Performance Analysis
    at.radio(key="nav_section").set_value("Performance Analysis").run()
    assert not at.exception
    assert at.session_state["theme"] == "dark"

    # Navigate to Scenario Planning & run a scenario in Dark mode
    at.radio(key="nav_section").set_value("Scenario Planning").run()
    assert not at.exception
    scen_cap = next((n for n in at.number_input if n.label == "Alternative vehicle capacity"), None)
    assert scen_cap is not None
    scen_cap.set_value(45).run()
    scen_btn = next((b for b in at.button if b.label == "Run Scenario"), None)
    assert scen_btn is not None
    scen_btn.click().run()
    assert not at.exception
    assert at.session_state["theme"] == "dark"

    entry_after = at.session_state["session_datasets"]["sig_a::upload_a.vrp"]
    assert entry_after["scenario"] is not None
    assert entry_after["scenario"].scenario_result.feasible is True
    assert entry_after["result"].total_distance == orig_dist

    # Switch back to Light mode and verify clean rerun
    at.toggle(key="dark_mode_switch").set_value(False).run()
    assert not at.exception
    assert at.session_state["theme"] == "light"


def test_independent_user_sessions_do_not_interfere() -> None:
    session_1 = AppTest.from_file(str(APP_PATH), default_timeout=30)
    session_2 = AppTest.from_file(str(APP_PATH), default_timeout=30)

    inst1 = parse_vrp_text(SYNTHETIC_20)
    inst2 = inst1.with_capacity(60, name_suffix="_S2")

    session_1.run()
    session_2.run()

    session_1.session_state["session_datasets"] = {
        "k1": {"filename": "s1.vrp", "instance": inst1, "result": None, "scenario": None}
    }
    session_1.session_state["active_dataset_key"] = "k1"

    session_2.session_state["session_datasets"] = {
        "k2": {"filename": "s2.vrp", "instance": inst2, "result": None, "scenario": None}
    }
    session_2.session_state["active_dataset_key"] = "k2"
    session_2.session_state["theme"] = "dark"

    session_1.run()
    session_2.run()

    assert session_1.session_state["session_datasets"]["k1"]["instance"].capacity == 30
    assert session_2.session_state["session_datasets"]["k2"]["instance"].capacity == 60
    assert session_1.session_state["theme"] == "light"
    assert session_2.session_state["theme"] == "dark"
    assert not session_1.exception
    assert not session_2.exception


def test_corrupted_bytes_rejected_cleanly() -> None:
    try:
        parse_vrp_bytes(b"\xff\xfe\x00\x00INVALID", fallback_name="bad")
        assert False, "Expected VRPParseError"
    except VRPParseError:
        pass
