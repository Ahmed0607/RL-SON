"""Smoke and contract tests for the read-only 5G SON Interactive NOC GUI backend (v2)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from gui.backend.app import app

client = TestClient(app)


def test_health_and_index() -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}

    idx = client.get("/")
    assert idx.status_code == 200
    assert "5G Self-Healing SON" in idx.text
    assert "Frozen Benchmarks" in idx.text


def test_meta_contains_layouts_and_all_models() -> None:
    r = client.get("/api/meta")
    assert r.status_code == 200
    meta = r.json()
    assert len(meta["sites"]) == 3
    assert len(meta["cell_names"]) == 9
    assert meta["ppo_budgets"] == [6, 26, 51, 101, 200]
    assert meta["hybrid_budgets"] == [6, 26, 51, 96, 206, 506, 1030]
    assert meta["detector_v3_available"] is True

    model_ids = {m["id"] for m in meta["models"]}
    expected = {
        "no_action",
        "manual",
        "max_power",
        "greedy_tilt",
        "ppo_v1",
        "ppo_v2",
        "sac_v3",
        "ppo_v3",
        "hybrid",
        "random_search",
        "simulated_annealing",
    }
    assert expected.issubset(model_ids)
    assert any(l["split"] == "test" and l["seed"] == 201 for l in meta["layouts"])


@pytest.mark.parametrize(
    "model_id",
    [
        "no_action",
        "manual",
        "max_power",
        "greedy_tilt",
        "ppo_v1",
        "ppo_v2",
        "sac_v3",
        "ppo_v3",
        "hybrid",
        "random_search",
        "simulated_annealing",
    ],
)
def test_all_models_run_on_single_cell_outage(model_id: str) -> None:
    cell_states = ["healthy"] * 9
    cell_states[1] = "failed"  # Site0_Sec1
    payload = {
        "layout_seed": 201,
        "cell_states": cell_states,
        "model_id": model_id,
        "agent_seed": 42,
        "hybrid_budget": 96,
    }
    r = client.post("/api/simulate", json=payload)
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["has_fault"] is True
    assert data["n_ues"] == len(data["ues"])
    assert len(data["cells"]) == 9
    assert data["cells"][1]["power_after"] == -100.0
    assert data["summary"]["after"]["qos_outage_pct"] >= 0.0
    assert data["detector"] is not None
    assert len(data["detector"]["pred_classes"]) == 9
    if model_id == "hybrid":
        assert data["n_evaluations"] == 96
        assert len(data["hybrid_curve"]) == 7
    if model_id == "ppo_v3":
        assert data["n_evaluations"] == 6
        assert len(data["ppo_trace"]) == 6
        assert len(data["ppo_curve"]) == 5


def test_healthy_network_can_be_optimized_by_models_and_manual() -> None:
    """Models & manual tuning must still run when all 9 cells are healthy."""
    healthy_states = ["healthy"] * 9

    # Greedy tilt on healthy network should run > 1 evals and improve or tie baseline QoS
    r_gt = client.post(
        "/api/simulate",
        json={"layout_seed": 201, "cell_states": healthy_states, "model_id": "greedy_tilt"},
    )
    assert r_gt.status_code == 200
    d_gt = r_gt.json()
    assert d_gt["has_fault"] is False
    assert d_gt["n_evaluations"] > 1
    assert d_gt["summary"]["after"]["qos_outage_pct"] <= d_gt["summary"]["before"]["qos_outage_pct"]

    # PPO v3 on healthy network should run 6 evals and produce a 6-point rollout trace
    r_ppo = client.post(
        "/api/simulate",
        json={"layout_seed": 201, "cell_states": healthy_states, "model_id": "ppo_v3", "agent_seed": 42},
    )
    assert r_ppo.status_code == 200
    d_ppo = r_ppo.json()
    assert d_ppo["n_evaluations"] == 6
    assert len(d_ppo["ppo_trace"]) == 6


def test_manual_sandbox_individual_cell_parameters_and_fault_lock() -> None:
    cell_states = ["healthy"] * 9
    cell_states[1] = "failed"
    cell_states[4] = "partial"
    tilts = [0.0, 5.0, 15.0, 20.0, 10.0, 0.0, 5.0, 10.0, 20.0]
    powers = [46.5, 48.0, 35.0, 42.0, 48.0, 44.5, 38.0, 41.5, 36.0]

    r = client.post(
        "/api/simulate",
        json={
            "layout_seed": 201,
            "cell_states": cell_states,
            "model_id": "manual",
            "manual_tilts": tilts,
            "manual_powers": powers,
        },
    )
    assert r.status_code == 200
    cells = r.json()["cells"]
    assert cells[0]["tilt_after"] == 0.0
    assert cells[0]["power_after"] == 46.5
    assert cells[2]["tilt_after"] == 15.0
    assert cells[2]["power_after"] == 35.0
    # Hardware fault states must remain enforced even in manual mode
    assert cells[1]["power_after"] == -100.0
    assert cells[4]["power_after"] == 20.0


def test_closed_loop_detector_v3_and_ppo_step_scrubber() -> None:
    cell_states = ["healthy"] * 9
    cell_states[1] = "failed"
    r = client.post(
        "/api/simulate",
        json={
            "layout_seed": 201,
            "cell_states": cell_states,
            "model_id": "ppo_v3",
            "mask_source": "detector_v3",
            "noise_db": 1.5,
            "ue_density_pct": 75,
            "ppo_step": 2,
        },
    )
    assert r.status_code == 200
    d = r.json()
    assert d["mask_source"] == "detector_v3"
    assert d["ue_density_pct"] == 75
    assert d["ppo_step"] == 2
    assert d["n_evaluations"] == 3
    assert d["detector"]["control_mask_exact"] is True


def test_benchmarks_and_figures_endpoints() -> None:
    r = client.get("/api/benchmarks")
    assert r.status_code == 200
    b = r.json()
    assert len(b["comparison"]) > 0
    assert len(b["bootstrap"]) > 0
    assert len(b["budget_curve"]) > 0
    assert len(b["closed_loop"]) == 2
    assert len(b["stress"]) > 0
    assert len(b["detector_val"]) > 0
    assert len(b["ablation"]) > 0
    assert len(b["figures"]) > 0

    fig_name = b["figures"][0]
    rf = client.get(f"/api/figures/{fig_name}")
    assert rf.status_code == 200
    assert rf.headers["content-type"] == "image/png"

    # Reject non-png or traversal attempts
    r_bad = client.get("/api/figures/not_a_png.txt")
    assert r_bad.status_code == 400


def test_extended_ppo_200_and_hybrid_1030_budgets() -> None:
    cell_states = ["healthy"] * 9
    cell_states[1] = "failed"

    r_ppo200 = client.post(
        "/api/simulate",
        json={
            "layout_seed": 201,
            "cell_states": cell_states,
            "model_id": "ppo_v3",
            "agent_seed": 42,
            "ppo_budget": 200,
        },
    )
    assert r_ppo200.status_code == 200
    dp = r_ppo200.json()
    assert dp["n_evaluations"] == 200
    assert dp["ppo_budget"] == 200
    p_map = {pt["budget"]: pt["qos_outage_pct"] for pt in dp["ppo_curve"]}
    assert p_map[200] <= p_map[6]

    r_hyb1030 = client.post(
        "/api/simulate",
        json={
            "layout_seed": 201,
            "cell_states": cell_states,
            "model_id": "hybrid",
            "agent_seed": 42,
            "hybrid_budget": 1030,
        },
    )
    assert r_hyb1030.status_code == 200
    dh = r_hyb1030.json()
    assert dh["n_evaluations"] == 1030
    assert dh["hybrid_budget"] == 1030
    h_map = {pt["budget"]: pt["qos_outage_pct"] for pt in dh["hybrid_curve"]}
    assert set(h_map.keys()) == {6, 26, 51, 96, 206, 506, 1030}
    assert h_map[1030] <= h_map[6]


def test_live_benchmarks_endpoint() -> None:
    cell_states = ["healthy"] * 9
    cell_states[1] = "failed"

    r_custom = client.post(
        "/api/benchmarks/live",
        json={
            "layout_seed": 201,
            "scenario_mode": "custom",
            "cell_states": cell_states,
            "agent_seed": 42,
            "ppo_budget": 200,
            "hybrid_budget": 1030,
        },
    )
    assert r_custom.status_code == 200, r_custom.text
    d = r_custom.json()
    assert d["n_scenarios"] == 1
    assert len(d["ppo_curve"]) == 5
    assert [pt["budget"] for pt in d["ppo_curve"]] == [6, 26, 51, 101, 200]
    assert len(d["hybrid_curve"]) == 7
    assert [pt["budget"] for pt in d["hybrid_curve"]] == [6, 26, 51, 96, 206, 506, 1030]
    expected_classical_cp = [1, 6, 10, 26, 51, 100, 206, 506, 1030, 2000]
    assert [pt["budget"] for pt in d["random_curve"]] == expected_classical_cp
    assert [pt["budget"] for pt in d["sa_curve"]] == expected_classical_cp
    assert d["random_curve"][-1]["qos_outage_pct"] <= d["random_curve"][0]["qos_outage_pct"]
    assert d["sa_curve"][-1]["qos_outage_pct"] <= d["sa_curve"][0]["qos_outage_pct"]
    assert len(d["waterfall"]) >= 5

    ids = {m["id"] for m in d["methods"]}
    assert {"no_action", "max_power", "greedy_tilt", "ppo_v3_6", "ppo_v3_200", "hybrid_206", "hybrid_1030", "random_search", "simulated_annealing"}.issubset(ids)
    sa_row = next(m for m in d["methods"] if m["id"] == "simulated_annealing")
    assert d["sa_curve"][-1]["qos_outage_pct"] == sa_row["qos_outage_pct"]
    for m in d["methods"]:
        assert len(m["cell_qos_ratios"]) == 9
        assert len(m["cell_mean_sinr_db"]) == 9
        assert len(m["cell_loads"]) == 9

    # Multi-scenario sweep: all 3 full-site outages averaged
    r_sites = client.post(
        "/api/benchmarks/live",
        json={
            "layout_seed": 201,
            "scenario_mode": "all_sites",
            "agent_seed": 42,
            "ppo_budget": 200,
            "hybrid_budget": 1030,
        },
    )
    assert r_sites.status_code == 200
    ds = r_sites.json()
    assert ds["n_scenarios"] == 3
    assert ds["scenario_mode"] == "all_sites"
    assert len(ds["methods"]) >= 10
