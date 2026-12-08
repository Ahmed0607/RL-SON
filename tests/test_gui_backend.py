"""Smoke and contract tests for the read-only 5G SON Interactive NOC GUI backend."""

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


def test_meta_contains_layouts_and_all_models() -> None:
    r = client.get("/api/meta")
    assert r.status_code == 200
    meta = r.json()
    assert len(meta["sites"]) == 3
    assert len(meta["cell_names"]) == 9
    assert meta["hybrid_budgets"] == [6, 26, 51, 96, 206]

    model_ids = {m["id"] for m in meta["models"]}
    expected = {
        "no_action",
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
    if model_id == "hybrid":
        assert data["n_evaluations"] == 96
        assert len(data["hybrid_curve"]) == 5
    if model_id == "ppo_v3":
        assert data["n_evaluations"] == 6
        assert len(data["ppo_trace"]) == 6


def test_fault_modes_healthy_site_double_partial() -> None:
    # Healthy baseline
    r = client.post(
        "/api/simulate",
        json={"layout_seed": 201, "cell_states": ["healthy"] * 9, "model_id": "ppo_v3"},
    )
    assert r.status_code == 200
    assert r.json()["has_fault"] is False
    assert r.json()["counts"]["rescued"] == 0

    # Partial -20 dB fault on Site0_Sec1 -> physically 20 dBm
    partial_states = ["healthy"] * 9
    partial_states[1] = "partial"
    r_part = client.post(
        "/api/simulate",
        json={"layout_seed": 201, "cell_states": partial_states, "model_id": "ppo_v3"},
    )
    assert r_part.status_code == 200
    assert r_part.json()["cells"][1]["power_after"] == 20.0

    # Double-cell outage
    double_states = ["healthy"] * 9
    double_states[1] = "failed"
    double_states[7] = "failed"
    r_dbl = client.post(
        "/api/simulate",
        json={"layout_seed": 201, "cell_states": double_states, "model_id": "hybrid", "hybrid_budget": 206},
    )
    assert r_dbl.status_code == 200
    d = r_dbl.json()
    assert d["cells"][1]["power_after"] == -100.0
    assert d["cells"][7]["power_after"] == -100.0
    # Hybrid-206 should monotonically improve or tie 6-eval PPO v3 on QoS
    curve_map = {pt["budget"]: pt["qos_outage_pct"] for pt in d["hybrid_curve"]}
    assert curve_map[206] <= curve_map[6]
