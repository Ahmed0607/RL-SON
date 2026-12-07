"""Guards for the thin presentation notebook and the optional SAC v3 artifacts."""

import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "01_Closed_Loop_Presentation.ipynb"


def test_presentation_notebook_is_thin_and_valid():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    code_sources = [
        "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"
    ]
    full_text = "\n".join(code_sources)

    for source in code_sources:
        compile(source, "notebook-cell", "exec")

    assert "drive.mount" not in full_text
    assert "pip install" not in full_text
    assert "fault_detector_v2.pkl" in full_text
    assert "ppo_v2_seed42.zip" in full_text
    assert "comparison_heldout.md" in full_text
    assert "run_closed_loop_episode" in full_text


def test_v3_comparison_matches_sac_artifacts_if_present():
    csv_path = ROOT / "results" / "tables" / "comparison_v3.csv"
    if not csv_path.exists():
        pytest.skip("Optional SAC v3 comparison has not been generated.")

    df = pd.read_csv(csv_path)
    assert {"no_action", "greedy_tilt", "random_search", "ppo_v2", "sac_v3"} <= set(df["method"])
    assert set(df["outage_type"]) == {"cell", "site"}
    assert (df["qos_outage_pct_mean"] >= 0).all()
