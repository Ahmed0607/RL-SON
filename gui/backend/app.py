"""FastAPI server for the 5G Self-Healing SON Interactive NOC Visualizer."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from gui.backend.simulator import CellFaultState, ModelName, SonGuiEngine

FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"

app = FastAPI(
    title="5G Self-Healing SON — Interactive NOC API",
    version="1.0.0",
    description="Read-only live RF simulation and model-comparison API over frozen 5G SON models.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = SonGuiEngine()


class SimulateRequest(BaseModel):
    layout_seed: int = Field(default=201, description="Gain bank layout seed")
    cell_states: list[CellFaultState] = Field(
        default_factory=lambda: ["healthy"] * 9,
        min_length=9,
        max_length=9,
        description="Per-cell fault state for the 9 sectors (healthy | failed | partial)",
    )
    model_id: ModelName = Field(default="no_action")
    agent_seed: int = Field(default=42)
    hybrid_budget: int = Field(default=206)
    partial_drop_db: float = Field(default=20.0, ge=1.0, le=40.0)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/meta")
def get_meta() -> dict:
    return engine.get_metadata()


@app.post("/api/simulate")
def run_simulation(req: SimulateRequest) -> dict:
    try:
        return engine.simulate(
            layout_seed=req.layout_seed,
            cell_states=list(req.cell_states),
            model_id=req.model_id,
            agent_seed=req.agent_seed,
            hybrid_budget=req.hybrid_budget,
            partial_drop_db=req.partial_drop_db,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# Mount frontend static assets and serve index.html at root
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(index_path))
