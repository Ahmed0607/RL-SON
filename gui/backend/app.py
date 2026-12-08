"""FastAPI server for the 5G Self-Healing SON Interactive NOC Visualizer."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from gui.backend.simulator import CellFaultState, MaskSource, ModelName, ScenarioMode, SonGuiEngine
from son.config import FIGURES_DIR

FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"

app = FastAPI(
    title="5G Self-Healing SON — Interactive NOC API",
    version="2.0.0",
    description="Read-only live RF simulation, Detector v3 closed-loop, manual sandbox, and benchmark API.",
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
    ppo_budget: int = Field(default=6, ge=6, le=200)
    hybrid_budget: int = Field(default=206, ge=6, le=1030)
    partial_drop_db: float = Field(default=20.0, ge=1.0, le=40.0)
    manual_tilts: list[float] | None = Field(default=None, min_length=9, max_length=9)
    manual_powers: list[float] | None = Field(default=None, min_length=9, max_length=9)
    mask_source: MaskSource = Field(default="oracle")
    noise_db: float = Field(default=1.5, ge=0.0, le=6.0)
    ue_density_pct: int = Field(default=100, ge=25, le=100)
    noise_seed: int = Field(default=31415)
    include_detector: bool = Field(default=True)
    ppo_step: int | None = Field(default=None, ge=0, le=5)


class LiveBenchmarkRequest(BaseModel):
    layout_seed: int = Field(default=201)
    scenario_mode: ScenarioMode = Field(default="custom")
    cell_states: list[CellFaultState] | None = Field(default=None, min_length=9, max_length=9)
    agent_seed: int = Field(default=42)
    ppo_budget: int = Field(default=200, ge=6, le=200)
    hybrid_budget: int = Field(default=1030, ge=6, le=1030)
    mask_source: MaskSource = Field(default="oracle")
    noise_db: float = Field(default=1.5, ge=0.0, le=6.0)
    ue_density_pct: int = Field(default=100, ge=25, le=100)
    noise_seed: int = Field(default=31415)
    partial_drop_db: float = Field(default=20.0, ge=1.0, le=40.0)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/meta")
def get_meta() -> dict:
    return engine.get_metadata()


@app.get("/api/benchmarks")
def get_benchmarks() -> dict:
    return engine.get_benchmarks()


@app.post("/api/benchmarks/live")
def run_live_benchmarks(req: LiveBenchmarkRequest) -> dict:
    try:
        return engine.run_live_benchmarks(
            layout_seed=req.layout_seed,
            scenario_mode=req.scenario_mode,
            cell_states=list(req.cell_states) if req.cell_states is not None else None,
            agent_seed=req.agent_seed,
            ppo_budget=req.ppo_budget,
            hybrid_budget=req.hybrid_budget,
            mask_source=req.mask_source,
            noise_db=req.noise_db,
            ue_density_pct=req.ue_density_pct,
            noise_seed=req.noise_seed,
            partial_drop_db=req.partial_drop_db,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/figures/{filename}")
def get_figure(filename: str) -> FileResponse:
    # Strict basename-only check so no path traversal is possible
    safe_name = Path(filename).name
    if safe_name != filename or not safe_name.endswith(".png"):
        raise HTTPException(status_code=400, detail="Invalid figure filename")
    path = FIGURES_DIR / safe_name
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Figure not found: {safe_name}")
    return FileResponse(str(path), media_type="image/png")


@app.post("/api/simulate")
def run_simulation(req: SimulateRequest) -> dict:
    try:
        return engine.simulate(
            layout_seed=req.layout_seed,
            cell_states=list(req.cell_states),
            model_id=req.model_id,
            agent_seed=req.agent_seed,
            ppo_budget=req.ppo_budget,
            hybrid_budget=req.hybrid_budget,
            partial_drop_db=req.partial_drop_db,
            manual_tilts=req.manual_tilts,
            manual_powers=req.manual_powers,
            mask_source=req.mask_source,
            noise_db=req.noise_db,
            ue_density_pct=req.ue_density_pct,
            noise_seed=req.noise_seed,
            include_detector=req.include_detector,
            ppo_step=req.ppo_step,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# Mount frontend static assets and serve index.html + root-relative assets cleanly
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


def _serve_frontend_asset(filename: str, media_type: str) -> FileResponse:
    path = FRONTEND_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"{filename} not found.")
    return FileResponse(str(path), media_type=media_type)


@app.get("/styles.css", include_in_schema=False)
def serve_styles() -> FileResponse:
    return _serve_frontend_asset("styles.css", "text/css")


@app.get("/app.js", include_in_schema=False)
def serve_app_js() -> FileResponse:
    return _serve_frontend_asset("app.js", "application/javascript")


@app.get("/rf_engine.js", include_in_schema=False)
def serve_rf_engine_js() -> FileResponse:
    return _serve_frontend_asset("rf_engine.js", "application/javascript")


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(index_path))
