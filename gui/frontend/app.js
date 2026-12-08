/**
 * 5G Self-Healing SON — Interactive NOC Frontend
 * Zero external dependencies; renders a live 3-site × 3-sector SVG RF map
 * backed by FastAPI (/api/meta, /api/simulate).
 */

const SVG_NS = "http://www.w3.org/2000/svg";

// 9 distinct sector colors (3 color families for Sites 0, 1, 2)
const CELL_COLORS = [
  "#38bdf8", "#0284c7", "#7dd3fc", // Site 0 (Sky / Cyan)
  "#a78bfa", "#7c3aed", "#c4b5fd", // Site 1 (Violet)
  "#fb923c", "#ea580c", "#fdba74", // Site 2 (Orange)
];

// Application state
const state = {
  meta: null,
  layoutSeed: 201,
  cellStates: [
    "healthy", "failed", "healthy", // Default showcase: Site0_Sec1 single-cell outage
    "healthy", "healthy", "healthy",
    "healthy", "healthy", "healthy",
  ],
  preset: "single_cell",
  clickMode: "toggle_fail", // toggle_fail | toggle_site | toggle_partial
  modelId: "ppo_v3",
  agentSeed: 42,
  hybridBudgetIndex: 4, // index into [6, 26, 51, 96, 206] -> 206
  overlay: "status", // status | sinr | rsrp | cell
  showBeams: true,
  showWedges: true,
  showLabels: true,
  peekingBefore: false,
  highlightedCell: null,
  simData: null,
  requestSeq: 0,
};

// DOM references
const dom = {
  layoutSelect: document.getElementById("layout-select"),
  layoutSplitBadge: document.getElementById("layout-split-badge"),
  themeToggle: document.getElementById("theme-toggle"),
  themeIcon: document.getElementById("theme-icon"),
  themeLabel: document.getElementById("theme-label"),
  btnResetHealthy: document.getElementById("btn-reset-healthy"),
  faultPresets: document.getElementById("fault-presets"),
  clickModeGroup: document.getElementById("click-mode-group"),
  cellMatrix: document.getElementById("cell-matrix"),
  modelList: document.getElementById("model-list"),
  evalPill: document.getElementById("eval-pill"),
  seedPickerBox: document.getElementById("seed-picker-box"),
  seedPills: document.getElementById("seed-pills"),
  hybridBudgetBox: document.getElementById("hybrid-budget-box"),
  hybridSlider: document.getElementById("hybrid-slider"),
  hybridBudgetReadout: document.getElementById("hybrid-budget-readout"),
  hybridTicks: document.getElementById("hybrid-ticks"),
  hybridMiniCurve: document.getElementById("hybrid-mini-curve"),
  modelInsightText: document.getElementById("model-insight-text"),
  overlayGroup: document.getElementById("overlay-group"),
  toggleBeams: document.getElementById("toggle-beams"),
  toggleWedges: document.getElementById("toggle-wedges"),
  toggleLabels: document.getElementById("toggle-labels"),
  btnPeekBefore: document.getElementById("btn-peek-before"),
  peekBanner: document.getElementById("peek-banner"),
  mapStage: document.getElementById("map-stage"),
  rfMap: document.getElementById("rf-map"),
  layerGrid: document.getElementById("layer-grid"),
  layerWedges: document.getElementById("layer-wedges"),
  layerBeams: document.getElementById("layer-beams"),
  layerUes: document.getElementById("layer-ues"),
  layerSites: document.getElementById("layer-sites"),
  layerLabels: document.getElementById("layer-labels"),
  mapLoading: document.getElementById("map-loading"),
  loadingText: document.getElementById("loading-text"),
  ueTooltip: document.getElementById("ue-tooltip"),
  mapFooter: document.getElementById("map-footer"),
  computeBadge: document.getElementById("compute-badge"),
  kpiQosAfter: document.getElementById("kpi-qos-after"),
  kpiQosDelta: document.getElementById("kpi-qos-delta"),
  kpiQosBefore: document.getElementById("kpi-qos-before"),
  kpiQosHealthy: document.getElementById("kpi-qos-healthy"),
  kpiRescued: document.getElementById("kpi-rescued"),
  kpiRegressed: document.getElementById("kpi-regressed"),
  kpiStillOut: document.getElementById("kpi-still-out"),
  kpiHandovers: document.getElementById("kpi-handovers"),
  kpiSinrAfter: document.getElementById("kpi-sinr-after"),
  kpiSinrDelta: document.getElementById("kpi-sinr-delta"),
  kpiSinrBefore: document.getElementById("kpi-sinr-before"),
  kpiP05After: document.getElementById("kpi-p05-after"),
  kpiP05Delta: document.getElementById("kpi-p05-delta"),
  kpiP05Before: document.getElementById("kpi-p05-before"),
  kpiTpAfter: document.getElementById("kpi-tp-after"),
  kpiTpDelta: document.getElementById("kpi-tp-delta"),
  kpiTpBefore: document.getElementById("kpi-tp-before"),
  kpiEvals: document.getElementById("kpi-evals"),
  kpiRlfAfter: document.getElementById("kpi-rlf-after"),
  ppoTraceBox: document.getElementById("ppo-trace-box"),
  ppoTraceSteps: document.getElementById("ppo-trace-steps"),
  rfCellsList: document.getElementById("rf-cells-list"),
};

// Map coordinate conversion: math (x, y) -> SVG (x, -y) so +Y is North
const mapX = (x) => x;
const mapY = (y) => -y;

function svgEl(tag, attrs = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  return el;
}

// ============================================================================
// Colormaps for SINR & RSRP overlays
// ============================================================================
function lerp(a, b, t) {
  return a + (b - a) * t;
}

function interpolateStops(t, stops) {
  const clamped = Math.max(0, Math.min(1, t));
  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, c0] = stops[i];
    const [t1, c1] = stops[i + 1];
    if (clamped >= t0 && clamped <= t1) {
      const f = (clamped - t0) / Math.max(t1 - t0, 1e-6);
      const r = Math.round(lerp(c0[0], c1[0], f));
      const g = Math.round(lerp(c0[1], c1[1], f));
      const b = Math.round(lerp(c0[2], c1[2], f));
      return `rgb(${r}, ${g}, ${b})`;
    }
  }
  const last = stops[stops.length - 1][1];
  return `rgb(${last[0]}, ${last[1]}, ${last[2]})`;
}

const RF_STOPS = [
  [0.0, [225, 29, 72]],   // Crimson (poor / RLF)
  [0.32, [245, 158, 11]], // Amber (near QoS threshold)
  [0.62, [56, 189, 248]], // Sky cyan (good)
  [1.0, [16, 185, 129]],  // Emerald (excellent)
];

function sinrColor(val) {
  return interpolateStops((val - -6) / (24 - -6), RF_STOPS);
}

function rsrpColor(val) {
  return interpolateStops((val - -115) / (-65 - -115), RF_STOPS);
}

// ============================================================================
// Geometry helpers for SVG sector wedges & stars
// ============================================================================
function sectorWedgePath(cx, cy, radius, yawDeg, halfSpreadDeg = 54) {
  const startRad = ((yawDeg - halfSpreadDeg) * Math.PI) / 180;
  const endRad = ((yawDeg + halfSpreadDeg) * Math.PI) / 180;
  const x1 = cx + radius * Math.cos(startRad);
  const y1 = cy + radius * Math.sin(startRad);
  const x2 = cx + radius * Math.cos(endRad);
  const y2 = cy + radius * Math.sin(endRad);
  // Because mapY flips sign, sweep flag is 0 for counter-clockwise math angles
  return [
    `M ${mapX(cx).toFixed(2)} ${mapY(cy).toFixed(2)}`,
    `L ${mapX(x1).toFixed(2)} ${mapY(y1).toFixed(2)}`,
    `A ${radius.toFixed(2)} ${radius.toFixed(2)} 0 0 0 ${mapX(x2).toFixed(2)} ${mapY(y2).toFixed(2)}`,
    "Z",
  ].join(" ");
}

function starPoints(cx, cy, outerR, innerR) {
  const pts = [];
  for (let i = 0; i < 10; i++) {
    const r = i % 2 === 0 ? outerR : innerR;
    const angle = (Math.PI / 5) * i - Math.PI / 2;
    pts.push(`${(cx + r * Math.cos(angle)).toFixed(2)},${(cy + r * Math.sin(angle)).toFixed(2)}`);
  }
  return pts.join(" ");
}

function trianglePoints(cx, cy, r) {
  const pts = [
    [cx, cy - r],
    [cx + r * 0.92, cy + r * 0.78],
    [cx - r * 0.92, cy + r * 0.78],
  ];
  return pts.map(([x, y]) => `${x.toFixed(2)},${y.toFixed(2)}`).join(" ");
}

function tiltToRadius(tiltDeg) {
  // 0° uptilt stretches farthest (112 m), 20° downtilt tightest (46 m)
  const norm = Math.max(0, Math.min(1, tiltDeg / 20));
  return 112 - norm * 66;
}

function powerToOpacity(powerDbm, faultState) {
  if (faultState === "failed") return 0.22;
  if (faultState === "partial") return 0.25;
  const norm = Math.max(0, Math.min(1, (powerDbm - 34) / (48 - 34)));
  return 0.12 + norm * 0.28;
}

// ============================================================================
// Initialization & Static Grid
// ============================================================================
async function init() {
  const res = await fetch("/api/meta");
  if (!res.ok) throw new Error(`Failed to load /api/meta: ${res.status}`);
  state.meta = await res.json();

  populateLayoutSelect();
  buildCellMatrix();
  buildModelSwitcher();
  buildSeedPills();
  buildHybridTicks();
  drawStaticGrid();
  bindEvents();

  await runSimulation();
}

function populateLayoutSelect() {
  const groups = {
    test: { label: "Test Layouts (Unseen)", items: [] },
    val: { label: "Validation Layouts", items: [] },
    train: { label: "Training Layouts", items: [] },
  };
  for (const lay of state.meta.layouts) {
    (groups[lay.split] || groups.train).items.push(lay);
  }
  dom.layoutSelect.innerHTML = "";
  for (const key of ["test", "val", "train"]) {
    const grp = groups[key];
    if (!grp.items.length) continue;
    const og = document.createElement("optgroup");
    og.label = grp.label;
    for (const lay of grp.items) {
      const opt = document.createElement("option");
      opt.value = String(lay.seed);
      opt.textContent = `Seed ${lay.seed} (${lay.n_ues} UEs)`;
      if (lay.seed === state.layoutSeed) opt.selected = true;
      og.appendChild(opt);
    }
    dom.layoutSelect.appendChild(og);
  }
  updateSplitBadge();
}

function updateSplitBadge() {
  const lay = state.meta.layouts.find((l) => l.seed === state.layoutSeed);
  if (!lay) return;
  dom.layoutSplitBadge.textContent = lay.split_label;
  dom.layoutSplitBadge.className = `split-badge split-${lay.split}`;
}

function buildCellMatrix() {
  dom.cellMatrix.innerHTML = "";
  for (let i = 0; i < 9; i++) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "matrix-cell";
    btn.dataset.cellIdx = String(i);
    btn.innerHTML = `<span class="mc-name">S${Math.floor(i / 3)}·C${i % 3}</span><span class="mc-state">OK</span>`;
    btn.addEventListener("click", () => handleCellClick(i));
    btn.addEventListener("mouseenter", () => setHighlightedCell(i));
    btn.addEventListener("mouseleave", () => setHighlightedCell(null));
    dom.cellMatrix.appendChild(btn);
  }
  syncCellMatrix();
}

function syncCellMatrix() {
  const buttons = dom.cellMatrix.querySelectorAll(".matrix-cell");
  buttons.forEach((btn, idx) => {
    const st = state.cellStates[idx];
    btn.classList.remove("state-failed", "state-partial");
    const label = btn.querySelector(".mc-state");
    if (st === "failed") {
      btn.classList.add("state-failed");
      label.textContent = "FAIL";
    } else if (st === "partial") {
      btn.classList.add("state-partial");
      label.textContent = "−20 dB";
    } else {
      label.textContent = "OK";
    }
  });
}

function buildModelSwitcher() {
  dom.modelList.innerHTML = "";
  const grouped = new Map();
  for (const m of state.meta.models) {
    if (!grouped.has(m.group)) grouped.set(m.group, []);
    grouped.get(m.group).push(m);
  }
  for (const [groupName, items] of grouped.entries()) {
    const lbl = document.createElement("div");
    lbl.className = "model-group-label";
    lbl.textContent = groupName;
    dom.modelList.appendChild(lbl);

    const wrap = document.createElement("div");
    wrap.className = "model-group-items";
    for (const m of items) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "model-btn";
      btn.dataset.modelId = m.id;
      btn.disabled = !m.available;
      btn.innerHTML = `
        <span class="model-btn-name">${m.name}</span>
        <span class="model-btn-badge">${m.supports_budget ? "6–206" : m.default_evals.toLocaleString()} eval${m.default_evals === 1 ? "" : "s"}</span>
      `;
      btn.addEventListener("click", () => {
        state.modelId = m.id;
        syncModelControls();
        runSimulation();
      });
      wrap.appendChild(btn);
    }
    dom.modelList.appendChild(wrap);
  }
  syncModelControls();
}

function buildSeedPills() {
  dom.seedPills.innerHTML = "";
  for (const s of state.meta.agent_seeds) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `seed-pill${s === state.agentSeed ? " active" : ""}`;
    btn.textContent = String(s);
    btn.dataset.seed = String(s);
    btn.addEventListener("click", () => {
      state.agentSeed = s;
      dom.seedPills.querySelectorAll(".seed-pill").forEach((el) => {
        el.classList.toggle("active", Number(el.dataset.seed) === s);
      });
      runSimulation();
    });
    dom.seedPills.appendChild(btn);
  }
}

function buildHybridTicks() {
  const budgets = state.meta.hybrid_budgets;
  dom.hybridSlider.min = "0";
  dom.hybridSlider.max = String(budgets.length - 1);
  dom.hybridSlider.value = String(state.hybridBudgetIndex);
  dom.hybridTicks.innerHTML = "";
  budgets.forEach((b, idx) => {
    const span = document.createElement("span");
    span.className = `slider-tick${idx === state.hybridBudgetIndex ? " active" : ""}`;
    span.textContent = `${b}`;
    span.addEventListener("click", () => {
      state.hybridBudgetIndex = idx;
      dom.hybridSlider.value = String(idx);
      syncHybridSliderUI();
      runSimulation();
    });
    dom.hybridTicks.appendChild(span);
  });
  syncHybridSliderUI();
}

function syncHybridSliderUI() {
  const budgets = state.meta.hybrid_budgets;
  const activeBudget = budgets[state.hybridBudgetIndex];
  dom.hybridBudgetReadout.textContent = `${activeBudget} evals`;
  dom.hybridTicks.querySelectorAll(".slider-tick").forEach((el, idx) => {
    el.classList.toggle("active", idx === state.hybridBudgetIndex);
  });
}

function syncModelControls() {
  const activeMeta = state.meta.models.find((m) => m.id === state.modelId);
  dom.modelList.querySelectorAll(".model-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.modelId === state.modelId);
  });
  dom.seedPickerBox.classList.toggle("hidden", !activeMeta?.supports_seed);
  dom.hybridBudgetBox.classList.toggle("hidden", !activeMeta?.supports_budget);
  dom.modelInsightText.textContent = activeMeta?.summary || "";
}

function drawStaticGrid() {
  dom.layerGrid.innerHTML = "";
  // Bounding box (-180..180)
  dom.layerGrid.appendChild(
    svgEl("rect", {
      x: -180,
      y: -180,
      width: 360,
      height: 360,
      fill: "none",
      stroke: "var(--border-strong)",
      "stroke-width": 0.9,
      rx: 4,
    })
  );

  for (let v = -180; v <= 180; v += 60) {
    const cls = v === 0 ? "grid-axis" : "grid-line";
    dom.layerGrid.appendChild(svgEl("line", { x1: v, y1: -180, x2: v, y2: 180, class: cls }));
    dom.layerGrid.appendChild(svgEl("line", { x1: -180, y1: v, x2: 180, y2: v, class: cls }));

    if (v !== 0) {
      const tx = svgEl("text", { x: v, y: 193, "text-anchor": "middle", class: "grid-label" });
      tx.textContent = `${v}m`;
      dom.layerGrid.appendChild(tx);

      const ty = svgEl("text", { x: -186, y: mapY(v) + 2.5, "text-anchor": "end", class: "grid-label" });
      ty.textContent = `${v}m`;
      dom.layerGrid.appendChild(ty);
    }
  }

  // Axis captions
  const xCap = svgEl("text", { x: 0, y: 201, "text-anchor": "middle", class: "grid-label" });
  xCap.textContent = "X (meters)";
  dom.layerGrid.appendChild(xCap);

  const yCap = svgEl("text", {
    x: -196,
    y: 0,
    "text-anchor": "middle",
    transform: "rotate(-90 -196 0)",
    class: "grid-label",
  });
  yCap.textContent = "Y (meters)";
  dom.layerGrid.appendChild(yCap);
}

// ============================================================================
// Event Binding
// ============================================================================
function bindEvents() {
  dom.layoutSelect.addEventListener("change", () => {
    state.layoutSeed = Number(dom.layoutSelect.value);
    updateSplitBadge();
    runSimulation();
  });

  dom.themeToggle.addEventListener("click", () => {
    const html = document.documentElement;
    const isDark = html.getAttribute("data-theme") === "dark";
    html.setAttribute("data-theme", isDark ? "light" : "dark");
    dom.themeIcon.textContent = isDark ? "☾" : "☀";
    dom.themeLabel.textContent = isDark ? "Dark NOC" : "Projector Light";
    if (state.simData) renderAll();
  });

  dom.btnResetHealthy.addEventListener("click", () => applyPreset("healthy"));

  dom.faultPresets.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => applyPreset(btn.dataset.preset));
  });

  dom.clickModeGroup.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.clickMode = btn.dataset.mode;
      dom.clickModeGroup.querySelectorAll(".seg-btn").forEach((el) => {
        el.classList.toggle("active", el === btn);
      });
    });
  });

  dom.hybridSlider.addEventListener("input", () => {
    state.hybridBudgetIndex = Number(dom.hybridSlider.value);
    syncHybridSliderUI();
    runSimulation();
  });

  dom.overlayGroup.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.overlay = btn.dataset.overlay;
      dom.overlayGroup.querySelectorAll(".seg-btn").forEach((el) => {
        el.classList.toggle("active", el === btn);
      });
      if (state.simData) renderMapAndLegend();
    });
  });

  dom.toggleBeams.addEventListener("change", () => {
    state.showBeams = dom.toggleBeams.checked;
    if (state.simData) renderMapAndLegend();
  });

  dom.toggleWedges.addEventListener("change", () => {
    state.showWedges = dom.toggleWedges.checked;
    if (state.simData) renderMapAndLegend();
  });

  dom.toggleLabels.addEventListener("change", () => {
    state.showLabels = dom.toggleLabels.checked;
    if (state.simData) renderMapAndLegend();
  });

  // Hold-to-peek unhealed outage state
  const startPeek = () => {
    if (!state.simData || !state.simData.has_fault) return;
    state.peekingBefore = true;
    dom.btnPeekBefore.classList.add("peeking");
    dom.peekBanner.classList.remove("hidden");
    renderMapAndLegend();
  };
  const stopPeek = () => {
    if (!state.peekingBefore) return;
    state.peekingBefore = false;
    dom.btnPeekBefore.classList.remove("peeking");
    dom.peekBanner.classList.add("hidden");
    renderMapAndLegend();
  };
  dom.btnPeekBefore.addEventListener("mousedown", startPeek);
  dom.btnPeekBefore.addEventListener("touchstart", (e) => { e.preventDefault(); startPeek(); });
  window.addEventListener("mouseup", stopPeek);
  window.addEventListener("touchend", stopPeek);
  dom.btnPeekBefore.addEventListener("mouseleave", stopPeek);
}

function applyPreset(preset) {
  state.preset = preset;
  const arr = Array(9).fill("healthy");
  if (preset === "single_cell") {
    arr[1] = "failed"; // Site0_Sec1
  } else if (preset === "full_site") {
    arr[3] = "failed"; arr[4] = "failed"; arr[5] = "failed"; // Site1
  } else if (preset === "double_cell") {
    arr[1] = "failed"; arr[7] = "failed"; // Site0_Sec1 + Site2_Sec1
  } else if (preset === "partial") {
    arr[1] = "partial"; // Site0_Sec1 -20 dB
  }
  state.cellStates = arr;
  dom.faultPresets.querySelectorAll(".preset-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.preset === preset);
  });
  syncCellMatrix();
  runSimulation();
}

function handleCellClick(cellIdx) {
  const next = [...state.cellStates];
  if (state.clickMode === "toggle_site") {
    const siteBase = Math.floor(cellIdx / 3) * 3;
    const allFailed = next[siteBase] === "failed" && next[siteBase + 1] === "failed" && next[siteBase + 2] === "failed";
    const target = allFailed ? "healthy" : "failed";
    next[siteBase] = target;
    next[siteBase + 1] = target;
    next[siteBase + 2] = target;
  } else if (state.clickMode === "toggle_partial") {
    next[cellIdx] = next[cellIdx] === "partial" ? "healthy" : "partial";
  } else {
    next[cellIdx] = next[cellIdx] === "failed" ? "healthy" : "failed";
  }
  state.cellStates = next;
  state.preset = "custom";
  dom.faultPresets.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
  syncCellMatrix();
  runSimulation();
}

function setHighlightedCell(cellIdx) {
  state.highlightedCell = cellIdx;
  dom.layerWedges.querySelectorAll(".sector-wedge").forEach((el) => {
    el.classList.toggle("highlighted", cellIdx !== null && Number(el.dataset.cellIdx) === cellIdx);
  });
}

// ============================================================================
// API Call
// ============================================================================
async function runSimulation() {
  const reqId = ++state.requestSeq;
  const slowModels = new Set(["random_search", "simulated_annealing", "hybrid"]);
  let loadingTimer = null;

  if (slowModels.has(state.modelId)) {
    loadingTimer = setTimeout(() => {
      dom.loadingText.textContent =
        state.modelId === "hybrid"
          ? "Running PPO v3 + Simulated Annealing…"
          : "Evaluating 2,000 RF configurations…";
      dom.mapLoading.classList.remove("hidden");
    }, 120);
  }

  const payload = {
    layout_seed: state.layoutSeed,
    cell_states: state.cellStates,
    model_id: state.modelId,
    agent_seed: state.agentSeed,
    hybrid_budget: state.meta.hybrid_budgets[state.hybridBudgetIndex],
    partial_drop_db: 20.0,
  };

  try {
    const res = await fetch("/api/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const errText = await res.text();
      throw new Error(`Simulation error (${res.status}): ${errText}`);
    }
    const data = await res.json();
    if (reqId !== state.requestSeq) return; // stale response
    state.simData = data;
    renderAll();
  } catch (err) {
    console.error(err);
  } finally {
    if (loadingTimer) clearTimeout(loadingTimer);
    if (reqId === state.requestSeq) {
      dom.mapLoading.classList.add("hidden");
    }
  }
}

// ============================================================================
// Render Pipeline
// ============================================================================
function renderAll() {
  renderMapAndLegend();
  renderKPIs();
  renderHybridMiniCurve();
  renderPpoTrace();
  renderRfCellsTable();
}

function renderMapAndLegend() {
  const data = state.simData;
  if (!data) return;
  const peek = state.peekingBefore;

  // 1. Sector Wedges + Labels
  dom.layerWedges.innerHTML = "";
  dom.layerLabels.innerHTML = "";

  const sitesById = new Map(state.meta.sites.map((s) => [s.site_idx, s]));

  for (const cell of data.cells) {
    const site = sitesById.get(cell.site_idx);
    const tilt = peek ? cell.tilt_before : cell.tilt_after;
    const power = peek ? cell.power_before : cell.power_after;
    const radius = tiltToRadius(tilt);
    const baseColor = CELL_COLORS[cell.cell_idx];

    if (state.showWedges) {
      const pathD = sectorWedgePath(site.x, site.y, radius, cell.yaw_deg, 54);
      let fill = baseColor;
      let stroke = baseColor;
      let dash = "";
      let strokeW = 1.0 + Math.max(0, (power - 34) / 14) * 1.1;

      if (cell.fault_state === "failed") {
        fill = "url(#hatch-fail)";
        stroke = "#f43f5e";
        dash = "3 2.5";
        strokeW = 1.4;
      } else if (cell.fault_state === "partial") {
        fill = "url(#hatch-partial)";
        stroke = "#f59e0b";
        dash = "3 2";
        strokeW = 1.4;
      }

      const wedge = svgEl("path", {
        d: pathD,
        fill,
        "fill-opacity": cell.fault_state === "healthy" ? powerToOpacity(power, cell.fault_state).toFixed(2) : "0.75",
        stroke,
        "stroke-width": strokeW.toFixed(2),
        "stroke-opacity": cell.fault_state === "healthy" ? "0.65" : "0.9",
        class: `sector-wedge${state.highlightedCell === cell.cell_idx ? " highlighted" : ""}`,
        "data-cell-idx": cell.cell_idx,
      });
      if (dash) wedge.setAttribute("stroke-dasharray", dash);

      const title = svgEl("title");
      title.textContent = `${cell.cell_name} (${cell.fault_state}) · Tilt ${tilt}° · Tx ${power} dBm — Click to toggle fault`;
      wedge.appendChild(title);

      wedge.addEventListener("click", () => handleCellClick(cell.cell_idx));
      wedge.addEventListener("mouseenter", () => setHighlightedCell(cell.cell_idx));
      wedge.addEventListener("mouseleave", () => setHighlightedCell(null));
      dom.layerWedges.appendChild(wedge);
    }

    if (state.showLabels) {
      const rad = (cell.yaw_deg * Math.PI) / 180;
      const labelDist = cell.fault_state === "healthy" ? Math.min(radius * 0.62, 56) : 38;
      const lx = site.x + labelDist * Math.cos(rad);
      const ly = site.y + labelDist * Math.sin(rad);
      const changed = !peek && (Math.abs(cell.tilt_after - cell.tilt_before) > 0.1 || Math.abs(cell.power_after - cell.power_before) > 0.2);

      const txt = svgEl("text", {
        x: mapX(lx).toFixed(1),
        y: mapY(ly).toFixed(1),
        "text-anchor": "middle",
        "dominant-baseline": "central",
        class: `rf-pill-text${cell.fault_state !== "healthy" ? " fault" : changed ? " changed" : ""}`,
      });
      if (cell.fault_state === "failed") {
        txt.textContent = `C${cell.sector_idx} OFF`;
      } else if (cell.fault_state === "partial") {
        txt.textContent = `C${cell.sector_idx} −20dB`;
      } else {
        txt.textContent = `${Math.round(tilt)}° · ${power.toFixed(0)}dBm`;
      }
      dom.layerLabels.appendChild(txt);
    }
  }

  // 2. Handover / Serving-Cell Beams
  dom.layerBeams.innerHTML = "";
  if (state.showBeams) {
    for (const ue of data.ues) {
      const snap = peek ? ue.before : ue.after;
      const siteIdx = Math.floor(snap.serving_cell / 3);
      const site = sitesById.get(siteIdx);
      const isHo = !peek && ue.handed_over;
      const isRescuedHo = isHo && ue.status === "rescued";

      let stroke = CELL_COLORS[snap.serving_cell];
      let opacity = 0.2;
      let width = 0.65;

      if (isRescuedHo) {
        stroke = "#10b981";
        opacity = 0.78;
        width = 1.25;
      } else if (isHo) {
        stroke = "#38bdf8";
        opacity = 0.5;
        width = 0.95;
      } else if (snap.in_outage) {
        stroke = "#f43f5e";
        opacity = 0.22;
        width = 0.65;
      }

      const line = svgEl("line", {
        x1: mapX(site.x).toFixed(1),
        y1: mapY(site.y).toFixed(1),
        x2: mapX(ue.x).toFixed(1),
        y2: mapY(ue.y).toFixed(1),
        stroke,
        "stroke-opacity": opacity.toFixed(2),
        "stroke-width": width.toFixed(2),
        class: `beam-line${isHo ? " beam-handover" : ""}`,
      });
      dom.layerBeams.appendChild(line);
    }
  }

  // 3. UE Markers (Draw healthy first, then outage, regressed, rescued on top)
  dom.layerUes.innerHTML = "";
  const drawOrder = { healthy: 0, outage: 1, regressed: 2, rescued: 3 };
  const sortedUes = [...data.ues].sort((a, b) => drawOrder[a.status] - drawOrder[b.status]);

  for (const ue of sortedUes) {
    const ux = mapX(ue.x);
    const uy = mapY(ue.y);
    const snap = peek ? ue.before : ue.after;
    const g = svgEl("g", { class: "ue-node" });

    if (state.overlay === "status") {
      const effectiveStatus = peek ? (ue.before.in_outage ? "outage" : "healthy") : ue.status;

      if (effectiveStatus === "rescued") {
        g.appendChild(
          svgEl("polygon", {
            points: starPoints(ux, uy, 6.2, 2.7),
            fill: "#10b981",
            stroke: "#022c22",
            "stroke-width": 0.9,
            filter: "url(#glow-emerald)",
          })
        );
      } else if (effectiveStatus === "outage") {
        g.appendChild(svgEl("circle", { cx: ux, cy: uy, r: 4.0, class: "ue-pulse-ring" }));
        g.appendChild(
          svgEl("circle", {
            cx: ux,
            cy: uy,
            r: 4.1,
            fill: "#f43f5e",
            stroke: "#4c0519",
            "stroke-width": 0.9,
            filter: "url(#glow-red)",
          })
        );
      } else if (effectiveStatus === "regressed") {
        g.appendChild(
          svgEl("polygon", {
            points: trianglePoints(ux, uy, 5.2),
            fill: "#f59e0b",
            stroke: "#451a03",
            "stroke-width": 0.9,
          })
        );
      } else {
        g.appendChild(
          svgEl("circle", {
            cx: ux,
            cy: uy,
            r: 3.3,
            fill: "var(--ue-healthy)",
            stroke: "var(--ue-healthy-stroke)",
            "stroke-width": 0.65,
            "fill-opacity": 0.85,
          })
        );
      }
    } else {
      let fill = "#94a3b8";
      if (state.overlay === "sinr") fill = sinrColor(snap.sinr_db);
      else if (state.overlay === "rsrp") fill = rsrpColor(snap.rsrp_dbm);
      else if (state.overlay === "cell") fill = CELL_COLORS[snap.serving_cell];

      const isOut = snap.in_outage;
      g.appendChild(
        svgEl("circle", {
          cx: ux,
          cy: uy,
          r: isOut ? 4.3 : 3.8,
          fill,
          stroke: isOut ? "#f43f5e" : "#0f172a",
          "stroke-width": isOut ? 1.35 : 0.7,
        })
      );
    }

    // Invisible hit target for easy hovering
    g.appendChild(svgEl("circle", { cx: ux, cy: uy, r: 8, fill: "transparent" }));
    g.addEventListener("mouseenter", (evt) => showUeTooltip(evt, ue));
    g.addEventListener("mousemove", (evt) => positionTooltip(evt));
    g.addEventListener("mouseleave", hideUeTooltip);

    dom.layerUes.appendChild(g);
  }

  // 4. Site Tower Markers
  dom.layerSites.innerHTML = "";
  for (const site of state.meta.sites) {
    const sCells = data.cells.filter((c) => c.site_idx === site.site_idx);
    const anyFailed = sCells.some((c) => c.fault_state === "failed");
    const anyPartial = sCells.some((c) => c.fault_state === "partial");
    const allFailed = sCells.every((c) => c.fault_state === "failed");
    const sx = mapX(site.x);
    const sy = mapY(site.y);

    const g = svgEl("g", { class: "site-tower" });
    const towerColor = allFailed ? "#f43f5e" : anyFailed ? "#fb7185" : anyPartial ? "#f59e0b" : "#0ea5e9";

    g.appendChild(
      svgEl("polygon", {
        points: trianglePoints(sx, sy, 8.2),
        fill: towerColor,
        stroke: "#ffffff",
        "stroke-width": 1.3,
      })
    );
    g.appendChild(svgEl("circle", { cx: sx, cy: sy + 1, r: 1.8, fill: "#ffffff" }));

    const lbl = svgEl("text", {
      x: sx,
      y: sy - 11,
      "text-anchor": "middle",
      class: "site-label",
    });
    lbl.textContent = `${site.name}${allFailed ? " (DOWN)" : anyFailed || anyPartial ? " (FAULT)" : ""}`;
    g.appendChild(lbl);

    g.addEventListener("click", () => {
      // Clicking the site triangle toggles the entire site!
      const prevMode = state.clickMode;
      state.clickMode = "toggle_site";
      handleCellClick(site.site_idx * 3);
      state.clickMode = prevMode;
    });

    const title = svgEl("title");
    title.textContent = `${site.name} (${site.x}m, ${site.y}m, h=${site.z}m) — Click tower to toggle full-site outage`;
    g.appendChild(title);

    dom.layerSites.appendChild(g);
  }

  renderLegend();
}

function renderLegend() {
  const data = state.simData;
  if (!data) return;

  if (state.overlay === "status") {
    const c = data.counts;
    dom.mapFooter.innerHTML = `
      <div class="legend-items">
        <span class="legend-item"><span class="swatch-dot" style="background:var(--ue-healthy)"></span>Healthy <strong>${c.healthy}</strong></span>
        <span class="legend-item"><span class="swatch-star">★</span>Rescued <strong>${c.rescued}</strong></span>
        <span class="legend-item"><span class="swatch-dot" style="background:var(--crimson)"></span>Outage <strong>${c.outage}</strong></span>
        <span class="legend-item"><span class="swatch-tri">▲</span>Collateral <strong>${c.regressed}</strong></span>
      </div>
      <div class="mini-hint">Click any sector wedge to inject/clear fault · Click tower ▲ for full-site outage</div>
    `;
  } else if (state.overlay === "sinr") {
    const threshPct = ((3 - -6) / (24 - -6)) * 100;
    dom.mapFooter.innerHTML = `
      <div class="colorbar-wrap">
        <span class="mini-label">SINR (dB)</span>
        <div class="colorbar-bar" style="background: linear-gradient(90deg, #e11d48 0%, #f59e0b 32%, #38bdf8 62%, #10b981 100%);">
          <div class="colorbar-thresh" style="left:${threshPct.toFixed(1)}%" title="QoS Threshold: 3.0 dB"></div>
        </div>
        <div class="colorbar-labels"><span>−6 dB</span><span><strong>3 dB QoS</strong></span><span>+24 dB</span></div>
      </div>
    `;
  } else if (state.overlay === "rsrp") {
    const threshPct = ((-100 - -115) / (-65 - -115)) * 100;
    dom.mapFooter.innerHTML = `
      <div class="colorbar-wrap">
        <span class="mini-label">RSRP (dBm)</span>
        <div class="colorbar-bar" style="background: linear-gradient(90deg, #e11d48 0%, #f59e0b 32%, #38bdf8 62%, #10b981 100%);">
          <div class="colorbar-thresh" style="left:${threshPct.toFixed(1)}%" title="QoS Threshold: -100 dBm"></div>
        </div>
        <div class="colorbar-labels"><span>−115 dBm</span><span><strong>−100 dBm QoS</strong></span><span>−65 dBm</span></div>
      </div>
    `;
  } else {
    dom.mapFooter.innerHTML = `
      <div class="legend-items">
        ${state.meta.cell_names
          .map(
            (name, idx) =>
              `<span class="legend-item"><span class="swatch-dot" style="background:${CELL_COLORS[idx]}"></span>${name.replace("Site", "S").replace("_Sec", "·C")}</span>`
          )
          .join("")}
      </div>
    `;
  }
}

// ============================================================================
// Hover Tooltip
// ============================================================================
function showUeTooltip(evt, ue) {
  const dSinr = ue.after.sinr_db - ue.before.sinr_db;
  const dRsrp = ue.after.rsrp_dbm - ue.before.rsrp_dbm;
  const dTp = ue.after.tp_mbps - ue.before.tp_mbps;

  const fmtDelta = (v, unit) => {
    const sign = v > 0 ? "+" : "";
    const cls = v > 0.05 ? "color:var(--emerald)" : v < -0.05 ? "color:var(--crimson)" : "color:var(--text-dim)";
    return `<span style="${cls}">(${sign}${v.toFixed(1)}${unit})</span>`;
  };

  dom.ueTooltip.innerHTML = `
    <div class="tt-head">
      <span class="tt-id">UE #${ue.id} · (${ue.x.toFixed(0)}m, ${ue.y.toFixed(0)}m)</span>
      <span class="tt-badge ${ue.status}">${ue.status}</span>
    </div>
    <div class="tt-row">
      <span class="tt-row-label">Serving Cell</span>
      <span>${ue.before.serving_name.replace("Site", "S").replace("_Sec", "·C")} → <strong>${ue.after.serving_name.replace("Site", "S").replace("_Sec", "·C")}</strong>${ue.handed_over ? `<span class="tt-ho">HO</span>` : ""}</span>
    </div>
    <div class="tt-row">
      <span class="tt-row-label">SINR (≥3 dB)</span>
      <span>${ue.before.sinr_db.toFixed(1)} → <strong>${ue.after.sinr_db.toFixed(1)}</strong> ${fmtDelta(dSinr, "")}</span>
    </div>
    <div class="tt-row">
      <span class="tt-row-label">RSRP (≥−100)</span>
      <span>${ue.before.rsrp_dbm.toFixed(1)} → <strong>${ue.after.rsrp_dbm.toFixed(1)}</strong> ${fmtDelta(dRsrp, "")}</span>
    </div>
    <div class="tt-row">
      <span class="tt-row-label">Throughput</span>
      <span>${ue.before.tp_mbps.toFixed(2)} → <strong>${ue.after.tp_mbps.toFixed(2)} Mbps</strong> ${fmtDelta(dTp, "")}</span>
    </div>
  `;
  dom.ueTooltip.classList.remove("hidden");
  positionTooltip(evt);
}

function positionTooltip(evt) {
  const rect = dom.mapStage.getBoundingClientRect();
  const tw = 252;
  const th = 148;
  let left = evt.clientX - rect.left + 14;
  let top = evt.clientY - rect.top - 12;
  if (left + tw > rect.width - 8) left = evt.clientX - rect.left - tw - 14;
  if (top + th > rect.height - 8) top = rect.height - th - 8;
  if (top < 8) top = 8;
  dom.ueTooltip.style.left = `${left}px`;
  dom.ueTooltip.style.top = `${top}px`;
}

function hideUeTooltip() {
  dom.ueTooltip.classList.add("hidden");
}

// ============================================================================
// Right Panel: KPIs, Traces, Per-Cell RF Table
// ============================================================================
function setDeltaBadge(el, delta, lowerIsBetter, unit = "") {
  const sign = delta > 0 ? "+" : "";
  el.textContent = `${sign}${delta.toFixed(2)}${unit}`;
  el.classList.remove("delta-good", "delta-bad", "delta-neutral");
  if (Math.abs(delta) < 0.01) {
    el.classList.add("delta-neutral");
  } else {
    const isGood = lowerIsBetter ? delta < 0 : delta > 0;
    el.classList.add(isGood ? "delta-good" : "delta-bad");
  }
}

function renderKPIs() {
  const data = state.simData;
  const b = data.summary.before;
  const a = data.summary.after;
  const h = data.summary.healthy_ref;

  dom.evalPill.textContent = `${data.n_evaluations.toLocaleString()} eval${data.n_evaluations === 1 ? "" : "s"}`;
  dom.computeBadge.textContent = `${data.compute_ms.toFixed(1)} ms`;

  dom.kpiQosAfter.textContent = `${a.qos_outage_pct.toFixed(2)}%`;
  setDeltaBadge(dom.kpiQosDelta, a.qos_outage_pct - b.qos_outage_pct, true, " pt");
  dom.kpiQosBefore.textContent = `${b.qos_outage_pct.toFixed(2)}%`;
  dom.kpiQosHealthy.textContent = `${h.qos_outage_pct.toFixed(2)}%`;

  dom.kpiRescued.textContent = `+${data.counts.rescued}`;
  dom.kpiRegressed.textContent = `${data.counts.regressed} collateral`;
  dom.kpiStillOut.textContent = `${data.counts.outage} / ${data.n_ues}`;
  dom.kpiHandovers.textContent = `${data.counts.handed_over}`;

  dom.kpiSinrAfter.textContent = `${a.mean_sinr_db.toFixed(2)} dB`;
  setDeltaBadge(dom.kpiSinrDelta, a.mean_sinr_db - b.mean_sinr_db, false, " dB");
  dom.kpiSinrBefore.textContent = `${b.mean_sinr_db.toFixed(2)} dB`;

  dom.kpiP05After.textContent = `${a.p05_sinr_db.toFixed(2)} dB`;
  setDeltaBadge(dom.kpiP05Delta, a.p05_sinr_db - b.p05_sinr_db, false, " dB");
  dom.kpiP05Before.textContent = `${b.p05_sinr_db.toFixed(2)} dB`;

  dom.kpiTpAfter.textContent = `${a.throughput_mbps.toFixed(1)} Mbps`;
  setDeltaBadge(dom.kpiTpDelta, a.throughput_mbps - b.throughput_mbps, false, "");
  dom.kpiTpBefore.textContent = `${b.throughput_mbps.toFixed(1)} Mbps`;

  dom.kpiEvals.textContent = data.n_evaluations.toLocaleString();
  dom.kpiRlfAfter.textContent = `${a.rlf_pct.toFixed(2)}%`;
}

function renderHybridMiniCurve() {
  const curve = state.simData?.hybrid_curve;
  if (!curve || state.modelId !== "hybrid") {
    dom.hybridMiniCurve.innerHTML = "";
    return;
  }
  const activeBudget = state.meta.hybrid_budgets[state.hybridBudgetIndex];
  dom.hybridMiniCurve.innerHTML = "";
  curve.forEach((pt, idx) => {
    const div = document.createElement("div");
    div.className = `curve-chip${pt.budget === activeBudget ? " active" : ""}`;
    div.innerHTML = `<span class="cc-b">${pt.budget}ev</span><span class="cc-v">${pt.qos_outage_pct.toFixed(1)}%</span>`;
    div.addEventListener("click", () => {
      state.hybridBudgetIndex = idx;
      dom.hybridSlider.value = String(idx);
      syncHybridSliderUI();
      runSimulation();
    });
    dom.hybridMiniCurve.appendChild(div);
  });
}

function renderPpoTrace() {
  const trace = state.simData?.ppo_trace;
  if (!trace || state.modelId !== "ppo_v3") {
    dom.ppoTraceBox.classList.add("hidden");
    return;
  }
  dom.ppoTraceBox.classList.remove("hidden");
  dom.ppoTraceSteps.innerHTML = "";
  for (const st of trace) {
    const div = document.createElement("div");
    div.className = `trace-step${st.is_best ? " best" : ""}`;
    div.innerHTML = `<span class="ts-k">${st.step === 0 ? "Init" : `S${st.step}`}</span><span class="ts-v">${st.qos_outage_pct.toFixed(1)}%</span>`;
    dom.ppoTraceSteps.appendChild(div);
  }
}

function renderRfCellsTable() {
  const data = state.simData;
  if (!data) return;
  dom.rfCellsList.innerHTML = "";

  for (const c of data.cells) {
    const row = document.createElement("div");
    row.className = `rf-cell-row${c.fault_state === "failed" ? " row-failed" : c.fault_state === "partial" ? " row-partial" : ""}`;

    const dTilt = c.tilt_after - c.tilt_before;
    const dPow = c.power_after - c.power_before;
    const tiltCls = dTilt < -0.1 ? "rf-uptilt" : dTilt > 0.1 ? "rf-downtilt" : "";
    const powCls = Math.abs(dPow) > 0.2 ? "rf-changed" : "";
    const tiltArrow = dTilt < -0.1 ? "▲" : dTilt > 0.1 ? "▼" : "·";

    let paramHtml = "";
    if (c.fault_state === "failed") {
      paramHtml = `<span class="rf-fault-tag">FAILED (−100 dBm)</span>`;
    } else if (c.fault_state === "partial") {
      paramHtml = `<span class="rf-partial-tag">PARTIAL (${c.power_after.toFixed(0)} dBm)</span>`;
    } else {
      paramHtml = `
        <div class="rf-param-col">
          <span class="${tiltCls}">${tiltArrow} ${c.tilt_before.toFixed(0)}° → ${c.tilt_after.toFixed(0)}°</span>
          <span class="${powCls}">${c.power_before.toFixed(0)} → ${c.power_after.toFixed(1)} dBm</span>
        </div>
      `;
    }

    const loadDelta = c.load_after - c.load_before;
    const loadSign = loadDelta > 0 ? `+${loadDelta}` : `${loadDelta}`;
    row.innerHTML = `
      <span class="rf-cell-name">
        <span class="cell-color-dot" style="background:${CELL_COLORS[c.cell_idx]}"></span>
        ${c.cell_name.replace("Site", "S").replace("_Sec", "·C")}
      </span>
      ${paramHtml}
      <span class="rf-load">${c.load_after} UEs (${loadDelta === 0 ? "0" : loadSign})</span>
      <span class="rf-load">${c.fault_state === "failed" ? "--" : `${c.mean_sinr_after.toFixed(1)}dB`}</span>
    `;

    row.addEventListener("mouseenter", () => setHighlightedCell(c.cell_idx));
    row.addEventListener("mouseleave", () => setHighlightedCell(null));
    row.addEventListener("click", () => handleCellClick(c.cell_idx));
    dom.rfCellsList.appendChild(row);
  }
}

init().catch((err) => {
  console.error("Failed to initialize 5G SON NOC GUI:", err);
  dom.modelInsightText.textContent = `Initialization error: ${err.message}`;
});
