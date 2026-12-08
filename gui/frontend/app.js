/**
 * 5G Self-Healing SON — Interactive NOC Visualizer v2
 * Features:
 *  - Interactive 3-site × 3-sector SVG RF Map (click-to-fail, wedges, handover beams, overlays, hover)
 *  - Works on BOTH Outage AND Healthy networks
 *  - 4-Step Story Mode + Live Detector v3 Closed-Loop (Oracle vs Detector mask, noise, UE density)
 *  - PPO v3 Step-by-Step Rollout Scrubber & Play Animation (S0..S5 + Best-of-5)
 *  - Manual Sandbox ("Beat the AI") — individual per-cell Tilt & Tx Power sliders
 *  - Side-by-Side Diff Mode — compare any two controllers live on synchronized maps
 *  - Frozen Benchmark Explorer tab — live read-only charts from results/tables/final_*.csv
 */

const SVG_NS = "http://www.w3.org/2000/svg";

const CELL_COLORS = [
  "#38bdf8", "#0284c7", "#7dd3fc", // Site 0
  "#a78bfa", "#7c3aed", "#c4b5fd", // Site 1
  "#fb923c", "#ea580c", "#fdba74", // Site 2
];

const state = {
  meta: null,
  activeTab: "noc", // noc | benchmarks
  storyStep: 4, // 1..4
  layoutSeed: 201,
  cellStates: [
    "healthy", "failed", "healthy",
    "healthy", "healthy", "healthy",
    "healthy", "healthy", "healthy",
  ],
  preset: "single_cell",
  clickMode: "toggle_fail",
  maskSource: "oracle", // oracle | detector_v3
  noiseDb: 1.5,
  ueDensityPct: 100,
  modelId: "ppo_v3",
  agentSeed: 42,
  ppoBudgetIndex: 0, // index into [6, 26, 51, 101, 200] -> 6
  hybridBudgetIndex: 4, // index into [6, 26, 51, 96, 206, 506, 1030] -> 206
  ppoStep: null, // null = Best-of-5, or 0..5
  ppoPlayTimer: null,
  manualTilts: Array(9).fill(10.0),
  manualPowers: Array(9).fill(40.0),
  mapMode: "single", // single | diff
  diffLeftModel: "no_action",
  diffRightModel: "ppo_v3",
  overlay: "status",
  showBeams: true,
  showWedges: true,
  showLabels: true,
  peekingBefore: false,
  highlightedCell: null,
  simData: null,
  diffLeftData: null,
  diffRightData: null,
  requestSeq: 0,
  diffSeq: 0,
  benchmarks: null,
  benchOutageType: "cell",
};

const dom = {
  mainTabs: document.querySelectorAll(".main-tab"),
  viewNoc: document.getElementById("view-noc"),
  viewBenchmarks: document.getElementById("view-benchmarks"),
  layoutPickerWrap: document.getElementById("layout-picker-wrap"),
  layoutSelect: document.getElementById("layout-select"),
  layoutSplitBadge: document.getElementById("layout-split-badge"),
  themeToggle: document.getElementById("theme-toggle"),
  themeIcon: document.getElementById("theme-icon"),
  themeLabel: document.getElementById("theme-label"),
  storySteps: document.getElementById("story-steps"),
  btnStoryNext: document.getElementById("btn-story-next"),
  healthyOptBadge: document.getElementById("healthy-opt-badge"),
  btnResetHealthy: document.getElementById("btn-reset-healthy"),
  faultPresets: document.getElementById("fault-presets"),
  clickModeGroup: document.getElementById("click-mode-group"),
  cellMatrix: document.getElementById("cell-matrix"),
  maskSourceGroup: document.getElementById("mask-source-group"),
  noiseGroup: document.getElementById("noise-group"),
  densityGroup: document.getElementById("density-group"),
  detExactPill: document.getElementById("det-exact-pill"),
  detMsLabel: document.getElementById("det-ms-label"),
  detGrid: document.getElementById("det-grid"),
  modelList: document.getElementById("model-list"),
  evalPill: document.getElementById("eval-pill"),
  seedPickerBox: document.getElementById("seed-picker-box"),
  seedPills: document.getElementById("seed-pills"),
  ppoBudgetBox: document.getElementById("ppo-budget-box"),
  ppoSlider: document.getElementById("ppo-slider"),
  ppoBudgetReadout: document.getElementById("ppo-budget-readout"),
  ppoTicks: document.getElementById("ppo-ticks"),
  ppoMiniCurve: document.getElementById("ppo-mini-curve"),
  hybridBudgetBox: document.getElementById("hybrid-budget-box"),
  hybridSlider: document.getElementById("hybrid-slider"),
  hybridBudgetReadout: document.getElementById("hybrid-budget-readout"),
  hybridTicks: document.getElementById("hybrid-ticks"),
  hybridMiniCurve: document.getElementById("hybrid-mini-curve"),
  modelInsightText: document.getElementById("model-insight-text"),
  mapModeGroup: document.getElementById("map-mode-group"),
  overlayGroup: document.getElementById("overlay-group"),
  toggleBeams: document.getElementById("toggle-beams"),
  toggleWedges: document.getElementById("toggle-wedges"),
  toggleLabels: document.getElementById("toggle-labels"),
  btnPeekBefore: document.getElementById("btn-peek-before"),
  peekBanner: document.getElementById("peek-banner"),
  mapStage: document.getElementById("map-stage"),
  rfMap: document.getElementById("rf-map"),
  mapLoading: document.getElementById("map-loading"),
  loadingText: document.getElementById("loading-text"),
  ueTooltip: document.getElementById("ue-tooltip"),
  diffStage: document.getElementById("diff-stage"),
  diffLeftSelect: document.getElementById("diff-left-select"),
  diffRightSelect: document.getElementById("diff-right-select"),
  diffLeftMetrics: document.getElementById("diff-left-metrics"),
  diffRightMetrics: document.getElementById("diff-right-metrics"),
  rfMapLeft: document.getElementById("rf-map-left"),
  rfMapRight: document.getElementById("rf-map-right"),
  diffLoading: document.getElementById("diff-loading"),
  diffTooltip: document.getElementById("diff-tooltip"),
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
  btnPpoPlay: document.getElementById("btn-ppo-play"),
  btnPpoBest: document.getElementById("btn-ppo-best"),
  btnToggleManual: document.getElementById("btn-toggle-manual"),
  manualToolbar: document.getElementById("manual-toolbar"),
  btnManualReset: document.getElementById("btn-manual-reset"),
  btnManualFromPpo: document.getElementById("btn-manual-from-ppo"),
  btnManualVsAi: document.getElementById("btn-manual-vs-ai"),
  rfCellsList: document.getElementById("rf-cells-list"),
  benchOutageToggle: document.getElementById("bench-outage-toggle"),
  chartComparison: document.getElementById("chart-comparison"),
  tableBootstrap: document.getElementById("table-bootstrap"),
  chartBudget: document.getElementById("chart-budget"),
  benchClosedLoop: document.getElementById("bench-closed-loop"),
  benchDetectorVal: document.getElementById("bench-detector-val"),
  benchStress: document.getElementById("bench-stress"),
  benchAblation: document.getElementById("bench-ablation"),
  benchFigures: document.getElementById("bench-figures"),
  figModal: document.getElementById("fig-modal"),
  figModalTitle: document.getElementById("fig-modal-title"),
  figModalImg: document.getElementById("fig-modal-img"),
  figModalClose: document.getElementById("fig-modal-close"),
};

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
// Colormaps & SVG Geometry Helpers
// ============================================================================
const RF_STOPS = [
  [0.0, [225, 29, 72]],
  [0.32, [245, 158, 11]],
  [0.62, [56, 189, 248]],
  [1.0, [16, 185, 129]],
];

function interpolateStops(t, stops) {
  const clamped = Math.max(0, Math.min(1, t));
  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, c0] = stops[i];
    const [t1, c1] = stops[i + 1];
    if (clamped >= t0 && clamped <= t1) {
      const f = (clamped - t0) / Math.max(t1 - t0, 1e-6);
      return `rgb(${Math.round(c0[0] + (c1[0] - c0[0]) * f)}, ${Math.round(c0[1] + (c1[1] - c0[1]) * f)}, ${Math.round(c0[2] + (c1[2] - c0[2]) * f)})`;
    }
  }
  const last = stops[stops.length - 1][1];
  return `rgb(${last[0]}, ${last[1]}, ${last[2]})`;
}

const sinrColor = (v) => interpolateStops((v - -6) / 30, RF_STOPS);
const rsrpColor = (v) => interpolateStops((v - -115) / 50, RF_STOPS);

function sectorWedgePath(cx, cy, radius, yawDeg, halfSpreadDeg = 54) {
  const s = ((yawDeg - halfSpreadDeg) * Math.PI) / 180;
  const e = ((yawDeg + halfSpreadDeg) * Math.PI) / 180;
  const x1 = cx + radius * Math.cos(s);
  const y1 = cy + radius * Math.sin(s);
  const x2 = cx + radius * Math.cos(e);
  const y2 = cy + radius * Math.sin(e);
  return `M ${mapX(cx).toFixed(2)} ${mapY(cy).toFixed(2)} L ${mapX(x1).toFixed(2)} ${mapY(y1).toFixed(2)} A ${radius.toFixed(2)} ${radius.toFixed(2)} 0 0 0 ${mapX(x2).toFixed(2)} ${mapY(y2).toFixed(2)} Z`;
}

function starPoints(cx, cy, outerR, innerR) {
  const pts = [];
  for (let i = 0; i < 10; i++) {
    const r = i % 2 === 0 ? outerR : innerR;
    const a = (Math.PI / 5) * i - Math.PI / 2;
    pts.push(`${(cx + r * Math.cos(a)).toFixed(2)},${(cy + r * Math.sin(a)).toFixed(2)}`);
  }
  return pts.join(" ");
}

function trianglePoints(cx, cy, r) {
  return [
    [cx, cy - r],
    [cx + r * 0.92, cy + r * 0.78],
    [cx - r * 0.92, cy + r * 0.78],
  ].map(([x, y]) => `${x.toFixed(2)},${y.toFixed(2)}`).join(" ");
}

const tiltToRadius = (tiltDeg) => 112 - Math.max(0, Math.min(1, tiltDeg / 20)) * 66;
const powerToOpacity = (p, st) => (st === "failed" ? 0.22 : st === "partial" ? 0.25 : 0.12 + Math.max(0, Math.min(1, (p - 34) / 14)) * 0.28);

// ============================================================================
// Reusable SVG Map Surface Builder (supports Single & Dual Diff Maps!)
// ============================================================================
function ensureMapScaffold(svgNode, prefix) {
  if (svgNode.querySelector(`#${prefix}-grid`)) return;
  svgNode.innerHTML = `
    <defs>
      <filter id="${prefix}-glow-e" x="-60%" y="-60%" width="220%" height="220%">
        <feGaussianBlur stdDeviation="2.4" result="blur" />
        <feMerge><feMergeNode in="blur" /><feMergeNode in="SourceGraphic" /></feMerge>
      </filter>
      <filter id="${prefix}-glow-r" x="-50%" y="-50%" width="200%" height="200%">
        <feGaussianBlur stdDeviation="2.0" result="blur" />
        <feMerge><feMergeNode in="blur" /><feMergeNode in="SourceGraphic" /></feMerge>
      </filter>
      <pattern id="${prefix}-hatch-fail" width="6" height="6" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse">
        <line x1="0" y1="0" x2="0" y2="6" stroke="#f43f5e" stroke-width="1.6" stroke-opacity="0.55" />
      </pattern>
      <pattern id="${prefix}-hatch-part" width="6" height="6" patternTransform="rotate(-45 0 0)" patternUnits="userSpaceOnUse">
        <line x1="0" y1="0" x2="0" y2="6" stroke="#f59e0b" stroke-width="1.6" stroke-opacity="0.6" />
      </pattern>
    </defs>
    <g id="${prefix}-grid"></g>
    <g id="${prefix}-wedges"></g>
    <g id="${prefix}-beams"></g>
    <g id="${prefix}-ues"></g>
    <g id="${prefix}-sites"></g>
    <g id="${prefix}-labels"></g>
  `;
  drawGridInto(svgNode.querySelector(`#${prefix}-grid`));
}

function drawGridInto(gridLayer) {
  gridLayer.innerHTML = "";
  gridLayer.appendChild(
    svgEl("rect", { x: -180, y: -180, width: 360, height: 360, fill: "none", stroke: "var(--border-strong)", "stroke-width": 0.9, rx: 4 })
  );
  for (let v = -180; v <= 180; v += 60) {
    const cls = v === 0 ? "grid-axis" : "grid-line";
    gridLayer.appendChild(svgEl("line", { x1: v, y1: -180, x2: v, y2: 180, class: cls }));
    gridLayer.appendChild(svgEl("line", { x1: -180, y1: v, x2: 180, y2: v, class: cls }));
    if (v !== 0) {
      const tx = svgEl("text", { x: v, y: 193, "text-anchor": "middle", class: "grid-label" });
      tx.textContent = `${v}m`;
      gridLayer.appendChild(tx);
      const ty = svgEl("text", { x: -186, y: mapY(v) + 2.5, "text-anchor": "end", class: "grid-label" });
      ty.textContent = `${v}m`;
      gridLayer.appendChild(ty);
    }
  }
}

function renderRfMapInto(svgNode, prefix, data, peek, tooltipEl, containerEl) {
  if (!data) return;
  const layerWedges = svgNode.querySelector(`#${prefix}-wedges`) || svgNode.querySelector("#layer-wedges");
  const layerBeams = svgNode.querySelector(`#${prefix}-beams`) || svgNode.querySelector("#layer-beams");
  const layerUes = svgNode.querySelector(`#${prefix}-ues`) || svgNode.querySelector("#layer-ues");
  const layerSites = svgNode.querySelector(`#${prefix}-sites`) || svgNode.querySelector("#layer-sites");
  const layerLabels = svgNode.querySelector(`#${prefix}-labels`) || svgNode.querySelector("#layer-labels");

  const hatchFail = prefix === "main" ? "url(#hatch-fail)" : `url(#${prefix}-hatch-fail)`;
  const hatchPart = prefix === "main" ? "url(#hatch-partial)" : `url(#${prefix}-hatch-part)`;
  const glowE = prefix === "main" ? "url(#glow-emerald)" : `url(#${prefix}-glow-e)`;
  const glowR = prefix === "main" ? "url(#glow-red)" : `url(#${prefix}-glow-r)`;

  layerWedges.innerHTML = "";
  layerBeams.innerHTML = "";
  layerUes.innerHTML = "";
  layerSites.innerHTML = "";
  layerLabels.innerHTML = "";

  const sitesById = new Map(state.meta.sites.map((s) => [s.site_idx, s]));

  // 1. Sector Wedges & RF Labels
  for (const cell of data.cells) {
    const site = sitesById.get(cell.site_idx);
    const tilt = peek ? cell.tilt_before : cell.tilt_after;
    const power = peek ? cell.power_before : cell.power_after;
    const radius = tiltToRadius(tilt);
    const baseColor = CELL_COLORS[cell.cell_idx];

    if (state.showWedges) {
      let fill = baseColor;
      let stroke = baseColor;
      let dash = "";
      let strokeW = 1.0 + Math.max(0, (power - 34) / 14) * 1.1;
      if (cell.fault_state === "failed") {
        fill = hatchFail; stroke = "#f43f5e"; dash = "3 2.5"; strokeW = 1.4;
      } else if (cell.fault_state === "partial") {
        fill = hatchPart; stroke = "#f59e0b"; dash = "3 2"; strokeW = 1.4;
      }
      const wedge = svgEl("path", {
        d: sectorWedgePath(site.x, site.y, radius, cell.yaw_deg, 54),
        fill,
        "fill-opacity": cell.fault_state === "healthy" ? powerToOpacity(power, cell.fault_state).toFixed(2) : "0.75",
        stroke,
        "stroke-width": strokeW.toFixed(2),
        "stroke-opacity": cell.fault_state === "healthy" ? "0.65" : "0.9",
        class: `sector-wedge${state.highlightedCell === cell.cell_idx ? " highlighted" : ""}`,
        "data-cell-idx": cell.cell_idx,
      });
      if (dash) wedge.setAttribute("stroke-dasharray", dash);
      const tEl = svgEl("title");
      tEl.textContent = `${cell.cell_name} (${cell.fault_state}) · Tilt ${tilt}° · Tx ${power} dBm — Click to toggle fault`;
      wedge.appendChild(tEl);
      wedge.addEventListener("click", () => handleCellClick(cell.cell_idx));
      wedge.addEventListener("mouseenter", () => setHighlightedCell(cell.cell_idx));
      wedge.addEventListener("mouseleave", () => setHighlightedCell(null));
      layerWedges.appendChild(wedge);
    }

    if (state.showLabels) {
      const rad = (cell.yaw_deg * Math.PI) / 180;
      const dist = cell.fault_state === "healthy" ? Math.min(radius * 0.62, 56) : 38;
      const lx = site.x + dist * Math.cos(rad);
      const ly = site.y + dist * Math.sin(rad);
      const changed = !peek && (Math.abs(cell.tilt_after - cell.tilt_before) > 0.1 || Math.abs(cell.power_after - cell.power_before) > 0.2);
      const txt = svgEl("text", {
        x: mapX(lx).toFixed(1),
        y: mapY(ly).toFixed(1),
        "text-anchor": "middle",
        "dominant-baseline": "central",
        class: `rf-pill-text${cell.fault_state !== "healthy" ? " fault" : changed ? " changed" : ""}`,
      });
      txt.textContent =
        cell.fault_state === "failed"
          ? `C${cell.sector_idx} OFF`
          : cell.fault_state === "partial"
            ? `C${cell.sector_idx} −20dB`
            : `${Math.round(tilt)}° · ${power.toFixed(0)}dBm`;
      layerLabels.appendChild(txt);
    }
  }

  // 2. Serving-Cell Handover Beams
  if (state.showBeams) {
    for (const ue of data.ues) {
      const snap = peek ? ue.before : ue.after;
      const site = sitesById.get(Math.floor(snap.serving_cell / 3));
      const isHo = !peek && ue.handed_over;
      const isRescuedHo = isHo && ue.status === "rescued";
      let stroke = CELL_COLORS[snap.serving_cell];
      let opacity = 0.2;
      let width = 0.65;
      if (isRescuedHo) { stroke = "#10b981"; opacity = 0.8; width = 1.25; }
      else if (isHo) { stroke = "#38bdf8"; opacity = 0.5; width = 0.95; }
      else if (snap.in_outage) { stroke = "#f43f5e"; opacity = 0.22; }
      layerBeams.appendChild(
        svgEl("line", {
          x1: mapX(site.x).toFixed(1),
          y1: mapY(site.y).toFixed(1),
          x2: mapX(ue.x).toFixed(1),
          y2: mapY(ue.y).toFixed(1),
          stroke,
          "stroke-opacity": opacity.toFixed(2),
          "stroke-width": width.toFixed(2),
          class: `beam-line${isHo ? " beam-handover" : ""}`,
        })
      );
    }
  }

  // 3. UE Markers
  const order = { healthy: 0, outage: 1, regressed: 2, rescued: 3 };
  for (const ue of [...data.ues].sort((a, b) => order[a.status] - order[b.status])) {
    const ux = mapX(ue.x);
    const uy = mapY(ue.y);
    const snap = peek ? ue.before : ue.after;
    const g = svgEl("g", { class: "ue-node" });

    if (state.overlay === "status") {
      const eff = peek ? (ue.before.in_outage ? "outage" : "healthy") : ue.status;
      if (eff === "rescued") {
        g.appendChild(svgEl("polygon", { points: starPoints(ux, uy, 6.2, 2.7), fill: "#10b981", stroke: "#022c22", "stroke-width": 0.9, filter: glowE }));
      } else if (eff === "outage") {
        g.appendChild(svgEl("circle", { cx: ux, cy: uy, r: 4.0, class: "ue-pulse-ring" }));
        g.appendChild(svgEl("circle", { cx: ux, cy: uy, r: 4.1, fill: "#f43f5e", stroke: "#4c0519", "stroke-width": 0.9, filter: glowR }));
      } else if (eff === "regressed") {
        g.appendChild(svgEl("polygon", { points: trianglePoints(ux, uy, 5.2), fill: "#f59e0b", stroke: "#451a03", "stroke-width": 0.9 }));
      } else {
        g.appendChild(svgEl("circle", { cx: ux, cy: uy, r: 3.3, fill: "var(--ue-healthy)", stroke: "var(--ue-healthy-stroke)", "stroke-width": 0.65, "fill-opacity": 0.85 }));
      }
    } else {
      const fill =
        state.overlay === "sinr" ? sinrColor(snap.sinr_db)
        : state.overlay === "rsrp" ? rsrpColor(snap.rsrp_dbm)
        : CELL_COLORS[snap.serving_cell];
      const isOut = snap.in_outage;
      g.appendChild(svgEl("circle", { cx: ux, cy: uy, r: isOut ? 4.3 : 3.8, fill, stroke: isOut ? "#f43f5e" : "#0f172a", "stroke-width": isOut ? 1.35 : 0.7 }));
    }

    g.appendChild(svgEl("circle", { cx: ux, cy: uy, r: 8, fill: "transparent" }));
    g.addEventListener("mouseenter", (evt) => showUeTooltip(evt, ue, tooltipEl, containerEl));
    g.addEventListener("mousemove", (evt) => positionTooltip(evt, tooltipEl, containerEl));
    g.addEventListener("mouseleave", () => tooltipEl.classList.add("hidden"));
    layerUes.appendChild(g);
  }

  // 4. Site Towers
  for (const site of state.meta.sites) {
    const sCells = data.cells.filter((c) => c.site_idx === site.site_idx);
    const anyFailed = sCells.some((c) => c.fault_state === "failed");
    const anyPartial = sCells.some((c) => c.fault_state === "partial");
    const allFailed = sCells.every((c) => c.fault_state === "failed");
    const sx = mapX(site.x);
    const sy = mapY(site.y);
    const g = svgEl("g", { class: "site-tower" });
    const towerColor = allFailed ? "#f43f5e" : anyFailed ? "#fb7185" : anyPartial ? "#f59e0b" : "#0ea5e9";
    g.appendChild(svgEl("polygon", { points: trianglePoints(sx, sy, 8.2), fill: towerColor, stroke: "#ffffff", "stroke-width": 1.3 }));
    g.appendChild(svgEl("circle", { cx: sx, cy: sy + 1, r: 1.8, fill: "#ffffff" }));
    const lbl = svgEl("text", { x: sx, y: sy - 11, "text-anchor": "middle", class: "site-label" });
    lbl.textContent = `${site.name}${allFailed ? " (DOWN)" : anyFailed || anyPartial ? " (FAULT)" : ""}`;
    g.appendChild(lbl);
    g.addEventListener("click", () => {
      const prev = state.clickMode;
      state.clickMode = "toggle_site";
      handleCellClick(site.site_idx * 3);
      state.clickMode = prev;
    });
    layerSites.appendChild(g);
  }
}

// ============================================================================
// Initialization
// ============================================================================
async function init() {
  const res = await fetch("/api/meta");
  if (!res.ok) throw new Error(`Failed to load /api/meta: ${res.status}`);
  state.meta = await res.json();

  populateLayoutSelect();
  buildCellMatrix();
  buildModelSwitcher();
  populateDiffSelects();
  buildSeedPills();
  buildPpoTicks();
  buildHybridTicks();
  drawGridInto(document.getElementById("layer-grid"));
  ensureMapScaffold(dom.rfMapLeft, "left");
  ensureMapScaffold(dom.rfMapRight, "right");
  bindEvents();

  await runActiveMode();
}

function populateLayoutSelect() {
  const groups = {
    test: { label: "Test Layouts (Unseen)", items: [] },
    val: { label: "Validation Layouts", items: [] },
    train: { label: "Training Layouts", items: [] },
  };
  for (const lay of state.meta.layouts) (groups[lay.split] || groups.train).items.push(lay);
  dom.layoutSelect.innerHTML = "";
  for (const key of ["test", "val", "train"]) {
    if (!groups[key].items.length) continue;
    const og = document.createElement("optgroup");
    og.label = groups[key].label;
    for (const lay of groups[key].items) {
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
    btn.innerHTML = `<span class="mc-name">S${Math.floor(i / 3)}·C${i % 3}</span><span class="mc-state">OK</span>`;
    btn.addEventListener("click", () => handleCellClick(i));
    btn.addEventListener("mouseenter", () => setHighlightedCell(i));
    btn.addEventListener("mouseleave", () => setHighlightedCell(null));
    dom.cellMatrix.appendChild(btn);
  }
  syncCellMatrix();
}

function syncCellMatrix() {
  dom.cellMatrix.querySelectorAll(".matrix-cell").forEach((btn, idx) => {
    const st = state.cellStates[idx];
    btn.classList.remove("state-failed", "state-partial");
    const label = btn.querySelector(".mc-state");
    if (st === "failed") { btn.classList.add("state-failed"); label.textContent = "FAIL"; }
    else if (st === "partial") { btn.classList.add("state-partial"); label.textContent = "−20 dB"; }
    else { label.textContent = "OK"; }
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
      const evalTxt = m.id === "manual" ? "manual" : m.supports_budget ? "6–1030" : m.supports_ppo_budget ? "6–200" : `${m.default_evals.toLocaleString()} ev`;
      btn.innerHTML = `<span class="model-btn-name">${m.name}</span><span class="model-btn-badge">${evalTxt}</span>`;
      btn.addEventListener("click", () => selectModel(m.id));
      wrap.appendChild(btn);
    }
    dom.modelList.appendChild(wrap);
  }
  syncModelControls();
}

function selectModel(modelId) {
  stopPpoPlay();
  // When entering Manual Sandbox, seed sliders from the currently displayed cell parameters!
  if (modelId === "manual" && state.simData) {
    state.manualTilts = state.simData.cells.map((c) => c.tilt_after);
    state.manualPowers = state.simData.cells.map((c) => (c.fault_state === "healthy" ? c.power_after : 40.0));
  }
  state.modelId = modelId;
  state.ppoStep = null;
  syncModelControls();
  runActiveMode();
}

function populateDiffSelects() {
  const opts = state.meta.models
    .filter((m) => m.available)
    .map((m) => `<option value="${m.id}">${m.name}</option>`)
    .join("");
  dom.diffLeftSelect.innerHTML = opts;
  dom.diffRightSelect.innerHTML = opts;
  dom.diffLeftSelect.value = state.diffLeftModel;
  dom.diffRightSelect.value = state.diffRightModel;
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
      state.ppoStep = null;
      dom.seedPills.querySelectorAll(".seed-pill").forEach((el) => el.classList.toggle("active", Number(el.dataset.seed) === s));
      runActiveMode();
    });
    dom.seedPills.appendChild(btn);
  }
}

function buildPpoTicks() {
  const budgets = state.meta.ppo_budgets;
  dom.ppoSlider.min = "0";
  dom.ppoSlider.max = String(budgets.length - 1);
  dom.ppoSlider.value = String(state.ppoBudgetIndex);
  dom.ppoTicks.innerHTML = "";
  budgets.forEach((b, idx) => {
    const span = document.createElement("span");
    span.className = `slider-tick${idx === state.ppoBudgetIndex ? " active" : ""}`;
    span.textContent = `${b}`;
    span.addEventListener("click", () => {
      stopPpoPlay();
      state.ppoBudgetIndex = idx;
      state.ppoStep = null;
      dom.ppoSlider.value = String(idx);
      syncPpoSliderUI();
      runActiveMode();
    });
    dom.ppoTicks.appendChild(span);
  });
  syncPpoSliderUI();
}

function syncPpoSliderUI() {
  const activeBudget = state.meta.ppo_budgets[state.ppoBudgetIndex];
  dom.ppoBudgetReadout.textContent = `${activeBudget} evals`;
  dom.ppoTicks.querySelectorAll(".slider-tick").forEach((el, idx) => el.classList.toggle("active", idx === state.ppoBudgetIndex));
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
      runActiveMode();
    });
    dom.hybridTicks.appendChild(span);
  });
  syncHybridSliderUI();
}

function syncHybridSliderUI() {
  const activeBudget = state.meta.hybrid_budgets[state.hybridBudgetIndex];
  dom.hybridBudgetReadout.textContent = `${activeBudget} evals`;
  dom.hybridTicks.querySelectorAll(".slider-tick").forEach((el, idx) => el.classList.toggle("active", idx === state.hybridBudgetIndex));
}

function syncModelControls() {
  const activeMeta = state.meta.models.find((m) => m.id === state.modelId);
  dom.modelList.querySelectorAll(".model-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.modelId === state.modelId);
  });
  dom.seedPickerBox.classList.toggle("hidden", !activeMeta?.supports_seed);
  dom.ppoBudgetBox.classList.toggle("hidden", !activeMeta?.supports_ppo_budget);
  dom.hybridBudgetBox.classList.toggle("hidden", !activeMeta?.supports_budget);
  dom.modelInsightText.textContent = activeMeta?.summary || "";

  const isManual = state.modelId === "manual";
  dom.manualToolbar.classList.toggle("hidden", !isManual);
  dom.btnToggleManual.classList.toggle("active", isManual);
  dom.btnToggleManual.textContent = isManual ? "✓ Manual Active" : "✎ Tune Manually";
}

function syncConditionButtons() {
  dom.maskSourceGroup.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.mask === state.maskSource));
  dom.noiseGroup.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", Number(b.dataset.noise) === state.noiseDb));
  dom.densityGroup.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", Number(b.dataset.density) === state.ueDensityPct));
  dom.storySteps.querySelectorAll(".story-step").forEach((b) => b.classList.toggle("active", Number(b.dataset.story) === state.storyStep));
}

// ============================================================================
// Story Mode Controller (1 -> 2 -> 3 -> 4)
// ============================================================================
function applyStoryStep(stepNum) {
  stopPpoPlay();
  state.storyStep = stepNum;
  if (stepNum === 1) {
    // Healthy network baseline
    state.cellStates = Array(9).fill("healthy");
    state.preset = "healthy";
    state.maskSource = "oracle";
    state.modelId = "no_action";
    state.ppoStep = null;
  } else if (stepNum === 2) {
    // Inject outage (keep current fault if one already exists, otherwise Site0_Sec1)
    if (!state.cellStates.some((s) => s !== "healthy")) {
      state.cellStates = Array(9).fill("healthy");
      state.cellStates[1] = "failed";
      state.preset = "single_cell";
    }
    state.maskSource = "oracle";
    state.modelId = "no_action";
    state.ppoStep = null;
  } else if (stepNum === 3) {
    // Run Fault Detector v3 on current outage with 1.5 dB noise
    if (!state.cellStates.some((s) => s !== "healthy")) {
      state.cellStates = Array(9).fill("healthy");
      state.cellStates[1] = "failed";
      state.preset = "single_cell";
    }
    state.maskSource = "detector_v3";
    state.modelId = "no_action";
    state.ppoStep = null;
  } else if (stepNum === 4) {
    // Engage PPO v3 self-healing using Detector v3's predicted control mask
    if (!state.cellStates.some((s) => s !== "healthy")) {
      state.cellStates = Array(9).fill("healthy");
      state.cellStates[1] = "failed";
      state.preset = "single_cell";
    }
    state.maskSource = "detector_v3";
    state.modelId = "ppo_v3";
    state.ppoStep = null;
  }

  dom.faultPresets.querySelectorAll(".preset-btn").forEach((b) => b.classList.toggle("active", b.dataset.preset === state.preset));
  syncCellMatrix();
  syncConditionButtons();
  syncModelControls();
  runActiveMode();
}

// ============================================================================
// Event Binding
// ============================================================================
function bindEvents() {
  // Primary tabs (Live NOC vs Frozen Benchmarks)
  dom.mainTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      state.activeTab = tab.dataset.tab;
      dom.mainTabs.forEach((t) => t.classList.toggle("active", t === tab));
      dom.viewNoc.classList.toggle("hidden", state.activeTab !== "noc");
      dom.viewBenchmarks.classList.toggle("hidden", state.activeTab !== "benchmarks");
      dom.layoutPickerWrap.classList.toggle("hidden", state.activeTab !== "noc");
      if (state.activeTab === "benchmarks") loadAndRenderBenchmarks();
    });
  });

  // Story mode stepper
  dom.storySteps.querySelectorAll(".story-step").forEach((btn) => {
    btn.addEventListener("click", () => applyStoryStep(Number(btn.dataset.story)));
  });
  dom.btnStoryNext.addEventListener("click", () => {
    const next = state.storyStep >= 4 ? 1 : state.storyStep + 1;
    applyStoryStep(next);
  });

  // Layout & Theme
  dom.layoutSelect.addEventListener("change", () => {
    state.layoutSeed = Number(dom.layoutSelect.value);
    updateSplitBadge();
    runActiveMode();
  });

  dom.themeToggle.addEventListener("click", () => {
    const html = document.documentElement;
    const isDark = html.getAttribute("data-theme") === "dark";
    html.setAttribute("data-theme", isDark ? "light" : "dark");
    dom.themeIcon.textContent = isDark ? "☾" : "☀";
    dom.themeLabel.textContent = isDark ? "Dark NOC" : "Projector Light";
    if (state.activeTab === "noc" && state.simData) renderAll();
    if (state.activeTab === "benchmarks" && state.benchmarks) renderBenchmarks();
  });

  // Fault presets & click mode
  dom.btnResetHealthy.addEventListener("click", () => applyPreset("healthy"));
  dom.faultPresets.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => applyPreset(btn.dataset.preset));
  });
  dom.clickModeGroup.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.clickMode = btn.dataset.mode;
      dom.clickModeGroup.querySelectorAll(".seg-btn").forEach((el) => el.classList.toggle("active", el === btn));
    });
  });

  // Closed-loop & stress conditions
  dom.maskSourceGroup.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.maskSource = btn.dataset.mask;
      syncConditionButtons();
      runActiveMode();
    });
  });
  dom.noiseGroup.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.noiseDb = Number(btn.dataset.noise);
      syncConditionButtons();
      runActiveMode();
    });
  });
  dom.densityGroup.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.ueDensityPct = Number(btn.dataset.density);
      syncConditionButtons();
      runActiveMode();
    });
  });

  // PPO v3 budget slider
  dom.ppoSlider.addEventListener("input", () => {
    stopPpoPlay();
    state.ppoBudgetIndex = Number(dom.ppoSlider.value);
    state.ppoStep = null;
    syncPpoSliderUI();
    runActiveMode();
  });

  // Hybrid slider
  dom.hybridSlider.addEventListener("input", () => {
    state.hybridBudgetIndex = Number(dom.hybridSlider.value);
    syncHybridSliderUI();
    runActiveMode();
  });

  // Map mode (Single vs Side-by-Side Diff)
  dom.mapModeGroup.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => setMapMode(btn.dataset.mapmode));
  });

  dom.diffLeftSelect.addEventListener("change", () => {
    state.diffLeftModel = dom.diffLeftSelect.value;
    runDiffSimulation();
  });
  dom.diffRightSelect.addEventListener("change", () => {
    state.diffRightModel = dom.diffRightSelect.value;
    runDiffSimulation();
  });

  // Overlays & layer toggles
  dom.overlayGroup.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.overlay = btn.dataset.overlay;
      dom.overlayGroup.querySelectorAll(".seg-btn").forEach((el) => el.classList.toggle("active", el === btn));
      renderCurrentMaps();
    });
  });
  dom.toggleBeams.addEventListener("change", () => { state.showBeams = dom.toggleBeams.checked; renderCurrentMaps(); });
  dom.toggleWedges.addEventListener("change", () => { state.showWedges = dom.toggleWedges.checked; renderCurrentMaps(); });
  dom.toggleLabels.addEventListener("change", () => { state.showLabels = dom.toggleLabels.checked; renderCurrentMaps(); });

  // Hold-to-peek
  const startPeek = () => {
    if (!state.simData || state.mapMode !== "single") return;
    state.peekingBefore = true;
    dom.btnPeekBefore.classList.add("peeking");
    dom.peekBanner.classList.remove("hidden");
    renderCurrentMaps();
  };
  const stopPeek = () => {
    if (!state.peekingBefore) return;
    state.peekingBefore = false;
    dom.btnPeekBefore.classList.remove("peeking");
    dom.peekBanner.classList.add("hidden");
    renderCurrentMaps();
  };
  dom.btnPeekBefore.addEventListener("mousedown", startPeek);
  dom.btnPeekBefore.addEventListener("touchstart", (e) => { e.preventDefault(); startPeek(); });
  window.addEventListener("mouseup", stopPeek);
  window.addEventListener("touchend", stopPeek);
  dom.btnPeekBefore.addEventListener("mouseleave", stopPeek);

  // PPO v3 Scrubber Play & Best buttons
  dom.btnPpoBest.addEventListener("click", () => {
    stopPpoPlay();
    state.ppoStep = null;
    runActiveMode();
  });
  dom.btnPpoPlay.addEventListener("click", () => {
    if (state.ppoPlayTimer) {
      stopPpoPlay();
      return;
    }
    let cur = 0;
    dom.btnPpoPlay.textContent = "■ Stop";
    dom.btnPpoPlay.classList.add("active");
    const tick = async () => {
      if (cur <= 5) {
        state.ppoStep = cur;
        await runSimulation();
        cur++;
      } else {
        state.ppoStep = null;
        await runSimulation();
        stopPpoPlay();
      }
    };
    tick();
    state.ppoPlayTimer = setInterval(tick, 850);
  });

  // Manual Sandbox controls
  dom.btnToggleManual.addEventListener("click", () => {
    if (state.modelId === "manual") {
      selectModel("ppo_v3");
    } else {
      selectModel("manual");
    }
  });
  dom.btnManualReset.addEventListener("click", () => {
    state.manualTilts = Array(9).fill(10.0);
    state.manualPowers = Array(9).fill(40.0);
    runActiveMode();
  });
  dom.btnManualFromPpo.addEventListener("click", async () => {
    const ppoData = await fetchSim({ model_id: "ppo_v3", ppo_step: null });
    state.manualTilts = ppoData.cells.map((c) => c.tilt_after);
    state.manualPowers = ppoData.cells.map((c) => (c.fault_state === "healthy" ? c.power_after : 40.0));
    runActiveMode();
  });
  dom.btnManualVsAi.addEventListener("click", () => {
    state.diffLeftModel = "manual";
    state.diffRightModel = "ppo_v3";
    dom.diffLeftSelect.value = "manual";
    dom.diffRightSelect.value = "ppo_v3";
    setMapMode("diff");
  });

  // Benchmark outage type toggle & Figure lightbox
  dom.benchOutageToggle.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.benchOutageType = btn.dataset.outage;
      dom.benchOutageToggle.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      if (state.benchmarks) renderBenchmarks();
    });
  });
  dom.figModalClose.addEventListener("click", () => dom.figModal.classList.add("hidden"));
  dom.figModal.addEventListener("click", (e) => {
    if (e.target === dom.figModal) dom.figModal.classList.add("hidden");
  });
}

function stopPpoPlay() {
  if (state.ppoPlayTimer) {
    clearInterval(state.ppoPlayTimer);
    state.ppoPlayTimer = null;
  }
  dom.btnPpoPlay.textContent = "▶ Play";
  dom.btnPpoPlay.classList.remove("active");
}

function setMapMode(mode) {
  state.mapMode = mode;
  dom.mapModeGroup.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.mapmode === mode));
  dom.mapStage.classList.toggle("hidden", mode !== "single");
  dom.diffStage.classList.toggle("hidden", mode !== "diff");
  dom.btnPeekBefore.classList.toggle("hidden", mode !== "single");
  runActiveMode();
}

function applyPreset(preset) {
  state.preset = preset;
  const arr = Array(9).fill("healthy");
  if (preset === "single_cell") arr[1] = "failed";
  else if (preset === "full_site") { arr[3] = "failed"; arr[4] = "failed"; arr[5] = "failed"; }
  else if (preset === "double_cell") { arr[1] = "failed"; arr[7] = "failed"; }
  else if (preset === "partial") arr[1] = "partial";
  state.cellStates = arr;
  state.ppoStep = null;
  dom.faultPresets.querySelectorAll(".preset-btn").forEach((b) => b.classList.toggle("active", b.dataset.preset === preset));
  syncCellMatrix();
  runActiveMode();
}

function handleCellClick(cellIdx) {
  const next = [...state.cellStates];
  if (state.clickMode === "toggle_site") {
    const base = Math.floor(cellIdx / 3) * 3;
    const allFail = next[base] === "failed" && next[base + 1] === "failed" && next[base + 2] === "failed";
    const t = allFail ? "healthy" : "failed";
    next[base] = t; next[base + 1] = t; next[base + 2] = t;
  } else if (state.clickMode === "toggle_partial") {
    next[cellIdx] = next[cellIdx] === "partial" ? "healthy" : "partial";
  } else {
    next[cellIdx] = next[cellIdx] === "failed" ? "healthy" : "failed";
  }
  state.cellStates = next;
  state.preset = "custom";
  state.ppoStep = null;
  dom.faultPresets.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
  syncCellMatrix();
  runActiveMode();
}

function setHighlightedCell(cellIdx) {
  state.highlightedCell = cellIdx;
  document.querySelectorAll(".sector-wedge").forEach((el) => {
    el.classList.toggle("highlighted", cellIdx !== null && Number(el.dataset.cellIdx) === cellIdx);
  });
}

// ============================================================================
// API Calls (Single & Side-by-Side Diff)
// ============================================================================
function buildSimPayload(overrides = {}) {
  return {
    layout_seed: state.layoutSeed,
    cell_states: state.cellStates,
    model_id: state.modelId,
    agent_seed: state.agentSeed,
    ppo_budget: state.meta.ppo_budgets[state.ppoBudgetIndex],
    hybrid_budget: state.meta.hybrid_budgets[state.hybridBudgetIndex],
    partial_drop_db: 20.0,
    manual_tilts: state.manualTilts,
    manual_powers: state.manualPowers,
    mask_source: state.maskSource,
    noise_db: state.noiseDb,
    ue_density_pct: state.ueDensityPct,
    include_detector: true,
    ppo_step: state.ppoStep,
    ...overrides,
  };
}

async function fetchSim(overrides = {}) {
  const res = await fetch("/api/simulate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(buildSimPayload(overrides)),
  });
  if (!res.ok) throw new Error(`Simulation error (${res.status}): ${await res.text()}`);
  return res.json();
}

async function runActiveMode() {
  if (state.mapMode === "diff") {
    await runDiffSimulation();
  } else {
    await runSimulation();
  }
}

async function runSimulation() {
  const reqId = ++state.requestSeq;
  const slowModels = new Set(["random_search", "simulated_annealing", "hybrid", "ppo_v3"]);
  let timer = null;
  if (slowModels.has(state.modelId)) {
    timer = setTimeout(() => {
      dom.loadingText.textContent =
        state.modelId === "hybrid"
          ? "Running PPO v3 + SA (up to 1,030 evals)…"
          : state.modelId === "ppo_v3"
            ? "Running PPO v3 multi-rollout (up to 200 evals)…"
            : "Evaluating 2,000 configs…";
      dom.mapLoading.classList.remove("hidden");
    }, 120);
  }
  try {
    const data = await fetchSim();
    if (reqId !== state.requestSeq) return;
    state.simData = data;
    renderAll();
  } catch (err) {
    console.error(err);
  } finally {
    if (timer) clearTimeout(timer);
    if (reqId === state.requestSeq) dom.mapLoading.classList.add("hidden");
  }
}

async function runDiffSimulation() {
  const seq = ++state.diffSeq;
  const timer = setTimeout(() => dom.diffLoading.classList.remove("hidden"), 120);
  try {
    const [leftData, rightData] = await Promise.all([
      fetchSim({ model_id: state.diffLeftModel, ppo_step: null }),
      fetchSim({ model_id: state.diffRightModel, ppo_step: null }),
    ]);
    if (seq !== state.diffSeq) return;
    state.diffLeftData = leftData;
    state.diffRightData = rightData;
    // Keep right panel telemetry synced with the primary right-side model (or Manual if Manual is on Left)
    state.simData = state.modelId === "manual" && state.diffLeftModel === "manual" ? leftData : rightData;
    renderAll();
  } catch (err) {
    console.error(err);
  } finally {
    clearTimeout(timer);
    if (seq === state.diffSeq) dom.diffLoading.classList.add("hidden");
  }
}

// ============================================================================
// Render Pipeline (NOC View)
// ============================================================================
function renderAll() {
  const data = state.simData;
  if (!data) return;
  dom.healthyOptBadge.classList.toggle("hidden", data.has_fault || state.modelId === "no_action");
  renderCurrentMaps();
  renderDetectorDiagnostics();
  renderKPIs();
  renderPpoMiniCurve();
  renderHybridMiniCurve();
  renderPpoTrace();
  renderRfCellsPanel();
}

function renderCurrentMaps() {
  if (state.mapMode === "diff" && state.diffLeftData && state.diffRightData) {
    renderRfMapInto(dom.rfMapLeft, "left", state.diffLeftData, false, dom.diffTooltip, dom.diffStage);
    renderRfMapInto(dom.rfMapRight, "right", state.diffRightData, false, dom.diffTooltip, dom.diffStage);
    renderDiffHeaders();
    renderLegend(state.diffRightData);
  } else if (state.simData) {
    renderRfMapInto(dom.rfMap, "main", state.simData, state.peekingBefore, dom.ueTooltip, dom.mapStage);
    renderLegend(state.simData);
  }
}

function renderDiffHeaders() {
  const L = state.diffLeftData;
  const R = state.diffRightData;
  const qosDiff = R.summary.after.qos_outage_pct - L.summary.after.qos_outage_pct;
  const sign = qosDiff > 0 ? "+" : "";
  const diffCls = Math.abs(qosDiff) < 0.05 ? "delta-neutral" : qosDiff < 0 ? "delta-good" : "delta-bad";

  dom.diffLeftMetrics.innerHTML = `
    <span class="diff-chip">QoS <strong>${L.summary.after.qos_outage_pct.toFixed(1)}%</strong></span>
    <span class="diff-chip">★ <strong>+${L.counts.rescued}</strong></span>
    <span class="diff-chip">SINR <strong>${L.summary.after.mean_sinr_db.toFixed(1)} dB</strong></span>
    <span class="diff-chip">${L.n_evaluations} ev</span>
  `;
  dom.diffRightMetrics.innerHTML = `
    <span class="diff-chip">QoS <strong>${R.summary.after.qos_outage_pct.toFixed(1)}%</strong></span>
    <span class="kpi-delta ${diffCls}">${sign}${qosDiff.toFixed(1)} pt vs A</span>
    <span class="diff-chip">★ <strong>+${R.counts.rescued}</strong></span>
    <span class="diff-chip">${R.n_evaluations} ev</span>
  `;
}

function renderDetectorDiagnostics() {
  const det = state.simData?.detector;
  if (!det) return;
  dom.detMsLabel.textContent = `${det.detector_ms.toFixed(1)} ms`;
  if (det.control_mask_exact) {
    dom.detExactPill.textContent = "Mask Exact";
    dom.detExactPill.className = "eval-pill pill-good";
  } else {
    dom.detExactPill.textContent = `FA:${det.n_false_alarms} Miss:${det.n_missed}`;
    dom.detExactPill.className = "eval-pill pill-warn";
  }

  const shortTag = { healthy: "OK", failed: "FAIL", partial: "PART", degraded_neighbor: "DEG" };
  dom.detGrid.innerHTML = "";
  for (let i = 0; i < 9; i++) {
    const p = det.pred_classes[i];
    const t = det.true_classes[i];
    const ctrlMatch = det.control_mask[i] === det.true_control_mask[i];
    const div = document.createElement("div");
    const cls = p === "failed" ? "det-failed" : p === "partial" ? "det-partial" : p === "degraded_neighbor" ? "det-degraded" : "";
    div.className = `det-cell ${cls}${ctrlMatch ? "" : " det-mismatch"}`;
    div.title = `S${Math.floor(i / 3)}_C${i % 3}: True=${t}, Detector v3=${p}`;
    div.innerHTML = `<span>S${Math.floor(i / 3)}C${i % 3}</span><span>${shortTag[p] || p}</span>`;
    dom.detGrid.appendChild(div);
  }
}

function renderLegend(data) {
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
      <div class="mini-hint">Click sector wedge to toggle fault · Click tower ▲ for full-site</div>
    `;
  } else if (state.overlay === "sinr") {
    const pct = ((3 - -6) / 30) * 100;
    dom.mapFooter.innerHTML = `
      <div class="colorbar-wrap">
        <span class="mini-label">SINR (dB)</span>
        <div class="colorbar-bar" style="background: linear-gradient(90deg, #e11d48 0%, #f59e0b 32%, #38bdf8 62%, #10b981 100%);">
          <div class="colorbar-thresh" style="left:${pct.toFixed(1)}%"></div>
        </div>
        <div class="colorbar-labels"><span>−6 dB</span><span><strong>3 dB QoS</strong></span><span>+24 dB</span></div>
      </div>`;
  } else if (state.overlay === "rsrp") {
    const pct = ((-100 - -115) / 50) * 100;
    dom.mapFooter.innerHTML = `
      <div class="colorbar-wrap">
        <span class="mini-label">RSRP (dBm)</span>
        <div class="colorbar-bar" style="background: linear-gradient(90deg, #e11d48 0%, #f59e0b 32%, #38bdf8 62%, #10b981 100%);">
          <div class="colorbar-thresh" style="left:${pct.toFixed(1)}%"></div>
        </div>
        <div class="colorbar-labels"><span>−115 dBm</span><span><strong>−100 dBm QoS</strong></span><span>−65 dBm</span></div>
      </div>`;
  } else {
    dom.mapFooter.innerHTML = `
      <div class="legend-items">
        ${state.meta.cell_names.map((n, i) => `<span class="legend-item"><span class="swatch-dot" style="background:${CELL_COLORS[i]}"></span>${n.replace("Site", "S").replace("_Sec", "·C")}</span>`).join("")}
      </div>`;
  }
}

function showUeTooltip(evt, ue, tooltipEl, containerEl) {
  const dSinr = ue.after.sinr_db - ue.before.sinr_db;
  const dRsrp = ue.after.rsrp_dbm - ue.before.rsrp_dbm;
  const dTp = ue.after.tp_mbps - ue.before.tp_mbps;
  const fmtD = (v) => `<span style="color:${v > 0.05 ? "var(--emerald)" : v < -0.05 ? "var(--crimson)" : "var(--text-dim)"}">(${v > 0 ? "+" : ""}${v.toFixed(1)})</span>`;
  tooltipEl.innerHTML = `
    <div class="tt-head">
      <span class="tt-id">UE #${ue.id} · (${ue.x.toFixed(0)}m, ${ue.y.toFixed(0)}m)</span>
      <span class="tt-badge ${ue.status}">${ue.status}</span>
    </div>
    <div class="tt-row"><span class="tt-row-label">Serving</span><span>${ue.before.serving_name.replace("Site", "S").replace("_Sec", "·C")} → <strong>${ue.after.serving_name.replace("Site", "S").replace("_Sec", "·C")}</strong>${ue.handed_over ? `<span class="tt-ho">HO</span>` : ""}</span></div>
    <div class="tt-row"><span class="tt-row-label">SINR (≥3 dB)</span><span>${ue.before.sinr_db.toFixed(1)} → <strong>${ue.after.sinr_db.toFixed(1)}</strong> ${fmtD(dSinr)}</span></div>
    <div class="tt-row"><span class="tt-row-label">RSRP (≥−100)</span><span>${ue.before.rsrp_dbm.toFixed(1)} → <strong>${ue.after.rsrp_dbm.toFixed(1)}</strong> ${fmtD(dRsrp)}</span></div>
    <div class="tt-row"><span class="tt-row-label">Throughput</span><span>${ue.before.tp_mbps.toFixed(2)} → <strong>${ue.after.tp_mbps.toFixed(2)} Mbps</strong> ${fmtD(dTp)}</span></div>
  `;
  tooltipEl.classList.remove("hidden");
  positionTooltip(evt, tooltipEl, containerEl);
}

function positionTooltip(evt, tooltipEl, containerEl) {
  const rect = containerEl.getBoundingClientRect();
  let left = evt.clientX - rect.left + 14;
  let top = evt.clientY - rect.top - 12;
  if (left + 252 > rect.width - 8) left = evt.clientX - rect.left - 262;
  if (top + 148 > rect.height - 8) top = rect.height - 156;
  if (top < 8) top = 8;
  tooltipEl.style.left = `${left}px`;
  tooltipEl.style.top = `${top}px`;
}

function setDeltaBadge(el, delta, lowerIsBetter, unit = "") {
  el.textContent = `${delta > 0 ? "+" : ""}${delta.toFixed(2)}${unit}`;
  el.classList.remove("delta-good", "delta-bad", "delta-neutral");
  if (Math.abs(delta) < 0.01) el.classList.add("delta-neutral");
  else el.classList.add((lowerIsBetter ? delta < 0 : delta > 0) ? "delta-good" : "delta-bad");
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

function renderPpoMiniCurve() {
  const curve = state.simData?.ppo_curve;
  if (!curve || state.modelId !== "ppo_v3") { dom.ppoMiniCurve.innerHTML = ""; return; }
  const activeBudget = state.meta.ppo_budgets[state.ppoBudgetIndex];
  dom.ppoMiniCurve.innerHTML = "";
  curve.forEach((pt, idx) => {
    const div = document.createElement("div");
    div.className = `curve-chip${pt.budget === activeBudget ? " active" : ""}`;
    div.innerHTML = `<span class="cc-b">${pt.budget}ev</span><span class="cc-v">${pt.qos_outage_pct.toFixed(1)}%</span>`;
    div.addEventListener("click", () => {
      stopPpoPlay();
      state.ppoBudgetIndex = idx;
      state.ppoStep = null;
      dom.ppoSlider.value = String(idx);
      syncPpoSliderUI();
      runActiveMode();
    });
    dom.ppoMiniCurve.appendChild(div);
  });
}

function renderHybridMiniCurve() {
  const curve = state.simData?.hybrid_curve;
  if (!curve || state.modelId !== "hybrid") { dom.hybridMiniCurve.innerHTML = ""; return; }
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
      runActiveMode();
    });
    dom.hybridMiniCurve.appendChild(div);
  });
}

function renderPpoTrace() {
  const trace = state.simData?.ppo_trace;
  const activeBudget = state.meta.ppo_budgets[state.ppoBudgetIndex];
  if (!trace || state.modelId !== "ppo_v3" || activeBudget !== 6) {
    dom.ppoTraceBox.classList.add("hidden");
    return;
  }
  dom.ppoTraceBox.classList.remove("hidden");
  dom.btnPpoBest.classList.toggle("active", state.ppoStep === null);
  dom.ppoTraceSteps.innerHTML = "";
  for (const st of trace) {
    const isSelected = state.ppoStep === st.step || (state.ppoStep === null && st.is_best);
    const div = document.createElement("button");
    div.type = "button";
    div.className = `trace-step${st.is_best ? " best" : ""}${isSelected ? " selected" : ""}`;
    div.innerHTML = `<span class="ts-k">${st.step === 0 ? "Init" : `S${st.step}`}${st.is_best ? "★" : ""}</span><span class="ts-v">${st.qos_outage_pct.toFixed(1)}%</span>`;
    div.addEventListener("click", () => {
      stopPpoPlay();
      state.ppoStep = st.step;
      runActiveMode();
    });
    dom.ppoTraceSteps.appendChild(div);
  }
}

function renderRfCellsPanel() {
  const data = state.simData;
  if (!data) return;
  dom.rfCellsList.innerHTML = "";
  const isManual = state.modelId === "manual";

  if (isManual) {
    // Interactive per-cell Tilt buttons + Tx Power slider!
    for (const c of data.cells) {
      const card = document.createElement("div");
      card.className = `rf-manual-card${c.fault_state === "failed" ? " row-failed" : c.fault_state === "partial" ? " row-partial" : ""}`;
      card.addEventListener("mouseenter", () => setHighlightedCell(c.cell_idx));
      card.addEventListener("mouseleave", () => setHighlightedCell(null));

      const top = document.createElement("div");
      top.className = "rmc-top";
      top.innerHTML = `
        <span class="rf-cell-name">
          <span class="cell-color-dot" style="background:${CELL_COLORS[c.cell_idx]}"></span>
          ${c.cell_name.replace("Site", "S").replace("_Sec", "·C")}
        </span>
        <span class="rf-load">${c.load_after} UEs · ${c.fault_state === "failed" ? "--" : `${c.mean_sinr_after.toFixed(1)} dB`}</span>
      `;
      card.appendChild(top);

      if (c.fault_state === "failed") {
        const tag = document.createElement("div");
        tag.className = "rf-fault-tag";
        tag.textContent = "FAILED (−100 dBm) · Click cell on map to restore";
        card.appendChild(tag);
      } else if (c.fault_state === "partial") {
        const tag = document.createElement("div");
        tag.className = "rf-partial-tag";
        tag.textContent = `PARTIAL FAULT (${c.power_after.toFixed(0)} dBm locked) · Click map to restore`;
        card.appendChild(tag);
      } else {
        const controls = document.createElement("div");
        controls.className = "rmc-controls";

        // Tilt selector row
        const tiltRow = document.createElement("div");
        tiltRow.className = "rmc-tilt-row";
        tiltRow.innerHTML = `<span class="mini-label">Tilt</span>`;
        const pills = document.createElement("div");
        pills.className = "tilt-pills";
        for (const tVal of state.meta.tilt_levels) {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = `tilt-pill${Math.abs(state.manualTilts[c.cell_idx] - tVal) < 0.1 ? " active" : ""}`;
          btn.textContent = `${tVal}°`;
          btn.addEventListener("click", () => {
            state.manualTilts[c.cell_idx] = tVal;
            runActiveMode();
          });
          pills.appendChild(btn);
        }
        tiltRow.appendChild(pills);
        controls.appendChild(tiltRow);

        // Power slider row
        const powRow = document.createElement("div");
        powRow.className = "rmc-power-row";
        const lbl = document.createElement("span");
        lbl.className = "mini-label";
        lbl.textContent = "Tx";
        const slider = document.createElement("input");
        slider.type = "range";
        slider.className = "rmc-power-slider";
        slider.min = String(state.meta.power_min_dbm);
        slider.max = String(state.meta.power_max_dbm);
        slider.step = "0.5";
        slider.value = String(state.manualPowers[c.cell_idx]);
        const valSpan = document.createElement("span");
        valSpan.className = "rmc-power-val";
        valSpan.textContent = `${Number(state.manualPowers[c.cell_idx]).toFixed(1)} dBm`;

        slider.addEventListener("input", () => {
          const v = Number(slider.value);
          state.manualPowers[c.cell_idx] = v;
          valSpan.textContent = `${v.toFixed(1)} dBm`;
          runActiveMode();
        });

        powRow.appendChild(lbl);
        powRow.appendChild(slider);
        powRow.appendChild(valSpan);
        controls.appendChild(powRow);

        card.appendChild(controls);
      }

      dom.rfCellsList.appendChild(card);
    }
    return;
  }

  // Read-only RF telemetry table (clicking a row toggles fault on that cell)
  for (const c of data.cells) {
    const row = document.createElement("div");
    row.className = `rf-cell-row${c.fault_state === "failed" ? " row-failed" : c.fault_state === "partial" ? " row-partial" : ""}`;
    const dTilt = c.tilt_after - c.tilt_before;
    const dPow = c.power_after - c.power_before;
    const tiltCls = dTilt < -0.1 ? "rf-uptilt" : dTilt > 0.1 ? "rf-downtilt" : "";
    const powCls = Math.abs(dPow) > 0.2 ? "rf-changed" : "";
    const tiltArrow = dTilt < -0.1 ? "▲" : dTilt > 0.1 ? "▼" : "·";

    const paramHtml =
      c.fault_state === "failed"
        ? `<span class="rf-fault-tag">FAILED (−100 dBm)</span>`
        : c.fault_state === "partial"
          ? `<span class="rf-partial-tag">PARTIAL (${c.power_after.toFixed(0)} dBm)</span>`
          : `<div class="rf-param-col"><span class="${tiltCls}">${tiltArrow} ${c.tilt_before.toFixed(0)}° → ${c.tilt_after.toFixed(0)}°</span><span class="${powCls}">${c.power_before.toFixed(0)} → ${c.power_after.toFixed(1)} dBm</span></div>`;

    const loadDelta = c.load_after - c.load_before;
    row.innerHTML = `
      <span class="rf-cell-name"><span class="cell-color-dot" style="background:${CELL_COLORS[c.cell_idx]}"></span>${c.cell_name.replace("Site", "S").replace("_Sec", "·C")}</span>
      ${paramHtml}
      <span class="rf-load">${c.load_after} UEs (${loadDelta > 0 ? `+${loadDelta}` : loadDelta})</span>
      <span class="rf-load">${c.fault_state === "failed" ? "--" : `${c.mean_sinr_after.toFixed(1)}dB`}</span>
    `;
    row.addEventListener("mouseenter", () => setHighlightedCell(c.cell_idx));
    row.addEventListener("mouseleave", () => setHighlightedCell(null));
    row.addEventListener("click", () => handleCellClick(c.cell_idx));
    dom.rfCellsList.appendChild(row);
  }
}

// ============================================================================
// TAB 2: Frozen Benchmark Explorer (Pure SVG Interactive Charts + Tables)
// ============================================================================
async function loadAndRenderBenchmarks() {
  if (!state.benchmarks) {
    const res = await fetch("/api/benchmarks");
    if (!res.ok) return;
    state.benchmarks = await res.json();
  }
  renderBenchmarks();
}

function renderBenchmarks() {
  const B = state.benchmarks;
  const otype = state.benchOutageType;

  // 1. Horizontal Bar Chart: Final Comparison
  const niceNames = {
    no_action: "No Action",
    max_power: "Max Power (48 dBm)",
    greedy_tilt: "Greedy Tilt",
    random_search_2000: "Random Search (2,000)",
    simulated_annealing_2000: "Simulated Annealing (2,000)",
    ppo_v3_last: "PPO v3 Last Step (6)",
    ppo_v3_best5: "PPO v3 Best-of-5 (6)",
    hybrid_26: "Hybrid PPO+SA (26)",
    hybrid_51: "Hybrid PPO+SA (51)",
    hybrid_96: "Hybrid PPO+SA (96)",
    hybrid_206: "Hybrid PPO+SA (206)",
  };
  const barColors = {
    no_action: "#64748b",
    max_power: "#f43f5e",
    greedy_tilt: "#f59e0b",
    random_search_2000: "#38bdf8",
    simulated_annealing_2000: "#a78bfa",
    ppo_v3_last: "#0ea5e9",
    ppo_v3_best5: "#10b981",
    hybrid_26: "#34d399",
    hybrid_51: "#10b981",
    hybrid_96: "#059669",
    hybrid_206: "#047857",
  };
  const compRows = B.comparison.filter((r) => r.outage_type === otype);
  const maxVal = Math.max(40, ...compRows.map((r) => r.mean + r.std));
  const rowH = 26;
  const padL = 185;
  const padR = 72;
  const svgW = 560;
  const svgH = compRows.length * rowH + 34;

  let barsSvg = `<svg class="bench-svg" viewBox="0 0 ${svgW} ${svgH}">`;
  for (let tick = 0; tick <= 40; tick += 10) {
    const x = padL + (tick / maxVal) * (svgW - padL - padR);
    barsSvg += `<line x1="${x}" y1="8" x2="${x}" y2="${svgH - 22}" stroke="var(--grid-line)" />`;
    barsSvg += `<text x="${x}" y="${svgH - 6}" text-anchor="middle" fill="var(--text-dim)" font-family="var(--font-mono)" font-size="10">${tick}%</text>`;
  }
  compRows.forEach((r, idx) => {
    const y = 12 + idx * rowH;
    const w = (r.mean / maxVal) * (svgW - padL - padR);
    const col = barColors[r.method] || "#38bdf8";
    barsSvg += `<text x="${padL - 8}" y="${y + 13}" text-anchor="end" fill="var(--text)" font-size="11" font-weight="600">${niceNames[r.method] || r.method}</text>`;
    barsSvg += `<rect x="${padL}" y="${y + 2}" width="${w.toFixed(1)}" height="16" rx="4" fill="${col}" fill-opacity="0.88"><title>${niceNames[r.method] || r.method}: ${r.mean.toFixed(2)} ± ${r.std.toFixed(2)}%</title></rect>`;
    barsSvg += `<text x="${(padL + w + 6).toFixed(1)}" y="${y + 13}" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="10.5">${r.mean.toFixed(2)} ± ${r.std.toFixed(2)}%</text>`;
  });
  barsSvg += `</svg>`;
  dom.chartComparison.innerHTML = barsSvg;

  // Bootstrap table
  const bootRows = B.bootstrap.filter((r) => r.outage_type === otype);
  dom.tableBootstrap.innerHTML = `
    <table class="bench-table">
      <thead><tr><th>Method</th><th>vs Comparator</th><th>Diff (pp)</th><th>95% CI</th></tr></thead>
      <tbody>
        ${bootRows
          .map((r) => {
            const cls = r.mean_diff_pp < 0 ? "color:var(--emerald)" : r.ci95_low_pp > 0 ? "color:var(--crimson)" : "color:var(--text-muted)";
            return `<tr><td>${niceNames[r.method] || r.method}</td><td>${niceNames[r.comparator] || r.comparator}</td><td style="${cls};font-weight:700">${r.mean_diff_pp > 0 ? "+" : ""}${r.mean_diff_pp.toFixed(2)}</td><td>[${r.ci95_low_pp.toFixed(2)}, ${r.ci95_high_pp.toFixed(2)}]</td></tr>`;
          })
          .join("")}
      </tbody>
    </table>
  `;

  // 2. Log-Scale Budget Curve SVG
  const bRows = B.budget_curve.filter((r) => r.outage_type === otype);
  const seriesColors = {
    random_search: "#38bdf8",
    coordinate_descent: "#f59e0b",
    simulated_annealing: "#a78bfa",
    hybrid_ppo_v3_sa: "#10b981",
    ppo_v3_best5: "#10b981",
  };
  const seriesLabels = {
    random_search: "Random Search",
    coordinate_descent: "Coord. Descent",
    simulated_annealing: "Sim. Annealing",
    hybrid_ppo_v3_sa: "Hybrid (PPO+SA)",
  };
  const byMethod = new Map();
  for (const r of bRows) {
    const key = r.method === "ppo_v3_best5" ? "hybrid_ppo_v3_sa" : r.method;
    if (!byMethod.has(key)) byMethod.set(key, []);
    byMethod.get(key).push(r);
  }
  const cw = 560;
  const ch = 260;
  const mL = 44; const mR = 16; const mT = 22; const mB = 42;
  const logMin = Math.log10(4); const logMax = Math.log10(2600);
  const sx = (b) => mL + ((Math.log10(b) - logMin) / (logMax - logMin)) * (cw - mL - mR);
  const sy = (q) => mT + (1 - Math.max(0, Math.min(40, q)) / 40) * (ch - mT - mB);

  let budSvg = `<svg class="bench-svg" viewBox="0 0 ${cw} ${ch}">`;
  for (const q of [0, 10, 20, 30, 40]) {
    budSvg += `<line x1="${mL}" y1="${sy(q)}" x2="${cw - mR}" y2="${sy(q)}" stroke="var(--grid-line)" />`;
    budSvg += `<text x="${mL - 6}" y="${sy(q) + 3}" text-anchor="end" fill="var(--text-dim)" font-family="var(--font-mono)" font-size="10">${q}%</text>`;
  }
  for (const b of [5, 10, 25, 50, 100, 200, 500, 2000]) {
    budSvg += `<line x1="${sx(b)}" y1="${mT}" x2="${sx(b)}" y2="${ch - mB}" stroke="var(--grid-line)" />`;
    budSvg += `<text x="${sx(b)}" y="${ch - mB + 14}" text-anchor="middle" fill="var(--text-dim)" font-family="var(--font-mono)" font-size="9.5">${b}</text>`;
  }
  budSvg += `<text x="${(mL + cw - mR) / 2}" y="${ch - 6}" text-anchor="middle" fill="var(--text-muted)" font-size="10.5">Network Evaluations (log scale)</text>`;

  for (const [m, pts] of byMethod.entries()) {
    const sorted = [...pts].sort((a, b) => a.budget - b.budget);
    const col = seriesColors[m] || "#38bdf8";
    const poly = sorted.map((p) => `${sx(p.budget).toFixed(1)},${sy(p.qos_outage_pct).toFixed(1)}`).join(" ");
    budSvg += `<polyline points="${poly}" fill="none" stroke="${col}" stroke-width="${m === "hybrid_ppo_v3_sa" ? 2.8 : 2}" />`;
    for (const p of sorted) {
      const isPpo6 = p.budget === 6;
      budSvg += `<circle cx="${sx(p.budget).toFixed(1)}" cy="${sy(p.qos_outage_pct).toFixed(1)}" r="${isPpo6 ? 5 : 3.5}" fill="${col}" stroke="var(--surface)" stroke-width="1.2"><title>${seriesLabels[m] || m} @ ${p.budget} evals: ${p.qos_outage_pct.toFixed(2)}% QoS outage</title></circle>`;
    }
  }
  // Inline legend
  let lx = mL + 6;
  for (const [m, lbl] of Object.entries(seriesLabels)) {
    budSvg += `<rect x="${lx}" y="4" width="9" height="9" rx="2" fill="${seriesColors[m]}" />`;
    budSvg += `<text x="${lx + 13}" y="12" fill="var(--text-muted)" font-size="10.5" font-weight="600">${lbl}</text>`;
    lx += 126;
  }
  budSvg += `</svg>`;
  dom.chartBudget.innerHTML = budSvg;

  // 3. Closed-Loop + Detector v3 tables
  dom.benchClosedLoop.innerHTML = `
    <table class="bench-table">
      <thead><tr><th>Outage</th><th>Oracle QoS</th><th>Detected QoS</th><th>Gap</th><th>Ctrl Exact</th></tr></thead>
      <tbody>
        ${B.closed_loop
          .map(
            (r) =>
              `<tr><td>${r.outage_type}</td><td>${r.oracle_qos_mean.toFixed(2)} ± ${r.oracle_qos_std.toFixed(2)}%</td><td>${r.detected_qos_mean.toFixed(2)} ± ${r.detected_qos_std.toFixed(2)}%</td><td style="color:var(--emerald);font-weight:700">${r.qos_gap_pct > 0 ? "+" : ""}${r.qos_gap_pct.toFixed(2)} pt</td><td><strong>${r.control_exact_pct.toFixed(1)}%</strong></td></tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;

  const detRf = B.detector_val.filter((r) => r.model === "random_forest");
  dom.benchDetectorVal.innerHTML = `
    <table class="bench-table">
      <thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr></thead>
      <tbody>
        ${detRf
          .map(
            (r) =>
              `<tr><td><strong>${r.class}</strong></td><td>${Number(r.precision).toFixed(3)}</td><td>${Number(r.recall).toFixed(3)}</td><td style="color:var(--accent);font-weight:700">${Number(r.f1).toFixed(3)}</td><td>${r.support}</td></tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;

  // 4. Stress tests & Ablation
  const stressPpo = B.stress.filter((r) => r.method === "ppo_v3_best5" && (r.outage_type === otype || r.stress === "double_cell"));
  dom.benchStress.innerHTML = `
    <table class="bench-table">
      <thead><tr><th>Stress Axis</th><th>Setting</th><th>PPO v3 QoS</th><th>Gain vs No-Act</th></tr></thead>
      <tbody>
        ${stressPpo
          .map(
            (r) =>
              `<tr><td>${r.stress}</td><td>${r.setting}</td><td><strong>${Number(r.qos_mean).toFixed(2)}%</strong></td><td style="color:var(--emerald);font-weight:700">−${Number(r.qos_gain_vs_no_action).toFixed(2)} pt</td></tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;

  const ablRows = B.ablation.filter((r) => r.outage_type === otype);
  dom.benchAblation.innerHTML = `
    <table class="bench-table">
      <thead><tr><th>Arm</th><th>Setting</th><th>QoS Outage</th><th>Throughput</th></tr></thead>
      <tbody>
        ${ablRows
          .map(
            (r) =>
              `<tr><td><strong>${r.arm}</strong></td><td>${r.setting}</td><td>${Number(r.qos_outage_pct_mean).toFixed(2)} ± ${Number(r.qos_outage_pct_std).toFixed(2)}%</td><td>${Number(r.throughput_mbps_mean).toFixed(1)} Mbps</td></tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;

  // 5. Official Figures Gallery
  dom.benchFigures.innerHTML = "";
  const priorityFigs = B.figures.filter((f) => f.startsWith("final_") || f.includes("detector_v3") || f.includes("ablation") || f.includes("learning_curve_ppo_v3"));
  for (const fname of priorityFigs) {
    const card = document.createElement("div");
    card.className = "fig-thumb";
    card.innerHTML = `<img src="/api/figures/${encodeURIComponent(fname)}" alt="${fname}" loading="lazy" /><div class="fig-thumb-cap">${fname}</div>`;
    card.addEventListener("click", () => {
      dom.figModalTitle.textContent = `results/figures/${fname}`;
      dom.figModalImg.src = `/api/figures/${encodeURIComponent(fname)}`;
      dom.figModal.classList.remove("hidden");
    });
    dom.benchFigures.appendChild(card);
  }
}

init().catch((err) => {
  console.error("Failed to initialize 5G SON NOC GUI:", err);
  dom.modelInsightText.textContent = `Initialization error: ${err.message}`;
});
