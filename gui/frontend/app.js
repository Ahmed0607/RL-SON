/**
 * RL·SON — 5G Self-Healing SON Interactive NOC Workspace
 * Strictly implements Obsidian Flat Bento + 5-Palette × 2-Mode Theme Engine
 * with zero third-party chart libraries and 100% preserved simulation features.
 */

import { loadStaticBundle, runLiveBenchmarksOffline, simulateOffline } from "./rf_engine.js";

const SVG_NS = "http://www.w3.org/2000/svg";

const CELL_COLORS = [
  "#38bdf8", "#0284c7", "#7dd3fc", // Site 0
  "#a78bfa", "#7c3aed", "#c4b5fd", // Site 1
  "#fb923c", "#ea580c", "#fdba74", // Site 2
];

// 5 Curated Palettes from Spec Section 3.2 & 5.4
const PALETTES = [
  {
    id: "monochrome",
    name: "Monochrome",
    desc: "Flat Swiss Studio · Zero Glow",
    dark: { bg: "#09090b", surf: "#0e0e11", elev: "#141418", brand: "#ffffff" },
    light: { bg: "#fafafa", surf: "#ffffff", elev: "#f4f4f5", brand: "#09090b" },
  },
  {
    id: "emerald",
    name: "Luminous Emerald",
    desc: "Mint-Jade & Glass Depth",
    dark: { bg: "#090a0d", surf: "#111318", elev: "#171a22", brand: "#10b981" },
    light: { bg: "#f5f6f8", surf: "#ffffff", elev: "#f8f9fb", brand: "#10b981" },
  },
  {
    id: "cobalt",
    name: "Cobalt Studio",
    desc: "Deep Slate & Royal Blue",
    dark: { bg: "#080b12", surf: "#0e131f", elev: "#141b2b", brand: "#3b82f6" },
    light: { bg: "#f5f7fc", surf: "#ffffff", elev: "#eef2fa", brand: "#2563eb" },
  },
  {
    id: "terracotta",
    name: "Warm Espresso",
    desc: "Stone & Burnt Copper",
    dark: { bg: "#0e0b09", surf: "#16120f", elev: "#1f1915", brand: "#e07232" },
    light: { bg: "#faf7f2", surf: "#ffffff", elev: "#f3ede4", brand: "#c2571a" },
  },
  {
    id: "crimson",
    name: "Midnight Crimson",
    desc: "Editorial Obsidian & Ruby",
    dark: { bg: "#0a090b", surf: "#110f13", elev: "#18151b", brand: "#f43f5e" },
    light: { bg: "#faf9fb", surf: "#ffffff", elev: "#f4f1f6", brand: "#e11d48" },
  },
];

// Lightweight English / Arabic (Zain RTL) dictionary
const I18N = {
  en: {
    brandCaption: "5G Self-Healing SON",
    tabNoc: "Live NOC",
    tabBench: "Benchmarks",
    secFault: "1. Fault Scenario",
    btnReset: "Reset",
    presetHealthy: "Healthy",
    presetSingle: "Single",
    presetSite: "Full Site",
    presetDouble: "Double",
    presetPartial: "−20 dB",
    lblMapClick: "Map Click",
    secDetector: "2. Detector v3 & RF Env",
    lblMask: "Mask",
    lblNoise: "Noise",
    lblDensity: "UEs",
    secController: "3. Healing Controller",
    lblSeed: "Agent Seed",
    lblNote: "RF Engineering Note",
    st1: "Healthy",
    st2: "Outage",
    st3: "Detect",
    st4: "Self-Heal",
    btnNext: "Next →",
    lblLayout: "Layout",
    lblLive: "Live",
    pulseController: "Controller",
    pulseFault: "Scenario",
    lblHealthScore: "QoS Health",
    kpiQos: "QoS Outage %",
    kpiRescued: "Rescued UEs",
    kpiSinr: "Mean SINR",
    kpiTp: "Total Throughput",
    mapTitle: "5G Urban RF Topography & Sector Beams",
    modeSingle: "Single Map",
    modeDiff: "Side-by-Side Diff",
    gaugeTitle: "QoS Coverage Index",
    allocTitle: "UE State Breakdown",
    rfDeckTitle: "9-Cell Antenna Tilt & Transmit Power Deck",
    benchTitle: "Frozen Benchmarks",
  },
  ar: {
    brandCaption: "شبكة 5G ذاتية المعالجة",
    tabNoc: "غرفة العمليات",
    tabBench: "المقارنات المرجعية",
    secFault: "١. سيناريو العطل",
    btnReset: "إعادة ضبط",
    presetHealthy: "سليم",
    presetSingle: "قطاع مفرد",
    presetSite: "موقع كامل",
    presetDouble: "عطل مزدوج",
    presetPartial: "هبوط −20 dB",
    lblMapClick: "نقرة الخريطة",
    secDetector: "٢. كاشف الأعطال والبيئة",
    lblMask: "القناع",
    lblNoise: "الضوضاء",
    lblDensity: "المستخدمون",
    secController: "٣. وحدة التحكم بالمعالجة",
    lblSeed: "بذرة النموذج",
    lblNote: "ملاحظة هندسية",
    st1: "سليم",
    st2: "عطل",
    st3: "كشف",
    st4: "معالجة",
    btnNext: "التالي ←",
    lblLayout: "التوزيع",
    lblLive: "مباشر",
    pulseController: "المتحكم",
    pulseFault: "السيناريو",
    lblHealthScore: "جودة التغطية",
    kpiQos: "نسبة انقطاع QoS",
    kpiRescued: "مستخدمون مُنقَذون",
    kpiSinr: "متوسط SINR",
    kpiTp: "معدل نقل البيانات",
    mapTitle: "خريطة التغطية والأشعة الراديوية لشبكة 5G",
    modeSingle: "خريطة واحدة",
    modeDiff: "مقارنة جنباً لجنب",
    gaugeTitle: "مؤشر تغطية QoS",
    allocTitle: "توزيع حالة المستخدمين",
    rfDeckTitle: "لوحة ميل الهوائي وقدرة الإرسال (٩ خلايا)",
    benchTitle: "النتائج المرجعية المعتمدة",
  },
};

function loadPref(key, fallback) {
  try {
    const v = localStorage.getItem(key);
    return v !== null ? v : fallback;
  } catch {
    return fallback;
  }
}
function savePref(key, val) {
  try {
    localStorage.setItem(key, String(val));
  } catch {
    /* ignore */
  }
}

const state = {
  // Appearance & Shell
  palette: loadPref("son.palette", "monochrome"),
  theme: loadPref("son.theme", "dark"),
  fontScale: loadPref("son.fontScale", "default"),
  lang: loadPref("son.lang", "en"),
  reduceMotion: loadPref("son.reduceMotion", "false") === "true",
  sidebarCollapsed: false,
  mobileMenuOpen: false,

  // Simulation
  meta: null,
  activeTab: "noc",
  storyStep: 4,
  layoutSeed: 201,
  cellStates: [
    "healthy", "failed", "healthy",
    "healthy", "healthy", "healthy",
    "healthy", "healthy", "healthy",
  ],
  preset: "single_cell",
  clickMode: "toggle_fail",
  maskSource: "oracle",
  noiseDb: 1.5,
  ueDensityPct: 100,
  modelId: "ppo_v3",
  agentSeed: 42,
  ppoBudgetIndex: 0, // [6, 26, 51, 101, 200] -> 6
  hybridBudgetIndex: 4, // [6, 26, 51, 96, 206, 506, 1030] -> 206
  ppoStep: null,
  ppoPlayTimer: null,
  manualTilts: Array(9).fill(10.0),
  manualPowers: Array(9).fill(40.0),
  mapMode: "single",
  diffLeftModel: "no_action",
  diffRightModel: "ppo_v3",
  overlay: "status",
  showBeams: true,
  showWedges: true,
  showLabels: true,
  showRings: true,
  peekingBefore: false,
  highlightedCell: null,
  simData: null,
  diffLeftData: null,
  diffRightData: null,
  requestSeq: 0,
  diffSeq: 0,
  benchmarks: null,
  benchOutageType: "cell",
  benchMode: "live", // live | frozen
  benchScenarioMode: "custom",
  benchLayoutSeed: 201,
  benchAgentSeed: 42,
  benchPpoBudget: 200,
  benchHybridBudget: 1030,
  benchSelectedMethodId: "ppo_v3_200",
  benchQuadrantFilter: "all",
  benchHeatmapMetric: "qos",
  benchFrontierMetric: "qos",
  benchFrontierHidden: new Set(),
  benchFrontierHoverSeries: null,
  benchFrontierPinnedKey: null,
  liveBenchData: null,
  liveBenchSeq: 0,
  engineMode: "detecting", // live | standalone
  apiBaseUrl: loadPref("son.apiUrl", ""),
};

const dom = {
  appRoot: document.getElementById("app-root"),
  sidebar: document.getElementById("sidebar"),
  sidebarScrim: document.getElementById("sidebar-scrim"),
  btnSidebarCollapse: document.getElementById("btn-sidebar-collapse"),
  btnSidebarExpand: document.getElementById("btn-sidebar-expand"),
  btnMobileMenu: document.getElementById("btn-mobile-menu"),
  wsPillBtns: document.querySelectorAll(".ws-pill-btn"),
  viewNoc: document.getElementById("view-noc"),
  viewBenchmarks: document.getElementById("view-benchmarks"),
  layoutPickerWrap: document.getElementById("layout-picker-wrap"),
  layoutSelect: document.getElementById("layout-select"),
  layoutSplitBadge: document.getElementById("layout-split-badge"),
  themeToggle: document.getElementById("theme-toggle"),
  themeIcon: document.getElementById("theme-icon"),
  sbThemeName: document.getElementById("sb-theme-name"),
  btnOpenSettings: document.getElementById("btn-open-settings"),
  btnOpenSettingsSb: document.getElementById("btn-open-settings-sb"),
  settingsModal: document.getElementById("settings-modal"),
  btnCloseSettings: document.getElementById("btn-close-settings"),
  settingsRailBtns: document.querySelectorAll(".settings-rail-btn"),
  settingsPaneTitle: document.getElementById("settings-pane-title"),
  settingsPaneAppearance: document.getElementById("settings-pane-appearance"),
  settingsPaneAccessibility: document.getElementById("settings-pane-accessibility"),
  settingsPaneEngine: document.getElementById("settings-pane-engine"),
  settingsModeGroup: document.getElementById("settings-mode-group"),
  palettePreviewGrid: document.getElementById("palette-preview-grid"),
  fontScaleGroup: document.getElementById("font-scale-group"),
  langGroup: document.getElementById("lang-group"),
  btnReduceMotion: document.getElementById("btn-reduce-motion"),
  engineModePill: document.getElementById("engine-mode-pill"),
  engineLiveDot: document.getElementById("engine-live-dot"),
  engineModeWord: document.getElementById("engine-mode-word"),
  engineStatusDesc: document.getElementById("engine-status-desc"),
  engineStatusBadge: document.getElementById("engine-status-badge"),
  inputApiUrl: document.getElementById("input-api-url"),
  btnApiConnect: document.getElementById("btn-api-connect"),
  btnApiStandalone: document.getElementById("btn-api-standalone"),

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

  pulseModel: document.getElementById("pulse-model"),
  pulseScenario: document.getElementById("pulse-scenario"),
  pulseUes: document.getElementById("pulse-ues"),
  pulseMaskSrc: document.getElementById("pulse-mask-src"),
  healthTicks: document.getElementById("health-ticks"),
  healthScoreVal: document.getElementById("health-score-val"),

  mapModeGroup: document.getElementById("map-mode-group"),
  overlayGroup: document.getElementById("overlay-group"),
  toggleBeams: document.getElementById("toggle-beams"),
  toggleWedges: document.getElementById("toggle-wedges"),
  toggleLabels: document.getElementById("toggle-labels"),
  toggleRings: document.getElementById("toggle-rings"),
  btnPeekBefore: document.getElementById("btn-peek-before"),
  peekBanner: document.getElementById("peek-banner"),
  mapSingleLayout: document.getElementById("map-single-layout"),
  mapStage: document.getElementById("map-stage"),
  rfMap: document.getElementById("rf-map"),
  mapLoading: document.getElementById("map-loading"),
  loadingText: document.getElementById("loading-text"),
  ueTooltip: document.getElementById("ue-tooltip"),

  qosGaugeSvg: document.getElementById("qos-gauge-svg"),
  gaugeTargetTag: document.getElementById("gauge-target-tag"),
  gaugePctVal: document.getElementById("gauge-pct-val"),
  gaugeServedCount: document.getElementById("gauge-served-count"),
  gaugeStatusSummary: document.getElementById("gauge-status-summary"),
  gaugeDeltaPill: document.getElementById("gauge-delta-pill"),
  allocTotalTag: document.getElementById("alloc-total-tag"),
  ueAllocGrid: document.getElementById("ue-alloc-grid"),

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
  kpiP05After: document.getElementById("kpi-p05-after"),
  kpiP05Delta: document.getElementById("kpi-p05-delta"),
  kpiTpAfter: document.getElementById("kpi-tp-after"),
  kpiTpDelta: document.getElementById("kpi-tp-delta"),
  kpiEvalsCorner: document.getElementById("kpi-evals-corner"),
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

  benchModeBadge: document.getElementById("bench-mode-badge"),
  benchSubtitle: document.getElementById("bench-subtitle"),
  benchModeToggle: document.getElementById("bench-mode-toggle"),
  benchOutageToggle: document.getElementById("bench-outage-toggle"),
  benchLiveView: document.getElementById("bench-live-view"),
  benchFrozenView: document.getElementById("bench-frozen-view"),
  benchScenarioSelect: document.getElementById("bench-scenario-select"),
  benchLayoutSelect: document.getElementById("bench-layout-select"),
  benchSeedGroup: document.getElementById("bench-seed-group"),
  benchPpoBudgetGroup: document.getElementById("bench-ppo-budget-group"),
  benchHybridBudgetGroup: document.getElementById("bench-hybrid-budget-group"),
  benchLiveMs: document.getElementById("bench-live-ms"),
  benchLiveSkeleton: document.getElementById("bench-live-skeleton"),
  benchLiveContent: document.getElementById("bench-live-content"),
  benchKpiRow: document.getElementById("bench-kpi-row"),
  benchQuadFilter: document.getElementById("bench-quad-filter"),
  benchScatterWrap: document.getElementById("bench-scatter-wrap"),
  benchScatterInspector: document.getElementById("bench-scatter-inspector"),
  wfSummaryBadge: document.getElementById("wf-summary-badge"),
  benchWaterfall: document.getElementById("bench-waterfall"),
  benchFrontierMetric: document.getElementById("bench-frontier-metric"),
  benchFrontierLegend: document.getElementById("bench-frontier-legend"),
  benchFrontierStage: document.getElementById("bench-frontier-stage"),
  benchLiveBudgetSvg: document.getElementById("bench-live-budget-svg"),
  benchFrontierTooltip: document.getElementById("bench-frontier-tooltip"),
  benchFrontierSpotlight: document.getElementById("bench-frontier-spotlight"),
  benchGoalBars: document.getElementById("bench-goal-bars"),
  benchHeatmapMetric: document.getElementById("bench-heatmap-metric"),
  benchHeatmapWrap: document.getElementById("bench-heatmap-wrap"),
  benchHeatmapInspector: document.getElementById("bench-heatmap-inspector"),
  benchHeatmapInsights: document.getElementById("bench-heatmap-insights"),
  benchLiveTable: document.getElementById("bench-live-table"),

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
  toastStack: document.getElementById("toast-stack"),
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
// Theme, Palette, RTL & Sidebar Transform Controller (Spec Sections 3 & 8)
// ============================================================================
function applyPreferences() {
  const root = document.documentElement;
  root.dataset.theme = state.theme;
  root.dataset.palette = state.palette;
  root.dataset.fontScale = state.fontScale;
  root.dataset.reduceMotion = String(state.reduceMotion);
  root.lang = state.lang;
  root.dataset.lang = state.lang;
  root.dir = state.lang === "ar" ? "rtl" : "ltr";

  root.classList.toggle("dark", state.theme === "dark");
  root.classList.toggle("light", state.theme === "light");

  savePref("son.palette", state.palette);
  savePref("son.theme", state.theme);
  savePref("son.fontScale", state.fontScale);
  savePref("son.lang", state.lang);
  savePref("son.reduceMotion", String(state.reduceMotion));

  dom.themeIcon.textContent = state.theme === "dark" ? "☀" : "☾";
  const palObj = PALETTES.find((p) => p.id === state.palette) || PALETTES[0];
  dom.sbThemeName.textContent = `${palObj.name} · ${state.theme === "dark" ? "Dark" : "Light"}`;

  // Sync Settings modal controls
  dom.settingsModeGroup.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.tmode === state.theme));
  dom.fontScaleGroup.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.scale === state.fontScale));
  dom.langGroup.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.lang === state.lang));
  dom.btnReduceMotion.setAttribute("aria-checked", String(state.reduceMotion));

  renderPaletteCards();
  applyI18n();
  applySidebarLayout();
}

function applyI18n() {
  const dict = I18N[state.lang] || I18N.en;
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.dataset.i18n;
    if (dict[key]) el.textContent = dict[key];
  });
}

// Compute sidebar slide-off transform dynamically in JS (avoids Spec Section 8.2 RTL selector bug)
function applySidebarLayout() {
  const isMobile = window.innerWidth <= 1024;
  const isRtl = state.lang === "ar";
  dom.appRoot.classList.toggle("sidebar-collapsed", state.sidebarCollapsed);

  if (isMobile) {
    dom.sidebar.style.transform = state.mobileMenuOpen
      ? "translateX(0)"
      : isRtl ? "translateX(100%)" : "translateX(-100%)";
    dom.sidebarScrim.classList.toggle("hidden", !state.mobileMenuOpen);
    dom.btnSidebarExpand.classList.add("hidden");
  } else {
    dom.sidebarScrim.classList.add("hidden");
    dom.sidebar.style.transform = state.sidebarCollapsed
      ? isRtl ? "translateX(100%)" : "translateX(-100%)"
      : "translateX(0)";
    dom.btnSidebarExpand.classList.toggle("hidden", !state.sidebarCollapsed);
  }
}

function renderPaletteCards() {
  dom.palettePreviewGrid.innerHTML = "";
  for (const p of PALETTES) {
    const sw = state.theme === "dark" ? p.dark : p.light;
    const card = document.createElement("button");
    card.type = "button";
    card.className = `palette-card${state.palette === p.id ? " active" : ""}`;
    card.innerHTML = `
      <div class="pal-mock" style="background:${sw.bg};border:1px solid ${state.theme === "dark" ? "rgba(255,255,255,0.08)" : "rgba(0,0,0,0.08)"}">
        <div class="pal-mock-top">
          <span class="pal-dot" style="background:${sw.brand}"></span>
          <span class="pal-bar" style="background:${sw.brand}"></span>
        </div>
        <div class="pal-rects">
          <div class="pal-rect" style="background:${sw.surf}"></div>
          <div class="pal-rect" style="background:${sw.elev}"></div>
          <div class="pal-rect" style="background:${sw.brand};opacity:0.85"></div>
        </div>
      </div>
      <div>
        <div class="pal-name">${p.name}</div>
        <div class="pal-desc">${p.desc}</div>
      </div>
    `;
    card.addEventListener("click", () => {
      state.palette = p.id;
      applyPreferences();
      showToast(`Palette switched to ${p.name}`);
      if (state.activeTab === "benchmarks" && state.benchmarks) renderBenchmarks();
    });
    dom.palettePreviewGrid.appendChild(card);
  }
}

function showToast(msg) {
  const div = document.createElement("div");
  div.className = "toast-card";
  div.textContent = msg;
  dom.toastStack.appendChild(div);
  setTimeout(() => div.remove(), 2200);
}

// ============================================================================
// Colormaps & Enhanced RF Geometry Helpers
// ============================================================================
const RF_STOPS = [
  [0.0, [239, 68, 68]],
  [0.32, [234, 179, 8]],
  [0.62, [59, 130, 246]],
  [1.0, [34, 197, 94]],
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

// Smooth tapered antenna main-beam radiation lobe (much sleeker than flat pie wedges!)
function taperedLobePath(cx, cy, radius, yawDeg, halfSpreadDeg = 46) {
  const rad0 = (yawDeg * Math.PI) / 180;
  const s = ((yawDeg - halfSpreadDeg) * Math.PI) / 180;
  const e = ((yawDeg + halfSpreadDeg) * Math.PI) / 180;
  const shoulderR = radius * 0.78;
  const x1 = cx + shoulderR * Math.cos(s);
  const y1 = cy + shoulderR * Math.sin(s);
  const tipX = cx + radius * Math.cos(rad0);
  const tipY = cy + radius * Math.sin(rad0);
  const x2 = cx + shoulderR * Math.cos(e);
  const y2 = cy + shoulderR * Math.sin(e);

  const c1s = ((yawDeg - halfSpreadDeg * 0.52) * Math.PI) / 180;
  const c2s = ((yawDeg + halfSpreadDeg * 0.52) * Math.PI) / 180;
  const c1x = cx + radius * 1.03 * Math.cos(c1s);
  const c1y = cy + radius * 1.03 * Math.sin(c1s);
  const c2x = cx + radius * 1.03 * Math.cos(c2s);
  const c2y = cy + radius * 1.03 * Math.sin(c2s);

  return [
    `M ${mapX(cx).toFixed(2)} ${mapY(cy).toFixed(2)}`,
    `L ${mapX(x1).toFixed(2)} ${mapY(y1).toFixed(2)}`,
    `Q ${mapX(c1x).toFixed(2)} ${mapY(c1y).toFixed(2)} ${mapX(tipX).toFixed(2)} ${mapY(tipY).toFixed(2)}`,
    `Q ${mapX(c2x).toFixed(2)} ${mapY(c2y).toFixed(2)} ${mapX(x2).toFixed(2)} ${mapY(y2).toFixed(2)}`,
    "Z",
  ].join(" ");
}

function curvedBeamPath(x1, y1, x2, y2, curveSign = 1) {
  const mx = (x1 + x2) / 2;
  const my = (y1 + y2) / 2;
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len = Math.hypot(dx, dy) || 1;
  const offset = Math.min(18, len * 0.14) * curveSign;
  const cx = mx - (dy / len) * offset;
  const cy = my + (dx / len) * offset;
  return `M ${mapX(x1).toFixed(1)} ${mapY(y1).toFixed(1)} Q ${mapX(cx).toFixed(1)} ${mapY(cy).toFixed(1)} ${mapX(x2).toFixed(1)} ${mapY(y2).toFixed(1)}`;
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

const tiltToRadius = (tiltDeg) => 118 - Math.max(0, Math.min(1, tiltDeg / 20)) * 68;
const powerToOpacity = (p, st) => (st === "failed" ? 0.25 : st === "partial" ? 0.28 : 0.11 + Math.max(0, Math.min(1, (p - 34) / 14)) * 0.26);

// ============================================================================
// Enhanced Architectural RF Map Surface
// ============================================================================
function ensureMapScaffold(svgNode, prefix) {
  if (svgNode.querySelector(`#${prefix}-grid`)) return;
  svgNode.innerHTML = `
    <defs>
      <pattern id="${prefix}-dots" width="20" height="20" patternUnits="userSpaceOnUse">
        <circle cx="10" cy="10" r="0.65" fill="var(--color-slate-700)" fill-opacity="0.45" />
      </pattern>
      <pattern id="${prefix}-hatch-fail" width="6" height="6" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse">
        <line x1="0" y1="0" x2="0" y2="6" stroke="#ef4444" stroke-width="1.6" stroke-opacity="0.65" />
      </pattern>
      <pattern id="${prefix}-hatch-part" width="6" height="6" patternTransform="rotate(-45 0 0)" patternUnits="userSpaceOnUse">
        <line x1="0" y1="0" x2="0" y2="6" stroke="#eab308" stroke-width="1.6" stroke-opacity="0.68" />
      </pattern>
    </defs>
    <g id="${prefix}-grid"></g>
    <g id="${prefix}-rings"></g>
    <g id="${prefix}-lobes"></g>
    <g id="${prefix}-beams"></g>
    <g id="${prefix}-ues"></g>
    <g id="${prefix}-sites"></g>
    <g id="${prefix}-labels"></g>
  `;
  drawGridInto(svgNode.querySelector(`#${prefix}-grid`), svgNode.querySelector(`#${prefix}-rings`), prefix);
}

function drawGridInto(gridLayer, ringsLayer, prefix) {
  gridLayer.innerHTML = "";
  ringsLayer.innerHTML = "";

  // Subtle architectural dot matrix backdrop
  gridLayer.appendChild(
    svgEl("rect", { x: -180, y: -180, width: 360, height: 360, fill: `url(#${prefix}-dots)`, rx: 8 })
  );
  gridLayer.appendChild(
    svgEl("rect", { x: -180, y: -180, width: 360, height: 360, fill: "none", stroke: "var(--app-border)", "stroke-width": 1.1, rx: 8 })
  );

  for (let v = -180; v <= 180; v += 60) {
    const cls = v === 0 ? "grid-axis" : "grid-line";
    gridLayer.appendChild(svgEl("line", { x1: v, y1: -180, x2: v, y2: 180, class: cls }));
    gridLayer.appendChild(svgEl("line", { x1: -180, y1: v, x2: 180, y2: v, class: cls }));
    if (v !== 0 && Math.abs(v) < 180) {
      const tx = svgEl("text", { x: v, y: 193, "text-anchor": "middle", class: "grid-label" });
      tx.textContent = `${v}m`;
      gridLayer.appendChild(tx);
      const ty = svgEl("text", { x: -186, y: mapY(v) + 2.5, "text-anchor": "end", class: "grid-label" });
      ty.textContent = `${v}m`;
      gridLayer.appendChild(ty);
    }
  }

  // Compass markers
  const compass = [
    ["N", 0, -189],
    ["S", 0, 195],
    ["E", 191, 2.5],
    ["W", -191, 2.5],
  ];
  for (const [lbl, x, y] of compass) {
    const t = svgEl("text", { x, y, "text-anchor": "middle", class: "compass-label" });
    t.textContent = lbl;
    gridLayer.appendChild(t);
  }

  // Scale bar (100m reference) bottom-right
  gridLayer.appendChild(svgEl("line", { x1: 72, y1: 170, x2: 172, y2: 170, stroke: "var(--color-slate-500)", "stroke-width": 1.4 }));
  gridLayer.appendChild(svgEl("line", { x1: 72, y1: 167, x2: 72, y2: 173, stroke: "var(--color-slate-500)", "stroke-width": 1.4 }));
  gridLayer.appendChild(svgEl("line", { x1: 172, y1: 167, x2: 172, y2: 173, stroke: "var(--color-slate-500)", "stroke-width": 1.4 }));
  const sbTxt = svgEl("text", { x: 122, y: 165, "text-anchor": "middle", class: "grid-label" });
  sbTxt.textContent = "100 m scale";
  gridLayer.appendChild(sbTxt);

  // Concentric RF range rings (60m, 120m, 180m)
  for (const r of [60, 120, 180]) {
    ringsLayer.appendChild(svgEl("circle", { cx: 0, cy: 0, r, class: "range-ring" }));
  }
}

function renderRfMapInto(svgNode, prefix, data, peek, tooltipEl, containerEl) {
  if (!data) return;
  ensureMapScaffold(svgNode, prefix);

  const layerRings = svgNode.querySelector(`#${prefix}-rings`);
  const layerLobes = svgNode.querySelector(`#${prefix}-lobes`);
  const layerBeams = svgNode.querySelector(`#${prefix}-beams`);
  const layerUes = svgNode.querySelector(`#${prefix}-ues`);
  const layerSites = svgNode.querySelector(`#${prefix}-sites`);
  const layerLabels = svgNode.querySelector(`#${prefix}-labels`);

  layerRings.style.display = state.showRings ? "block" : "none";
  layerLobes.innerHTML = "";
  layerBeams.innerHTML = "";
  layerUes.innerHTML = "";
  layerSites.innerHTML = "";
  layerLabels.innerHTML = "";

  const hatchFail = `url(#${prefix}-hatch-fail)`;
  const hatchPart = `url(#${prefix}-hatch-part)`;
  const sitesById = new Map(state.meta.sites.map((s) => [s.site_idx, s]));

  // 1. Multi-Layered Directional Antenna Lobes + Boresight Rays + Pill Badges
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
        fill = hatchFail;
        stroke = "#ef4444";
        dash = "3 2.5";
        strokeW = 1.35;
      } else if (cell.fault_state === "partial") {
        fill = hatchPart;
        stroke = "#eab308";
        dash = "3 2";
        strokeW = 1.35;
      }

      // Outer tapered radiation lobe
      const outerLobe = svgEl("path", {
        d: taperedLobePath(site.x, site.y, radius, cell.yaw_deg, 48),
        fill,
        "fill-opacity": cell.fault_state === "healthy" ? powerToOpacity(power, cell.fault_state).toFixed(2) : "0.78",
        stroke,
        "stroke-width": strokeW.toFixed(2),
        "stroke-opacity": cell.fault_state === "healthy" ? "0.62" : "0.9",
        class: `sector-lobe${state.highlightedCell === cell.cell_idx ? " highlighted" : ""}`,
        "data-cell-idx": cell.cell_idx,
      });
      if (dash) outerLobe.setAttribute("stroke-dasharray", dash);
      const tEl = svgEl("title");
      tEl.textContent = `${cell.cell_name} (${cell.fault_state}) · Tilt ${tilt}° · Tx ${power} dBm — Click to toggle fault`;
      outerLobe.appendChild(tEl);
      outerLobe.addEventListener("click", () => handleCellClick(cell.cell_idx));
      outerLobe.addEventListener("mouseenter", () => setHighlightedCell(cell.cell_idx));
      outerLobe.addEventListener("mouseleave", () => setHighlightedCell(null));
      layerLobes.appendChild(outerLobe);

      // Inner 52% high-gain core lobe (for healthy cells)
      if (cell.fault_state === "healthy") {
        layerLobes.appendChild(
          svgEl("path", {
            d: taperedLobePath(site.x, site.y, radius * 0.54, cell.yaw_deg, 32),
            fill: baseColor,
            "fill-opacity": (powerToOpacity(power, "healthy") * 0.65).toFixed(2),
            stroke: "none",
            style: "pointer-events:none",
          })
        );
      }

      // Boresight azimuth guideline
      const bRad = (cell.yaw_deg * Math.PI) / 180;
      layerLobes.appendChild(
        svgEl("line", {
          x1: mapX(site.x).toFixed(1),
          y1: mapY(site.y).toFixed(1),
          x2: mapX(site.x + radius * 0.92 * Math.cos(bRad)).toFixed(1),
          y2: mapY(site.y + radius * 0.92 * Math.sin(bRad)).toFixed(1),
          stroke,
          "stroke-opacity": "0.38",
          "stroke-width": "0.75",
          class: "sector-boresight",
        })
      );
    }

    if (state.showLabels) {
      const rad = (cell.yaw_deg * Math.PI) / 180;
      const dist = cell.fault_state === "healthy" ? Math.min(radius * 0.64, 60) : 40;
      const lx = mapX(site.x + dist * Math.cos(rad));
      const ly = mapY(site.y + dist * Math.sin(rad));
      const changed = !peek && (Math.abs(cell.tilt_after - cell.tilt_before) > 0.1 || Math.abs(cell.power_after - cell.power_before) > 0.2);
      const badgeLabel =
        cell.fault_state === "failed"
          ? `C${cell.sector_idx} OFF`
          : cell.fault_state === "partial"
            ? `C${cell.sector_idx} −20dB`
            : `${Math.round(tilt)}°·${power.toFixed(0)}dBm`;

      const pillW = Math.max(36, badgeLabel.length * 3.8 + 8);
      const pillCls = cell.fault_state !== "healthy" ? " fault" : changed ? " changed" : "";

      layerLabels.appendChild(
        svgEl("rect", {
          x: (lx - pillW / 2).toFixed(1),
          y: (ly - 5.5).toFixed(1),
          width: pillW.toFixed(1),
          height: 11,
          rx: 5.5,
          class: `rf-badge-rect${pillCls}`,
          style: "pointer-events:none",
        })
      );
      const txt = svgEl("text", {
        x: lx.toFixed(1),
        y: (ly + 0.3).toFixed(1),
        "text-anchor": "middle",
        "dominant-baseline": "central",
        class: `rf-badge-text${pillCls}`,
      });
      txt.textContent = badgeLabel;
      layerLabels.appendChild(txt);
    }
  }

  // 2. Curved Bezier Serving & Handover Signal Arcs
  if (state.showBeams) {
    for (const ue of data.ues) {
      const snap = peek ? ue.before : ue.after;
      const site = sitesById.get(Math.floor(snap.serving_cell / 3));
      const isHo = !peek && ue.handed_over;
      const isRescuedHo = isHo && ue.status === "rescued";

      let stroke = CELL_COLORS[snap.serving_cell];
      let opacity = 0.22;
      let width = 0.7;
      if (isRescuedHo) {
        stroke = "#22c55e";
        opacity = 0.85;
        width = 1.35;
      } else if (isHo) {
        stroke = "#3b82f6";
        opacity = 0.56;
        width = 1.0;
      } else if (snap.in_outage) {
        stroke = "#ef4444";
        opacity = 0.24;
      }

      const curveSign = ue.id % 2 === 0 ? 1 : -1;
      layerBeams.appendChild(
        svgEl("path", {
          d: curvedBeamPath(site.x, site.y, ue.x, ue.y, curveSign),
          stroke,
          "stroke-opacity": opacity.toFixed(2),
          "stroke-width": width.toFixed(2),
          class: `beam-arc${isHo ? " beam-handover" : ""}`,
        })
      );
    }
  }

  // 3. Sharp Flat UE Glyphs
  const order = { healthy: 0, outage: 1, regressed: 2, rescued: 3 };
  for (const ue of [...data.ues].sort((a, b) => order[a.status] - order[b.status])) {
    const ux = mapX(ue.x);
    const uy = mapY(ue.y);
    const snap = peek ? ue.before : ue.after;
    const g = svgEl("g", { class: "ue-node" });

    if (state.overlay === "status") {
      const eff = peek ? (ue.before.in_outage ? "outage" : "healthy") : ue.status;
      if (eff === "rescued") {
        g.appendChild(svgEl("circle", { cx: ux, cy: uy, r: 7.4, fill: "none", stroke: "#22c55e", "stroke-width": 0.9, "stroke-opacity": 0.55 }));
        g.appendChild(svgEl("polygon", { points: starPoints(ux, uy, 6.2, 2.7), fill: "#22c55e", stroke: "#052e16", "stroke-width": 0.9 }));
      } else if (eff === "outage") {
        g.appendChild(svgEl("circle", { cx: ux, cy: uy, r: 4.1, class: "ue-pulse-ring" }));
        g.appendChild(svgEl("circle", { cx: ux, cy: uy, r: 4.1, fill: "#ef4444", stroke: "#450a0a", "stroke-width": 0.9 }));
      } else if (eff === "regressed") {
        g.appendChild(svgEl("polygon", { points: trianglePoints(ux, uy, 5.2), fill: "#eab308", stroke: "#422006", "stroke-width": 0.9 }));
      } else {
        g.appendChild(svgEl("circle", { cx: ux, cy: uy, r: 3.3, fill: "var(--color-slate-500)", stroke: "var(--color-slate-200)", "stroke-width": 0.65, "fill-opacity": 0.9 }));
      }
    } else {
      const fill =
        state.overlay === "sinr" ? sinrColor(snap.sinr_db)
        : state.overlay === "rsrp" ? rsrpColor(snap.rsrp_dbm)
        : CELL_COLORS[snap.serving_cell];
      const isOut = snap.in_outage;
      g.appendChild(svgEl("circle", { cx: ux, cy: uy, r: isOut ? 4.3 : 3.8, fill, stroke: isOut ? "#ef4444" : "#09090b", "stroke-width": isOut ? 1.4 : 0.7 }));
    }

    g.appendChild(svgEl("circle", { cx: ux, cy: uy, r: 8.2, fill: "transparent" }));
    g.addEventListener("mouseenter", (evt) => showUeTooltip(evt, ue, tooltipEl, containerEl));
    g.addEventListener("mousemove", (evt) => positionTooltip(evt, tooltipEl, containerEl));
    g.addEventListener("mouseleave", () => tooltipEl.classList.add("hidden"));
    layerUes.appendChild(g);
  }

  // 4. Architectural Site Hubs & Pill Labels
  for (const site of state.meta.sites) {
    const sCells = data.cells.filter((c) => c.site_idx === site.site_idx);
    const anyFailed = sCells.some((c) => c.fault_state === "failed");
    const anyPartial = sCells.some((c) => c.fault_state === "partial");
    const allFailed = sCells.every((c) => c.fault_state === "failed");
    const sx = mapX(site.x);
    const sy = mapY(site.y);
    const g = svgEl("g", { class: "site-hub" });
    const hubColor = allFailed ? "#ef4444" : anyFailed ? "#fb7185" : anyPartial ? "#eab308" : "#3b82f6";

    // Outer architectural ring + 3 sector ticks + inner solid core
    g.appendChild(svgEl("circle", { cx: sx, cy: sy, r: 9.5, fill: "var(--app-surface)", stroke: hubColor, "stroke-width": 1.6 }));
    for (const yaw of [0, 120, 240]) {
      const r = (yaw * Math.PI) / 180;
      g.appendChild(
        svgEl("line", {
          x1: (sx + 4.5 * Math.cos(r)).toFixed(1),
          y1: (sy - 4.5 * Math.sin(r)).toFixed(1),
          x2: (sx + 9.2 * Math.cos(r)).toFixed(1),
          y2: (sy - 9.2 * Math.sin(r)).toFixed(1),
          stroke: hubColor,
          "stroke-width": 1.4,
        })
      );
    }
    g.appendChild(svgEl("circle", { cx: sx, cy: sy, r: 4.2, fill: hubColor }));

    const lblTxt = `${site.name}${allFailed ? " DOWN" : anyFailed || anyPartial ? " FAULT" : ` · ${site.z}m`}`;
    const pillW = Math.max(48, lblTxt.length * 4.3 + 10);
    g.appendChild(
      svgEl("rect", {
        x: (sx - pillW / 2).toFixed(1),
        y: (sy - 23.5).toFixed(1),
        width: pillW.toFixed(1),
        height: 12,
        rx: 6,
        class: "site-pill-rect",
      })
    );
    const lbl = svgEl("text", { x: sx, y: sy - 17.2, "text-anchor": "middle", "dominant-baseline": "central", class: "site-pill-text" });
    lbl.textContent = lblTxt;
    g.appendChild(lbl);

    g.addEventListener("click", () => {
      const prev = state.clickMode;
      state.clickMode = "toggle_site";
      handleCellClick(site.site_idx * 3);
      state.clickMode = prev;
    });

    const title = svgEl("title");
    title.textContent = `${site.name} (${site.x}m, ${site.y}m, h=${site.z}m) — Click hub to toggle full-site outage`;
    g.appendChild(title);

    layerSites.appendChild(g);
  }
}

// ============================================================================
// Pattern 2 (14-Tick Health Bar), Pattern 3 (26-Seg Gauge), Pattern 4 (Alloc)
// ============================================================================
function renderHealthMeter(qosOutagePct) {
  const healthPct = Math.max(0, Math.min(100, 100 - qosOutagePct));
  dom.healthTicks.innerHTML = "";
  for (let i = 0; i < 14; i++) {
    const filled = (i + 1) / 14 <= healthPct / 100;
    const tick = document.createElement("span");
    tick.className = `health-tick${filled ? " filled" : ""}`;
    dom.healthTicks.appendChild(tick);
  }
  dom.healthScoreVal.textContent = `${healthPct.toFixed(1)}%`;
}

function renderQosGauge(data) {
  const a = data.summary.after;
  const b = data.summary.before;
  const h = data.summary.healthy_ref;
  const covPct = Math.max(0, Math.min(100, 100 - a.qos_outage_pct));
  const refCovPct = Math.max(0, Math.min(100, 100 - h.qos_outage_pct));
  const servedCount = data.counts.healthy + data.counts.rescued;
  const filledSegments = covPct <= 0 ? 0 : Math.max(1, Math.min(26, Math.round((covPct / 100) * 26)));
  const goalReached = covPct >= refCovPct - 0.5;

  dom.qosGaugeSvg.innerHTML = "";
  for (let idx = 0; idx < 26; idx++) {
    const angleDeg = 180 - (idx / 25) * 180;
    const rad = (angleDeg * Math.PI) / 180;
    const x = 160 + 114 * Math.cos(rad);
    const y = 152 - 114 * Math.sin(rad);
    const rotDeg = -angleDeg;
    const fill =
      idx < filledSegments
        ? goalReached ? "var(--color-emerald-400)" : "var(--color-brand-400)"
        : "var(--color-slate-800)";

    dom.qosGaugeSvg.appendChild(
      svgEl("rect", {
        x: -13,
        y: -4.2,
        width: 26,
        height: 8.4,
        rx: 4.2,
        transform: `translate(${x.toFixed(2)}, ${y.toFixed(2)}) rotate(${rotDeg.toFixed(2)})`,
        fill,
        style: "transition: fill 0.3s ease",
      })
    );
  }

  dom.gaugeTargetTag.textContent = `Ref ${refCovPct.toFixed(1)}%`;
  dom.gaugePctVal.textContent = `${covPct.toFixed(1)}%`;
  dom.gaugeServedCount.textContent = `${servedCount}/${data.n_ues}`;

  const gainPt = b.qos_outage_pct - a.qos_outage_pct;
  dom.gaugeStatusSummary.textContent =
    data.counts.rescued > 0
      ? `Rescued ${data.counts.rescued} dropped users`
      : !data.has_fault
        ? `Baseline healthy coverage`
        : `${data.counts.outage} UEs still below QoS`;
  dom.gaugeDeltaPill.textContent = `${gainPt >= 0 ? "+" : ""}${gainPt.toFixed(1)} pt`;
}

function renderUeAllocation(data) {
  const total = Math.max(1, data.n_ues);
  const cols = [
    { key: "healthy", label: "Healthy", count: data.counts.healthy, bg: "var(--color-slate-700)", fg: "var(--color-slate-100)" },
    { key: "rescued", label: "Rescued", count: data.counts.rescued, bg: "var(--color-emerald-500)", fg: "#ffffff" },
    { key: "outage", label: "Outage", count: data.counts.outage, bg: "var(--color-rose-500)", fg: "#ffffff" },
    { key: "regressed", label: "Collat.", count: data.counts.regressed, bg: "var(--color-amber-400)", fg: "#09090b" },
  ];

  dom.allocTotalTag.textContent = `${data.n_ues} UEs`;
  dom.ueAllocGrid.innerHTML = "";
  for (const col of cols) {
    const pct = Math.round((col.count / total) * 100);
    const wrap = document.createElement("div");
    wrap.className = "alloc-col";
    const track = document.createElement("div");
    track.className = "alloc-track pattern-hatched";

    if (col.count > 0) {
      const fill = document.createElement("div");
      fill.className = "alloc-fill";
      fill.style.height = `${Math.max(26, pct)}%`;
      fill.style.backgroundColor = col.bg;
      fill.style.color = col.fg;
      fill.innerHTML = `<span class="alloc-fill-pct font-mono">${pct}%</span><span class="alloc-fill-cnt font-mono">${col.count}</span>`;
      track.appendChild(fill);
    } else {
      const zero = document.createElement("div");
      zero.className = "alloc-zero font-mono";
      zero.textContent = "0%";
      track.appendChild(zero);
    }

    const lbl = document.createElement("span");
    lbl.className = "alloc-lbl";
    lbl.textContent = col.label;
    wrap.appendChild(track);
    wrap.appendChild(lbl);
    dom.ueAllocGrid.appendChild(wrap);
  }
}

// ============================================================================
// Engine Detection & Dual-Mode URL Routing (Live FastAPI vs Standalone JS)
// ============================================================================
function normalizeApiBase(raw) {
  return (raw || "").trim().replace(/\/+$/, "");
}

function apiUrl(path) {
  const clean = path.startsWith("/") ? path : `/${path}`;
  return state.apiBaseUrl ? `${state.apiBaseUrl}${clean}` : `.${clean}`;
}

function figureUrl(fname) {
  if (state.engineMode === "standalone") {
    return `./static-data/figures/${encodeURIComponent(fname)}`;
  }
  return apiUrl(`/api/figures/${encodeURIComponent(fname)}`);
}

async function probeApiHealth(baseUrl, timeoutMs = 1500) {
  const url = baseUrl ? `${baseUrl}/api/health` : "./api/health";
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const res = await fetch(url, { signal: ctrl.signal });
    if (!res.ok) return false;
    const d = await res.json();
    return d?.status === "ok";
  } catch {
    return false;
  } finally {
    clearTimeout(timer);
  }
}

function updateEngineStatusUI() {
  const isLive = state.engineMode === "live";
  if (dom.engineModeWord) {
    dom.engineModeWord.textContent = isLive ? "Live API" : "Pages JS";
  }
  if (dom.engineLiveDot) {
    dom.engineLiveDot.style.background = isLive ? "var(--color-emerald-400)" : "var(--color-sky-400)";
  }
  if (dom.engineStatusBadge) {
    dom.engineStatusBadge.className = `status-badge font-mono ${isLive ? "badge-emerald" : "badge-sky"}`;
    dom.engineStatusBadge.innerHTML = `<span class="status-dot"></span><span>${isLive ? "Live FastAPI" : "Standalone JS"}</span>`;
  }
  if (dom.engineStatusDesc) {
    dom.engineStatusDesc.textContent = isLive
      ? `Connected to PyTorch + FastAPI backend (${state.apiBaseUrl || window.location.origin}).`
      : "Running 100% client-side in your browser (5G RF physics + Classical Search in JS + precomputed PyTorch policies).";
  }
  if (dom.inputApiUrl && dom.inputApiUrl.value !== state.apiBaseUrl) {
    dom.inputApiUrl.value = state.apiBaseUrl;
  }
}

async function detectEngine() {
  const params = new URLSearchParams(window.location.search);
  const apiParam = params.get("api");
  if (apiParam !== null) {
    const cleaned = normalizeApiBase(apiParam);
    state.apiBaseUrl = cleaned;
    savePref("son.apiUrl", cleaned);
  }

  if (state.apiBaseUrl) {
    const ok = await probeApiHealth(state.apiBaseUrl, 2200);
    if (ok) {
      state.engineMode = "live";
      updateEngineStatusUI();
      return;
    }
  } else {
    const sameOriginOk = await probeApiHealth("", 1200);
    if (sameOriginOk) {
      state.engineMode = "live";
      updateEngineStatusUI();
      return;
    }
  }

  state.engineMode = "standalone";
  updateEngineStatusUI();
}

// ============================================================================
// Initialization
// ============================================================================
async function init() {
  applyPreferences();
  await detectEngine();

  if (state.engineMode === "live") {
    const res = await fetch(apiUrl("/api/meta"));
    if (!res.ok) throw new Error(`Failed to load /api/meta: ${res.status}`);
    state.meta = await res.json();
  } else {
    const bundle = await loadStaticBundle();
    state.meta = bundle.meta;
  }

  populateLayoutSelect();
  buildCellMatrix();
  buildModelSwitcher();
  populateDiffSelects();
  buildSeedPills();
  buildPpoTicks();
  buildHybridTicks();
  initBenchmarkControls();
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
  const cls = lay.split === "test" ? "badge-emerald" : lay.split === "val" ? "badge-sky" : "badge-amber";
  dom.layoutSplitBadge.className = `status-badge ${cls}`;
  dom.layoutSplitBadge.innerHTML = `<span class="status-dot"></span><span>${lay.split_label}</span>`;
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
  dom.btnToggleManual.textContent = isManual ? "✓ Manual Active" : "✎ Manual Sandbox";
  dom.btnToggleManual.className = isManual ? "btn-primary btn-xs" : "btn-secondary btn-xs";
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
    state.cellStates = Array(9).fill("healthy");
    state.preset = "healthy";
    state.maskSource = "oracle";
    state.modelId = "no_action";
  } else if (stepNum === 2) {
    if (!state.cellStates.some((s) => s !== "healthy")) {
      state.cellStates = Array(9).fill("healthy");
      state.cellStates[1] = "failed";
      state.preset = "single_cell";
    }
    state.maskSource = "oracle";
    state.modelId = "no_action";
  } else if (stepNum === 3) {
    if (!state.cellStates.some((s) => s !== "healthy")) {
      state.cellStates = Array(9).fill("healthy");
      state.cellStates[1] = "failed";
      state.preset = "single_cell";
    }
    state.maskSource = "detector_v3";
    state.modelId = "no_action";
  } else if (stepNum === 4) {
    if (!state.cellStates.some((s) => s !== "healthy")) {
      state.cellStates = Array(9).fill("healthy");
      state.cellStates[1] = "failed";
      state.preset = "single_cell";
    }
    state.maskSource = "detector_v3";
    state.modelId = "ppo_v3";
  }
  state.ppoStep = null;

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
  // Sidebar collapse & mobile drawer
  dom.btnSidebarCollapse.addEventListener("click", () => {
    if (window.innerWidth <= 1024) {
      state.mobileMenuOpen = false;
    } else {
      state.sidebarCollapsed = !state.sidebarCollapsed;
    }
    applySidebarLayout();
  });
  dom.btnSidebarExpand.addEventListener("click", () => {
    state.sidebarCollapsed = false;
    applySidebarLayout();
  });
  dom.btnMobileMenu.addEventListener("click", () => {
    state.mobileMenuOpen = true;
    applySidebarLayout();
  });
  dom.sidebarScrim.addEventListener("click", () => {
    state.mobileMenuOpen = false;
    applySidebarLayout();
  });
  window.addEventListener("resize", applySidebarLayout);
  window.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "b") {
      e.preventDefault();
      state.sidebarCollapsed = !state.sidebarCollapsed;
      applySidebarLayout();
    } else if (e.key === "Escape") {
      dom.settingsModal.classList.add("hidden");
      dom.figModal.classList.add("hidden");
    }
  });

  // Workspace Pill Switcher (Live NOC | Benchmarks)
  dom.wsPillBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      state.activeTab = btn.dataset.tab;
      dom.wsPillBtns.forEach((b) => {
        const active = b === btn;
        b.classList.toggle("stakent-pill-active", active);
        b.setAttribute("aria-selected", String(active));
      });
      dom.viewNoc.classList.toggle("hidden", state.activeTab !== "noc");
      dom.viewBenchmarks.classList.toggle("hidden", state.activeTab !== "benchmarks");
      dom.layoutPickerWrap.classList.toggle("hidden", state.activeTab !== "noc");
      if (state.activeTab === "benchmarks") refreshBenchmarkTab();
    });
  });

  // Settings Modal & 5-Palette + Backend Engine Controls
  const switchSettingsTab = (stab) => {
    dom.settingsRailBtns.forEach((b) => b.classList.toggle("active", b.dataset.stab === stab));
    dom.settingsPaneAppearance.classList.toggle("hidden", stab !== "appearance");
    dom.settingsPaneAccessibility.classList.toggle("hidden", stab !== "accessibility");
    dom.settingsPaneEngine.classList.toggle("hidden", stab !== "engine");
    dom.settingsPaneTitle.textContent =
      stab === "appearance"
        ? "Theme Palette & Color Mode"
        : stab === "accessibility"
          ? "Accessibility, Font Scale & RTL"
          : "Simulation Backend Engine";
  };
  const openSettings = (stab = "appearance") => {
    switchSettingsTab(stab);
    updateEngineStatusUI();
    dom.settingsModal.classList.remove("hidden");
  };
  const closeSettings = () => dom.settingsModal.classList.add("hidden");
  dom.btnOpenSettings.addEventListener("click", () => openSettings("appearance"));
  dom.btnOpenSettingsSb.addEventListener("click", () => openSettings("appearance"));
  dom.engineModePill.addEventListener("click", () => openSettings("engine"));
  dom.btnCloseSettings.addEventListener("click", closeSettings);
  dom.settingsModal.addEventListener("click", (e) => {
    if (e.target === dom.settingsModal) closeSettings();
  });
  dom.settingsRailBtns.forEach((btn) => {
    btn.addEventListener("click", () => switchSettingsTab(btn.dataset.stab));
  });
  dom.btnApiConnect.addEventListener("click", async () => {
    const candidate = normalizeApiBase(dom.inputApiUrl.value);
    if (!candidate) {
      showToast("Enter a FastAPI URL (or click Standalone JS)");
      return;
    }
    dom.btnApiConnect.disabled = true;
    const ok = await probeApiHealth(candidate, 3000);
    dom.btnApiConnect.disabled = false;
    if (!ok) {
      showToast(`Could not reach ${candidate}/api/health`);
      return;
    }
    state.apiBaseUrl = candidate;
    savePref("son.apiUrl", candidate);
    state.engineMode = "live";
    state.benchmarks = null;
    updateEngineStatusUI();
    await runActiveMode();
    if (state.activeTab === "benchmarks") refreshBenchmarkTab();
    showToast(`Connected to Live API: ${candidate}`);
  });
  dom.btnApiStandalone.addEventListener("click", async () => {
    state.apiBaseUrl = "";
    savePref("son.apiUrl", "");
    state.engineMode = "standalone";
    state.benchmarks = null;
    updateEngineStatusUI();
    await loadStaticBundle();
    await runActiveMode();
    if (state.activeTab === "benchmarks") refreshBenchmarkTab();
    showToast("Switched to Standalone Browser JS Engine");
  });
  dom.settingsModeGroup.querySelectorAll(".seg-btn").forEach((b) => {
    b.addEventListener("click", () => {
      state.theme = b.dataset.tmode;
      applyPreferences();
      if (state.activeTab === "benchmarks") refreshBenchmarkTab();
    });
  });
  dom.fontScaleGroup.querySelectorAll(".seg-btn").forEach((b) => {
    b.addEventListener("click", () => {
      state.fontScale = b.dataset.scale;
      applyPreferences();
    });
  });
  dom.langGroup.querySelectorAll(".seg-btn").forEach((b) => {
    b.addEventListener("click", () => {
      state.lang = b.dataset.lang;
      applyPreferences();
      showToast(state.lang === "ar" ? "تم تفعيل الواجهة العربية (RTL)" : "Switched to English (LTR)");
    });
  });
  dom.btnReduceMotion.addEventListener("click", () => {
    state.reduceMotion = !state.reduceMotion;
    applyPreferences();
  });

  // Quick Dark/Light header toggle
  dom.themeToggle.addEventListener("click", () => {
    state.theme = state.theme === "dark" ? "light" : "dark";
    applyPreferences();
    if (state.activeTab === "benchmarks") refreshBenchmarkTab();
  });

  // Story mode stepper
  dom.storySteps.querySelectorAll(".story-step").forEach((btn) => {
    btn.addEventListener("click", () => applyStoryStep(Number(btn.dataset.story)));
  });
  dom.btnStoryNext.addEventListener("click", () => {
    applyStoryStep(state.storyStep >= 4 ? 1 : state.storyStep + 1);
  });

  // Layout selector
  dom.layoutSelect.addEventListener("change", () => {
    state.layoutSeed = Number(dom.layoutSelect.value);
    updateSplitBadge();
    runActiveMode();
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

  // PPO v3 & Hybrid budget sliders
  dom.ppoSlider.addEventListener("input", () => {
    stopPpoPlay();
    state.ppoBudgetIndex = Number(dom.ppoSlider.value);
    state.ppoStep = null;
    syncPpoSliderUI();
    runActiveMode();
  });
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
  dom.toggleRings.addEventListener("change", () => { state.showRings = dom.toggleRings.checked; renderCurrentMaps(); });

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

  // PPO Scrubber Play & Best
  dom.btnPpoBest.addEventListener("click", () => {
    stopPpoPlay();
    state.ppoStep = null;
    runActiveMode();
  });
  dom.btnPpoPlay.addEventListener("click", () => {
    if (state.ppoPlayTimer) { stopPpoPlay(); return; }
    let cur = 0;
    dom.btnPpoPlay.textContent = "■ Stop";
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
  dom.btnToggleManual.addEventListener("click", () => selectModel(state.modelId === "manual" ? "ppo_v3" : "manual"));
  dom.btnManualReset.addEventListener("click", () => {
    state.manualTilts = Array(9).fill(10.0);
    state.manualPowers = Array(9).fill(40.0);
    runActiveMode();
  });
  dom.btnManualFromPpo.addEventListener("click", async () => {
    const ppoData = await fetchSim({ model_id: "ppo_v3", ppo_budget: 6, ppo_step: null });
    state.manualTilts = ppoData.cells.map((c) => c.tilt_after);
    state.manualPowers = ppoData.cells.map((c) => (c.fault_state === "healthy" ? c.power_after : 40.0));
    runActiveMode();
    showToast("Loaded PPO v3 parameters into Manual Sandbox");
  });
  dom.btnManualVsAi.addEventListener("click", () => {
    state.diffLeftModel = "manual";
    state.diffRightModel = "ppo_v3";
    dom.diffLeftSelect.value = "manual";
    dom.diffRightSelect.value = "ppo_v3";
    setMapMode("diff");
  });

  // Benchmarks (Live Dynamic vs Frozen) & Figure Lightbox
  dom.benchModeToggle.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.benchMode = btn.dataset.bmode;
      dom.benchModeToggle.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      refreshBenchmarkTab();
    });
  });
  dom.benchScenarioSelect.addEventListener("change", () => {
    state.benchScenarioMode = dom.benchScenarioSelect.value;
    loadAndRenderLiveBenchmarks();
  });
  dom.benchLayoutSelect.addEventListener("change", () => {
    state.benchLayoutSeed = Number(dom.benchLayoutSelect.value);
    loadAndRenderLiveBenchmarks();
  });
  dom.benchFrontierMetric.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.benchFrontierMetric = btn.dataset.fm;
      dom.benchFrontierMetric.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      if (state.liveBenchData) renderHeroBudgetFrontier(state.liveBenchData);
    });
  });
  dom.benchQuadFilter.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.benchQuadrantFilter = btn.dataset.q;
      dom.benchQuadFilter.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      if (state.liveBenchData) renderLiveScatterAndInspector(state.liveBenchData);
    });
  });
  dom.benchHeatmapMetric.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.benchHeatmapMetric = btn.dataset.hm;
      dom.benchHeatmapMetric.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      if (state.liveBenchData) renderLiveHeatmap(state.liveBenchData);
    });
  });
  dom.benchOutageToggle.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.benchOutageType = btn.dataset.outage;
      dom.benchOutageToggle.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      if (state.benchmarks) renderBenchmarks();
    });
  });
  dom.figModalClose.addEventListener("click", () => dom.figModal.classList.add("hidden"));
  dom.figModal.addEventListener("click", (e) => { if (e.target === dom.figModal) dom.figModal.classList.add("hidden"); });
}

function stopPpoPlay() {
  if (state.ppoPlayTimer) {
    clearInterval(state.ppoPlayTimer);
    state.ppoPlayTimer = null;
  }
  dom.btnPpoPlay.textContent = "▶ Play";
}

function setMapMode(mode) {
  state.mapMode = mode;
  dom.mapModeGroup.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.mapmode === mode));
  dom.mapSingleLayout.classList.toggle("hidden", mode !== "single");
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
  document.querySelectorAll(".sector-lobe").forEach((el) => {
    el.classList.toggle("highlighted", cellIdx !== null && Number(el.dataset.cellIdx) === cellIdx);
  });
}

// ============================================================================
// API Calls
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
  const payload = buildSimPayload(overrides);
  if (state.engineMode === "standalone") {
    return simulateOffline(payload);
  }
  const res = await fetch(apiUrl("/api/simulate"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(`Simulation error (${res.status}): ${await res.text()}`);
  return res.json();
}

async function runActiveMode() {
  if (state.mapMode === "diff") await runDiffSimulation();
  else await runSimulation();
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

  const modelMeta = state.meta.models.find((m) => m.id === state.modelId);
  dom.pulseModel.textContent = modelMeta ? modelMeta.name.split(" (")[0] : state.modelId;

  const faultCells = data.cells.filter((c) => c.fault_state !== "healthy").map((c) => c.cell_name.replace("Site", "S").replace("_Sec", "·C"));
  dom.pulseScenario.textContent = faultCells.length === 0 ? "Healthy (All 9)" : faultCells.length <= 2 ? faultCells.join(" + ") : `${faultCells.length} Cells Faulted`;
  dom.pulseUes.textContent = `${data.n_ues}`;
  dom.pulseMaskSrc.textContent = state.maskSource === "detector_v3" ? "Detector v3" : "Oracle";
  dom.healthyOptBadge.classList.toggle("hidden", data.has_fault || state.modelId === "no_action");

  renderHealthMeter(data.summary.after.qos_outage_pct);
  renderCurrentMaps();
  renderDetectorDiagnostics();
  renderKPIs();
  renderQosGauge(data);
  renderUeAllocation(data);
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
    <span class="delta-chip ${diffCls}">${sign}${qosDiff.toFixed(1)} pt vs A</span>
    <span class="diff-chip">★ <strong>+${R.counts.rescued}</strong></span>
    <span class="diff-chip">${R.n_evaluations} ev</span>
  `;
}

function renderDetectorDiagnostics() {
  const det = state.simData?.detector;
  if (!det) return;
  dom.detMsLabel.textContent = `${det.detector_ms.toFixed(1)} ms`;
  if (det.control_mask_exact) {
    dom.detExactPill.className = "status-badge badge-emerald";
    dom.detExactPill.innerHTML = `<span class="status-dot"></span><span>Exact</span>`;
  } else {
    dom.detExactPill.className = "status-badge badge-amber";
    dom.detExactPill.innerHTML = `<span class="status-dot"></span><span>FA:${det.n_false_alarms} M:${det.n_missed}</span>`;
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
        <span class="legend-item"><span class="swatch-dot" style="background:var(--color-slate-500)"></span>Healthy <strong>${c.healthy}</strong></span>
        <span class="legend-item"><span class="swatch-star">★</span>Rescued <strong>${c.rescued}</strong></span>
        <span class="legend-item"><span class="swatch-dot" style="background:var(--color-rose-400)"></span>Outage <strong>${c.outage}</strong></span>
        <span class="legend-item"><span class="swatch-tri">▲</span>Collateral <strong>${c.regressed}</strong></span>
      </div>
      <div class="micro-muted font-mono">Hover UE for link metrics · Click lobe or hub to inject/clear fault</div>
    `;
  } else if (state.overlay === "sinr") {
    const pct = ((3 - -6) / 30) * 100;
    dom.mapFooter.innerHTML = `
      <div class="colorbar-wrap">
        <span class="sb-mini-label">SINR (dB)</span>
        <div class="colorbar-bar" style="background: linear-gradient(90deg, #ef4444 0%, #eab308 32%, #3b82f6 62%, #22c55e 100%);">
          <div class="colorbar-thresh" style="left:${pct.toFixed(1)}%"></div>
        </div>
        <div class="colorbar-labels"><span>−6 dB</span><span><strong>3 dB QoS</strong></span><span>+24 dB</span></div>
      </div>`;
  } else if (state.overlay === "rsrp") {
    const pct = ((-100 - -115) / 50) * 100;
    dom.mapFooter.innerHTML = `
      <div class="colorbar-wrap">
        <span class="sb-mini-label">RSRP (dBm)</span>
        <div class="colorbar-bar" style="background: linear-gradient(90deg, #ef4444 0%, #eab308 32%, #3b82f6 62%, #22c55e 100%);">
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
  const fmtD = (v) => `<span style="color:${v > 0.05 ? "var(--color-emerald-400)" : v < -0.05 ? "var(--color-rose-400)" : "var(--color-slate-500)"}">(${v > 0 ? "+" : ""}${v.toFixed(1)})</span>`;
  const badgeCls = ue.status === "rescued" ? "badge-emerald" : ue.status === "outage" ? "badge-rose" : ue.status === "regressed" ? "badge-amber" : "badge-neutral";

  tooltipEl.innerHTML = `
    <div class="tt-head">
      <span class="tt-id">UE #${ue.id} · (${ue.x.toFixed(0)}m, ${ue.y.toFixed(0)}m)</span>
      <span class="status-badge ${badgeCls}">${ue.status}</span>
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
  if (left + 268 > rect.width - 8) left = evt.clientX - rect.left - 278;
  if (top + 154 > rect.height - 8) top = rect.height - 162;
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

  dom.evalPill.textContent = `${data.n_evaluations.toLocaleString()} ev`;
  dom.computeBadge.textContent = `${data.compute_ms.toFixed(1)} ms`;

  dom.kpiQosAfter.textContent = `${a.qos_outage_pct.toFixed(2)}%`;
  const qosDelta = a.qos_outage_pct - b.qos_outage_pct;
  dom.kpiQosDelta.textContent = `${qosDelta > 0 ? "+" : ""}${qosDelta.toFixed(2)} pt`;
  dom.kpiQosDelta.className = `hero-delta-pill font-mono${qosDelta > 0.05 ? " bad" : ""}`;
  dom.kpiQosBefore.textContent = `${b.qos_outage_pct.toFixed(2)}%`;
  dom.kpiQosHealthy.textContent = `${h.qos_outage_pct.toFixed(2)}%`;

  dom.kpiRescued.textContent = `+${data.counts.rescued}`;
  dom.kpiRegressed.textContent = `${data.counts.regressed} collat.`;
  dom.kpiStillOut.textContent = `${data.counts.outage}/${data.n_ues}`;
  dom.kpiHandovers.textContent = `${data.counts.handed_over}`;

  dom.kpiSinrAfter.textContent = `${a.mean_sinr_db.toFixed(2)} dB`;
  setDeltaBadge(dom.kpiSinrDelta, a.mean_sinr_db - b.mean_sinr_db, false, " dB");
  dom.kpiP05After.textContent = `${a.p05_sinr_db.toFixed(1)} dB`;
  const p05D = a.p05_sinr_db - b.p05_sinr_db;
  dom.kpiP05Delta.textContent = `${p05D >= 0 ? "+" : ""}${p05D.toFixed(1)}`;

  dom.kpiTpAfter.textContent = `${a.throughput_mbps.toFixed(1)} Mbps`;
  setDeltaBadge(dom.kpiTpDelta, a.throughput_mbps - b.throughput_mbps, false, " Mbps");
  dom.kpiEvalsCorner.textContent = data.n_evaluations.toLocaleString();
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
  dom.btnPpoBest.className = state.ppoStep === null ? "btn-primary btn-2xs" : "btn-secondary btn-2xs";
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

  // 3 Sites × 3 Sectors Bento Deck
  for (const site of state.meta.sites) {
    const siteCard = document.createElement("div");
    siteCard.className = "site-col-card";
    const sCells = data.cells.filter((c) => c.site_idx === site.site_idx);
    const anyFault = sCells.some((c) => c.fault_state !== "healthy");

    siteCard.innerHTML = `
      <div class="site-col-head">
        <span class="site-col-title">${site.name}</span>
        <span class="status-badge ${anyFault ? "badge-rose" : "badge-emerald"} font-mono"><span class="status-dot"></span>${anyFault ? "FAULT" : `${site.z}m OK`}</span>
      </div>
    `;

    for (const c of sCells) {
      const tile = document.createElement("div");
      const stateCls = c.fault_state === "failed" ? " row-failed" : c.fault_state === "partial" ? " row-partial" : "";
      tile.className = `cell-tile${isManual ? "" : " clickable"}${stateCls}`;
      tile.addEventListener("mouseenter", () => setHighlightedCell(c.cell_idx));
      tile.addEventListener("mouseleave", () => setHighlightedCell(null));
      if (!isManual) tile.addEventListener("click", () => handleCellClick(c.cell_idx));

      const top = document.createElement("div");
      top.className = "cell-tile-top";
      const loadDelta = c.load_after - c.load_before;
      top.innerHTML = `
        <span class="rf-cell-name"><span class="cell-color-dot" style="background:${CELL_COLORS[c.cell_idx]}"></span>Sec ${c.sector_idx} (${c.yaw_deg}°)</span>
        <span class="micro-muted font-mono">${c.load_after} UEs (${loadDelta > 0 ? `+${loadDelta}` : loadDelta}) · ${c.fault_state === "failed" ? "--" : `${c.mean_sinr_after.toFixed(1)}dB`}</span>
      `;
      tile.appendChild(top);

      if (c.fault_state === "failed") {
        const msg = document.createElement("div");
        msg.className = "font-mono";
        msg.style.cssText = "font-size:0.68rem;font-weight:700;color:var(--color-rose-400)";
        msg.textContent = "FAILED (−100 dBm) · Click lobe to restore";
        tile.appendChild(msg);
      } else if (c.fault_state === "partial") {
        const msg = document.createElement("div");
        msg.className = "font-mono";
        msg.style.cssText = "font-size:0.68rem;font-weight:700;color:var(--color-amber-400)";
        msg.textContent = `PARTIAL (${c.power_after.toFixed(0)} dBm locked) · Click lobe to restore`;
        tile.appendChild(msg);
      } else if (isManual) {
        const tiltRow = document.createElement("div");
        tiltRow.className = "rmc-tilt-row";
        tiltRow.innerHTML = `<span class="sb-mini-label">Tilt</span>`;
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
        tile.appendChild(tiltRow);

        const powRow = document.createElement("div");
        powRow.className = "rmc-power-row";
        const lbl = document.createElement("span");
        lbl.className = "sb-mini-label";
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
        tile.appendChild(powRow);
      } else {
        const dTilt = c.tilt_after - c.tilt_before;
        const dPow = c.power_after - c.power_before;
        const tiltCls = dTilt < -0.1 ? "rf-uptilt" : dTilt > 0.1 ? "rf-downtilt" : "";
        const powCls = Math.abs(dPow) > 0.2 ? "rf-changed" : "";
        const tiltArrow = dTilt < -0.1 ? "▲" : dTilt > 0.1 ? "▼" : "·";
        const pctPow = Math.max(4, Math.min(100, ((c.power_after - 34) / 14) * 100));

        const met = document.createElement("div");
        met.className = "cell-tile-metrics";
        met.innerHTML = `
          <span class="${tiltCls}">Tilt ${tiltArrow} ${c.tilt_before.toFixed(0)}° → ${c.tilt_after.toFixed(0)}°</span>
          <span class="${powCls}">${c.power_before.toFixed(0)} → ${c.power_after.toFixed(1)} dBm</span>
        `;
        tile.appendChild(met);

        const bar = document.createElement("div");
        bar.className = "power-bar-track";
        bar.innerHTML = `<div class="power-bar-fill" style="width:${pctPow.toFixed(1)}%;background:${CELL_COLORS[c.cell_idx]}"></div>`;
        tile.appendChild(bar);
      }

      siteCard.appendChild(tile);
    }

    dom.rfCellsList.appendChild(siteCard);
  }
}

// ============================================================================
// VIEW 2: LIVE DYNAMIC ANALYTICS & FROZEN BENCHMARKS (Spec Section 6)
// ============================================================================
function initBenchmarkControls() {
  // Mirror layout options into benchmark layout picker
  dom.benchLayoutSelect.innerHTML = dom.layoutSelect.innerHTML;
  dom.benchLayoutSelect.value = String(state.benchLayoutSeed);

  // Agent seed pills
  dom.benchSeedGroup.innerHTML = "";
  for (const s of state.meta.agent_seeds) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = `seg-btn${s === state.benchAgentSeed ? " active" : ""}`;
    b.textContent = String(s);
    b.addEventListener("click", () => {
      state.benchAgentSeed = s;
      dom.benchSeedGroup.querySelectorAll(".seg-btn").forEach((el) => el.classList.toggle("active", el === b));
      loadAndRenderLiveBenchmarks();
    });
    dom.benchSeedGroup.appendChild(b);
  }

  // PPO v3 eval budget pills (6..200)
  dom.benchPpoBudgetGroup.innerHTML = "";
  for (const bud of state.meta.ppo_budgets) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = `seg-btn${bud === state.benchPpoBudget ? " active" : ""}`;
    b.textContent = String(bud);
    b.addEventListener("click", () => {
      state.benchPpoBudget = bud;
      dom.benchPpoBudgetGroup.querySelectorAll(".seg-btn").forEach((el) => el.classList.toggle("active", el === b));
      loadAndRenderLiveBenchmarks();
    });
    dom.benchPpoBudgetGroup.appendChild(b);
  }

  // Hybrid SA eval budget pills (6..1030)
  dom.benchHybridBudgetGroup.innerHTML = "";
  for (const bud of state.meta.hybrid_budgets) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = `seg-btn${bud === state.benchHybridBudget ? " active" : ""}`;
    b.textContent = String(bud);
    b.addEventListener("click", () => {
      state.benchHybridBudget = bud;
      dom.benchHybridBudgetGroup.querySelectorAll(".seg-btn").forEach((el) => el.classList.toggle("active", el === b));
      loadAndRenderLiveBenchmarks();
    });
    dom.benchHybridBudgetGroup.appendChild(b);
  }
}

function refreshBenchmarkTab() {
  const isLive = state.benchMode === "live";
  dom.benchLiveView.classList.toggle("hidden", !isLive);
  dom.benchFrozenView.classList.toggle("hidden", isLive);
  dom.benchOutageToggle.classList.toggle("hidden", isLive);

  if (isLive) {
    dom.benchModeBadge.className = "status-badge badge-emerald font-mono";
    dom.benchModeBadge.innerHTML = `<span class="status-dot"></span>Live Real-Time Engine`;
    dom.benchSubtitle.textContent =
      "Evaluating all 12 controllers in real time on the active layout & fault scenario (PPO up to 200 evals · Hybrid up to 1,030 evals).";
    if (state.benchScenarioMode === "custom") {
      state.benchLayoutSeed = state.layoutSeed;
      dom.benchLayoutSelect.value = String(state.benchLayoutSeed);
    }
    loadAndRenderLiveBenchmarks();
  } else {
    dom.benchModeBadge.className = "status-badge badge-neutral font-mono";
    dom.benchModeBadge.innerHTML = `<span class="status-dot"></span>v3-final · Layouts 201–203`;
    dom.benchSubtitle.textContent =
      "Official frozen test evaluation loaded read-only from results/tables/final_*.csv, detector_v3_val.csv, and ablation_val.csv.";
    loadAndRenderBenchmarks();
  }
}

async function loadAndRenderLiveBenchmarks() {
  const seq = ++state.liveBenchSeq;
  dom.benchLiveSkeleton.classList.remove("hidden");
  dom.benchLiveContent.classList.add("hidden");

  try {
    const reqBody = {
      layout_seed: state.benchLayoutSeed,
      scenario_mode: state.benchScenarioMode,
      cell_states: state.cellStates,
      agent_seed: state.benchAgentSeed,
      ppo_budget: state.benchPpoBudget,
      hybrid_budget: state.benchHybridBudget,
      mask_source: state.maskSource,
      noise_db: state.noiseDb,
      ue_density_pct: state.ueDensityPct,
    };
    let data;
    if (state.engineMode === "standalone") {
      data = await runLiveBenchmarksOffline(reqBody);
    } else {
      const res = await fetch(apiUrl("/api/benchmarks/live"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(reqBody),
      });
      if (!res.ok) throw new Error(`Live benchmark error (${res.status}): ${await res.text()}`);
      data = await res.json();
    }
    if (seq !== state.liveBenchSeq) return;
    state.liveBenchData = data;
    renderLiveBenchmarks(data);
  } catch (err) {
    console.error(err);
    showToast(`Benchmark error: ${err.message}`);
  } finally {
    if (seq === state.liveBenchSeq) {
      dom.benchLiveSkeleton.classList.add("hidden");
      dom.benchLiveContent.classList.remove("hidden");
    }
  }
}

function jumpToLiveMap(methodRow) {
  stopPpoPlay();
  state.layoutSeed = state.benchLayoutSeed;
  dom.layoutSelect.value = String(state.layoutSeed);
  updateSplitBadge();

  if (state.benchScenarioMode !== "custom") {
    applyPresetSilent(state.benchScenarioMode);
  }

  state.agentSeed = state.benchAgentSeed;
  dom.seedPills.querySelectorAll(".seed-pill").forEach((el) => el.classList.toggle("active", Number(el.dataset.seed) === state.agentSeed));

  state.modelId = methodRow.model_id;
  if (methodRow.model_id === "ppo_v3" && methodRow.budget_param) {
    const idx = state.meta.ppo_budgets.indexOf(methodRow.budget_param);
    if (idx >= 0) {
      state.ppoBudgetIndex = idx;
      dom.ppoSlider.value = String(idx);
      syncPpoSliderUI();
    }
  } else if (methodRow.model_id === "hybrid" && methodRow.budget_param) {
    const idx = state.meta.hybrid_budgets.indexOf(methodRow.budget_param);
    if (idx >= 0) {
      state.hybridBudgetIndex = idx;
      dom.hybridSlider.value = String(idx);
      syncHybridSliderUI();
    }
  }
  state.ppoStep = null;
  syncModelControls();

  // Switch back to Live NOC tab
  state.activeTab = "noc";
  dom.wsPillBtns.forEach((b) => {
    const act = b.dataset.tab === "noc";
    b.classList.toggle("stakent-pill-active", act);
    b.setAttribute("aria-selected", String(act));
  });
  dom.viewNoc.classList.remove("hidden");
  dom.viewBenchmarks.classList.add("hidden");
  dom.layoutPickerWrap.classList.remove("hidden");
  runActiveMode();
  showToast(`Loaded ${methodRow.label} on Live NOC map`);
}

function applyPresetSilent(mode) {
  const arr = Array(9).fill("healthy");
  if (mode === "single_cell" || mode === "all_cells") arr[1] = "failed";
  else if (mode === "full_site" || mode === "all_sites") { arr[3] = "failed"; arr[4] = "failed"; arr[5] = "failed"; }
  else if (mode === "double_cell") { arr[1] = "failed"; arr[7] = "failed"; }
  else if (mode === "partial") arr[1] = "partial";
  state.cellStates = arr;
  state.preset = mode === "all_cells" ? "single_cell" : mode === "all_sites" ? "full_site" : mode;
  dom.faultPresets.querySelectorAll(".preset-btn").forEach((b) => b.classList.toggle("active", b.dataset.preset === state.preset));
  syncCellMatrix();
}

function renderLiveBenchmarks(D) {
  dom.benchLiveMs.textContent = `${D.compute_ms.toFixed(1)} ms · ${D.scenario_label}`;
  if (!D.methods.some((m) => m.id === state.benchSelectedMethodId)) {
    state.benchSelectedMethodId = D.methods[D.methods.length - 1]?.id || "no_action";
  }
  renderLiveKpiRow(D);
  renderHeroBudgetFrontier(D);
  renderLiveScatterAndInspector(D);
  renderLiveWaterfall(D);
  renderLiveGoalBars(D);
  renderLiveHeatmap(D);
  renderLiveLeaderboard(D);
}

// Pattern 1: 4-Column Executive Bento KPI Row
function renderLiveKpiRow(D) {
  const best = [...D.methods].sort((a, b) => a.qos_outage_pct - b.qos_outage_pct || b.mean_sinr_db - a.mean_sinr_db)[0];
  const ppoActive = D.methods.find((m) => m.id === `ppo_v3_${D.ppo_budget}`) || D.methods.find((m) => m.model_id === "ppo_v3");
  const hybActive = D.methods.find((m) => m.id === `hybrid_${D.hybrid_budget}`) || D.methods.find((m) => m.model_id === "hybrid");
  const peakTp = [...D.methods].sort((a, b) => b.throughput_mbps - a.throughput_mbps)[0];
  const noActQos = D.no_action_ref.qos_outage_pct;

  dom.benchKpiRow.innerHTML = `
    <article class="hero-card-emerald keep-white kpi-bento animate-fade-up" style="animation-delay:0ms">
      <div class="hero-orb" aria-hidden="true"></div>
      <div class="kpi-top">
        <span class="kpi-title-hero">Best Live QoS Outage</span>
        <span class="hero-icon-box font-mono">${best.n_evaluations}</span>
      </div>
      <div class="kpi-hero-num font-mono">${best.qos_outage_pct.toFixed(2)}%</div>
      <div class="kpi-hero-foot">
        <span class="hero-delta-pill font-mono">−${best.qos_gain_pp.toFixed(1)} pt</span>
        <span class="hero-sub font-mono">${best.label} · Base ${noActQos.toFixed(1)}%</span>
      </div>
    </article>

    <article class="card kpi-bento animate-fade-up" style="animation-delay:60ms">
      <div class="kpi-top">
        <span class="kpi-title">PPO v3 @ ${ppoActive ? ppoActive.n_evaluations : D.ppo_budget} Evals</span>
        <span class="bento-corner-icon font-mono">RL</span>
      </div>
      <div class="kpi-num font-mono">${ppoActive ? ppoActive.qos_outage_pct.toFixed(2) : "--"}%</div>
      <div class="kpi-foot">
        <span class="delta-chip ${ppoActive && ppoActive.qos_gain_pp >= 0 ? "delta-good" : "delta-bad"} font-mono">−${ppoActive ? ppoActive.qos_gain_pp.toFixed(1) : "0"} pt</span>
        <span class="kpi-hint font-mono">SINR <strong>${ppoActive ? ppoActive.mean_sinr_db.toFixed(1) : "--"} dB</strong></span>
      </div>
    </article>

    <article class="card kpi-bento animate-fade-up" style="animation-delay:120ms">
      <div class="kpi-top">
        <span class="kpi-title">Hybrid @ ${hybActive ? hybActive.n_evaluations : D.hybrid_budget} Evals</span>
        <span class="bento-corner-icon font-mono">HYB</span>
      </div>
      <div class="kpi-num font-mono">${hybActive ? hybActive.qos_outage_pct.toFixed(2) : "--"}%</div>
      <div class="kpi-foot">
        <span class="delta-chip ${hybActive && hybActive.qos_gain_pp >= 0 ? "delta-good" : "delta-bad"} font-mono">−${hybActive ? hybActive.qos_gain_pp.toFixed(1) : "0"} pt</span>
        <span class="kpi-hint font-mono">P05 <strong>${hybActive ? hybActive.p05_sinr_db.toFixed(1) : "--"} dB</strong></span>
      </div>
    </article>

    <article class="card kpi-bento animate-fade-up" style="animation-delay:180ms">
      <div class="kpi-top">
        <span class="kpi-title">Peak Network Throughput</span>
        <span class="bento-corner-icon font-mono">TP</span>
      </div>
      <div class="kpi-num font-mono">${peakTp.throughput_mbps.toFixed(1)} <span style="font-size:0.9rem">Mbps</span></div>
      <div class="kpi-foot">
        <span class="delta-chip delta-good font-mono">+${(peakTp.throughput_mbps - D.no_action_ref.throughput_mbps).toFixed(1)} Mbps</span>
        <span class="kpi-hint font-mono">${peakTp.label.split(" (")[0]}</span>
      </div>
    </article>
  `;
}

// Pattern 6: 2x2 Interactive SVG Scatter / Quadrant Matrix
function renderLiveScatterAndInspector(D) {
  const pad = { top: 34, right: 28, bottom: 44, left: 60 };
  const W = 680;
  const H = 370;
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const methods = D.methods;
  const minLogX = Math.log10(0.8);
  const maxLogX = Math.log10(3200);
  const cutLogX = Math.log10(150); // <=150 evals = Fast/Low-Eval side; >150 = Heavy Opt

  const gains = methods.map((m) => m.qos_gain_pp);
  const minY = Math.min(-2, Math.floor(Math.min(...gains) - 2));
  const maxY = Math.max(10, Math.ceil(Math.max(...gains) + 3));
  const cutY = Math.max(2, (maxY + Math.max(0, minY)) * 0.45);
  const maxTp = Math.max(1, ...methods.map((m) => m.throughput_mbps));

  const xPos = (ev) => pad.left + ((Math.log10(Math.max(1, ev)) - minLogX) / (maxLogX - minLogX)) * plotW;
  const yPos = (g) => pad.top + (1 - (g - minY) / Math.max(1e-6, maxY - minY)) * plotH;
  const cutX = pad.left + ((cutLogX - minLogX) / (maxLogX - minLogX)) * plotW;
  const cutYpx = yPos(cutY);

  const classifyQuad = (m) => {
    const fast = m.n_evaluations <= 150;
    const highGain = m.qos_gain_pp >= cutY;
    if (fast && highGain) return "q_fast_win";
    if (!fast && highGain) return "q_heavy";
    return "q_weak";
  };

  const quadColors = {
    q_fast_win: "var(--color-emerald-400)",
    q_heavy: "var(--color-violet-400)",
    q_weak: "var(--color-rose-400)",
  };

  const filtered = state.benchQuadrantFilter === "all" ? methods : methods.filter((m) => classifyQuad(m) === state.benchQuadrantFilter);

  let svg = `<svg class="bench-svg" viewBox="0 0 ${W} ${H}">`;
  // 4 Translucent Quadrant Rectangles (Spec Pattern 6)
  svg += `<rect x="${pad.left}" y="${pad.top}" width="${(cutX - pad.left).toFixed(1)}" height="${(cutYpx - pad.top).toFixed(1)}" fill="rgba(16, 185, 129, 0.09)" />`;
  svg += `<rect x="${cutX.toFixed(1)}" y="${pad.top}" width="${(pad.left + plotW - cutX).toFixed(1)}" height="${(cutYpx - pad.top).toFixed(1)}" fill="rgba(139, 92, 246, 0.08)" />`;
  svg += `<rect x="${pad.left}" y="${cutYpx.toFixed(1)}" width="${(cutX - pad.left).toFixed(1)}" height="${(pad.top + plotH - cutYpx).toFixed(1)}" fill="rgba(244, 63, 94, 0.06)" />`;
  svg += `<rect x="${cutX.toFixed(1)}" y="${cutYpx.toFixed(1)}" width="${(pad.left + plotW - cutX).toFixed(1)}" height="${(pad.top + plotH - cutYpx).toFixed(1)}" fill="rgba(245, 158, 11, 0.07)" />`;

  // Dashed Cutoff Crosshairs
  svg += `<line x1="${cutX.toFixed(1)}" y1="${pad.top}" x2="${cutX.toFixed(1)}" y2="${pad.top + plotH}" stroke="#34d399" stroke-opacity="0.45" stroke-width="1.5" stroke-dasharray="5 4" />`;
  svg += `<line x1="${pad.left}" y1="${cutYpx.toFixed(1)}" x2="${pad.left + plotW}" y2="${cutYpx.toFixed(1)}" stroke="#34d399" stroke-opacity="0.45" stroke-width="1.5" stroke-dasharray="5 4" />`;

  // Quadrant Corner Labels
  svg += `<text x="${pad.left + 8}" y="${pad.top + 16}" fill="var(--color-emerald-400)" font-size="10" font-weight="700" letter-spacing="0.06em">FAST RL SWEET SPOT (≤150 EV)</text>`;
  svg += `<text x="${pad.left + plotW - 8}" y="${pad.top + 16}" text-anchor="end" fill="var(--color-violet-400)" font-size="10" font-weight="700" letter-spacing="0.06em">HIGH-BUDGET OPTIMIZATION</text>`;
  svg += `<text x="${pad.left + 8}" y="${pad.top + plotH - 8}" fill="var(--color-rose-400)" font-size="10" font-weight="700" letter-spacing="0.06em">LOW RECOVERY</text>`;
  svg += `<text x="${pad.left + plotW - 8}" y="${pad.top + plotH - 8}" text-anchor="end" fill="var(--color-amber-400)" font-size="10" font-weight="700" letter-spacing="0.06em">HIGH COST / LOW GAIN</text>`;

  // Axes ticks
  for (const ev of [1, 6, 26, 100, 500, 2000]) {
    const x = xPos(ev);
    svg += `<text x="${x.toFixed(1)}" y="${pad.top + plotH + 16}" text-anchor="middle" fill="var(--color-slate-500)" font-family="var(--font-mono)" font-size="10">${ev}</text>`;
  }
  svg += `<text x="${pad.left + plotW / 2}" y="${H - 8}" text-anchor="middle" fill="var(--color-slate-400)" font-size="10.5">Network Evaluations (log scale, left = faster)</text>`;

  const yStep = Math.max(5, Math.ceil((maxY - minY) / 4 / 5) * 5);
  for (let yv = Math.ceil(minY / 5) * 5; yv <= maxY; yv += yStep) {
    const y = yPos(yv);
    svg += `<text x="${pad.left - 8}" y="${y.toFixed(1)}" text-anchor="end" dominant-baseline="central" fill="var(--color-slate-500)" font-family="var(--font-mono)" font-size="10">${yv > 0 ? `+${yv}` : yv}</text>`;
  }
  svg += `<text x="16" y="${pad.top + plotH / 2}" text-anchor="middle" transform="rotate(-90 16 ${pad.top + plotH / 2})" fill="var(--color-slate-400)" font-size="10.5">QoS Recovery (pp)</text>`;

  // Bubbles with sqrt scaling & smart label collision flip
  for (const m of filtered) {
    const cx = xPos(m.n_evaluations);
    const cy = yPos(m.qos_gain_pp);
    const r = 7 + Math.sqrt(Math.max(0, m.throughput_mbps) / maxTp) * 14;
    const col = quadColors[classifyQuad(m)];
    const isSel = m.id === state.benchSelectedMethodId;
    const flipLeft = cx > pad.left + plotW * 0.7;
    const lblX = flipLeft ? cx - r - 6 : cx + r + 6;
    const anchor = flipLeft ? "end" : "start";
    const shortLbl = m.label.replace("Simulated Annealing", "SA").replace("Random Search", "Random").replace("Greedy Tilt Search", "Greedy");

    svg += `<g class="scatter-pt" data-mid="${m.id}" style="cursor:pointer">`;
    if (isSel) {
      svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${(r + 5).toFixed(1)}" fill="${col}" fill-opacity="0.22" stroke="${col}" stroke-width="1.5" />`;
    }
    svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r.toFixed(1)}" fill="${col}" fill-opacity="0.82" stroke="var(--app-surface)" stroke-width="1.5" />`;
    svg += `<text x="${lblX.toFixed(1)}" y="${(cy + 3).toFixed(1)}" text-anchor="${anchor}" fill="var(--color-slate-200)" font-size="10" font-weight="${isSel ? "700" : "600"}">${shortLbl}</text>`;
    svg += `</g>`;
  }
  svg += `</svg>`;
  dom.benchScatterWrap.innerHTML = svg;

  dom.benchScatterWrap.querySelectorAll(".scatter-pt").forEach((g) => {
    const selectThis = () => {
      state.benchSelectedMethodId = g.dataset.mid;
      renderLiveScatterAndInspector(D);
    };
    g.addEventListener("click", selectThis);
    g.addEventListener("mouseenter", selectThis);
  });

  // Render Right Inspector
  const sel = methods.find((m) => m.id === state.benchSelectedMethodId) || methods[0];
  const quad = classifyQuad(sel);
  const verdict =
    quad === "q_fast_win"
      ? `Strong recovery (+${sel.qos_gain_pp.toFixed(1)} pp) in only ${sel.n_evaluations} evaluations — ideal for real-time closed-loop SON.`
      : quad === "q_heavy"
        ? `High optimality (+${sel.qos_gain_pp.toFixed(1)} pp) using ${sel.n_evaluations.toLocaleString()} evaluations (${sel.compute_ms.toFixed(0)} ms CPU).`
        : `Low QoS recovery (+${sel.qos_gain_pp.toFixed(1)} pp) on this scenario — compare against PPO v3 or Hybrid.`;

  dom.benchScatterInspector.innerHTML = `
    <div class="qi-head">
      <div>
        <div class="micro-kicker">${sel.group}</div>
        <div class="qi-title">${sel.label}</div>
      </div>
      <span class="status-badge ${quad === "q_fast_win" ? "badge-emerald" : quad === "q_heavy" ? "badge-sky" : "badge-amber"} font-mono">${sel.n_evaluations} ev</span>
    </div>
    <div class="qi-grid">
      <div class="qi-tile"><div class="qi-lbl">QoS Outage</div><div class="qi-val font-mono">${sel.qos_outage_pct.toFixed(2)}%</div></div>
      <div class="qi-tile"><div class="qi-lbl">Recovery Gain</div><div class="qi-val font-mono" style="color:var(--color-emerald-400)">${sel.qos_gain_pp >= 0 ? "+" : ""}${sel.qos_gain_pp.toFixed(2)} pp</div></div>
      <div class="qi-tile"><div class="qi-lbl">Mean / P05 SINR</div><div class="qi-val font-mono">${sel.mean_sinr_db.toFixed(1)} / ${sel.p05_sinr_db.toFixed(1)} dB</div></div>
      <div class="qi-tile"><div class="qi-lbl">Throughput</div><div class="qi-val font-mono">${sel.throughput_mbps.toFixed(1)} Mbps</div></div>
    </div>
    <div class="qi-callout">${verdict}</div>
    <button type="button" id="btn-qi-open-map" class="btn-primary">Load on Live Map →</button>
  `;
  document.getElementById("btn-qi-open-map").addEventListener("click", () => jumpToLiveMap(sel));
}

// Pattern 8 (Left 7-col): Multi-Stage QoS Recovery Waterfall
function renderLiveWaterfall(D) {
  const maxQ = Math.max(40, ...D.waterfall.map((w) => w.qos));
  const netSaved = D.no_action_ref.qos_outage_pct - D.waterfall[D.waterfall.length - 1].qos;
  dom.wfSummaryBadge.textContent = `Outage ${D.no_action_ref.qos_outage_pct.toFixed(1)}% → ${D.waterfall[D.waterfall.length - 1].qos.toFixed(1)}%`;

  let html = "";
  for (const row of D.waterfall) {
    const pct = Math.max(3, Math.min(100, (row.qos / maxQ) * 100));
    const fillCol =
      row.kind === "base" ? "var(--color-slate-400)"
      : row.kind === "loss" ? "var(--color-rose-500)"
      : row.kind === "subtotal" ? "var(--color-brand-500)"
      : "var(--color-emerald-500)";
    const dStr = row.kind === "base" ? "Baseline" : `${row.delta > 0 ? "+" : ""}${row.delta.toFixed(2)} pp`;
    const dCol = row.delta < 0 ? "var(--color-emerald-400)" : row.delta > 0 ? "var(--color-rose-400)" : "var(--color-slate-400)";

    html += `
      <div class="wf-row${row.kind === "subtotal" ? " wf-subtotal" : ""}">
        <div class="wf-top">
          <div>
            <div class="wf-title">${row.stage}</div>
            <div class="wf-sub">${row.sub}</div>
          </div>
          <div class="wf-nums font-mono">
            <span style="color:${dCol}">${dStr}</span> · <span>${row.qos.toFixed(2)}%</span>
          </div>
        </div>
        <div class="wf-track">
          <div class="wf-fill" style="width:${pct.toFixed(1)}%;background:${fillCol}"></div>
        </div>
      </div>
    `;
  }
  html += `
    <div class="wf-banner">
      <span>Max Classical Recovery vs. Unhealed Outage</span>
      <span class="font-mono">−${Math.max(0, netSaved).toFixed(2)} pp QoS Outage</span>
    </div>
  `;
  dom.benchWaterfall.innerHTML = html;
}

// HERO STAGE: Full-Width All-Models Evaluation Budget Frontier (1 -> 2,000 Evals)
function renderHeroBudgetFrontier(D) {
  const metricCfg = {
    qos: {
      key: "qos_outage_pct",
      label: "QoS Outage (%)",
      badge: "Lower is Better ↓",
      fmt: (v) => `${v.toFixed(2)}%`,
      tickFmt: (v) => `${v.toFixed(0)}%`,
      lowerBetter: true,
    },
    sinr: {
      key: "mean_sinr_db",
      label: "Mean SINR (dB)",
      badge: "Higher is Better ↑",
      fmt: (v) => `${v.toFixed(2)} dB`,
      tickFmt: (v) => `${v.toFixed(1)}`,
      lowerBetter: false,
    },
    tp: {
      key: "throughput_mbps",
      label: "Total Throughput (Mbps)",
      badge: "Higher is Better ↑",
      fmt: (v) => `${v.toFixed(1)} Mbps`,
      tickFmt: (v) => `${v.toFixed(0)}`,
      lowerBetter: false,
    },
  }[state.benchFrontierMetric || "qos"];

  const mById = new Map((D.methods || []).map((m) => [m.id, m]));
  const getVal = (row) => Number(row[metricCfg.key] ?? 0);
  const noActQos = Number(D.no_action_ref?.qos_outage_pct ?? 0);

  const hybCurve = D.hybrid_curve || [];
  const ppoCurve = D.ppo_curve || [];
  const saCurve = D.sa_curve || [];
  const rsCurve = D.random_curve || [];
  const greedyRow = mById.get("greedy_tilt");
  const ppoV1 = mById.get("ppo_v1");
  const ppoV2 = mById.get("ppo_v2");
  const sacV3 = mById.get("sac_v3");
  const noActRow = mById.get("no_action");
  const maxPowRow = mById.get("max_power");

  const activeHybPt = hybCurve.find((p) => p.budget === D.hybrid_budget) || hybCurve[hybCurve.length - 1];
  const activePpoPt = ppoCurve.find((p) => p.budget === D.ppo_budget) || ppoCurve[ppoCurve.length - 1];
  const lastSaPt = saCurve[saCurve.length - 1] || mById.get("simulated_annealing");
  const lastRsPt = rsCurve[rsCurve.length - 1] || mById.get("random_search");

  // 7 interactive legend groups covering every controller & curve
  const legendSeries = [
    {
      key: "hybrid",
      label: "Hybrid PPO+SA (6→1,030)",
      color: "var(--color-emerald-400)",
      swatch: `<svg width="16" height="10" viewBox="0 0 16 10"><line x1="1" y1="5" x2="15" y2="5" stroke="var(--color-emerald-400)" stroke-width="3"/><circle cx="8" cy="5" r="3" fill="var(--color-emerald-400)"/></svg>`,
      readout: activeHybPt ? metricCfg.fmt(getVal(activeHybPt)) : "--",
    },
    {
      key: "ppo_v3",
      label: "PPO v3 (6→200)",
      color: "var(--color-sky-400)",
      swatch: `<svg width="16" height="10" viewBox="0 0 16 10"><line x1="1" y1="5" x2="15" y2="5" stroke="var(--color-sky-400)" stroke-width="2.5"/><circle cx="8" cy="5" r="2.8" fill="var(--color-sky-400)"/></svg>`,
      readout: activePpoPt ? metricCfg.fmt(getVal(activePpoPt)) : "--",
    },
    {
      key: "sa",
      label: "Sim. Annealing (1→2,000)",
      color: "var(--color-violet-400)",
      swatch: `<svg width="16" height="10" viewBox="0 0 16 10"><line x1="1" y1="5" x2="15" y2="5" stroke="var(--color-violet-400)" stroke-width="2.4"/><polygon points="8,1.5 11.5,5 8,8.5 4.5,5" fill="var(--color-violet-400)"/></svg>`,
      readout: lastSaPt ? metricCfg.fmt(getVal(lastSaPt)) : "--",
    },
    {
      key: "random",
      label: "Random Search (1→2,000)",
      color: "#f97316",
      swatch: `<svg width="16" height="10" viewBox="0 0 16 10"><line x1="1" y1="5" x2="15" y2="5" stroke="#f97316" stroke-width="2.2" stroke-dasharray="4 2"/><rect x="5.5" y="2.5" width="5" height="5" fill="#f97316"/></svg>`,
      readout: lastRsPt ? metricCfg.fmt(getVal(lastRsPt)) : "--",
    },
    {
      key: "greedy",
      label: greedyRow ? `Greedy Tilt (${greedyRow.n_evaluations} ev)` : "Greedy Tilt",
      color: "var(--color-amber-400)",
      swatch: `<svg width="14" height="12" viewBox="0 0 14 12"><polygon points="7,1.5 12.5,10.5 1.5,10.5" fill="var(--color-amber-400)"/></svg>`,
      readout: greedyRow ? metricCfg.fmt(getVal(greedyRow)) : "--",
    },
    {
      key: "rl_legacy",
      label: "PPO v1 / v2 & SAC v3 (6)",
      color: "#f472b6",
      swatch: `<svg width="14" height="12" viewBox="0 0 14 12"><polygon points="7,1 12,6 7,11 2,6" fill="#f472b6"/></svg>`,
      readout: sacV3 ? metricCfg.fmt(getVal(sacV3)) : ppoV2 ? metricCfg.fmt(getVal(ppoV2)) : "--",
    },
    {
      key: "baselines",
      label: "No Action & Max Power (1)",
      color: "var(--color-rose-400)",
      swatch: `<svg width="14" height="12" viewBox="0 0 14 12"><circle cx="7" cy="6" r="4" fill="var(--color-rose-400)"/></svg>`,
      readout: noActRow ? metricCfg.fmt(getVal(noActRow)) : "--",
    },
  ];

  // Render interactive legend pills
  dom.benchFrontierLegend.innerHTML = legendSeries
    .map((s) => {
      const isHidden = state.benchFrontierHidden.has(s.key);
      return `
        <button type="button" class="frontier-pill${isHidden ? " is-hidden" : ""}" data-fseries="${s.key}" title="Click to toggle · Hover to spotlight">
          <span class="frontier-swatch">${s.swatch}</span>
          <span>${s.label}</span>
          <span class="frontier-pill-val">${s.readout}</span>
        </button>`;
    })
    .join("");

  const isVis = (k) => !state.benchFrontierHidden.has(k);

  // Gather visible Y values to compute crisp padded Y scale
  const allVals = [];
  if (isVis("hybrid")) hybCurve.forEach((p) => allVals.push(getVal(p)));
  if (isVis("ppo_v3")) ppoCurve.forEach((p) => allVals.push(getVal(p)));
  if (isVis("sa")) saCurve.forEach((p) => allVals.push(getVal(p)));
  if (isVis("random")) rsCurve.forEach((p) => allVals.push(getVal(p)));
  if (isVis("greedy") && greedyRow) allVals.push(getVal(greedyRow));
  if (isVis("rl_legacy")) [ppoV1, ppoV2, sacV3].forEach((r) => { if (r) allVals.push(getVal(r)); });
  if (isVis("baselines")) [noActRow, maxPowRow].forEach((r) => { if (r) allVals.push(getVal(r)); });
  if (!allVals.length) allVals.push(0, 10);

  let rawMin = Math.min(...allVals);
  let rawMax = Math.max(...allVals);
  if (rawMax - rawMin < 1.0) {
    rawMin -= 1.0;
    rawMax += 1.0;
  }
  const span = rawMax - rawMin;
  let yMin = metricCfg.key === "qos_outage_pct" ? Math.max(0, Math.floor((rawMin - span * 0.1) / 2) * 2) : rawMin - span * 0.12;
  let yMax = metricCfg.key === "qos_outage_pct" ? Math.ceil((rawMax + span * 0.12) / 2) * 2 : rawMax + span * 0.12;
  if (yMax - yMin < 2) yMax = yMin + 2;

  const W = 1120;
  const H = 440;
  const pad = { top: 36, right: 172, bottom: 54, left: 66 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;
  const logMin = Math.log10(0.82);
  const logMax = Math.log10(2500);
  const sx = (ev) => pad.left + ((Math.log10(Math.max(1, ev)) - logMin) / (logMax - logMin)) * plotW;
  const sy = (val) => pad.top + (1 - (val - yMin) / Math.max(1e-6, yMax - yMin)) * plotH;

  let svg = `<svg class="bench-svg" id="frontier-hero-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="All-models evaluation budget frontier">`;

  // Shaded Real-Time RL (<=100 ev) vs High-Budget Search (>100 ev) background zones
  const cut100X = sx(100);
  svg += `<rect x="${pad.left}" y="${pad.top}" width="${(cut100X - pad.left).toFixed(1)}" height="${plotH}" fill="rgba(16, 185, 129, 0.055)" />`;
  svg += `<rect x="${cut100X.toFixed(1)}" y="${pad.top}" width="${(pad.left + plotW - cut100X).toFixed(1)}" height="${plotH}" fill="rgba(139, 92, 246, 0.04)" />`;
  svg += `<line x1="${cut100X.toFixed(1)}" y1="${pad.top}" x2="${cut100X.toFixed(1)}" y2="${pad.top + plotH}" stroke="var(--color-emerald-400)" stroke-opacity="0.32" stroke-width="1.2" stroke-dasharray="4 4" />`;
  svg += `<text x="${pad.left + 10}" y="${pad.top + 16}" fill="var(--color-emerald-400)" font-size="10" font-weight="700" letter-spacing="0.06em" opacity="0.88">REAL-TIME RL ZONE (≤100 EVALS) · ${metricCfg.badge.toUpperCase()}</text>`;
  svg += `<text x="${cut100X + 10}" y="${pad.top + 16}" fill="var(--color-violet-300)" font-size="10" font-weight="700" letter-spacing="0.06em" opacity="0.85">HIGH-BUDGET REFINEMENT &amp; SEARCH (&gt;100 EVALS)</text>`;

  // Horizontal Y grid & labels
  const nYTicks = 5;
  for (let i = 0; i <= nYTicks; i++) {
    const val = yMin + ((yMax - yMin) * i) / nYTicks;
    const y = sy(val);
    svg += `<line x1="${pad.left}" y1="${y.toFixed(1)}" x2="${pad.left + plotW}" y2="${y.toFixed(1)}" stroke="var(--app-border)" stroke-width="1" />`;
    svg += `<text x="${pad.left - 10}" y="${y.toFixed(1)}" text-anchor="end" dominant-baseline="central" fill="var(--color-slate-400)" font-family="var(--font-mono)" font-size="10.5">${metricCfg.tickFmt(val)}</text>`;
  }
  svg += `<text x="18" y="${pad.top + plotH / 2}" text-anchor="middle" transform="rotate(-90 18 ${pad.top + plotH / 2})" fill="var(--color-slate-300)" font-size="11.5" font-weight="600">${metricCfg.label}</text>`;

  // Vertical X grid & log-scale checkpoint ticks
  const xTicks = [1, 6, 10, 26, 51, 100, 206, 506, 1030, 2000];
  for (const ev of xTicks) {
    const x = sx(ev);
    svg += `<line x1="${x.toFixed(1)}" y1="${pad.top}" x2="${x.toFixed(1)}" y2="${pad.top + plotH}" stroke="var(--app-border)" stroke-opacity="0.7" />`;
    svg += `<text x="${x.toFixed(1)}" y="${pad.top + plotH + 18}" text-anchor="middle" fill="var(--color-slate-300)" font-family="var(--font-mono)" font-size="10.5">${ev.toLocaleString()}</text>`;
  }
  svg += `<text x="${pad.left + plotW / 2}" y="${H - 12}" text-anchor="middle" fill="var(--color-slate-300)" font-size="11.5" font-weight="600">Network Evaluations (log scale · left = faster inference)</text>`;

  // Pre-rendered interactive hover crosshair
  svg += `<line id="frontier-crosshair" x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${pad.top + plotH}" stroke="var(--color-slate-300)" stroke-width="1.2" stroke-dasharray="3 3" opacity="0" pointer-events="none" />`;

  // Registry of every clickable/hoverable marker point across all models
  const pointsRegistry = [];
  const callouts = [];

  const regPoint = (ptData) => {
    const idx = pointsRegistry.length;
    pointsRegistry.push(ptData);
    return idx;
  };

  // Helper to compute QoS gain even on curve checkpoints that omit qos_gain_pp
  const calcGain = (pt) => (pt.qos_gain_pp !== undefined ? Number(pt.qos_gain_pp) : noActQos - Number(pt.qos_outage_pct));

  // 1. Baselines horizontal ref + markers @ 1 eval
  if (isVis("baselines")) {
    svg += `<g class="frontier-series-group" data-fgroup="baselines">`;
    if (noActRow) {
      const v = getVal(noActRow);
      const y = sy(v);
      const x = sx(1);
      svg += `<line x1="${pad.left}" y1="${y.toFixed(1)}" x2="${pad.left + plotW}" y2="${y.toFixed(1)}" stroke="var(--color-slate-400)" stroke-width="1.3" stroke-dasharray="6 4" stroke-opacity="0.7" />`;
      const idx = regPoint({
        key: "no_action",
        series: "baselines",
        model_id: "no_action",
        budget_param: null,
        label: noActRow.label,
        budget: 1,
        val: v,
        qos: noActRow.qos_outage_pct,
        gain: 0,
        sinr: noActRow.mean_sinr_db,
        p05: noActRow.p05_sinr_db,
        tp: noActRow.throughput_mbps,
        color: "var(--color-slate-300)",
        cx: x,
        cy: y,
      });
      svg += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="6" fill="var(--color-slate-400)" stroke="var(--app-surface)" stroke-width="1.8" />`;
      svg += `<circle class="frontier-hit" data-pidx="${idx}" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="13" fill="transparent" />`;
      callouts.push({ y, xEnd: pad.left + plotW, text: `No Action ${metricCfg.fmt(v)}`, color: "var(--color-slate-300)", series: "baselines" });
    }
    if (maxPowRow) {
      const v = getVal(maxPowRow);
      const y = sy(v);
      // Slight horizontal offset if very close vertically to No Action at x=1
      const closeToNoAct = noActRow && Math.abs(sy(getVal(noActRow)) - y) < 12;
      const x = sx(1) + (closeToNoAct ? 7 : 0);
      const idx = regPoint({
        key: "max_power",
        series: "baselines",
        model_id: "max_power",
        budget_param: null,
        label: maxPowRow.label,
        budget: 1,
        val: v,
        qos: maxPowRow.qos_outage_pct,
        gain: calcGain(maxPowRow),
        sinr: maxPowRow.mean_sinr_db,
        p05: maxPowRow.p05_sinr_db,
        tp: maxPowRow.throughput_mbps,
        color: "var(--color-rose-400)",
        cx: x,
        cy: y,
      });
      svg += `<polygon points="${trianglePoints(x, y, 7.2).replace(/,/g, " ")}" transform="rotate(180 ${x.toFixed(1)} ${y.toFixed(1)})" fill="var(--color-rose-400)" stroke="var(--app-surface)" stroke-width="1.5" />`;
      svg += `<circle class="frontier-hit" data-pidx="${idx}" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="13" fill="transparent" />`;
      callouts.push({ y, xEnd: x, text: `MaxP 48dBm ${metricCfg.fmt(v)}`, color: "var(--color-rose-400)", series: "baselines" });
    }
    svg += `</g>`;
  }

  // 2. Random Search (1 -> 2,000) dashed orange
  if (isVis("random") && rsCurve.length) {
    svg += `<g class="frontier-series-group" data-fgroup="random">`;
    const poly = rsCurve.map((p) => `${sx(p.budget).toFixed(1)},${sy(getVal(p)).toFixed(1)}`).join(" ");
    svg += `<polyline points="${poly}" fill="none" stroke="#f97316" stroke-width="2.4" stroke-dasharray="7 4" stroke-linecap="round" stroke-linejoin="round" />`;
    for (const p of rsCurve) {
      const cx = sx(p.budget);
      const cy = sy(getVal(p));
      const idx = regPoint({
        key: `random_${p.budget}`,
        series: "random",
        model_id: "random_search",
        budget_param: null,
        label: `Random Search (${p.budget.toLocaleString()} ev)`,
        budget: p.budget,
        val: getVal(p),
        qos: p.qos_outage_pct,
        gain: calcGain(p),
        sinr: p.mean_sinr_db,
        p05: p.p05_sinr_db,
        tp: p.throughput_mbps,
        color: "#f97316",
        cx,
        cy,
      });
      svg += `<rect x="${(cx - 3.6).toFixed(1)}" y="${(cy - 3.6).toFixed(1)}" width="7.2" height="7.2" rx="1.2" fill="#f97316" stroke="var(--app-surface)" stroke-width="1.3" />`;
      svg += `<circle class="frontier-hit" data-pidx="${idx}" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="12" fill="transparent" />`;
    }
    const last = rsCurve[rsCurve.length - 1];
    callouts.push({ y: sy(getVal(last)), xEnd: sx(last.budget), text: `Random (2k) ${metricCfg.fmt(getVal(last))}`, color: "#f97316", series: "random" });
    svg += `</g>`;
  }

  // 3. Simulated Annealing (1 -> 2,000) violet + subtle SA-2000 reference dash
  if (isVis("sa") && saCurve.length) {
    svg += `<g class="frontier-series-group" data-fgroup="sa">`;
    const last = saCurve[saCurve.length - 1];
    svg += `<line x1="${pad.left}" y1="${sy(getVal(last)).toFixed(1)}" x2="${pad.left + plotW}" y2="${sy(getVal(last)).toFixed(1)}" stroke="var(--color-violet-400)" stroke-width="1.1" stroke-dasharray="3 4" stroke-opacity="0.55" />`;
    const poly = saCurve.map((p) => `${sx(p.budget).toFixed(1)},${sy(getVal(p)).toFixed(1)}`).join(" ");
    svg += `<polyline points="${poly}" fill="none" stroke="var(--color-violet-400)" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" />`;
    for (const p of saCurve) {
      const cx = sx(p.budget);
      const cy = sy(getVal(p));
      const idx = regPoint({
        key: `sa_${p.budget}`,
        series: "sa",
        model_id: "simulated_annealing",
        budget_param: null,
        label: `Sim. Annealing (${p.budget.toLocaleString()} ev)`,
        budget: p.budget,
        val: getVal(p),
        qos: p.qos_outage_pct,
        gain: calcGain(p),
        sinr: p.mean_sinr_db,
        p05: p.p05_sinr_db,
        tp: p.throughput_mbps,
        color: "var(--color-violet-400)",
        cx,
        cy,
      });
      const r = p.budget === 2000 ? 6 : 4.3;
      svg += `<polygon points="${cx.toFixed(1)},${(cy - r).toFixed(1)} ${(cx + r).toFixed(1)},${cy.toFixed(1)} ${cx.toFixed(1)},${(cy + r).toFixed(1)} ${(cx - r).toFixed(1)},${cy.toFixed(1)}" fill="var(--color-violet-400)" stroke="var(--app-surface)" stroke-width="1.4" />`;
      svg += `<circle class="frontier-hit" data-pidx="${idx}" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="12" fill="transparent" />`;
    }
    callouts.push({ y: sy(getVal(last)), xEnd: sx(last.budget), text: `SA (2k) ${metricCfg.fmt(getVal(last))}`, color: "var(--color-violet-400)", series: "sa" });
    svg += `</g>`;
  }

  // 4. Greedy Tilt Search (~73-81 ev) amber triangle
  if (isVis("greedy") && greedyRow) {
    svg += `<g class="frontier-series-group" data-fgroup="greedy">`;
    const cx = sx(greedyRow.n_evaluations);
    const cy = sy(getVal(greedyRow));
    const idx = regPoint({
      key: "greedy_tilt",
      series: "greedy",
      model_id: "greedy_tilt",
      budget_param: null,
      label: greedyRow.label,
      budget: greedyRow.n_evaluations,
      val: getVal(greedyRow),
      qos: greedyRow.qos_outage_pct,
      gain: calcGain(greedyRow),
      sinr: greedyRow.mean_sinr_db,
      p05: greedyRow.p05_sinr_db,
      tp: greedyRow.throughput_mbps,
      color: "var(--color-amber-400)",
      cx,
      cy,
    });
    svg += `<line x1="${cx.toFixed(1)}" y1="${cy.toFixed(1)}" x2="${cx.toFixed(1)}" y2="${pad.top + plotH}" stroke="var(--color-amber-400)" stroke-opacity="0.32" stroke-dasharray="2 3" />`;
    svg += `<polygon points="${trianglePoints(cx, cy, 7.6)}" fill="var(--color-amber-400)" stroke="var(--app-surface)" stroke-width="1.5" />`;
    svg += `<circle class="frontier-hit" data-pidx="${idx}" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="13" fill="transparent" />`;
    callouts.push({ y: cy, xEnd: cx, text: `Greedy (${greedyRow.n_evaluations}) ${metricCfg.fmt(getVal(greedyRow))}`, color: "var(--color-amber-400)", series: "greedy" });
    svg += `</g>`;
  }

  // 5. PPO v3 (6 -> 200) sky blue curve
  if (isVis("ppo_v3") && ppoCurve.length) {
    svg += `<g class="frontier-series-group" data-fgroup="ppo_v3">`;
    const poly = ppoCurve.map((p) => `${sx(p.budget).toFixed(1)},${sy(getVal(p)).toFixed(1)}`).join(" ");
    svg += `<polyline points="${poly}" fill="none" stroke="var(--color-sky-400)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" />`;
    for (const p of ppoCurve) {
      const cx = sx(p.budget);
      const cy = sy(getVal(p));
      const isAct = p.budget === D.ppo_budget;
      const idx = regPoint({
        key: `ppo_v3_${p.budget}`,
        series: "ppo_v3",
        model_id: "ppo_v3",
        budget_param: p.budget,
        label: `PPO v3 (${p.budget} ev)`,
        budget: p.budget,
        val: getVal(p),
        qos: p.qos_outage_pct,
        gain: calcGain(p),
        sinr: p.mean_sinr_db,
        p05: p.p05_sinr_db,
        tp: p.throughput_mbps,
        color: "var(--color-sky-400)",
        cx,
        cy,
      });
      if (isAct) {
        svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="9.5" fill="var(--color-sky-400)" fill-opacity="0.22" stroke="var(--color-sky-400)" stroke-width="1.4" />`;
      }
      svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${isAct ? 5.6 : 4}" fill="var(--color-sky-400)" stroke="var(--app-surface)" stroke-width="1.5" />`;
      svg += `<circle class="frontier-hit" data-pidx="${idx}" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="13" fill="transparent" />`;
    }
    if (activePpoPt) {
      callouts.push({ y: sy(getVal(activePpoPt)), xEnd: sx(activePpoPt.budget), text: `PPO v3 (${activePpoPt.budget}) ${metricCfg.fmt(getVal(activePpoPt))}`, color: "var(--color-sky-400)", series: "ppo_v3" });
    }
    svg += `</g>`;
  }

  // 6. Hybrid PPO+SA (6 -> 1,030) primary thick emerald curve
  if (isVis("hybrid") && hybCurve.length) {
    svg += `<g class="frontier-series-group" data-fgroup="hybrid">`;
    const poly = hybCurve.map((p) => `${sx(p.budget).toFixed(1)},${sy(getVal(p)).toFixed(1)}`).join(" ");
    svg += `<polyline points="${poly}" fill="none" stroke="var(--color-emerald-400)" stroke-width="3.6" stroke-linecap="round" stroke-linejoin="round" />`;
    for (const p of hybCurve) {
      const cx = sx(p.budget);
      const cy = sy(getVal(p));
      const isAct = p.budget === D.hybrid_budget;
      const idx = regPoint({
        key: `hybrid_${p.budget}`,
        series: "hybrid",
        model_id: "hybrid",
        budget_param: p.budget,
        label: `Hybrid PPO+SA (${p.budget.toLocaleString()} ev)`,
        budget: p.budget,
        val: getVal(p),
        qos: p.qos_outage_pct,
        gain: calcGain(p),
        sinr: p.mean_sinr_db,
        p05: p.p05_sinr_db,
        tp: p.throughput_mbps,
        color: "var(--color-emerald-400)",
        cx,
        cy,
      });
      if (isAct) {
        svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="10.5" fill="var(--color-emerald-400)" fill-opacity="0.24" stroke="var(--color-emerald-400)" stroke-width="1.6" />`;
      }
      svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${isAct ? 6 : 4.2}" fill="var(--color-emerald-400)" stroke="var(--app-surface)" stroke-width="1.6" />`;
      svg += `<circle class="frontier-hit" data-pidx="${idx}" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="13" fill="transparent" />`;
    }
    if (activeHybPt) {
      callouts.push({ y: sy(getVal(activeHybPt)), xEnd: sx(activeHybPt.budget), text: `Hybrid (${activeHybPt.budget}) ${metricCfg.fmt(getVal(activeHybPt))}`, color: "var(--color-emerald-400)", series: "hybrid" });
    }
    svg += `</g>`;
  }

  // 7. Single-budget RL policies at 6 evals: PPO v1, PPO v2, SAC v3
  if (isVis("rl_legacy")) {
    svg += `<g class="frontier-series-group" data-fgroup="rl_legacy">`;
    const legacySpecs = [
      { row: ppoV1, id: "ppo_v1", short: "PPO v1", color: "#94a3b8", shape: "square", dx: -7 },
      { row: ppoV2, id: "ppo_v2", short: "PPO v2", color: "#22d3ee", shape: "hollow_diamond", dx: 0 },
      { row: sacV3, id: "sac_v3", short: "SAC v3", color: "#f472b6", shape: "diamond", dx: 7 },
    ];
    for (const sp of legacySpecs) {
      if (!sp.row) continue;
      const v = getVal(sp.row);
      const cy = sy(v);
      const cx = sx(sp.row.n_evaluations) + sp.dx;
      const idx = regPoint({
        key: sp.id,
        series: "rl_legacy",
        model_id: sp.id,
        budget_param: null,
        label: sp.row.label,
        budget: sp.row.n_evaluations,
        val: v,
        qos: sp.row.qos_outage_pct,
        gain: calcGain(sp.row),
        sinr: sp.row.mean_sinr_db,
        p05: sp.row.p05_sinr_db,
        tp: sp.row.throughput_mbps,
        color: sp.color,
        cx,
        cy,
      });
      if (sp.shape === "square") {
        svg += `<rect x="${(cx - 4.8).toFixed(1)}" y="${(cy - 4.8).toFixed(1)}" width="9.6" height="9.6" rx="1.5" fill="${sp.color}" stroke="var(--app-surface)" stroke-width="1.5" />`;
      } else if (sp.shape === "hollow_diamond") {
        svg += `<polygon points="${cx.toFixed(1)},${(cy - 6.2).toFixed(1)} ${(cx + 6.2).toFixed(1)},${cy.toFixed(1)} ${cx.toFixed(1)},${(cy + 6.2).toFixed(1)} ${(cx - 6.2).toFixed(1)},${cy.toFixed(1)}" fill="var(--app-surface)" stroke="${sp.color}" stroke-width="2.4" />`;
      } else {
        svg += `<polygon points="${cx.toFixed(1)},${(cy - 6.4).toFixed(1)} ${(cx + 6.4).toFixed(1)},${cy.toFixed(1)} ${cx.toFixed(1)},${(cy + 6.4).toFixed(1)} ${(cx - 6.4).toFixed(1)},${cy.toFixed(1)}" fill="${sp.color}" stroke="var(--app-surface)" stroke-width="1.4" />`;
      }
      svg += `<circle class="frontier-hit" data-pidx="${idx}" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="13" fill="transparent" />`;
      callouts.push({ y: cy, xEnd: cx, text: `${sp.short} ${metricCfg.fmt(v)}`, color: sp.color, series: "rl_legacy" });
    }
    svg += `</g>`;
  }

  // Right-gutter direct callouts with vertical de-collision solver
  callouts.sort((a, b) => a.y - b.y);
  const minGap = 19;
  const topBound = pad.top + 10;
  const botBound = pad.top + plotH - 6;
  for (let i = 0; i < callouts.length; i++) {
    callouts[i].labelY = Math.max(topBound, Math.min(botBound, callouts[i].y));
    if (i > 0 && callouts[i].labelY - callouts[i - 1].labelY < minGap) {
      callouts[i].labelY = callouts[i - 1].labelY + minGap;
    }
  }
  for (let i = callouts.length - 1; i >= 0; i--) {
    if (i === callouts.length - 1) callouts[i].labelY = Math.min(callouts[i].labelY, botBound);
    else if (callouts[i + 1].labelY - callouts[i].labelY < minGap) {
      callouts[i].labelY = Math.max(topBound, callouts[i + 1].labelY - minGap);
    }
  }

  const gutterX = pad.left + plotW + 10;
  for (const c of callouts) {
    svg += `<g class="frontier-series-group" data-fgroup="${c.series}" pointer-events="none">`;
    svg += `<line x1="${c.xEnd.toFixed(1)}" y1="${c.y.toFixed(1)}" x2="${gutterX - 3}" y2="${c.labelY.toFixed(1)}" stroke="${c.color}" stroke-opacity="0.35" stroke-width="1" stroke-dasharray="2 2" />`;
    svg += `<circle cx="${gutterX + 3}" cy="${c.labelY.toFixed(1)}" r="3.2" fill="${c.color}" />`;
    svg += `<text x="${gutterX + 10}" y="${c.labelY.toFixed(1)}" dominant-baseline="central" fill="var(--color-slate-200)" font-family="var(--font-mono)" font-size="10.2" font-weight="700">${c.text}</text>`;
    svg += `</g>`;
  }

  svg += `</svg>`;
  dom.benchLiveBudgetSvg.innerHTML = svg;

  // Bind clickable/hoverable legend pills
  const applySeriesHighlight = (activeSeries) => {
    dom.benchLiveBudgetSvg.querySelectorAll(".frontier-series-group").forEach((g) => {
      g.classList.toggle("is-dimmed", Boolean(activeSeries && g.dataset.fgroup !== activeSeries));
    });
  };
  dom.benchFrontierLegend.querySelectorAll(".frontier-pill").forEach((pill) => {
    const fkey = pill.dataset.fseries;
    pill.addEventListener("click", () => {
      if (state.benchFrontierHidden.has(fkey)) state.benchFrontierHidden.delete(fkey);
      else state.benchFrontierHidden.add(fkey);
      renderHeroBudgetFrontier(D);
    });
    pill.addEventListener("mouseenter", () => {
      if (!state.benchFrontierHidden.has(fkey)) applySeriesHighlight(fkey);
    });
    pill.addEventListener("mouseleave", () => applySeriesHighlight(null));
  });

  // Update pinned bottom spotlight readout
  const renderSpotlight = (pt) => {
    if (!pt) {
      dom.benchFrontierSpotlight.innerHTML = `<span class="micro-muted">Hover any point on the chart to inspect metrics · Click to pin</span>`;
      return;
    }
    const gStr = `${pt.gain >= 0 ? "+" : ""}${pt.gain.toFixed(2)} pp`;
    dom.benchFrontierSpotlight.innerHTML = `
      <div class="spotlight-left">
        <span class="swatch-dot" style="background:${pt.color};width:11px;height:11px"></span>
        <div>
          <div class="spotlight-title">${pt.label}</div>
          <div class="micro-muted font-mono">${pt.budget.toLocaleString()} evals · Δ vs No Action: ${gStr}</div>
        </div>
      </div>
      <div class="spotlight-chips">
        <span class="spotlight-chip">QoS <strong>${pt.qos.toFixed(2)}%</strong></span>
        <span class="spotlight-chip">SINR <strong>${pt.sinr.toFixed(2)} dB</strong></span>
        <span class="spotlight-chip">P05 <strong>${pt.p05.toFixed(2)} dB</strong></span>
        <span class="spotlight-chip">Tp <strong>${pt.tp.toFixed(1)} Mbps</strong></span>
        <button type="button" id="btn-frontier-load-map" class="btn-primary btn-xs">Load on Live Map →</button>
      </div>
    `;
    document.getElementById("btn-frontier-load-map").addEventListener("click", () => {
      jumpToLiveMap({
        model_id: pt.model_id,
        budget_param: pt.budget_param,
        label: pt.label,
      });
    });
  };

  const defaultPinned =
    pointsRegistry.find((p) => p.key === state.benchFrontierPinnedKey) ||
    pointsRegistry.find((p) => p.key === `hybrid_${D.hybrid_budget}`) ||
    pointsRegistry.find((p) => p.key === `ppo_v3_${D.ppo_budget}`) ||
    pointsRegistry[pointsRegistry.length - 1];
  renderSpotlight(defaultPinned);

  // Interactive hover crosshair & tooltip + click-to-pin
  const crosshair = document.getElementById("frontier-crosshair");
  const showTip = (pt, evt) => {
    if (crosshair) {
      crosshair.setAttribute("x1", pt.cx.toFixed(1));
      crosshair.setAttribute("x2", pt.cx.toFixed(1));
      crosshair.setAttribute("opacity", "0.75");
    }
    const gainCol = pt.gain >= 0 ? "var(--color-emerald-400)" : "var(--color-rose-400)";
    dom.benchFrontierTooltip.innerHTML = `
      <div class="tt-head">
        <span class="tt-id" style="color:${pt.color}">${pt.label}</span>
        <span class="font-mono micro-muted">${pt.budget.toLocaleString()} ev</span>
      </div>
      <div class="tt-row"><span class="tt-row-label">QoS Outage</span><strong>${pt.qos.toFixed(2)}%</strong></div>
      <div class="tt-row"><span class="tt-row-label">Δ vs No Action</span><strong style="color:${gainCol}">${pt.gain >= 0 ? "+" : ""}${pt.gain.toFixed(2)} pp</strong></div>
      <div class="tt-row"><span class="tt-row-label">Mean / P05 SINR</span><strong>${pt.sinr.toFixed(2)} / ${pt.p05.toFixed(2)} dB</strong></div>
      <div class="tt-row"><span class="tt-row-label">Throughput</span><strong>${pt.tp.toFixed(1)} Mbps</strong></div>
    `;
    dom.benchFrontierTooltip.classList.remove("hidden");

    const stageRect = dom.benchFrontierStage.getBoundingClientRect();
    const tipW = 262;
    const tipH = 148;
    let left = evt.clientX - stageRect.left + 16;
    let top = evt.clientY - stageRect.top - 24;
    if (left + tipW > stageRect.width - 8) left = evt.clientX - stageRect.left - tipW - 16;
    if (left < 8) left = 8;
    if (top + tipH > stageRect.height - 8) top = stageRect.height - tipH - 8;
    if (top < 8) top = 8;
    dom.benchFrontierTooltip.style.left = `${left}px`;
    dom.benchFrontierTooltip.style.top = `${top}px`;
  };

  dom.benchLiveBudgetSvg.querySelectorAll(".frontier-hit").forEach((hit) => {
    const pt = pointsRegistry[Number(hit.dataset.pidx)];
    if (!pt) return;
    hit.addEventListener("mouseenter", (e) => showTip(pt, e));
    hit.addEventListener("mousemove", (e) => showTip(pt, e));
    hit.addEventListener("mouseleave", () => {
      if (crosshair) crosshair.setAttribute("opacity", "0");
      dom.benchFrontierTooltip.classList.add("hidden");
    });
    hit.addEventListener("click", () => {
      state.benchFrontierPinnedKey = pt.key;
      renderSpotlight(pt);
    });
  });
}

// Pattern 8 (Right 5-col): Goal vs Actual All-Models Bar Comparison
function renderLiveGoalBars(D) {
  const saRow = D.methods.find((m) => m.id === "simulated_annealing");
  const targetQos = saRow ? saRow.qos_outage_pct : 10;
  const barModels = D.methods;
  const maxBarQ = Math.max(35, ...barModels.map((m) => m.qos_outage_pct));
  const targetBottomPct = Math.min(92, Math.max(8, (targetQos / maxBarQ) * 100));

  const meetingTarget = barModels.filter((m) => m.id !== "no_action" && m.qos_outage_pct <= targetQos + 0.5).length;
  const fastRlModels = barModels.filter((m) => m.n_evaluations <= 100 && (m.model_id.startsWith("ppo") || m.model_id === "sac_v3"));
  const bestFastRl = [...fastRlModels].sort((a, b) => a.qos_outage_pct - b.qos_outage_pct)[0];

  const shortTag = (m) => {
    if (m.id === "no_action") return "NoAct";
    if (m.id === "max_power") return "MaxP";
    if (m.id === "greedy_tilt") return "Grdy";
    if (m.id === "ppo_v1") return "Pv1";
    if (m.id === "ppo_v2") return "Pv2";
    if (m.id === "sac_v3") return "SAC";
    if (m.model_id === "ppo_v3") return `P${m.budget_param || m.n_evaluations}`;
    if (m.model_id === "hybrid") return `H${m.budget_param || m.n_evaluations}`;
    if (m.id === "random_search") return "RS2k";
    if (m.id === "simulated_annealing") return "SA2k";
    return m.id.slice(0, 4);
  };

  const barColor = (m) => {
    if (m.id === "no_action") return "var(--color-slate-500)";
    if (m.id === "max_power") return "var(--color-rose-400)";
    if (m.qos_outage_pct <= targetQos + 0.5) return "var(--color-emerald-500)";
    if (m.model_id === "ppo_v3") return "var(--color-sky-400)";
    return "var(--color-brand-500)";
  };

  dom.benchGoalBars.innerHTML = `
    <div class="goal-summary-row">
      <div class="qi-tile">
        <div class="qi-lbl">Beating / Matching SA-2000</div>
        <div class="qi-val font-mono" style="color:var(--color-emerald-400)">${meetingTarget} / ${Math.max(1, barModels.length - 1)}</div>
      </div>
      <div class="qi-tile">
        <div class="qi-lbl">Best Fast RL (≤100 ev)</div>
        <div class="qi-val font-mono">${bestFastRl ? `${bestFastRl.qos_outage_pct.toFixed(1)}%` : "--"}</div>
      </div>
    </div>
    <div class="inset-head" style="margin-bottom:0">
      <span class="sb-mini-label">All ${barModels.length} Controllers · QoS Outage %</span>
      <span class="font-mono micro-muted">Click bar → Live Map</span>
    </div>
    <div class="goal-bars-strip">
      <div class="goal-ref-line" style="bottom:${targetBottomPct.toFixed(1)}%">
        <span class="goal-ref-tag">SA-2000 (${targetQos.toFixed(1)}%)</span>
      </div>
      ${barModels
        .map((m) => {
          const hPct = Math.max(6, Math.min(100, (m.qos_outage_pct / maxBarQ) * 100));
          return `
            <div class="goal-bar-col" data-mid="${m.id}" title="${m.label}: ${m.qos_outage_pct.toFixed(2)}% QoS outage (${m.n_evaluations} evals)">
              <span class="goal-bar-val">${m.qos_outage_pct.toFixed(0)}%</span>
              <div class="goal-bar-rect" style="height:${hPct.toFixed(1)}%;background:${barColor(m)}"></div>
              <span class="goal-bar-lbl">${shortTag(m)}</span>
            </div>`;
        })
        .join("")}
    </div>
  `;
  dom.benchGoalBars.querySelectorAll(".goal-bar-col").forEach((col) => {
    col.addEventListener("click", () => {
      const m = barModels.find((row) => row.id === col.dataset.mid);
      if (m) jumpToLiveMap(m);
    });
  });
}

// Pattern 7: 9-Cell x All Controllers Intensity Heatmap Matrix
function renderLiveHeatmap(D) {
  const methods = D.methods;
  const metric = state.benchHeatmapMetric; // qos | sinr | load
  const cols = methods.length;
  dom.benchHeatmapWrap.innerHTML = "";

  const grid = document.createElement("div");
  grid.className = "hm-grid";
  grid.style.gridTemplateColumns = `68px repeat(${cols}, minmax(54px, 1fr))`;

  // Header row
  const corner = document.createElement("div");
  corner.className = "hm-col-head";
  corner.textContent = "Cell";
  grid.appendChild(corner);
  for (const m of methods) {
    const h = document.createElement("div");
    h.className = "hm-col-head";
    h.title = m.label;
    h.textContent = m.label.replace("Simulated Annealing", "SA").replace("Random Search", "Rand").replace("Greedy Tilt Search", "Greedy").replace("Max Power (48 dBm)", "MaxP").replace("Hybrid PPO+SA", "Hyb");
    grid.appendChild(h);
  }

  const getVal = (m, cellIdx) =>
    metric === "qos" ? m.cell_qos_ratios[cellIdx] : metric === "sinr" ? m.cell_mean_sinr_db[cellIdx] : m.cell_loads[cellIdx];

  const bucketStyle = (val) => {
    if (metric === "qos") {
      // Lower QoS outage % is better (emerald), higher is worse (rose)
      if (val <= 5) return "background:rgba(34,197,94,0.22);color:var(--color-emerald-400)";
      if (val <= 15) return "background:rgba(59,130,246,0.2);color:var(--color-sky-400)";
      if (val <= 30) return "background:rgba(234,179,8,0.2);color:var(--color-amber-400)";
      if (val <= 50) return "background:rgba(239,68,68,0.24);color:var(--color-rose-400)";
      return "background:rgba(239,68,68,0.42);color:var(--color-rose-300)";
    }
    if (metric === "sinr") {
      if (val >= 14) return "background:rgba(34,197,94,0.26);color:var(--color-emerald-400)";
      if (val >= 8) return "background:rgba(59,130,246,0.2);color:var(--color-sky-400)";
      if (val >= 3) return "background:rgba(234,179,8,0.2);color:var(--color-amber-400)";
      return "background:rgba(239,68,68,0.28);color:var(--color-rose-400)";
    }
    // Load (UE count)
    if (val <= 0.1) return "background:var(--app-surface-elevated);color:var(--color-slate-500)";
    if (val <= 6) return "background:rgba(59,130,246,0.16);color:var(--color-sky-400)";
    if (val <= 12) return "background:rgba(16,185,129,0.22);color:var(--color-emerald-400)";
    return "background:rgba(234,179,8,0.24);color:var(--color-amber-400)";
  };

  for (let c = 0; c < 9; c++) {
    const lbl = document.createElement("div");
    lbl.className = "hm-row-lbl";
    lbl.textContent = `S${Math.floor(c / 3)}·C${c % 3}`;
    grid.appendChild(lbl);

    for (const m of methods) {
      const val = getVal(m, c);
      const tile = document.createElement("div");
      tile.className = "hm-cell";
      tile.style.cssText = bucketStyle(val);
      tile.textContent = metric === "qos" ? `${val.toFixed(0)}%` : metric === "sinr" ? `${val.toFixed(1)}` : `${val.toFixed(0)}`;
      tile.addEventListener("mouseenter", () => {
        dom.benchHeatmapInspector.innerHTML = `
          <div><strong>${state.meta.cell_names[c]}</strong> under <strong>${m.label}</strong>:
            <span class="font-mono">QoS Outage <strong>${m.cell_qos_ratios[c].toFixed(1)}%</strong> · Mean SINR <strong>${m.cell_mean_sinr_db[c].toFixed(1)} dB</strong> · Load <strong>${m.cell_loads[c]} UEs</strong></span>
          </div>
          <div class="hm-legend"><span>Worst</span><span class="hm-swatch" style="background:rgba(239,68,68,0.42)"></span><span class="hm-swatch" style="background:rgba(234,179,8,0.22)"></span><span class="hm-swatch" style="background:rgba(59,130,246,0.22)"></span><span class="hm-swatch" style="background:rgba(34,197,94,0.26)"></span><span>Best</span></div>
        `;
      });
      grid.appendChild(tile);
    }
  }
  dom.benchHeatmapWrap.appendChild(grid);

  dom.benchHeatmapInspector.innerHTML = `
    <span class="micro-muted">Hover any cell tile above to inspect per-sector QoS %, SINR, and UE load.</span>
    <div class="hm-legend"><span>Worst</span><span class="hm-swatch" style="background:rgba(239,68,68,0.42)"></span><span class="hm-swatch" style="background:rgba(234,179,8,0.22)"></span><span class="hm-swatch" style="background:rgba(59,130,246,0.22)"></span><span class="hm-swatch" style="background:rgba(34,197,94,0.26)"></span><span>Best</span></div>
  `;

  // 4 Footer Insight Cards (Pattern 7)
  const bestQos = [...methods].sort((a, b) => a.qos_outage_pct - b.qos_outage_pct)[0];
  const fastRl = [...methods.filter((m) => m.model_id.startsWith("ppo") || m.model_id === "sac_v3")].sort((a, b) => a.qos_outage_pct - b.qos_outage_pct)[0] || bestQos;
  const bestSinr = [...methods].sort((a, b) => b.mean_sinr_db - a.mean_sinr_db)[0];
  const bestP05 = [...methods].sort((a, b) => b.p05_sinr_db - a.p05_sinr_db)[0];

  dom.benchHeatmapInsights.innerHTML = `
    <div class="hm-insight-card"><div class="qi-lbl">Lowest QoS Outage</div><div class="qi-val font-mono">${bestQos.qos_outage_pct.toFixed(2)}%</div><div class="micro-muted">${bestQos.label}</div></div>
    <div class="hm-insight-card"><div class="qi-lbl">Best Pure RL Policy</div><div class="qi-val font-mono">${fastRl.qos_outage_pct.toFixed(2)}%</div><div class="micro-muted">${fastRl.label} (${fastRl.n_evaluations} ev)</div></div>
    <div class="hm-insight-card"><div class="qi-lbl">Highest Mean SINR</div><div class="qi-val font-mono">${bestSinr.mean_sinr_db.toFixed(2)} dB</div><div class="micro-muted">${bestSinr.label}</div></div>
    <div class="hm-insight-card"><div class="qi-lbl">Best Edge (5th-Pctl) SINR</div><div class="qi-val font-mono">${bestP05.p05_sinr_db.toFixed(2)} dB</div><div class="micro-muted">${bestP05.label}</div></div>
  `;
}

// Pattern 5 + Section 7.2 Live Leaderboard Table
function renderLiveLeaderboard(D) {
  const sorted = [...D.methods].sort((a, b) => a.qos_outage_pct - b.qos_outage_pct || b.mean_sinr_db - a.mean_sinr_db);
  dom.benchLiveTable.innerHTML = `
    <table class="bench-table">
      <thead>
        <tr>
          <th>Controller</th>
          <th>Group</th>
          <th>Evals</th>
          <th>QoS Outage</th>
          <th>Recovery</th>
          <th>Mean SINR</th>
          <th>P05 SINR</th>
          <th>Throughput</th>
          <th>Map Action</th>
        </tr>
      </thead>
      <tbody>
        ${sorted
          .map(
            (m) => `
          <tr>
            <td><strong>${m.label}</strong></td>
            <td><span class="status-badge badge-neutral">${m.group}</span></td>
            <td>${m.n_evaluations.toLocaleString()}</td>
            <td><strong>${m.qos_outage_pct.toFixed(2)}%</strong></td>
            <td style="color:${m.qos_gain_pp >= 0 ? "var(--color-emerald-400)" : "var(--color-rose-400)"};font-weight:700">${m.qos_gain_pp >= 0 ? "+" : ""}${m.qos_gain_pp.toFixed(2)} pp</td>
            <td>${m.mean_sinr_db.toFixed(2)} dB</td>
            <td>${m.p05_sinr_db.toFixed(2)} dB</td>
            <td>${m.throughput_mbps.toFixed(1)} Mbps</td>
            <td><button type="button" class="btn-secondary btn-2xs lb-open-btn" data-mid="${m.id}">Open Map →</button></td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;
  dom.benchLiveTable.querySelectorAll(".lb-open-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const m = D.methods.find((row) => row.id === btn.dataset.mid);
      if (m) jumpToLiveMap(m);
    });
  });
}

// ============================================================================
// Frozen Benchmarks Sub-View (v3-final)
// ============================================================================
async function loadAndRenderBenchmarks() {
  if (!state.benchmarks) {
    if (state.engineMode === "standalone") {
      const bundle = await loadStaticBundle();
      state.benchmarks = bundle.benchmarks;
    } else {
      const res = await fetch(apiUrl("/api/benchmarks"));
      if (!res.ok) return;
      state.benchmarks = await res.json();
    }
  }
  renderBenchmarks();
}

function renderBenchmarks() {
  const B = state.benchmarks;
  const otype = state.benchOutageType;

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
    no_action: "var(--color-slate-500)",
    max_power: "var(--color-rose-400)",
    greedy_tilt: "var(--color-amber-400)",
    random_search_2000: "var(--color-sky-400)",
    simulated_annealing_2000: "var(--color-violet-400)",
    ppo_v3_last: "var(--color-sky-300)",
    ppo_v3_best5: "var(--color-emerald-400)",
    hybrid_26: "var(--color-emerald-400)",
    hybrid_51: "var(--color-emerald-400)",
    hybrid_96: "var(--color-emerald-500)",
    hybrid_206: "var(--color-emerald-500)",
  };

  // Pattern 5: Horizontal Progress Breakdown Comparison
  const compRows = B.comparison.filter((r) => r.outage_type === otype);
  const maxVal = Math.max(40, ...compRows.map((r) => r.mean));
  dom.chartComparison.innerHTML = compRows
    .map((r) => {
      const pct = Math.max(4, Math.min(100, (r.mean / maxVal) * 100));
      return `
        <div class="prog-row">
          <div class="prog-top">
            <span class="prog-name">${niceNames[r.method] || r.method}</span>
            <span class="prog-val font-mono">${r.mean.toFixed(2)} ± ${r.std.toFixed(2)}%</span>
          </div>
          <div class="prog-track">
            <div class="prog-fill" style="width:${pct.toFixed(1)}%;background:${barColors[r.method] || "var(--color-brand-500)"}"></div>
          </div>
        </div>`;
    })
    .join("");

  // Bootstrap table
  const bootRows = B.bootstrap.filter((r) => r.outage_type === otype);
  dom.tableBootstrap.innerHTML = `
    <table class="bench-table">
      <thead><tr><th>Method</th><th>vs Comparator</th><th>Diff (pp)</th><th>95% CI</th></tr></thead>
      <tbody>
        ${bootRows
          .map((r) => {
            const cls = r.mean_diff_pp < 0 ? "color:var(--color-emerald-400)" : r.ci95_low_pp > 0 ? "color:var(--color-rose-400)" : "color:var(--color-slate-400)";
            return `<tr><td>${niceNames[r.method] || r.method}</td><td>${niceNames[r.comparator] || r.comparator}</td><td style="${cls};font-weight:700">${r.mean_diff_pp > 0 ? "+" : ""}${r.mean_diff_pp.toFixed(2)}</td><td>[${r.ci95_low_pp.toFixed(2)}, ${r.ci95_high_pp.toFixed(2)}]</td></tr>`;
          })
          .join("")}
      </tbody>
    </table>
  `;

  // Pure SVG Log-Scale Budget Curve (adapts to all 10 theme states)
  const bRows = B.budget_curve.filter((r) => r.outage_type === otype);
  const seriesColors = {
    random_search: "var(--color-sky-400)",
    coordinate_descent: "var(--color-amber-400)",
    simulated_annealing: "var(--color-violet-400)",
    hybrid_ppo_v3_sa: "var(--color-emerald-400)",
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
  const ch = 265;
  const mL = 44; const mR = 16; const mT = 24; const mB = 42;
  const logMin = Math.log10(4); const logMax = Math.log10(2600);
  const sx = (b) => mL + ((Math.log10(b) - logMin) / (logMax - logMin)) * (cw - mL - mR);
  const sy = (q) => mT + (1 - Math.max(0, Math.min(40, q)) / 40) * (ch - mT - mB);

  let budSvg = `<svg class="bench-svg" viewBox="0 0 ${cw} ${ch}">`;
  for (const q of [0, 10, 20, 30, 40]) {
    budSvg += `<line x1="${mL}" y1="${sy(q)}" x2="${cw - mR}" y2="${sy(q)}" stroke="var(--app-border)" />`;
    budSvg += `<text x="${mL - 6}" y="${sy(q) + 3}" text-anchor="end" fill="var(--color-slate-500)" font-family="var(--font-mono)" font-size="10">${q}%</text>`;
  }
  for (const b of [5, 10, 25, 50, 100, 200, 500, 2000]) {
    budSvg += `<line x1="${sx(b)}" y1="${mT}" x2="${sx(b)}" y2="${ch - mB}" stroke="var(--app-border)" />`;
    budSvg += `<text x="${sx(b)}" y="${ch - mB + 14}" text-anchor="middle" fill="var(--color-slate-500)" font-family="var(--font-mono)" font-size="9.5">${b}</text>`;
  }
  budSvg += `<text x="${(mL + cw - mR) / 2}" y="${ch - 6}" text-anchor="middle" fill="var(--color-slate-400)" font-size="10.5">Network Evaluations (log scale)</text>`;

  for (const [m, pts] of byMethod.entries()) {
    const sorted = [...pts].sort((a, b) => a.budget - b.budget);
    const col = seriesColors[m] || "var(--color-brand-400)";
    const poly = sorted.map((p) => `${sx(p.budget).toFixed(1)},${sy(p.qos_outage_pct).toFixed(1)}`).join(" ");
    budSvg += `<polyline points="${poly}" fill="none" stroke="${col}" stroke-width="${m === "hybrid_ppo_v3_sa" ? 2.8 : 2}" />`;
    for (const p of sorted) {
      budSvg += `<circle cx="${sx(p.budget).toFixed(1)}" cy="${sy(p.qos_outage_pct).toFixed(1)}" r="${p.budget === 6 ? 5 : 3.5}" fill="${col}" stroke="var(--app-surface)" stroke-width="1.2"><title>${seriesLabels[m] || m} @ ${p.budget} evals: ${p.qos_outage_pct.toFixed(2)}%</title></circle>`;
    }
  }
  let lx = mL + 4;
  for (const [m, lbl] of Object.entries(seriesLabels)) {
    budSvg += `<rect x="${lx}" y="4" width="9" height="9" rx="2" fill="${seriesColors[m]}" />`;
    budSvg += `<text x="${lx + 13}" y="12" fill="var(--color-slate-300)" font-size="10.5" font-weight="600">${lbl}</text>`;
    lx += 126;
  }
  budSvg += `</svg>`;
  dom.chartBudget.innerHTML = budSvg;

  // Closed-Loop + Detector tables
  dom.benchClosedLoop.innerHTML = `
    <table class="bench-table">
      <thead><tr><th>Outage</th><th>Oracle QoS</th><th>Detected QoS</th><th>Gap</th><th>Ctrl Exact</th></tr></thead>
      <tbody>
        ${B.closed_loop
          .map(
            (r) =>
              `<tr><td>${r.outage_type}</td><td>${r.oracle_qos_mean.toFixed(2)} ± ${r.oracle_qos_std.toFixed(2)}%</td><td>${r.detected_qos_mean.toFixed(2)} ± ${r.detected_qos_std.toFixed(2)}%</td><td style="color:var(--color-emerald-400);font-weight:700">${r.qos_gap_pct > 0 ? "+" : ""}${r.qos_gap_pct.toFixed(2)} pt</td><td><strong>${r.control_exact_pct.toFixed(1)}%</strong></td></tr>`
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
              `<tr><td><strong>${r.class}</strong></td><td>${Number(r.precision).toFixed(3)}</td><td>${Number(r.recall).toFixed(3)}</td><td style="color:var(--color-brand-400);font-weight:700">${Number(r.f1).toFixed(3)}</td><td>${r.support}</td></tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;

  const stressPpo = B.stress.filter((r) => r.method === "ppo_v3_best5" && (r.outage_type === otype || r.stress === "double_cell"));
  dom.benchStress.innerHTML = `
    <table class="bench-table">
      <thead><tr><th>Stress Axis</th><th>Setting</th><th>PPO v3 QoS</th><th>Gain vs No-Act</th></tr></thead>
      <tbody>
        ${stressPpo
          .map(
            (r) =>
              `<tr><td>${r.stress}</td><td>${r.setting}</td><td><strong>${Number(r.qos_mean).toFixed(2)}%</strong></td><td style="color:var(--color-emerald-400);font-weight:700">−${Number(r.qos_gain_vs_no_action).toFixed(2)} pt</td></tr>`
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

  dom.benchFigures.innerHTML = "";
  const priorityFigs = B.figures.filter((f) => f.startsWith("final_") || f.includes("detector_v3") || f.includes("ablation") || f.includes("learning_curve_ppo_v3"));
  for (const fname of priorityFigs) {
    const fSrc = figureUrl(fname);
    const card = document.createElement("div");
    card.className = "fig-thumb";
    card.innerHTML = `<img src="${fSrc}" alt="${fname}" loading="lazy" /><div class="fig-thumb-cap">${fname}</div>`;
    card.addEventListener("click", () => {
      dom.figModalTitle.textContent = `results/figures/${fname}`;
      dom.figModalImg.src = fSrc;
      dom.figModal.classList.remove("hidden");
    });
    dom.benchFigures.appendChild(card);
  }
}

init().catch((err) => {
  console.error("Failed to initialize RL·SON NOC Workspace:", err);
  dom.modelInsightText.textContent = `Initialization error: ${err.message}`;
});
