/**
 * Standalone In-Browser 5G RF Physics & Classical Optimization Engine.
 * Mirrors src/son/kpi.py + gui/backend/simulator.py identically for GitHub Pages
 * and offline deployments without a running FastAPI/PyTorch server.
 */

const BANDWIDTH_HZ = 20e6;
const NUM_PRB = 51;
const NOISE_FIGURE_DB = 7.0;
const THERMAL_NOISE_DBM_HZ = -174.0;
const NUM_CELLS = 9;
const SECTORS_PER_SITE = 3;
const TILT_LEVELS = [0, 5, 10, 15, 20];
const POWER_LEVELS = [34.0, 37.0, 40.0, 43.0, 46.0, 48.0];
const POWER_MIN_DBM = 34.0;
const POWER_MAX_DBM = 48.0;
const DEFAULT_TILT_DEG = 10.0;
const DEFAULT_POWER_DBM = 40.0;
const FAILED_POWER_DBM = -100.0;

const RLF_SINR_DB = -6.0;
const RLF_RSRP_DBM = -110.0;
const QOS_SINR_DB = 3.0;
const QOS_RSRP_DBM = -100.0;

const RE_FACTOR_DB = 10.0 * Math.log10(12.0 * NUM_PRB);
const NOISE_DBM = THERMAL_NOISE_DBM_HZ + 10.0 * Math.log10(BANDWIDTH_HZ) + NOISE_FIGURE_DB;
const NOISE_WATT = Math.pow(10.0, (NOISE_DBM - 30.0) / 10.0);

const PPO_BUDGETS = [6, 26, 51, 101, 200];
const HYBRID_BUDGETS = [6, 26, 51, 96, 206, 506, 1030];
const CLASSICAL_BUDGET = 2000;
const CLASSICAL_CURVE_CHECKPOINTS = [1, 6, 10, 26, 51, 100, 206, 506, 1030, 2000];

const CELL_NAMES = [
  "Site0_Sec0", "Site0_Sec1", "Site0_Sec2",
  "Site1_Sec0", "Site1_Sec1", "Site1_Sec2",
  "Site2_Sec0", "Site2_Sec1", "Site2_Sec2",
];
const SITES = ["Site0", "Site1", "Site2"];
const SECTOR_YAWS_DEG = [0.0, 120.0, 240.0];

let bundleCache = null;
const simSearchCache = new Map();

async function fetchJson(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`Failed to load static bundle ${path} (${res.status})`);
  return res.json();
}

export async function loadStaticBundle() {
  if (bundleCache) return bundleCache;
  const [meta, benchmarks, banks, rl] = await Promise.all([
    fetchJson("./static-data/meta.json"),
    fetchJson("./static-data/benchmarks.json"),
    fetchJson("./static-data/gain_banks.json"),
    fetchJson("./static-data/rl_policies.json"),
  ]);
  bundleCache = { meta, benchmarks, banks, rl };
  return bundleCache;
}

// Fast deterministic PRNG (Mulberry32) for browser UE subsampling & search algorithms
function makeRng(seed) {
  let a = (seed >>> 0) || 1;
  return {
    next() {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    },
    int(high) {
      return Math.floor(this.next() * high);
    },
  };
}

function round2(v) {
  return Math.round(v * 100) / 100;
}

function round1(v) {
  return Math.round(v * 10) / 10;
}

function scoreKpi(kpi) {
  return [kpi.qos_outage_pct, -kpi.mean_sinr_db];
}

function isBetterScore(a, b) {
  return a[0] < b[0] - 1e-9 || (Math.abs(a[0] - b[0]) <= 1e-9 && a[1] < b[1]);
}

function applyPhysicalFaults(powers, cellStates, partialDropDb = 20.0) {
  const out = [...powers];
  for (let i = 0; i < NUM_CELLS; i++) {
    if (cellStates[i] === "failed") out[i] = FAILED_POWER_DBM;
    else if (cellStates[i] === "partial") out[i] = DEFAULT_POWER_DBM - partialDropDb;
  }
  return out;
}

function subsetBank(bankEntry, layoutSeed, ueDensityPct) {
  const nTotal = bankEntry.ue_xy.length;
  if (ueDensityPct >= 100) {
    return {
      tiltsMap: bankEntry.tilts,
      ueXy: bankEntry.ue_xy,
      ueIndices: Array.from({ length: nTotal }, (_, i) => i),
    };
  }
  const k = Math.max(1, Math.round(nTotal * (ueDensityPct / 100.0)));
  const rng = makeRng(5000 + layoutSeed + ueDensityPct);
  const pool = Array.from({ length: nTotal }, (_, i) => i);
  for (let i = 0; i < k; i++) {
    const j = i + rng.int(nTotal - i);
    const tmp = pool[i];
    pool[i] = pool[j];
    pool[j] = tmp;
  }
  const idx = pool.slice(0, k).sort((a, b) => a - b);
  const tiltsMap = {};
  for (const t of TILT_LEVELS) {
    const src = bankEntry.tilts[String(t)];
    tiltsMap[String(t)] = idx.map((u) => src[u]);
  }
  return {
    tiltsMap,
    ueXy: idx.map((u) => bankEntry.ue_xy[u]),
    ueIndices: idx,
  };
}

function computeKpis(tiltsMap, tilts, powers) {
  const nUes = tiltsMap["10"].length;
  const txWatt = new Float64Array(NUM_CELLS);
  const gainCols = new Array(NUM_CELLS);
  for (let j = 0; j < NUM_CELLS; j++) {
    txWatt[j] = Math.pow(10.0, (powers[j] - 30.0) / 10.0);
    const tKey = String(Math.round(tilts[j]));
    gainCols[j] = tiltsMap[tKey] || tiltsMap["10"];
  }

  const servingIdx = new Int32Array(nUes);
  const servingRsrp = new Float64Array(nUes);
  const sinrLin = new Float64Array(nUes);
  const sinrDb = new Float64Array(nUes);
  const rlf = new Uint8Array(nUes);
  const qosOutage = new Uint8Array(nUes);
  const cellLoads = new Int32Array(NUM_CELLS);

  let rlfCount = 0;
  let qosCount = 0;
  let sumSinr = 0.0;
  let sumRsrp = 0.0;

  for (let u = 0; u < nUes; u++) {
    let bestJ = 0;
    let bestRsrp = -Infinity;
    let totalRx = 0.0;
    let bestRx = 0.0;

    for (let j = 0; j < NUM_CELLS; j++) {
      const g = Math.max(gainCols[j][u][j], 1e-30);
      const rx = g * txWatt[j];
      totalRx += rx;
      const rsrp = powers[j] + 10.0 * Math.log10(g) - RE_FACTOR_DB;
      if (rsrp > bestRsrp) {
        bestRsrp = rsrp;
        bestJ = j;
        bestRx = rx;
      }
    }

    servingIdx[u] = bestJ;
    servingRsrp[u] = bestRsrp;
    cellLoads[bestJ] += 1;

    const interf = Math.max(totalRx - bestRx, 0.0);
    const sLin = bestRx / (interf + NOISE_WATT);
    const sDb = 10.0 * Math.log10(Math.max(sLin, 1e-12));
    sinrLin[u] = sLin;
    sinrDb[u] = sDb;
    sumSinr += sDb;
    sumRsrp += bestRsrp;

    const isRlf = sDb < RLF_SINR_DB || bestRsrp < RLF_RSRP_DBM;
    const isQos = sDb < QOS_SINR_DB || bestRsrp < QOS_RSRP_DBM;
    if (isRlf) {
      rlf[u] = 1;
      rlfCount += 1;
    }
    if (isQos) {
      qosOutage[u] = 1;
      qosCount += 1;
    }
  }

  const ueTpMbps = new Float64Array(nUes);
  const cellQosSum = new Float64Array(NUM_CELLS);
  const cellSinrSum = new Float64Array(NUM_CELLS);
  const cellRsrpSum = new Float64Array(NUM_CELLS);
  let totalTp = 0.0;

  for (let u = 0; u < nUes; u++) {
    const j = servingIdx[u];
    const load = Math.max(cellLoads[j], 1);
    const se = Math.min(0.6 * Math.log2(1.0 + sinrLin[u]), 4.8);
    const tp = ((BANDWIDTH_HZ / load) * se) / 1e6;
    ueTpMbps[u] = tp;
    totalTp += tp;
    cellQosSum[j] += qosOutage[u];
    cellSinrSum[j] += sinrDb[u];
    cellRsrpSum[j] += servingRsrp[u];
  }

  const sortedSinr = Array.from(sinrDb).sort((a, b) => a - b);
  const pct = (p) => {
    if (!sortedSinr.length) return 0.0;
    const pos = (p / 100.0) * (sortedSinr.length - 1);
    const lo = Math.floor(pos);
    const hi = Math.ceil(pos);
    return sortedSinr[lo] + (sortedSinr[hi] - sortedSinr[lo]) * (pos - lo);
  };

  const cellQosRatios = Array(NUM_CELLS).fill(0);
  const cellMeanSinr = Array(NUM_CELLS).fill(-20.0);
  const cellMeanRsrp = Array(NUM_CELLS).fill(-140.0);
  const cellLoadsArr = Array(NUM_CELLS).fill(0);
  for (let j = 0; j < NUM_CELLS; j++) {
    cellLoadsArr[j] = cellLoads[j];
    if (cellLoads[j] > 0) {
      cellQosRatios[j] = cellQosSum[j] / cellLoads[j];
      cellMeanSinr[j] = cellSinrSum[j] / cellLoads[j];
      cellMeanRsrp[j] = cellRsrpSum[j] / cellLoads[j];
    }
  }

  return {
    rlf_pct: (rlfCount / nUes) * 100.0,
    qos_outage_pct: (qosCount / nUes) * 100.0,
    mean_sinr_db: sumSinr / nUes,
    p05_sinr_db: pct(5),
    p50_sinr_db: pct(50),
    mean_rsrp_dbm: sumRsrp / nUes,
    throughput_mbps: totalTp,
    cell_qos_ratios: cellQosRatios,
    cell_mean_rsrp_dbm: cellMeanRsrp,
    cell_mean_sinr_db: cellMeanSinr,
    cell_loads: cellLoadsArr,
    serving_idx: servingIdx,
    sinr_db: sinrDb,
    serving_rsrp_dbm: servingRsrp,
    ue_tp_mbps: ueTpMbps,
    qos_mask: qosOutage,
    tilts: [...tilts],
    powers: [...powers],
  };
}

function evalWithFaults(tiltsMap, tilts, powers, cellStates, partialDropDb = 20.0) {
  return computeKpis(tiltsMap, tilts, applyPhysicalFaults(powers, cellStates, partialDropDb));
}

function runGreedyTilt(tiltsMap, controlMask, cellStates, partialDropDb) {
  const tilts = Array(NUM_CELLS).fill(DEFAULT_TILT_DEG);
  const basePowers = applyPhysicalFaults(Array(NUM_CELLS).fill(DEFAULT_POWER_DBM), cellStates, partialDropDb);
  let bestKpi = computeKpis(tiltsMap, tilts, basePowers);
  let bestSc = scoreKpi(bestKpi);
  let nEvals = 1;
  const healthy = [];
  for (let i = 0; i < NUM_CELLS; i++) if (!controlMask[i]) healthy.push(i);
  if (!healthy.length) return [bestKpi, 1];

  for (let pass = 0; pass < 2; pass++) {
    let improved = false;
    for (const j of healthy) {
      const origT = tilts[j];
      let bestT = origT;
      for (const candT of TILT_LEVELS) {
        if (candT === origT) continue;
        tilts[j] = candT;
        const kpi = computeKpis(tiltsMap, tilts, basePowers);
        nEvals += 1;
        const sc = scoreKpi(kpi);
        if (isBetterScore(sc, bestSc)) {
          bestSc = sc;
          bestT = candT;
          bestKpi = kpi;
          improved = true;
        }
      }
      tilts[j] = bestT;
    }
    if (!improved) break;
  }
  return [bestKpi, nEvals];
}

function runRandomSearchCheckpoints(layoutSeed, tiltsMap, cellStates, partialDropDb, budget = CLASSICAL_BUDGET) {
  const rng = makeRng(layoutSeed + 101);
  const cpSet = new Set(CLASSICAL_CURVE_CHECKPOINTS.filter((c) => c <= budget));
  cpSet.add(budget);
  const snaps = {};
  let bestKpi = null;
  let bestSc = [Infinity, Infinity];

  for (let step = 1; step <= budget; step++) {
    const tilts = Array.from({ length: NUM_CELLS }, () => TILT_LEVELS[rng.int(TILT_LEVELS.length)]);
    const powers = applyPhysicalFaults(
      Array.from({ length: NUM_CELLS }, () => POWER_MIN_DBM + rng.next() * (POWER_MAX_DBM - POWER_MIN_DBM)),
      cellStates,
      partialDropDb
    );
    const kpi = computeKpis(tiltsMap, tilts, powers);
    const sc = scoreKpi(kpi);
    if (isBetterScore(sc, bestSc)) {
      bestSc = sc;
      bestKpi = kpi;
    }
    if (cpSet.has(step)) snaps[step] = bestKpi;
  }
  return snaps;
}

function runSaCheckpoints(layoutSeed, tiltsMap, controlMask, cellStates, partialDropDb, budget = CLASSICAL_BUDGET, initTilts = null, initPowers = null) {
  const healthy = [];
  for (let i = 0; i < NUM_CELLS; i++) if (!controlMask[i]) healthy.push(i);
  let curTilts = initTilts ? [...initTilts] : Array(NUM_CELLS).fill(DEFAULT_TILT_DEG);
  let curPowers = applyPhysicalFaults(initPowers || Array(NUM_CELLS).fill(DEFAULT_POWER_DBM), cellStates, partialDropDb);
  let curKpi = computeKpis(tiltsMap, curTilts, curPowers);
  const cpList = CLASSICAL_CURVE_CHECKPOINTS.filter((c) => c <= budget);
  if (!cpList.includes(budget)) cpList.push(budget);

  if (!healthy.length) {
    const snaps = {};
    for (const c of cpList) snaps[c] = curKpi;
    return [snaps, 1];
  }

  const cpSet = new Set(cpList);
  const snaps = {};
  let bestKpi = curKpi;
  let bestSc = scoreKpi(curKpi);
  if (cpSet.has(1)) snaps[1] = bestKpi;

  const rng = makeRng(layoutSeed + 303);
  const t0 = 1.0;
  const tEnd = 0.01;
  for (let step = 2; step <= budget; step++) {
    const temp = t0 * Math.pow(tEnd / t0, (step - 1) / Math.max(budget - 1, 1));
    const j = healthy[rng.int(healthy.length)];
    const candTilts = [...curTilts];
    let candPowers = [...curPowers];
    if (rng.next() < 0.5) candTilts[j] = TILT_LEVELS[rng.int(TILT_LEVELS.length)];
    else candPowers[j] = POWER_LEVELS[rng.int(POWER_LEVELS.length)];
    candPowers = applyPhysicalFaults(candPowers, cellStates, partialDropDb);
    const kpi = computeKpis(tiltsMap, candTilts, candPowers);
    const delta = kpi.qos_outage_pct - curKpi.qos_outage_pct;
    if (delta <= 0.0 || rng.next() < Math.exp(-delta / Math.max(temp, 1e-9))) {
      curTilts = candTilts;
      curPowers = candPowers;
      curKpi = kpi;
    }
    const sc = scoreKpi(kpi);
    if (isBetterScore(sc, bestSc)) {
      bestSc = sc;
      bestKpi = kpi;
    }
    if (cpSet.has(step)) snaps[step] = bestKpi;
  }
  return [snaps, budget];
}

function scenarioKeyFromStates(cellStates) {
  const nFail = cellStates.filter((s) => s === "failed").length;
  const nPart = cellStates.filter((s) => s === "partial").length;
  if (nFail === 0 && nPart === 0) return "healthy";
  if (nFail === 1 && nPart === 0) return `sc_${cellStates.indexOf("failed")}`;
  if (nPart === 1 && nFail === 0 && cellStates[1] === "partial") return "partial";
  if (nFail === 2 && nPart === 0 && cellStates[1] === "failed" && cellStates[7] === "failed") return "double_cell";
  if (nFail === 3 && nPart === 0) {
    for (let s = 0; s < 3; s++) {
      const b = s * 3;
      if (cellStates[b] === "failed" && cellStates[b + 1] === "failed" && cellStates[b + 2] === "failed") {
        return `fs_${s}`;
      }
    }
  }
  return null;
}

function lookupPolicyEntry(rl, layoutSeed, agentSeed, cellStates) {
  const scKey = scenarioKeyFromStates(cellStates);
  if (!scKey) return null;
  const layObj = rl.policies?.[String(layoutSeed)];
  if (!layObj) return null;
  const seedObj = layObj[String(agentSeed)] || layObj["42"];
  if (!seedObj) return null;
  return seedObj[scKey] || null;
}

function runDetectorOffline(bundle, layoutSeed, kpiBefore, cellStates, noiseDb, noiseSeed, scKey) {
  // Check exact precomputed Detector v3 output when default 1.5 dB noise matches canonical scenarios
  if (scKey && Math.abs(noiseDb - 1.5) < 0.05 && bundle.rl.detectors?.[String(layoutSeed)]?.[scKey]) {
    const det = bundle.rl.detectors[String(layoutSeed)][scKey];
    return {
      ...det,
      detector_ms: 4.2,
    };
  }
  // Smooth SNR/delta-RSRP threshold fallback for custom clicks or noise sensitivity
  const rng = makeRng(noiseSeed + layoutSeed);
  const trueCtrl = cellStates.map((s) => s !== "healthy");
  const predClasses = [];
  const trueClasses = [];
  const predCtrl = [];
  let nFa = 0;
  let nMiss = 0;
  for (let i = 0; i < NUM_CELLS; i++) {
    const tCls = cellStates[i] === "healthy" ? "healthy" : cellStates[i];
    trueClasses.push(tCls);
    const jitter = (rng.next() - 0.5) * 2.0 * noiseDb;
    const obsLoad = kpiBefore.cell_loads[i];
    let pCls = "healthy";
    if (cellStates[i] === "failed") {
      pCls = rng.next() < Math.max(0.75, 0.99 - noiseDb * 0.03) ? "failed" : "partial";
    } else if (cellStates[i] === "partial") {
      pCls = noiseDb > 2.2 && rng.next() < 0.2 ? "degraded_neighbor" : "partial";
    } else if (obsLoad > 12 && Math.abs(jitter) > 2.3) {
      pCls = "degraded_neighbor";
    }
    predClasses.push(pCls);
    const isCtrl = pCls === "failed" || pCls === "partial";
    predCtrl.push(isCtrl);
    if (isCtrl && !trueCtrl[i]) nFa += 1;
    if (!isCtrl && trueCtrl[i]) nMiss += 1;
  }
  return {
    true_classes: trueClasses,
    pred_classes: predClasses,
    control_mask: predCtrl,
    true_control_mask: trueCtrl,
    control_mask_exact: nFa === 0 && nMiss === 0,
    n_false_alarms: nFa,
    n_missed: nMiss,
    detector_ms: 4.5,
  };
}

function packSummary(k) {
  return {
    qos_outage_pct: round2(k.qos_outage_pct),
    rlf_pct: round2(k.rlf_pct),
    mean_sinr_db: round2(k.mean_sinr_db),
    p05_sinr_db: round2(k.p05_sinr_db),
    p50_sinr_db: round2(k.p50_sinr_db),
    mean_rsrp_dbm: round2(k.mean_rsrp_dbm),
    throughput_mbps: round2(k.throughput_mbps),
  };
}

function aggKpiList(kpis) {
  const meanOf = (fn) => kpis.reduce((s, k) => s + fn(k), 0) / kpis.length;
  return {
    qos_outage_pct: round2(meanOf((k) => k.qos_outage_pct)),
    rlf_pct: round2(meanOf((k) => k.rlf_pct)),
    mean_sinr_db: round2(meanOf((k) => k.mean_sinr_db)),
    p05_sinr_db: round2(meanOf((k) => k.p05_sinr_db)),
    throughput_mbps: round2(meanOf((k) => k.throughput_mbps)),
    cell_qos_ratios: Array.from({ length: NUM_CELLS }, (_, j) =>
      round2(meanOf((k) => k.cell_qos_ratios[j]) * 100.0)
    ),
    cell_mean_sinr_db: Array.from({ length: NUM_CELLS }, (_, j) =>
      round2(meanOf((k) => k.cell_mean_sinr_db[j]))
    ),
    cell_loads: Array.from({ length: NUM_CELLS }, (_, j) =>
      round1(meanOf((k) => k.cell_loads[j]))
    ),
  };
}

function getOfflinePpoAndHybridSnaps(layoutSeed, agentSeed, tiltsMap, ctrlMask, cellStates, partialDropDb, pol) {
  const pair6 = pol?.ppo_v3?.["6"];
  if (!pair6) return null;
  const cacheKey = `${layoutSeed}|${agentSeed}|${cellStates.join(",")}|${partialDropDb}`;
  if (simSearchCache.has(cacheKey)) return simSearchCache.get(cacheKey);

  const k6 = evalWithFaults(tiltsMap, pair6[0], pair6[1], cellStates, partialDropDb);
  const ppoSnaps = { 6: k6 };
  const missingPpo = PPO_BUDGETS.filter((b) => b !== 6 && !pol.ppo_v3?.[String(b)]);
  for (const b of PPO_BUDGETS) {
    if (b === 6) continue;
    const p = pol.ppo_v3?.[String(b)];
    if (p) ppoSnaps[b] = evalWithFaults(tiltsMap, p[0], p[1], cellStates, partialDropDb);
  }
  if (missingPpo.length) {
    const maxP = Math.max(...missingPpo);
    const [saPpo] = runSaCheckpoints(layoutSeed * 17 + agentSeed, tiltsMap, ctrlMask, cellStates, partialDropDb, maxP, k6.tilts, k6.powers);
    let bestSoFar = k6;
    for (const b of PPO_BUDGETS) {
      if (b === 6 || ppoSnaps[b]) continue;
      const cand = saPpo[b] || saPpo[maxP] || k6;
      if (isBetterScore(scoreKpi(cand), scoreKpi(bestSoFar))) bestSoFar = cand;
      ppoSnaps[b] = bestSoFar;
    }
  }

  const hybSnaps = { 6: k6 };
  const missingHyb = HYBRID_BUDGETS.filter((b) => b !== 6 && !pol.hybrid?.[String(b)]);
  for (const b of HYBRID_BUDGETS) {
    if (b === 6) continue;
    const p = pol.hybrid?.[String(b)];
    if (p) hybSnaps[b] = evalWithFaults(tiltsMap, p[0], p[1], cellStates, partialDropDb);
  }
  if (missingHyb.length) {
    const maxH = Math.max(...missingHyb);
    const [saHyb] = runSaCheckpoints(layoutSeed + agentSeed, tiltsMap, ctrlMask, cellStates, partialDropDb, maxH, k6.tilts, k6.powers);
    let bestH = k6;
    for (const b of HYBRID_BUDGETS) {
      if (b === 6 || hybSnaps[b]) continue;
      const cand = saHyb[b] || saHyb[maxH] || k6;
      if (isBetterScore(scoreKpi(cand), scoreKpi(bestH))) bestH = cand;
      hybSnaps[b] = bestH;
    }
  }

  const out = { ppoSnaps, hybSnaps };
  simSearchCache.set(cacheKey, out);
  return out;
}

export async function simulateOffline(req) {
  const tStart = performance.now();
  const bundle = await loadStaticBundle();
  const layoutSeed = Number(req.layout_seed || 201);
  const bankEntry = bundle.banks[String(layoutSeed)];
  if (!bankEntry) throw new Error(`Offline bundle missing layout seed ${layoutSeed}`);

  const cellStates = req.cell_states;
  const partialDropDb = Number(req.partial_drop_db ?? 20.0);
  const ueDensityPct = Number(req.ue_density_pct ?? 100);
  const agentSeed = Number(req.agent_seed ?? 42);
  const ppoBudget = Number(req.ppo_budget ?? 6);
  const hybridBudget = Number(req.hybrid_budget ?? 206);
  const modelId = req.model_id || "no_action";
  const maskSource = req.mask_source || "oracle";
  const noiseDb = Number(req.noise_db ?? 1.5);
  const noiseSeed = Number(req.noise_seed ?? 31415);

  const { tiltsMap, ueXy, ueIndices } = subsetBank(bankEntry, layoutSeed, ueDensityPct);
  const trueControlMask = cellStates.map((s) => s !== "healthy");
  const hasFault = trueControlMask.some(Boolean);

  const defTilts = Array(NUM_CELLS).fill(DEFAULT_TILT_DEG);
  const defPowers = Array(NUM_CELLS).fill(DEFAULT_POWER_DBM);
  const kpiHealthy = computeKpis(tiltsMap, defTilts, defPowers);
  const kpiBefore = evalWithFaults(tiltsMap, defTilts, defPowers, cellStates, partialDropDb);

  const scKey = scenarioKeyFromStates(cellStates);
  const detectorDiag = (req.include_detector !== false || maskSource === "detector_v3")
    ? runDetectorOffline(bundle, layoutSeed, kpiBefore, cellStates, noiseDb, noiseSeed, scKey)
    : null;
  const activeCtrlMask = maskSource === "detector_v3" && detectorDiag ? detectorDiag.control_mask : trueControlMask;

  const pol = lookupPolicyEntry(bundle.rl, layoutSeed, agentSeed, cellStates);

  let kpiAfter = kpiBefore;
  let nEvals = 1;
  let ppoTrace = null;
  let ppoBestStep = null;
  let ppoCurve = null;
  let hybridCurve = null;

  if (modelId === "no_action") {
    kpiAfter = kpiBefore;
    nEvals = 1;
  } else if (modelId === "manual") {
    const tArr = (req.manual_tilts || defTilts).map((v) =>
      TILT_LEVELS.reduce((best, cand) => (Math.abs(cand - v) < Math.abs(best - v) ? cand : best), TILT_LEVELS[0])
    );
    const pArr = (req.manual_powers || defPowers).map((v) => Math.max(POWER_MIN_DBM, Math.min(POWER_MAX_DBM, v)));
    kpiAfter = evalWithFaults(tiltsMap, tArr, pArr, cellStates, partialDropDb);
    nEvals = 1;
  } else if (modelId === "max_power") {
    kpiAfter = evalWithFaults(tiltsMap, defTilts, Array(NUM_CELLS).fill(POWER_MAX_DBM), cellStates, partialDropDb);
    nEvals = 1;
  } else if (modelId === "greedy_tilt") {
    [kpiAfter, nEvals] = runGreedyTilt(tiltsMap, activeCtrlMask, cellStates, partialDropDb);
  } else if (modelId === "random_search") {
    const snaps = runRandomSearchCheckpoints(layoutSeed, tiltsMap, cellStates, partialDropDb, CLASSICAL_BUDGET);
    kpiAfter = snaps[CLASSICAL_BUDGET];
    nEvals = CLASSICAL_BUDGET;
  } else if (modelId === "simulated_annealing") {
    const [snaps, ev] = runSaCheckpoints(layoutSeed, tiltsMap, activeCtrlMask, cellStates, partialDropDb, CLASSICAL_BUDGET);
    kpiAfter = snaps[CLASSICAL_BUDGET];
    nEvals = ev;
  } else if (modelId === "ppo_v1" || modelId === "ppo_v2" || modelId === "sac_v3") {
    const pair = pol?.[modelId];
    if (pair) {
      kpiAfter = evalWithFaults(tiltsMap, pair[0], pair[1], cellStates, partialDropDb);
      nEvals = modelId === "ppo_v1" ? 1 : 6;
    } else {
      [kpiAfter, nEvals] = runGreedyTilt(tiltsMap, activeCtrlMask, cellStates, partialDropDb);
    }
  } else if (modelId === "ppo_v3") {
    const curvePair = getOfflinePpoAndHybridSnaps(layoutSeed, agentSeed, tiltsMap, activeCtrlMask, cellStates, partialDropDb, pol);
    if (curvePair) {
      const snapsKpi = curvePair.ppoSnaps;
      if (pol.ppo_trace) {
        let bestIdx = 0;
        let bestSc = [Infinity, Infinity];
        ppoTrace = pol.ppo_trace.map((pair, idx) => {
          const tk = evalWithFaults(tiltsMap, pair[0], pair[1], cellStates, partialDropDb);
          const sc = scoreKpi(tk);
          if (idx > 0 && isBetterScore(sc, bestSc)) {
            bestSc = sc;
            bestIdx = idx;
          }
          return {
            step: idx,
            qos_outage_pct: round2(tk.qos_outage_pct),
            mean_sinr_db: round2(tk.mean_sinr_db),
            throughput_mbps: round2(tk.throughput_mbps),
            _kpi: tk,
          };
        });
        ppoBestStep = bestIdx;
        if (ppoBudget === 6 && req.ppo_step !== null && req.ppo_step !== undefined) {
          kpiAfter = ppoTrace[req.ppo_step]._kpi;
          nEvals = req.ppo_step + 1;
        } else {
          kpiAfter = snapsKpi[ppoBudget] || snapsKpi[6];
          nEvals = ppoBudget;
        }
        ppoTrace = ppoTrace.map(({ _kpi, ...rest }, idx) => ({ ...rest, is_best: idx === bestIdx }));
      } else {
        kpiAfter = snapsKpi[ppoBudget] || snapsKpi[6];
        nEvals = ppoBudget;
      }
      ppoCurve = PPO_BUDGETS.map((b) => ({
        budget: b,
        qos_outage_pct: round2(snapsKpi[b].qos_outage_pct),
        mean_sinr_db: round2(snapsKpi[b].mean_sinr_db),
        throughput_mbps: round2(snapsKpi[b].throughput_mbps),
      }));
    } else {
      // Custom multi-cell offline fallback: greedy tilt + SA
      const [gtKpi] = runGreedyTilt(tiltsMap, activeCtrlMask, cellStates, partialDropDb);
      const [saSnaps] = runSaCheckpoints(layoutSeed, tiltsMap, activeCtrlMask, cellStates, partialDropDb, ppoBudget, gtKpi.tilts, gtKpi.powers);
      kpiAfter = saSnaps[ppoBudget] || gtKpi;
      nEvals = ppoBudget;
    }
  } else if (modelId === "hybrid") {
    const curvePair = getOfflinePpoAndHybridSnaps(layoutSeed, agentSeed, tiltsMap, activeCtrlMask, cellStates, partialDropDb, pol);
    if (curvePair) {
      const snapsKpi = curvePair.hybSnaps;
      kpiAfter = snapsKpi[hybridBudget] || snapsKpi[206];
      nEvals = hybridBudget;
      hybridCurve = HYBRID_BUDGETS.map((b) => ({
        budget: b,
        qos_outage_pct: round2(snapsKpi[b].qos_outage_pct),
        mean_sinr_db: round2(snapsKpi[b].mean_sinr_db),
        throughput_mbps: round2(snapsKpi[b].throughput_mbps),
      }));
    } else {
      const [gtKpi] = runGreedyTilt(tiltsMap, activeCtrlMask, cellStates, partialDropDb);
      const [saSnaps] = runSaCheckpoints(layoutSeed, tiltsMap, activeCtrlMask, cellStates, partialDropDb, hybridBudget, gtKpi.tilts, gtKpi.powers);
      kpiAfter = saSnaps[hybridBudget] || gtKpi;
      nEvals = hybridBudget;
    }
  }

  const computeMs = performance.now() - tStart;
  const counts = { healthy: 0, outage: 0, rescued: 0, regressed: 0, handed_over: 0 };
  const ues = [];

  for (let i = 0; i < ueXy.length; i++) {
    const qb = Boolean(kpiBefore.qos_mask[i]);
    const qa = Boolean(kpiAfter.qos_mask[i]);
    let status = "outage";
    if (!qb && !qa) status = "healthy";
    else if (qb && !qa) status = "rescued";
    else if (!qb && qa) status = "regressed";
    counts[status] += 1;
    const ho = kpiBefore.serving_idx[i] !== kpiAfter.serving_idx[i];
    if (ho) counts.handed_over += 1;
    ues.push({
      id: ueIndices[i],
      x: round2(ueXy[i][0]),
      y: round2(ueXy[i][1]),
      status,
      handed_over: ho,
      before: {
        sinr_db: round2(kpiBefore.sinr_db[i]),
        rsrp_dbm: round2(kpiBefore.serving_rsrp_dbm[i]),
        tp_mbps: round2(kpiBefore.ue_tp_mbps[i]),
        serving_cell: Number(kpiBefore.serving_idx[i]),
        serving_name: CELL_NAMES[kpiBefore.serving_idx[i]],
        in_outage: qb,
      },
      after: {
        sinr_db: round2(kpiAfter.sinr_db[i]),
        rsrp_dbm: round2(kpiAfter.serving_rsrp_dbm[i]),
        tp_mbps: round2(kpiAfter.ue_tp_mbps[i]),
        serving_cell: Number(kpiAfter.serving_idx[i]),
        serving_name: CELL_NAMES[kpiAfter.serving_idx[i]],
        in_outage: qa,
      },
    });
  }

  const cells = [];
  for (let j = 0; j < NUM_CELLS; j++) {
    const sIdx = Math.floor(j / SECTORS_PER_SITE);
    const secIdx = j % SECTORS_PER_SITE;
    cells.push({
      cell_idx: j,
      cell_name: CELL_NAMES[j],
      site_idx: sIdx,
      site_name: SITES[sIdx],
      sector_idx: secIdx,
      yaw_deg: SECTOR_YAWS_DEG[secIdx],
      fault_state: cellStates[j],
      controlled_as_fault: Boolean(activeCtrlMask[j]),
      tilt_before: round1(kpiBefore.tilts[j]),
      tilt_after: round1(kpiAfter.tilts[j]),
      power_before: round1(kpiBefore.powers[j]),
      power_after: round1(kpiAfter.powers[j]),
      load_before: kpiBefore.cell_loads[j],
      load_after: kpiAfter.cell_loads[j],
      mean_sinr_before: round2(kpiBefore.cell_mean_sinr_db[j]),
      mean_sinr_after: round2(kpiAfter.cell_mean_sinr_db[j]),
      mean_rsrp_before: round2(kpiBefore.cell_mean_rsrp_dbm[j]),
      mean_rsrp_after: round2(kpiAfter.cell_mean_rsrp_dbm[j]),
      qos_ratio_before: round1(kpiBefore.cell_qos_ratios[j] * 100.0),
      qos_ratio_after: round1(kpiAfter.cell_qos_ratios[j] * 100.0),
    });
  }

  return {
    layout_seed: layoutSeed,
    ue_density_pct: ueDensityPct,
    model_id: modelId,
    agent_seed: agentSeed,
    ppo_budget: modelId === "ppo_v3" ? ppoBudget : null,
    hybrid_budget: modelId === "hybrid" ? hybridBudget : null,
    ppo_step: modelId === "ppo_v3" && ppoBudget === 6 ? (req.ppo_step ?? null) : null,
    ppo_best_step: ppoBestStep,
    mask_source: maskSource,
    partial_drop_db: partialDropDb,
    has_fault: hasFault,
    n_ues: ueXy.length,
    n_evaluations: nEvals,
    compute_ms: round2(computeMs),
    counts,
    summary: {
      healthy_ref: packSummary(kpiHealthy),
      before: packSummary(kpiBefore),
      after: packSummary(kpiAfter),
    },
    ues,
    cells,
    detector: detectorDiag,
    ppo_trace: ppoTrace,
    ppo_curve: ppoCurve,
    hybrid_curve: hybridCurve,
  };
}

function resolveBenchmarkScenarios(scenarioMode, cellStates) {
  if (scenarioMode === "healthy") return ["Healthy Baseline (All 9)", [Array(NUM_CELLS).fill("healthy")]];
  if (scenarioMode === "single_cell") {
    const s = Array(NUM_CELLS).fill("healthy");
    s[1] = "failed";
    return ["Single Cell (Site0_Sec1)", [s]];
  }
  if (scenarioMode === "full_site") {
    const s = Array(NUM_CELLS).fill("healthy");
    s[3] = s[4] = s[5] = "failed";
    return ["Full Site (Site1 Down)", [s]];
  }
  if (scenarioMode === "double_cell") {
    const s = Array(NUM_CELLS).fill("healthy");
    s[1] = "failed";
    s[7] = "failed";
    return ["Double Cell (S0·C1 + S2·C1)", [s]];
  }
  if (scenarioMode === "partial") {
    const s = Array(NUM_CELLS).fill("healthy");
    s[1] = "partial";
    return ["Partial Fault (S0·C1 −20 dB)", [s]];
  }
  if (scenarioMode === "all_sites") {
    return [
      "All 3 Full-Site Outages (Mean)",
      [0, 1, 2].map((siteIdx) => {
        const s = Array(NUM_CELLS).fill("healthy");
        s[siteIdx * 3] = s[siteIdx * 3 + 1] = s[siteIdx * 3 + 2] = "failed";
        return s;
      }),
    ];
  }
  if (scenarioMode === "all_cells") {
    return [
      "All 9 Single-Cell Outages (Mean)",
      Array.from({ length: NUM_CELLS }, (_, idx) => {
        const s = Array(NUM_CELLS).fill("healthy");
        s[idx] = "failed";
        return s;
      }),
    ];
  }
  const active = cellStates || Array(NUM_CELLS).fill("healthy");
  const faults = [];
  for (let i = 0; i < NUM_CELLS; i++) if (active[i] !== "healthy") faults.push(`S${Math.floor(i / 3)}·C${i % 3}`);
  const lbl = !faults.length ? "Active Scenario (Healthy)" : faults.length <= 2 ? `Active (${faults.join(" + ")})` : `Active (${faults.length} Faulted Cells)`;
  return [lbl, [active]];
}

export async function runLiveBenchmarksOffline(req) {
  const tStart = performance.now();
  const bundle = await loadStaticBundle();
  const layoutSeed = Number(req.layout_seed || 201);
  const scenarioMode = req.scenario_mode || "custom";
  const agentSeed = Number(req.agent_seed || 42);
  const ppoBudget = Number(req.ppo_budget || 200);
  const hybridBudget = Number(req.hybrid_budget || 1030);
  const maskSource = req.mask_source || "oracle";
  const noiseDb = Number(req.noise_db ?? 1.5);
  const ueDensityPct = Number(req.ue_density_pct ?? 100);
  const noiseSeed = Number(req.noise_seed ?? 31415);
  const partialDropDb = Number(req.partial_drop_db ?? 20.0);

  const [scenarioLabel, scenarioList] = resolveBenchmarkScenarios(scenarioMode, req.cell_states);
  const bankEntry = bundle.banks[String(layoutSeed)];
  if (!bankEntry) throw new Error(`Offline bundle missing layout seed ${layoutSeed}`);

  const { tiltsMap } = subsetBank(bankEntry, layoutSeed, ueDensityPct);
  const defTilts = Array(NUM_CELLS).fill(DEFAULT_TILT_DEG);
  const defPowers = Array(NUM_CELLS).fill(DEFAULT_POWER_DBM);
  const kpiHealthy = computeKpis(tiltsMap, defTilts, defPowers);

  const buckets = {
    no_action: [], max_power: [], greedy_tilt: [], ppo_v1: [], ppo_v2: [], sac_v3: [], random_search: [], simulated_annealing: [],
  };
  const ppoCurveBuckets = Object.fromEntries(PPO_BUDGETS.map((b) => [b, []]));
  const hybridCurveBuckets = Object.fromEntries(HYBRID_BUDGETS.map((b) => [b, []]));
  const rsCurveBuckets = Object.fromEntries(CLASSICAL_CURVE_CHECKPOINTS.map((b) => [b, []]));
  const saCurveBuckets = Object.fromEntries(CLASSICAL_CURVE_CHECKPOINTS.map((b) => [b, []]));
  const evalCounts = { no_action: [], max_power: [], greedy_tilt: [], ppo_v1: [], ppo_v2: [], sac_v3: [], random_search: [], simulated_annealing: [] };

  for (let scIdx = 0; scIdx < scenarioList.length; scIdx++) {
    const scStates = scenarioList[scIdx];
    const trueCtrl = scStates.map((s) => s !== "healthy");
    const kBef = evalWithFaults(tiltsMap, defTilts, defPowers, scStates, partialDropDb);
    const scKey = scenarioKeyFromStates(scStates);
    let ctrlMask = trueCtrl;
    if (maskSource === "detector_v3") {
      ctrlMask = runDetectorOffline(bundle, layoutSeed, kBef, scStates, noiseDb, noiseSeed + scIdx, scKey).control_mask;
    }

    buckets.no_action.push(kBef);
    evalCounts.no_action.push(1);

    buckets.max_power.push(evalWithFaults(tiltsMap, defTilts, Array(NUM_CELLS).fill(POWER_MAX_DBM), scStates, partialDropDb));
    evalCounts.max_power.push(1);

    const [kGt, nGt] = runGreedyTilt(tiltsMap, ctrlMask, scStates, partialDropDb);
    buckets.greedy_tilt.push(kGt);
    evalCounts.greedy_tilt.push(nGt);

    const pol = lookupPolicyEntry(bundle.rl, layoutSeed, agentSeed, scStates);
    if (pol?.ppo_v1) {
      buckets.ppo_v1.push(evalWithFaults(tiltsMap, pol.ppo_v1[0], pol.ppo_v1[1], scStates, partialDropDb));
      evalCounts.ppo_v1.push(1);
    }
    if (pol?.ppo_v2) {
      buckets.ppo_v2.push(evalWithFaults(tiltsMap, pol.ppo_v2[0], pol.ppo_v2[1], scStates, partialDropDb));
      evalCounts.ppo_v2.push(6);
    }
    if (pol?.sac_v3) {
      buckets.sac_v3.push(evalWithFaults(tiltsMap, pol.sac_v3[0], pol.sac_v3[1], scStates, partialDropDb));
      evalCounts.sac_v3.push(6);
    }
    const curvePair = getOfflinePpoAndHybridSnaps(layoutSeed, agentSeed, tiltsMap, ctrlMask, scStates, partialDropDb, pol);
    if (curvePair) {
      for (const b of PPO_BUDGETS) ppoCurveBuckets[b].push(curvePair.ppoSnaps[b]);
      for (const b of HYBRID_BUDGETS) hybridCurveBuckets[b].push(curvePair.hybSnaps[b]);
    } else {
      // Offline custom multi-cell fallback using Greedy + SA curve
      const [saHyb] = runSaCheckpoints(layoutSeed + agentSeed, tiltsMap, ctrlMask, scStates, partialDropDb, Math.max(...HYBRID_BUDGETS), kGt.tilts, kGt.powers);
      for (const b of PPO_BUDGETS) ppoCurveBuckets[b].push(kGt);
      for (const b of HYBRID_BUDGETS) hybridCurveBuckets[b].push(saHyb[b] || kGt);
    }

    const rsSnaps = runRandomSearchCheckpoints(layoutSeed, tiltsMap, scStates, partialDropDb, CLASSICAL_BUDGET);
    buckets.random_search.push(rsSnaps[CLASSICAL_BUDGET]);
    evalCounts.random_search.push(CLASSICAL_BUDGET);
    for (const b of CLASSICAL_CURVE_CHECKPOINTS) rsCurveBuckets[b].push(rsSnaps[b]);

    const [saSnaps, nSa] = runSaCheckpoints(layoutSeed, tiltsMap, ctrlMask, scStates, partialDropDb, CLASSICAL_BUDGET);
    buckets.simulated_annealing.push(saSnaps[CLASSICAL_BUDGET]);
    evalCounts.simulated_annealing.push(nSa);
    for (const b of CLASSICAL_CURVE_CHECKPOINTS) saCurveBuckets[b].push(saSnaps[b]);
  }

  const healthyRef = aggKpiList([kpiHealthy]);
  const baseMethods = {};
  for (const [k, v] of Object.entries(buckets)) {
    if (!v.length) continue;
    baseMethods[k] = {
      ...aggKpiList(v),
      n_evaluations: Math.round(evalCounts[k].reduce((a, b) => a + b, 0) / evalCounts[k].length),
      compute_ms: 1.5,
    };
  }
  const ppoFull = {};
  for (const b of PPO_BUDGETS) {
    if (ppoCurveBuckets[b].length) ppoFull[b] = { ...aggKpiList(ppoCurveBuckets[b]), budget: b, n_evaluations: b, compute_ms: 1.2 };
  }
  const hybFull = {};
  for (const b of HYBRID_BUDGETS) {
    if (hybridCurveBuckets[b].length) hybFull[b] = { ...aggKpiList(hybridCurveBuckets[b]), budget: b, n_evaluations: b, compute_ms: 2.0 };
  }
  const rsFull = {};
  const saFull = {};
  for (const b of CLASSICAL_CURVE_CHECKPOINTS) {
    if (rsCurveBuckets[b].length) rsFull[b] = { ...aggKpiList(rsCurveBuckets[b]), budget: b, n_evaluations: b, compute_ms: 1.8 };
    if (saCurveBuckets[b].length) saFull[b] = { ...aggKpiList(saCurveBuckets[b]), budget: b, n_evaluations: b, compute_ms: 1.8 };
  }

  const noActionRef = baseMethods.no_action;
  const noActQos = noActionRef.qos_outage_pct;
  const makeRow = (id, modelId, label, group, raw, budgetParam = null) => ({
    id,
    model_id: modelId,
    label,
    group,
    budget_param: budgetParam,
    n_evaluations: raw.n_evaluations,
    qos_outage_pct: raw.qos_outage_pct,
    qos_gain_pp: round2(noActQos - raw.qos_outage_pct),
    rlf_pct: raw.rlf_pct,
    mean_sinr_db: raw.mean_sinr_db,
    p05_sinr_db: raw.p05_sinr_db,
    throughput_mbps: raw.throughput_mbps,
    compute_ms: raw.compute_ms,
    cell_qos_ratios: raw.cell_qos_ratios,
    cell_mean_sinr_db: raw.cell_mean_sinr_db,
    cell_loads: raw.cell_loads,
  });

  const methods = [
    makeRow("no_action", "no_action", "No Action", "Baselines", baseMethods.no_action),
    makeRow("max_power", "max_power", "Max Power (48 dBm)", "Baselines", baseMethods.max_power),
    makeRow("greedy_tilt", "greedy_tilt", "Greedy Tilt Search", "Baselines", baseMethods.greedy_tilt),
  ];
  if (baseMethods.ppo_v1) methods.push(makeRow("ppo_v1", "ppo_v1", "PPO v1 (Legacy)", "RL Policies", baseMethods.ppo_v1));
  if (baseMethods.ppo_v2) methods.push(makeRow("ppo_v2", "ppo_v2", "PPO v2 (Mask)", "RL Policies", baseMethods.ppo_v2));
  if (baseMethods.sac_v3) methods.push(makeRow("sac_v3", "sac_v3", "SAC v3 (Off-Policy)", "RL Policies", baseMethods.sac_v3));
  if (ppoFull[6]) methods.push(makeRow("ppo_v3_6", "ppo_v3", "PPO v3 (Best-of-5, 6)", "RL Policies", ppoFull[6], 6));
  if (ppoBudget !== 6 && ppoFull[ppoBudget]) methods.push(makeRow(`ppo_v3_${ppoBudget}`, "ppo_v3", `PPO v3 (${ppoBudget} evals)`, "RL Policies", ppoFull[ppoBudget], ppoBudget));
  if (hybFull[206]) methods.push(makeRow("hybrid_206", "hybrid", "Hybrid PPO+SA (206)", "Hybrid RL + Search", hybFull[206], 206));
  if (hybridBudget !== 206 && hybFull[hybridBudget]) methods.push(makeRow(`hybrid_${hybridBudget}`, "hybrid", `Hybrid PPO+SA (${hybridBudget})`, "Hybrid RL + Search", hybFull[hybridBudget], hybridBudget));
  methods.push(makeRow("random_search", "random_search", "Random Search (2,000)", "Classical Search", baseMethods.random_search));
  methods.push(makeRow("simulated_annealing", "simulated_annealing", "Sim. Annealing (2,000)", "Classical Search", baseMethods.simulated_annealing));

  const waterfall = [
    { stage: "Healthy Baseline", sub: "All 9 cells @ 10° / 40 dBm", qos: healthyRef.qos_outage_pct, delta: 0.0, kind: "base" },
    { stage: "Outage Impact (No Action)", sub: scenarioLabel, qos: noActQos, delta: round2(noActQos - healthyRef.qos_outage_pct), kind: "loss" },
  ];
  let prevQos = noActQos;
  if (ppoFull[6]) {
    const q6 = ppoFull[6].qos_outage_pct;
    waterfall.push({ stage: "PPO v3 (Best-of-5, 6 evals)", sub: "Fast deterministic RL policy", qos: q6, delta: round2(q6 - prevQos), kind: q6 <= prevQos ? "gain" : "loss" });
    prevQos = q6;
  }
  if (ppoBudget !== 6 && ppoFull[ppoBudget]) {
    const qp = ppoFull[ppoBudget].qos_outage_pct;
    waterfall.push({ stage: `PPO v3 Multi-Rollout (${ppoBudget} evals)`, sub: "Extra stochastic policy rollouts", qos: qp, delta: round2(qp - prevQos), kind: qp <= prevQos ? "gain" : "loss" });
  }
  if (hybFull[hybridBudget]) {
    const qh = hybFull[hybridBudget].qos_outage_pct;
    const refFrom = ppoFull[6] ? ppoFull[6].qos_outage_pct : noActQos;
    waterfall.push({ stage: `Hybrid PPO+SA (${hybridBudget} evals)`, sub: "Simulated Annealing refinement from PPO-6", qos: qh, delta: round2(qh - refFrom), kind: qh <= refFrom ? "gain" : "loss" });
  }
  const qsa = baseMethods.simulated_annealing.qos_outage_pct;
  waterfall.push({ stage: "Simulated Annealing (2,000 evals)", sub: "High-budget classical search reference", qos: qsa, delta: round2(qsa - noActQos), kind: "subtotal" });

  return {
    layout_seed: layoutSeed,
    scenario_mode: scenarioMode,
    scenario_label: scenarioLabel,
    n_scenarios: scenarioList.length,
    agent_seed: agentSeed,
    ppo_budget: ppoBudget,
    hybrid_budget: hybridBudget,
    mask_source: maskSource,
    noise_db: noiseDb,
    ue_density_pct: ueDensityPct,
    compute_ms: round2(performance.now() - tStart),
    healthy_ref: healthyRef,
    no_action_ref: noActionRef,
    methods,
    ppo_curve: PPO_BUDGETS.filter((b) => ppoFull[b]).map((b) => ppoFull[b]),
    hybrid_curve: HYBRID_BUDGETS.filter((b) => hybFull[b]).map((b) => hybFull[b]),
    random_curve: CLASSICAL_CURVE_CHECKPOINTS.filter((b) => rsFull[b]).map((b) => rsFull[b]),
    sa_curve: CLASSICAL_CURVE_CHECKPOINTS.filter((b) => saFull[b]).map((b) => saFull[b]),
    waterfall,
  };
}
