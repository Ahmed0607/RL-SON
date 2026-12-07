"""Pure-NumPy 5G KPI calculation (RSRP, SINR, RLF, QoS outage, throughput)."""

from __future__ import annotations

from typing import Mapping

import numpy as np

from son.config import (
    BANDWIDTH_HZ,
    NOISE_FIGURE_DB,
    NUM_CELLS,
    NUM_PRB,
    QOS_RSRP_DBM,
    QOS_SINR_DB,
    RLF_RSRP_DBM,
    RLF_SINR_DB,
    THERMAL_NOISE_DBM_HZ,
)


def mix_gain_bank(gain_bank: Mapping[float, np.ndarray], tilts: np.ndarray) -> np.ndarray:
    """Select per-cell channel gains from a tilt-indexed gain bank.

    Args:
        gain_bank: Mapping from tilt_deg (float) to (num_ues, num_cells) gain array.
        tilts: Array of shape (num_cells,) with tilt values present in gain_bank.

    Returns:
        Array of shape (num_ues, num_cells) combining each cell's selected tilt column.
    """
    num_cells = len(tilts)
    return np.column_stack([gain_bank[float(tilts[j])][:, j] for j in range(num_cells)])


def compute_kpis(
    channel_gain: np.ndarray,
    tilts: np.ndarray,
    powers: np.ndarray,
    bandwidth_hz: float = BANDWIDTH_HZ,
    num_prb: int = NUM_PRB,
    noise_figure_db: float = NOISE_FIGURE_DB,
) -> dict[str, object]:
    """Compute UE-level and cell-level 5G KPIs from precomputed channel gains.

    Args:
        channel_gain: Array of shape (num_ues, num_cells) with linear channel power gains.
        tilts: Array of shape (num_cells,) in degrees.
        powers: Array of shape (num_cells,) in dBm (failed cells typically -100 dBm).
        bandwidth_hz: System bandwidth in Hz.
        num_prb: Number of physical resource blocks (used for per-RE RSRP scaling).
        noise_figure_db: Receiver noise figure in dB.

    Returns:
        Dictionary of scalar network KPIs and per-cell / per-UE arrays.
    """
    channel_gain = np.asarray(channel_gain, dtype=np.float64)
    tilts = np.asarray(tilts, dtype=np.float64)
    powers = np.asarray(powers, dtype=np.float64)

    num_ues, num_cells = channel_gain.shape
    safe_gain = np.maximum(channel_gain, 1e-30)

    # Transmit power in Watts and received wideband power per cell
    tx_powers_watt = 10.0 ** ((powers - 30.0) / 10.0)
    rx_power_watt = safe_gain * tx_powers_watt[np.newaxis, :]

    # Per-RE RSRP in dBm
    re_factor_db = 10.0 * np.log10(12.0 * num_prb)
    rsrp_mat = powers[np.newaxis, :] + 10.0 * np.log10(safe_gain) - re_factor_db

    ue_idx = np.arange(num_ues)
    serving_idx = np.argmax(rsrp_mat, axis=1)
    serving_rsrp = rsrp_mat[ue_idx, serving_idx]

    # Wideband SINR
    noise_dbm = THERMAL_NOISE_DBM_HZ + 10.0 * np.log10(bandwidth_hz) + noise_figure_db
    noise_watt = 10.0 ** ((noise_dbm - 30.0) / 10.0)
    serving_rx_w = rx_power_watt[ue_idx, serving_idx]
    interf_w = np.maximum(np.sum(rx_power_watt, axis=1) - serving_rx_w, 0.0)

    sinr_lin = serving_rx_w / (interf_w + noise_watt)
    sinr_db = 10.0 * np.log10(np.maximum(sinr_lin, 1e-12))

    # Outage metrics
    rlf = (sinr_db < RLF_SINR_DB) | (serving_rsrp < RLF_RSRP_DBM)
    qos_outage = (sinr_db < QOS_SINR_DB) | (serving_rsrp < QOS_RSRP_DBM)

    # Throughput (Mbps) using truncated Shannon formula shared across serving cell UEs
    loads = np.maximum(np.bincount(serving_idx, minlength=num_cells)[serving_idx], 1)
    spectral_eff = np.minimum(0.6 * np.log2(1.0 + sinr_lin), 4.8)
    ue_tp_mbps = (bandwidth_hz / loads) * spectral_eff / 1e6

    # Per-cell aggregations
    cell_rlf_counts = np.zeros(num_cells, dtype=np.int32)
    cell_rlf_ratios = np.zeros(num_cells, dtype=np.float32)
    cell_qos_ratios = np.zeros(num_cells, dtype=np.float32)
    cell_mean_rsrp_dbm = np.full(num_cells, -140.0, dtype=np.float32)
    cell_mean_sinr_db = np.full(num_cells, -20.0, dtype=np.float32)
    cell_throughputs_mbps = np.zeros(num_cells, dtype=np.float32)
    cell_loads = np.bincount(serving_idx, minlength=num_cells).astype(np.int32)

    for j in range(num_cells):
        mask = serving_idx == j
        if np.any(mask):
            cell_rlf_counts[j] = int(np.sum(rlf[mask]))
            cell_rlf_ratios[j] = float(np.mean(rlf[mask]))
            cell_qos_ratios[j] = float(np.mean(qos_outage[mask]))
            cell_mean_rsrp_dbm[j] = float(np.mean(serving_rsrp[mask]))
            cell_mean_sinr_db[j] = float(np.mean(sinr_db[mask]))
            cell_throughputs_mbps[j] = float(np.sum(ue_tp_mbps[mask]))

    return {
        "rlf_pct": float(np.mean(rlf)) * 100.0,
        "qos_outage_pct": float(np.mean(qos_outage)) * 100.0,
        "mean_sinr_db": float(np.mean(sinr_db)),
        "p05_sinr_db": float(np.percentile(sinr_db, 5)),
        "p50_sinr_db": float(np.percentile(sinr_db, 50)),
        "mean_rsrp_dbm": float(np.mean(serving_rsrp)),
        "throughput_mbps": float(np.sum(ue_tp_mbps)),
        "cell_rlf_counts": cell_rlf_counts,
        "cell_rlf_ratios": cell_rlf_ratios,
        "cell_qos_ratios": cell_qos_ratios,
        "cell_mean_rsrp_dbm": cell_mean_rsrp_dbm,
        "cell_mean_sinr_db": cell_mean_sinr_db,
        "cell_throughputs_mbps": cell_throughputs_mbps,
        "cell_loads": cell_loads,
        "serving_idx": serving_idx,
        "sinr_db": sinr_db,
        "serving_rsrp_dbm": serving_rsrp,
        "tilts": tilts.astype(np.float32),
        "powers": powers.astype(np.float32),
    }
