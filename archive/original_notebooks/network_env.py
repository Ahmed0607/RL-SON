import numpy as np
import pandas as pd
import sionna.rt as rt


class FiveGSONSimulator:
    """3D Ray-Tracing 5G SON Environment: 3 Sites x 3 Sectors (9 Cells), 100 UEs."""

    def __init__(self, num_ues=100, carrier_freq=3.5e9, bandwidth_hz=20e6, seed=42):
        self.carrier_freq = float(carrier_freq)
        self.bandwidth_hz = float(bandwidth_hz)
        self.num_prb = 52
        self.num_ues = int(num_ues)
        self.rng = np.random.default_rng(seed)

        self.scene = rt.load_scene(rt.scene.florence)
        self.scene.frequency = self.carrier_freq
        self.scene.tx_array = rt.PlanarArray(
            num_rows=8, num_cols=4, vertical_spacing=0.5, horizontal_spacing=0.5,
            pattern="tr38901", polarization="cross"
        )
        self.scene.rx_array = rt.PlanarArray(
            num_rows=1, num_cols=1, vertical_spacing=0.5, horizontal_spacing=0.5,
            pattern="iso", polarization="V"
        )

        self.path_solver = rt.PathSolver()
        self.rm_solver = rt.RadioMapSolver()
        self.gnbs = {}
        self.ues = []
        self._deploy_towers_and_users()

    def _deploy_towers_and_users(self):
        # 3 Sites with Egyptian rooftop heights, each having 3 sectors (0, 120, 240 deg)
        sites = [
            {"site": "Site0", "pos": [-75.0, -55.0, 38.0]},
            {"site": "Site1", "pos": [100.0, -60.0, 28.0]},
            {"site": "Site2", "pos": [0.0,   110.0, 25.0]},
        ]
        self.default_configs = []
        for s in sites:
            for sec_idx, yaw in enumerate([0.0, 120.0, 240.0]):
                cell_name = f"{s['site']}_Sec{sec_idx}"
                cfg = {
                    "name": cell_name, "site": s["site"], "pos": s["pos"],
                    "yaw_deg": yaw, "tilt_deg": 8.0, "power_dbm": 43.0
                }
                self.default_configs.append(cfg)
                tx = rt.Transmitter(
                    name=cell_name,
                    position=[float(c) for c in s["pos"]],
                    orientation=[float(np.deg2rad(yaw)), float(np.deg2rad(8.0)), 0.0],
                    power_dbm=43.0
                )
                self.scene.add(tx)
                self.gnbs[cell_name] = {"obj": tx, **cfg}

        # 100 UEs: 60% in two busy street hotspots + 40% across side streets
        n_h1, n_h2 = int(self.num_ues * 0.3), int(self.num_ues * 0.3)
        n_bg = self.num_ues - n_h1 - n_h2
        h1 = self.rng.normal(loc=[-60.0, -30.0], scale=40.0, size=(n_h1, 2))
        h2 = self.rng.normal(loc=[40.0, 20.0], scale=40.0, size=(n_h2, 2))
        bg = self.rng.uniform(-165.0, 165.0, size=(n_bg, 2))

        self.ue_xy = np.clip(np.vstack([h1, h2, bg]), -170.0, 170.0)
        self.ue_waypoints = self.rng.uniform(-165.0, 165.0, size=(self.num_ues, 2))
        self.ue_speeds = self.rng.uniform(1.2, 8.0, size=self.num_ues)

        for i in range(self.num_ues):
            rx = rt.Receiver(name=f"UE_{i}", position=[float(self.ue_xy[i, 0]), float(self.ue_xy[i, 1]), 1.5])
            self.scene.add(rx)
            self.ues.append(rx)

    def move_users(self, dt_sec=2.0):
        direction = self.ue_waypoints - self.ue_xy
        dist = np.linalg.norm(direction, axis=1, keepdims=True)
        step = (self.ue_speeds * dt_sec)[:, np.newaxis]
        reached = dist.squeeze() <= step.squeeze()
        if np.any(reached):
            self.ue_waypoints[reached] = self.rng.uniform(-165.0, 165.0, size=(int(np.sum(reached)), 2))
            direction = self.ue_waypoints - self.ue_xy
            dist = np.linalg.norm(direction, axis=1, keepdims=True)
        unit_dir = np.divide(direction, dist, out=np.zeros_like(direction), where=dist > 1e-6)
        self.ue_xy = np.clip(self.ue_xy + unit_dir * step, -170.0, 170.0)
        for i, rx in enumerate(self.ues):
            rx.position = [float(self.ue_xy[i, 0]), float(self.ue_xy[i, 1]), 1.5]

    def set_tower(self, cell_name, tilt_deg=None, power_dbm=None):
        entry = self.gnbs[cell_name]
        if tilt_deg is not None:
            entry["tilt_deg"] = float(np.clip(tilt_deg, 0.0, 25.0))
            entry["obj"].orientation = [
                float(np.deg2rad(entry["yaw_deg"])),
                float(np.deg2rad(entry["tilt_deg"])),
                0.0
            ]
        if power_dbm is not None:
            entry["power_dbm"] = float(power_dbm) if power_dbm < 0 else float(np.clip(power_dbm, 30.0, 48.0))
            entry["obj"].power_dbm = entry["power_dbm"]

    def reset_towers(self):
        for cfg in self.default_configs:
            self.set_tower(cfg["name"], tilt_deg=cfg["tilt_deg"], power_dbm=cfg["power_dbm"])

    def compute_kpis_from_gain(self, channel_gain, tilts, powers):
        """Fast KPI computation across all 9 cells from precomputed channel_gain."""
        cell_names = list(self.gnbs.keys())
        num_cells = len(cell_names)
        tx_powers_watt = 10.0 ** ((powers - 30.0) / 10.0)
        rx_power_watt = channel_gain * tx_powers_watt[np.newaxis, :]
        re_factor_db = 10.0 * np.log10(12.0 * self.num_prb)
        rsrp_mat = powers[np.newaxis, :] + 10.0 * np.log10(channel_gain) - re_factor_db

        serving_idx = np.argmax(rsrp_mat, axis=1)
        serving_rsrp = rsrp_mat[np.arange(self.num_ues), serving_idx]

        noise_dbm = -174.0 + 10.0 * np.log10(self.bandwidth_hz) + 7.0
        noise_watt = 10.0 ** ((noise_dbm - 30.0) / 10.0)
        serving_rx_w = rx_power_watt[np.arange(self.num_ues), serving_idx]
        interf_w = np.maximum(np.sum(rx_power_watt, axis=1) - serving_rx_w, 0.0)

        sinr_lin = serving_rx_w / (interf_w + noise_watt)
        sinr_db = 10.0 * np.log10(np.maximum(sinr_lin, 1e-12))

        loads = np.maximum(np.bincount(serving_idx, minlength=num_cells)[serving_idx], 1)
        tp_mbps = (self.bandwidth_hz / loads) * np.minimum(0.6 * np.log2(1.0 + sinr_lin), 4.8) / 1e6
        rlf = (sinr_db < -6.0) | (serving_rsrp < -115.0)
        tp_mbps[rlf] = 0.0

        rows = []
        for idx, name in enumerate(cell_names):
            m = (serving_idx == idx)
            tot, drp = int(np.sum(m)), int(np.sum(m & rlf))
            rows.append({
                "tower": name, "site": self.gnbs[name]["site"],
                "tilt_deg": float(tilts[idx]), "power_dbm": float(powers[idx]),
                "connected_ues": tot - drp, "rlf_count": drp,
                "rlf_ratio": round(drp / max(tot, 1), 3),
                "mean_rsrp_dbm": round(float(np.mean(serving_rsrp[m])), 2) if np.any(m) else -140.0,
                "mean_sinr_db": round(float(np.mean(sinr_db[m])), 2) if np.any(m) else -20.0,
                "throughput_mbps": round(float(np.sum(tp_mbps[m])), 2),
            })
        return pd.DataFrame(rows), float(np.mean(rlf)) * 100.0, float(np.mean(sinr_db)), float(np.sum(tp_mbps))

    def compute_sinr_map(self):
        rm = self.rm_solver(
            scene=self.scene, center=[0.0, 0.0, 1.5], orientation=[0.0, 0.0, 0.0],
            size=[420.0, 420.0], cell_size=(6.0, 6.0), max_depth=2, samples_per_tx=10**5
        )
        best_sinr = np.max(np.asarray(rm.sinr), axis=0)
        return 10.0 * np.log10(np.maximum(best_sinr, 1e-4))
