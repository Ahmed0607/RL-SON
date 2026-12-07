"""Self-contained, idempotent Sionna RT gain-bank builder for Google Colab (T4 GPU).

By default generates the original 8 UE-layout gain banks (5 train seeds + 3 test
seeds) with rooftop heights (38m, 36m, 35m), 5 tilts (0, 5, 10, 15, 20 deg), and
outdoor UE filtering. Pass ``--seeds`` to build additional layouts (e.g. Phase L
train seeds 301-316 and validation seeds 401-403) without changing the map.

Outputs: ``<out-dir>/gain_bank_seed<seed>.npz`` (default ``/content/out``).
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SEEDS = [42, 101, 102, 103, 104, 201, 202, 203]
TILT_LEVELS = [0.0, 5.0, 10.0, 15.0, 20.0]
OUT_DIR = Path("/content/out")

SITE_CONFIGS = [
    {"site": "Site0", "pos": [-75.0, -55.0, 38.0]},
    {"site": "Site1", "pos": [100.0, -60.0, 36.0]},
    {"site": "Site2", "pos": [0.0, 110.0, 35.0]},
]


def ensure_sionna():
    try:
        import sionna.rt  # noqa: F401
    except ImportError:
        print("Installing sionna...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "sionna"])


def build_for_seed(seed: int, out_path: Path) -> None:
    import sionna.rt as rt

    rng = np.random.default_rng(seed)
    num_ues = 100
    num_prb = 52

    scene = rt.load_scene(rt.scene.florence)
    scene.frequency = 3.5e9
    scene.tx_array = rt.PlanarArray(
        num_rows=8,
        num_cols=4,
        vertical_spacing=0.5,
        horizontal_spacing=0.5,
        pattern="tr38901",
        polarization="cross",
    )
    scene.rx_array = rt.PlanarArray(
        num_rows=1,
        num_cols=1,
        vertical_spacing=0.5,
        horizontal_spacing=0.5,
        pattern="iso",
        polarization="V",
    )

    gnbs = {}
    cell_names = []
    for s in SITE_CONFIGS:
        for sec_idx, yaw in enumerate([0.0, 120.0, 240.0]):
            name = f"{s['site']}_Sec{sec_idx}"
            cell_names.append(name)
            tx = rt.Transmitter(
                name=name,
                position=[float(c) for c in s["pos"]],
                orientation=[float(np.deg2rad(yaw)), float(np.deg2rad(10.0)), 0.0],
                power_dbm=43.0,
            )
            scene.add(tx)
            gnbs[name] = {"obj": tx, "yaw_deg": yaw}

    n_h1, n_h2 = int(num_ues * 0.3), int(num_ues * 0.3)
    n_bg = num_ues - n_h1 - n_h2
    h1 = rng.normal(loc=[-60.0, -30.0], scale=40.0, size=(n_h1, 2))
    h2 = rng.normal(loc=[40.0, 20.0], scale=40.0, size=(n_h2, 2))
    bg = rng.uniform(-165.0, 165.0, size=(n_bg, 2))
    ue_xy = np.clip(np.vstack([h1, h2, bg]), -170.0, 170.0)

    for i in range(num_ues):
        rx = rt.Receiver(name=f"UE_{i}", position=[float(ue_xy[i, 0]), float(ue_xy[i, 1]), 1.5])
        scene.add(rx)

    path_solver = rt.PathSolver()
    gain_bank = {}
    t0 = time.time()
    for t_val in TILT_LEVELS:
        for name in cell_names:
            gnbs[name]["obj"].orientation = [
                float(np.deg2rad(gnbs[name]["yaw_deg"])),
                float(np.deg2rad(t_val)),
                0.0,
            ]
        paths = path_solver(scene=scene, max_depth=3, los=True, specular_reflection=True, refraction=True)
        a, _ = paths.cir()
        a_np = (np.asarray(a[0]) + 1j * np.asarray(a[1])) if isinstance(a, (tuple, list)) else np.asarray(a)
        if a_np.ndim == 6:
            a_np = a_np[..., 0]
        gain_bank[t_val] = np.maximum(np.mean(np.sum(np.abs(a_np) ** 2, axis=-1), axis=(1, 3)), 1e-20)

    # Outdoor UE filter at reference 10 deg, 43 dBm
    g_ref = gain_bank[10.0]
    rsrp_ref = 43.0 + 10.0 * np.log10(g_ref) - 10.0 * np.log10(12.0 * num_prb)
    outdoor_idx = np.where(np.max(rsrp_ref, axis=1) >= -112.0)[0]

    payload = {f"tilt_{int(k)}": v[outdoor_idx, :] for k, v in gain_bank.items()}
    payload["outdoor_idx"] = outdoor_idx
    payload["ue_xy_outdoor"] = ue_xy[outdoor_idx, :]
    np.savez_compressed(out_path, **payload)
    print(f"[seed={seed}] saved {out_path.name} ({len(outdoor_idx)} outdoor UEs) in {time.time() - t0:.1f}s")


def main():
    parser = argparse.ArgumentParser(description="Build Sionna RT gain banks for selected UE-layout seeds.")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ensure_sionna()
    artifacts = []
    for seed in args.seeds:
        out_path = out_dir / f"gain_bank_seed{seed}.npz"
        if out_path.exists():
            print(f"[seed={seed}] skipped, already exists: {out_path}")
        else:
            build_for_seed(seed, out_path)
        artifacts.append(str(out_path))
    print("DONE " + " ".join(artifacts))


if __name__ == "__main__":
    main()
