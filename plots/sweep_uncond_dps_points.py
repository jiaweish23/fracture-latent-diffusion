"""Unconditional sampling + DPS on a handful of DISCRETE observation points.

DPS is training-free: it only differentiates the residual between the decoded volume and
the observations, so it never passes through the CondEncoder.  That matters here -- the
CondEncoder was trained on continuous boreholes and misreads a sparse mask (an earlier
test fed it a borehole with the fracture voxels removed from the MASK and it still scored
72.7% fracture-hit, i.e. it read the holes as fracture).  DPS has no such training
distribution, so discrete points can be tested without retraining anything.

Setup: 2 boreholes as usual, but only `--n_points` voxels sampled from those columns are
given as hard data.  w_cfg is fixed at 0, so the context is arithmetically discarded
(D_u + 0*(D_c - D_u)) and the ONLY channel through which the wells act is the DPS gradient.

Two satisfaction numbers are reported:
  obs      the given points -- did DPS enforce what it was told
  column   every fracture voxel in the full borehole -- did it generalise to the rest of
           the well it was never shown
plus density and thickness, because the conditioned arm buys satisfaction with volume
(25.7% -> 32.0%) and the question is whether DPS pays the same price.

    python plots/sweep_uncond_dps_points.py --device cuda:1 --n_points 8
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from train_ldm import load_vae
from plots.eval_utils import set_deterministic
from plots.eval_harddata_3d import load_ldm_and_encoder, generate_conditioned_edm_3d
from plots.sweep_harddata_3d_binary import surface_frac
from train_ldm_harddata_edm_3d import build_well_inputs_3d

RUN = "runs/3d_harddata_binfromtudf_w12"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", type=str, default="cuda:1")
    p.add_argument("--n_points", type=int, default=8, help="discrete observations in total")
    p.add_argument("--n_wells", type=int, default=2)
    p.add_argument("--well_margin", type=int, default=4)
    p.add_argument("--n_gen", type=int, default=8)
    p.add_argument("--n_refs", type=int, default=4)
    p.add_argument("--num_steps", type=int, default=32)
    p.add_argument("--w_dps", type=float, nargs="+",
                   default=[0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ldm", type=str, default=f"{RUN}/snapshots/LDM_ema_ep500.pt")
    p.add_argument("--cond", type=str, default=f"{RUN}/snapshots/CondEncoder_ema_ep500.pt")
    p.add_argument("--csv", type=str, default=f"{RUN}/uncond_dps_points.csv")
    args = p.parse_args()
    set_deterministic(True)
    device = args.device

    vae, vae_cfg = load_vae("runs/3d_vae_binfromtudf/VAE_config.yml",
                            "runs/3d_vae_binfromtudf/UnetVAE.pt", device, ndim=3)
    ldm, enc = load_ldm_and_encoder(args.ldm, args.cond, 128, [1, 2, 4, 8], 32, 1, 32, device)
    st = yaml.safe_load(open(f"{RUN}/latent_stats.yml"))
    lm, sd, ls = st["latent_mean"], st["sigma_data"], tuple(st["latent_shape"])

    data = np.load("data/3D_binary_gt50_5000.npy").astype(np.float32)
    data = (data > 0.5).astype(np.float32)
    ridx = np.random.RandomState(args.seed).choice(len(data), args.n_refs, replace=False)

    setups = []
    for r in ridx:
        refv = data[int(r)]
        ref = torch.from_numpy(refv).reshape(1, 1, 32, 32, 32).to(device)
        torch.manual_seed(args.seed + int(r))
        vm, mk = build_well_inputs_3d(ref, args.n_wells, device, beta=1.0,
                                      well_margin=args.well_margin)
        full = np.argwhere(mk[0, 0].cpu().numpy() > 0.5)          # every logged voxel
        rng = np.random.RandomState(args.seed + int(r))
        pick = full[rng.choice(len(full), min(args.n_points, len(full)), replace=False)]
        sparse = torch.zeros_like(mk)
        sparse[0, 0, pick[:, 0], pick[:, 1], pick[:, 2]] = 1.0
        vmn = vm[0, 0].cpu().numpy() > 0.5
        obs_f = pick[vmn[pick[:, 0], pick[:, 1], pick[:, 2]]]     # given fracture points
        col_f = full[vmn[full[:, 0], full[:, 1], full[:, 2]]]     # all fracture in column
        setups.append((int(r), refv, vm, sparse, obs_f, col_f))
        print(f"ref {int(r)}: {len(pick)} points given, {len(obs_f)} of them fracture; "
              f"full column has {len(col_f)} fracture voxels", flush=True)

    rfv = 100.0 * (data[ridx] > 0.5).mean()
    print(f"\nw_cfg=0 (unconditional), {args.num_steps} steps, {args.n_refs} refs x "
          f"{args.n_gen} realizations   real fracvol {rfv:.1f}%\n", flush=True)
    print(f"{'w_dps':>7} {'obs hit':>9} {'column hit':>11} {'fracvol':>9} "
          f"{'surf':>7} {'thick':>7}", flush=True)

    rows = []
    for w in args.w_dps:
        oh, ch, fv, sf, th = [], [], [], [], []
        for r, refv, vm, sparse, obs_f, col_f in setups:
            torch.manual_seed(args.seed + r)
            g = generate_conditioned_edm_3d(ldm, enc, vae, vae_cfg, vm, sparse, args.n_gen,
                                            device, 0.0, w, args.num_steps, lm, sd, ls
                                            )[:, 0].cpu().numpy()
            for j in range(args.n_gen):
                occ = g[j] > 0.5
                if len(obs_f):
                    oh.append(100.0 * occ[obs_f[:, 0], obs_f[:, 1], obs_f[:, 2]].mean())
                ch.append(100.0 * occ[col_f[:, 0], col_f[:, 1], col_f[:, 2]].mean())
                fv.append(100.0 * occ.mean())
                sf.append(surface_frac(occ))
                th.append((2 * distance_transform_edt(occ)[occ]).mean())
        rows.append([w, np.mean(oh), np.mean(ch), np.mean(fv), np.mean(sf), np.mean(th)])
        print(f"{w:7.1f} {np.mean(oh):8.1f}% {np.mean(ch):10.1f}% {np.mean(fv):8.1f}% "
              f"{np.mean(sf):7.3f} {np.mean(th):7.2f}", flush=True)

    with open(args.csv, "w", newline="") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(["w_dps", "obs_hit_pct", "column_hit_pct", "fracvol_pct",
                       "surface_frac", "thickness"])
        wcsv.writerows(rows)
    print(f"\nWrote {args.csv}", flush=True)


if __name__ == "__main__":
    main()
