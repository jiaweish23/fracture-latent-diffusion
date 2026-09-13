"""Multi-realization statistics -- the paper-grade version of the single-realization figures.

Single realizations are not reportable here: at the same operating point and seed the
fracture-well satisfaction of one realization ranged from 29% to 88% across earlier runs.
Part of that was cuDNN non-determinism in the DPS backward pass (now fixed, see
eval_utils.set_deterministic), but genuine realization-to-realization spread remains --
each well carries only ~10-20 fracture observations, and a realization that happens to
place no sheet near a well simply misses them all.

This script therefore reports DISTRIBUTIONS over n_gen realizations spanning n_refs
reference volumes, against the real-data distribution and the VAE-reconstruction ceiling:
  - fracture-well satisfaction (%)      - fracvol (%)
  - surface_frac (thin sheet ~0.9)      - reconstructed plane count
  - planarity

    python plots/eval_w12_statistics.py --device cuda:1 --n_refs 6 --n_gen 4
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from train_ldm import load_vae
from plots.eval_utils import vae_decode, set_deterministic
from plots.eval_harddata_3d import load_ldm_and_encoder, generate_conditioned_edm_3d
from plots.sweep_harddata_3d_binary import surface_frac
from plots.binary_to_planes import reconstruct_binary
from train_ldm_harddata_edm_3d import build_well_inputs_3d

RUN = "runs/3d_harddata_binfromtudf_w12"


def describe(name, d):
    return (f"{name:<22} " + "  ".join(
        f"{k} {np.mean(v):6.2f}+-{np.std(v):5.2f}" for k, v in d.items()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", type=str, default="cuda:1")
    p.add_argument("--n_refs", type=int, default=6)
    p.add_argument("--n_gen", type=int, default=4, help="realizations per reference")
    p.add_argument("--w_cfg", type=float, default=1.0)
    p.add_argument("--w_dps", type=float, default=0.5)
    p.add_argument("--num_steps", type=int, default=32)
    p.add_argument("--n_wells", type=int, default=2)
    p.add_argument("--well_margin", type=int, default=4)
    p.add_argument("--min_inliers", type=int, default=150,
                   help="unified plane-fit threshold; 250 dropped visibly-present sheets on "
                        "blobbier volumes (see plots/diag_plane_threshold.py)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", type=str, default=f"{RUN}/statistics")
    p.add_argument("--nondeterministic", action="store_true")
    args = p.parse_args()
    set_deterministic(not args.nondeterministic)
    device = args.device
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    vae, vae_cfg = load_vae("runs/3d_vae_binfromtudf/VAE_config.yml",
                            "runs/3d_vae_binfromtudf/UnetVAE.pt", device, ndim=3)
    ldm, enc = load_ldm_and_encoder(f"{RUN}/snapshots/LDM_ema_ep500.pt",
                                    f"{RUN}/snapshots/CondEncoder_ema_ep500.pt",
                                    128, [1, 2, 4, 8], 32, 1, 32, device)
    st = yaml.safe_load(open(f"{RUN}/latent_stats.yml"))
    lm, sd, ls = st["latent_mean"], st["sigma_data"], tuple(st["latent_shape"])

    data = np.load("data/3D_binary_gt50_5000.npy").astype(np.float32)
    data = (data > 0.5).astype(np.float32)
    ridx = np.random.RandomState(args.seed).choice(len(data), args.n_refs, replace=False)

    stat = {k: {"real": [], "vae": [], "gen": []}
            for k in ("frac_well", "fracvol", "surf", "planes", "planarity")}
    rows = []

    for r in ridx:
        refv = data[int(r)]
        ref = torch.from_numpy(refv).reshape(1, 1, 32, 32, 32).to(device)
        torch.manual_seed(args.seed + int(r))
        vm, mk = build_well_inputs_3d(ref, args.n_wells, device, beta=1.0,
                                      well_margin=args.well_margin)
        m = mk[0, 0].cpu().numpy() > 0.5
        v = vm[0, 0].cpu().numpy() > 0.5
        obs = np.argwhere(m & v)

        with torch.no_grad():
            mu, _ = vae.encode(ref)
            rec = vae_decode(vae, vae_cfg, mu.reshape(1, *ls))[0, 0].cpu().numpy()
        torch.manual_seed(args.seed + int(r))
        gen = generate_conditioned_edm_3d(ldm, enc, vae, vae_cfg, vm, mk, args.n_gen,
                                          device, args.w_cfg, args.w_dps, args.num_steps,
                                          lm, sd, ls)[:, 0].cpu().numpy()

        for tag, vols in (("real", [refv]), ("vae", [rec]), ("gen", list(gen))):
            for vv in vols:
                polys, planarity = reconstruct_binary(vv, min_inliers=args.min_inliers)
                hit = 100.0 * (vv[obs[:, 0], obs[:, 1], obs[:, 2]] > 0.5).mean()
                vals = dict(frac_well=hit, fracvol=100.0 * (vv > 0.5).mean(),
                            surf=surface_frac(vv > 0.5), planes=float(len(polys)),
                            planarity=planarity)
                for k, x in vals.items():
                    stat[k][tag].append(x)
                rows.append([int(r), tag, len(obs)] + [vals[k] for k in
                            ("frac_well", "fracvol", "surf", "planes", "planarity")])
        print(f"ref {int(r):5d}  {len(obs):3d} fracture obs  done", flush=True)

    with open(out / "statistics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ref_idx", "kind", "n_frac_obs", "frac_well_pct", "fracvol_pct",
                    "surface_frac", "n_planes", "planarity"])
        w.writerows(rows)

    print(f"\n{args.n_refs} references x {args.n_gen} realizations "
          f"(w_cfg={args.w_cfg:g}, w_dps={args.w_dps:g}, {args.num_steps} steps)\n"
          f"{'':<22} {'mean +- std':>0}", flush=True)
    for tag, label in (("real", "real data"), ("vae", "VAE recon (ceiling)"),
                       ("gen", f"LDM ({len(stat['surf']['gen'])} realizations)")):
        print(describe(label, {k: stat[k][tag] for k in
                               ("frac_well", "fracvol", "surf", "planes", "planarity")}),
              flush=True)

    panels = [("frac_well", "fracture-well satisfaction (%)"),
              ("fracvol", "fracvol (%)"), ("surf", "surface_frac"),
              ("planes", "reconstructed planes"), ("planarity", "planarity")]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.1 * len(panels), 3.6))
    for ax, (k, title) in zip(axes, panels):
        d = [stat[k]["real"], stat[k]["vae"], stat[k]["gen"]]
        bp = ax.boxplot(d, patch_artist=True, widths=0.6,
                        labels=["real", "VAE", "LDM"])
        for patch, c in zip(bp["boxes"], ["#606060", "#4a9a4a", "#2c7fb8"]):
            patch.set_facecolor(c); patch.set_alpha(0.65)
        for i, series in enumerate(d):
            ax.scatter(np.random.normal(i + 1, 0.05, len(series)), series,
                       s=10, c="k", alpha=0.45, zorder=3)
        ax.set_title(title, fontsize=10); ax.grid(alpha=0.25, axis="y")
    fig.suptitle(f"w12 multi-realization statistics   w_cfg={args.w_cfg:g}, "
                 f"w_dps={args.w_dps:g}, {args.num_steps} steps   "
                 f"{args.n_refs} refs x {args.n_gen} realizations   "
                 f"(deterministic sampling)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out / "statistics.png", dpi=130)
    print(f"\nWrote {out}/statistics.csv, statistics.png", flush=True)


if __name__ == "__main__":
    main()
