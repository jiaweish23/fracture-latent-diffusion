"""Reporting figure: unconditional vs hard-data-conditioned realizations.

Two rows sharing the same reference and the same initial noise per column, so any
difference down a column is the conditioning and nothing else:

  row 1  unconditional (w_cfg=0)      -- no wells drawn, the model never saw them
  row 2  hard-data conditioned        -- boreholes + fracture observations drawn,
                                         green = the realization put fracture there,
                                         red = it did not

Fracture voxels are drawn semi-transparent so the boreholes and the observation markers
inside the volume stay visible; matplotlib 3D has no true depth compositing, so the well
trace and markers are drawn last at high zorder.

    python plots/fig_uncond_vs_cond_report.py --device cuda:1 --n_gen 4
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from train_ldm import load_vae
from plots.eval_utils import set_deterministic
from plots.eval_harddata_3d import load_ldm_and_encoder, generate_conditioned_edm_3d
from plots.sweep_harddata_3d_binary import surface_frac
from train_ldm_harddata_edm_3d import build_well_inputs_3d

RUN = "runs/3d_harddata_binfromtudf_w12"
C_HIT, C_MISS, C_OBS = "#1a9850", "#d73027", "#2c3e50"


def render(ax, vol, title, face, alpha, wells=None, obs=None, obs_c=None):
    """Volumes are (D,H,W) with the boreholes running along axis 0 (depth).  ax.voxels
    maps array axis 0 -> screen x, which would lay the wells on their side.  Plotting the
    transpose (H,W,D) sends the depth axis to z, so boreholes stand upright; z is then
    inverted so depth increases downward, as in plots/binary_to_planes.py."""
    D = vol.shape[0]
    ax.voxels(vol.transpose(1, 2, 0) > 0.5, facecolors=face, alpha=alpha, shade=False,
              edgecolors=(0, 0, 0, 0.05), linewidth=0.12)
    if wells is not None:
        for (h, w) in wells:                       # vertical borehole at (x=h, y=w)
            ax.plot([h + 0.5, h + 0.5], [w + 0.5, w + 0.5], [0, D],
                    color="#0570b0", lw=2.4, zorder=20)
    if obs is not None and len(obs):
        q = obs[:, [1, 2, 0]] + 0.5                # (d,h,w) -> plot (x,y,z)
        ax.scatter(q[:, 0], q[:, 1], q[:, 2], c=obs_c, s=46,
                   depthshade=False, edgecolors="k", linewidths=0.5, zorder=30)
    ax.set_xlim(0, vol.shape[1]); ax.set_ylim(0, vol.shape[2]); ax.set_zlim(D, 0)
    ax.set_box_aspect((1, 1, 1)); ax.set_title(title, fontsize=9)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([]); ax.grid(False)
    ax.view_init(elev=18, azim=-60)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", type=str, default="cuda:1")
    p.add_argument("--n_gen", type=int, default=4)
    p.add_argument("--w_cfg", type=float, default=1.0)
    p.add_argument("--w_dps", type=float, default=0.5)
    p.add_argument("--num_steps", type=int, default=32)
    p.add_argument("--n_wells", type=int, default=2)
    p.add_argument("--well_margin", type=int, default=4)
    p.add_argument("--alpha", type=float, default=0.25, help="fracture voxel opacity")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--ldm", type=str, default=f"{RUN}/snapshots/LDM_ema_ep500.pt")
    p.add_argument("--cond", type=str, default=f"{RUN}/snapshots/CondEncoder_ema_ep500.pt")
    p.add_argument("--save_path", type=str, default=f"{RUN}/fig_uncond_vs_cond.png")
    p.add_argument("--cache", type=str, default=f"{RUN}/fig_uncond_vs_cond.npz",
                   help="generated volumes + well geometry, so the rendering can be "
                        "changed without re-sampling")
    p.add_argument("--from_cache", action="store_true",
                   help="re-render the cached volumes; loads no model and touches no GPU")
    args = p.parse_args()
    set_deterministic(True)
    device = args.device

    if args.from_cache:
        z = np.load(args.cache)
        refv, rows = z["ref"], [z["uncond"], z["cond"]]
        wells, obs_f, idx = z["wells"], z["obs_f"], int(z["ref_idx"])
        args.n_gen = rows[0].shape[0]
        args.w_cfg, args.w_dps = float(z["w_cfg"]), float(z["w_dps"])
    else:
        vae, vae_cfg = load_vae("runs/3d_vae_binfromtudf/VAE_config.yml",
                                "runs/3d_vae_binfromtudf/UnetVAE.pt", device, ndim=3)
        ldm, enc = load_ldm_and_encoder(args.ldm, args.cond, 128, [1, 2, 4, 8], 32, 1, 32,
                                        device)
        st = yaml.safe_load(open(f"{RUN}/latent_stats.yml"))
        lm, sd, ls = st["latent_mean"], st["sigma_data"], tuple(st["latent_shape"])

        data = np.load("data/3D_binary_gt50_5000.npy").astype(np.float32)
        data = (data > 0.5).astype(np.float32)
        idx = int(np.random.RandomState(args.seed).randint(len(data)))
        refv = data[idx]
        ref = torch.from_numpy(refv).reshape(1, 1, 32, 32, 32).to(device)

        torch.manual_seed(args.seed)
        vm, mk = build_well_inputs_3d(ref, args.n_wells, device, beta=1.0,
                                      well_margin=args.well_margin)
        m = mk[0, 0].cpu().numpy() > 0.5
        v = vm[0, 0].cpu().numpy() > 0.5
        wells = np.argwhere(m.any(axis=0))
        obs_f = np.argwhere(m & v)

        rows = []
        for wc, wd in ((0.0, 0.0), (args.w_cfg, args.w_dps)):
            torch.manual_seed(args.seed)          # identical initial noise per column
            rows.append(generate_conditioned_edm_3d(ldm, enc, vae, vae_cfg, vm, mk,
                                                    args.n_gen, device, wc, wd,
                                                    args.num_steps, lm, sd, ls
                                                    )[:, 0].cpu().numpy())

        np.savez_compressed(args.cache, ref=refv, uncond=rows[0], cond=rows[1],
                            wells=wells, obs_f=obs_f, ref_idx=idx,
                            w_cfg=args.w_cfg, w_dps=args.w_dps)
        print("Cached volumes:", args.cache, flush=True)

    # Per-panel fracvol swings hugely at n=4 (the unconditional arm spans 10-31% here while
    # its population mean is 25.5%), so the row label carries the mean -- otherwise a single
    # outlier panel reads as a shift in the model.
    labels = [f"unconditional\nmean fracvol {100*(rows[0]>0.5).mean():.1f}%",
              f"hard-data conditioned\nmean fracvol {100*(rows[1]>0.5).mean():.1f}%"]
    ncol = 1 + args.n_gen
    fig = plt.figure(figsize=(3.3 * ncol, 3.7 * 2))
    print(f"ref idx={idx}   {len(wells)} wells, {len(obs_f)} fracture observations\n",
          flush=True)
    for i, (g, lab) in enumerate(zip(rows, labels)):
        ax = fig.add_subplot(2, ncol, i * ncol + 1, projection="3d")
        render(ax, refv, f"reference (real)\nfracvol {100*(refv>0.5).mean():.0f}%   "
                         f"surf {surface_frac(refv > 0.5):.2f}", "#9a9a9a", args.alpha,
               wells, obs_f, [C_OBS] * len(obs_f))
        ax.text2D(-0.10, 0.5, lab, transform=ax.transAxes, fontsize=11, rotation=90,
                  va="center", ha="center", fontweight="bold")
        for j in range(args.n_gen):
            vv = g[j]
            hit = vv[obs_f[:, 0], obs_f[:, 1], obs_f[:, 2]] > 0.5
            t = (f"fracvol {100*(vv>0.5).mean():.0f}%   surf {surface_frac(vv>0.5):.2f}")
            ax = fig.add_subplot(2, ncol, i * ncol + 2 + j, projection="3d")
            if i == 0:                       # unconditional: no wells, none were given
                render(ax, vv, f"realization {j+1}\n{t}", "#2c7fb8", args.alpha)
            else:
                render(ax, vv, f"realization {j+1}   well {100*hit.mean():.0f}%\n{t}",
                       "#2c7fb8", args.alpha, wells, obs_f,
                       np.where(hit, C_HIT, C_MISS))
            print(f"  row{i+1} gen{j+1}: fracvol {100*(vv>0.5).mean():5.1f}%  "
                  f"surf {surface_frac(vv>0.5):.3f}  well {100*hit.mean():5.1f}%",
                  flush=True)

    fig.legend(handles=[Line2D([], [], color="#0570b0", lw=2.4, label="borehole"),
                        Line2D([], [], marker="o", ls="", color=C_OBS,
                               label="fracture observation (reference)"),
                        Line2D([], [], marker="o", ls="", color=C_HIT,
                               label="honoured"),
                        Line2D([], [], marker="o", ls="", color=C_MISS,
                               label="missed")],
               loc="lower center", ncol=4, fontsize=10, frameon=False)
    fig.suptitle(f"Unconditional vs hard-data-conditioned realizations   "
                 f"(w_cfg={args.w_cfg:g}, w_dps={args.w_dps:g}; "
                 f"identical initial noise per column)", fontsize=13)
    fig.tight_layout(rect=[0.015, 0.05, 1, 0.94])
    fig.savefig(args.save_path, dpi=140)
    print("\nSaved:", args.save_path, flush=True)


if __name__ == "__main__":
    main()
