"""Realizations at the best operating point, with the FRACTURE well observations marked.

Operating point from the fine DPS sweep: w_cfg=1, w_dps=0.5, 32 steps
(frac 81.4%, matrix 85.2%, surface_frac 0.755 -- geometry unchanged vs w_dps=0).

Boreholes run along axis 0 of the (D,H,W) volume (the training script builds them as
`col_count = frac.sum(dim=1)`, i.e. one column per (h,w)).  ax.voxels maps axis 0 -> x,
so a borehole is a line in x at fixed (y=h, z=w).  Earlier figures drew it along z --
wrong axis; fixed here.

Each fracture observation voxel is drawn as a dot: GREEN if the realization put fracture
there (hit), RED if it did not (miss).  The reference panel shows them in navy.

    python plots/eval_w12_realizations_wells.py --device cuda:1 --n_gen 4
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


def render(ax, vol, title, face, wells, obs=None, obs_c=None, level=0.5, alpha=0.18):
    """Low alpha turns the fracture volume into a ghost shell so every observation on the
    borehole stays visible; the well trace and markers are drawn afterwards at high zorder
    so they read as being in front (matplotlib 3D has no true depth compositing)."""
    D = vol.shape[0]
    ax.voxels(vol > level, facecolors=face, alpha=alpha, shade=False,
              edgecolors=(0, 0, 0, 0.06), linewidth=0.15)
    for (h, w) in wells:                      # borehole runs along axis 0 -> x
        ax.plot([0, D], [h + 0.5, h + 0.5], [w + 0.5, w + 0.5],
                color="#0570b0", lw=2.2, alpha=1.0, zorder=20)
    if obs is not None and len(obs):
        ax.scatter(obs[:, 0] + 0.5, obs[:, 1] + 0.5, obs[:, 2] + 0.5,
                   c=obs_c, s=48, depthshade=False, edgecolors="k",
                   linewidths=0.5, zorder=30)
    ax.set_xlim(0, D); ax.set_ylim(0, vol.shape[1]); ax.set_zlim(0, vol.shape[2])
    ax.set_box_aspect((1, 1, 1)); ax.set_title(title, fontsize=9)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([]); ax.grid(False)
    ax.view_init(elev=20, azim=-62)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", type=str, default="cuda:1")
    p.add_argument("--w_cfg", type=float, default=1.0)
    p.add_argument("--w_dps", type=float, default=0.5)
    p.add_argument("--num_steps", type=int, default=32)
    p.add_argument("--n_gen", type=int, default=4)
    p.add_argument("--n_wells", type=int, default=2)
    p.add_argument("--well_margin", type=int, default=4)
    p.add_argument("--alpha", type=float, default=0.18,
                   help="fracture-volume opacity; low = ghost shell so wells stay visible")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--ldm", type=str, default=f"{RUN}/snapshots/LDM_ema_ep500.pt")
    p.add_argument("--cond", type=str, default=f"{RUN}/snapshots/CondEncoder_ema_ep500.pt")
    p.add_argument("--tag", type=str, default="", help="appended to the figure title")
    p.add_argument("--save_path", type=str, default=f"{RUN}/w12_realizations_wells_ghost.png")
    p.add_argument("--nondeterministic", action="store_true",
                   help="allow non-deterministic cuDNN (faster, but DPS sampling is then irreproducible)")
    args = p.parse_args()
    set_deterministic(not args.nondeterministic)
    device = args.device

    vae, vae_cfg = load_vae("runs/3d_vae_binfromtudf/VAE_config.yml",
                            "runs/3d_vae_binfromtudf/UnetVAE.pt", device, ndim=3)
    ldm, enc = load_ldm_and_encoder(args.ldm, args.cond,
                                    128, [1, 2, 4, 8], 32, 1, 32, device)
    st = yaml.safe_load(open(f"{RUN}/latent_stats.yml"))
    lm, sd, ls = st["latent_mean"], st["sigma_data"], tuple(st["latent_shape"])

    data = np.load("data/3D_binary_gt50_5000.npy").astype(np.float32)
    data = (data > 0.5).astype(np.float32)
    idx = int(np.random.RandomState(args.seed).randint(len(data)))
    ref = torch.from_numpy(data[idx]).reshape(1, 1, 32, 32, 32).to(device)

    torch.manual_seed(args.seed)
    vm, mk = build_well_inputs_3d(ref, args.n_wells, device, beta=1.0,
                                  well_margin=args.well_margin)
    m = mk[0, 0].cpu().numpy() > 0.5
    v = vm[0, 0].cpu().numpy() > 0.5
    wells = np.argwhere(m.any(axis=0))                 # (n,2) -> (h,w)
    obs_f = np.argwhere(m & v)                         # fracture observations (d,h,w)
    obs_m = np.argwhere(m & ~v)
    print(f"ref idx={idx}  wells={len(wells)}  fracture obs={len(obs_f)}  "
          f"matrix obs={len(obs_m)}", flush=True)

    torch.manual_seed(args.seed)
    gen = generate_conditioned_edm_3d(ldm, enc, vae, vae_cfg, vm, mk, args.n_gen, device,
                                      args.w_cfg, args.w_dps, args.num_steps,
                                      lm, sd, ls)[:, 0].cpu().numpy()

    ncol = 1 + args.n_gen
    fig = plt.figure(figsize=(3.3 * ncol, 3.8))
    refv = ref[0, 0].cpu().numpy()
    ax = fig.add_subplot(1, ncol, 1, projection="3d")
    render(ax, refv, f"reference\nfracvol {100*(refv>0.5).mean():.0f}%  "
                     f"surf {surface_frac(refv>0.5):.2f}", "#9a9a9a", wells,
           obs_f, C_OBS, alpha=args.alpha)
    for j in range(args.n_gen):
        g = gen[j]
        hit = g[obs_f[:, 0], obs_f[:, 1], obs_f[:, 2]] > 0.5
        cols = np.where(hit, C_HIT, C_MISS)
        ax = fig.add_subplot(1, ncol, 2 + j, projection="3d")
        render(ax, g, f"gen {j+1}   frac-well {100*hit.mean():.0f}%\n"
                      f"fracvol {100*(g>0.5).mean():.0f}%  "
                      f"surf {surface_frac(g>0.5):.2f}", "#2c7fb8", wells, obs_f, cols, alpha=args.alpha)
        print(f"  gen{j+1}: frac-well {100*hit.mean():5.1f}%  "
              f"fracvol {100*(g>0.5).mean():.1f}%  surf {surface_frac(g>0.5):.3f}", flush=True)

    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=C_OBS,
                               label="fracture observation (reference)"),
                        Line2D([], [], marker="o", ls="", color=C_HIT, label="hit"),
                        Line2D([], [], marker="o", ls="", color=C_MISS, label="miss"),
                        Line2D([], [], color="#333333", label="borehole")],
               loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.suptitle(f"w12 realizations {args.tag}  w_cfg={args.w_cfg:g}, w_dps={args.w_dps:g}, "
                 f"{args.num_steps} steps   {args.n_wells} wells (margin "
                 f"{args.well_margin})   threshold > 0.5", fontsize=11)
    fig.tight_layout(rect=[0, 0.07, 1, 0.93])
    fig.savefig(args.save_path, dpi=130)
    print("Saved:", args.save_path, flush=True)


if __name__ == "__main__":
    main()
