"""Well-plane SLICES: the clearest read of whether a realization honours the hard data.

The 3D voxel view occludes most observation points inside the volume.  Each borehole runs
along axis 0 of the (D,H,W) volume at a fixed (h,w), so the slice vol[:, h, :] contains the
ENTIRE borehole: it appears as a vertical line at column w, with depth increasing downward.
Every fracture observation on that well is therefore visible, none hidden.

Rows = wells, columns = reference | realizations.  Fracture observations are drawn on the
borehole: GREEN where the realization put fracture (hit), RED where it did not (miss).

    python plots/eval_w12_well_slices.py --device cuda:1 --n_gen 4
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
from train_ldm_harddata_edm_3d import build_well_inputs_3d

RUN = "runs/3d_harddata_binfromtudf_w12"
C_HIT, C_MISS, C_OBS = "#1a9850", "#d73027", "#2c3e50"


def panel(ax, sl, h, w, obs_d, colors, title):
    """sl = vol[:, h, :]  -> rows = depth, cols = W; borehole is the column at w."""
    ax.imshow(sl > 0.5, cmap="gray_r", interpolation="nearest", vmin=0, vmax=1)
    ax.axvline(w, color="#0570b0", lw=1.2, alpha=0.9)          # borehole trace
    if len(obs_d):
        ax.scatter(np.full(len(obs_d), w), obs_d, c=colors, s=30,
                   edgecolors="k", linewidths=0.4, zorder=5)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", type=str, default="cuda:1")
    p.add_argument("--w_cfg", type=float, default=1.0)
    p.add_argument("--w_dps", type=float, default=0.5)
    p.add_argument("--num_steps", type=int, default=32)
    p.add_argument("--n_gen", type=int, default=4)
    p.add_argument("--n_wells", type=int, default=2)
    p.add_argument("--well_margin", type=int, default=4)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--save_path", type=str, default=f"{RUN}/w12_well_slices.png")
    p.add_argument("--nondeterministic", action="store_true",
                   help="allow non-deterministic cuDNN (faster, but DPS sampling is then irreproducible)")
    args = p.parse_args()
    set_deterministic(not args.nondeterministic)
    device = args.device

    vae, vae_cfg = load_vae("runs/3d_vae_binfromtudf/VAE_config.yml",
                            "runs/3d_vae_binfromtudf/UnetVAE.pt", device, ndim=3)
    ldm, enc = load_ldm_and_encoder(f"{RUN}/snapshots/LDM_ema_ep500.pt",
                                    f"{RUN}/snapshots/CondEncoder_ema_ep500.pt",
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
    wells = [tuple(x) for x in np.argwhere(m.any(axis=0))]     # [(h,w), ...]

    torch.manual_seed(args.seed)
    gen = generate_conditioned_edm_3d(ldm, enc, vae, vae_cfg, vm, mk, args.n_gen, device,
                                      args.w_cfg, args.w_dps, args.num_steps,
                                      lm, sd, ls)[:, 0].cpu().numpy()
    refv = ref[0, 0].cpu().numpy()

    ncol = 1 + args.n_gen
    fig, axes = plt.subplots(len(wells), ncol, figsize=(2.5 * ncol, 2.8 * len(wells)),
                             squeeze=False)
    for i, (h, w) in enumerate(wells):
        obs_d = np.where(m[:, h, w] & v[:, h, w])[0]           # fracture obs depths
        n_obs = len(obs_d)
        panel(axes[i][0], refv[:, h, :], h, w, obs_d, [C_OBS] * n_obs,
              f"reference   well (h={h}, w={w})\n{n_obs} fracture obs")
        axes[i][0].set_ylabel(f"well {i+1}\ndepth ->", fontsize=9)
        for j in range(args.n_gen):
            hit = gen[j][obs_d, h, w] > 0.5
            panel(axes[i][j + 1], gen[j][:, h, :], h, w, obs_d,
                  np.where(hit, C_HIT, C_MISS),
                  f"gen {j+1}   {100*hit.mean():.0f}%  ({hit.sum()}/{n_obs})")
        print(f"well{i+1} (h={h},w={w})  {n_obs} fracture obs  "
              + "  ".join(f"gen{j+1} {100*(gen[j][obs_d,h,w]>0.5).mean():.0f}%"
                          for j in range(args.n_gen)), flush=True)

    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=C_OBS,
                               label="fracture observation (reference)"),
                        Line2D([], [], marker="o", ls="", color=C_HIT, label="hit"),
                        Line2D([], [], marker="o", ls="", color=C_MISS, label="miss"),
                        Line2D([], [], color="#0570b0", label="borehole")],
               loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.suptitle(f"Well-plane slices  vol[:, h, :]   w_cfg={args.w_cfg:g}, "
                 f"w_dps={args.w_dps:g}, {args.num_steps} steps   "
                 f"(black = fracture)", fontsize=11)
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    fig.savefig(args.save_path, dpi=140)
    print("Saved:", args.save_path, flush=True)


if __name__ == "__main__":
    main()
