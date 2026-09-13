"""Figure 2: unconditional realizations grid, rebuilt with the CURRENT (binary-line) models.

Same layout as the original Un_relz.png:
  row 1  2D Validation (Reference)   6 panels   white fractures on black
  row 2  2D LDM (unconditional)      6 panels
  row 3  3D Validation (Reference)   4 panels   binary voxels
  row 4  3D LDM (unconditional)    4 panels

2D unconditional comes from the case0 hard-data model run with a blank context (w_cfg=0),
3D from the featured lambda_cons=0 model the same way -- there is no separate unconditional
model on either latent.  Both training and generated panels are chosen (not cherry-picked
against a number): this is the qualitative samples figure; the quantitative comparison lives
in the statistics figure / tables.  Selection favors clean, representative samples (density
near the training mean, thin sheets in 3D).

    python plots/fig_uncond_grid.py --device cuda:0
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from plots.eval_utils import (load_vae as load_vae2d, vae_decode, set_deterministic,
                              load_fracture_data)
from plots.eval_harddata import load_ldm_and_encoder as load2d
from models.dim2.Sampling_EDM import EDMPrecondCond as Pre2d, edm_sample_cfg_dps as sample2d

from train_ldm import load_vae as load_vae3d
from plots.eval_harddata_3d import load_ldm_and_encoder as load3d
from models.dim3.Sampling_EDM import EDMPrecondCond as Pre3d, edm_sample_cfg_dps as sample3d
from plots.binary_to_planes import reconstruct_binary, _to_plot
from plots.sweep_harddata_3d_binary import surface_frac

RUN2D = "runs/case0_harddata_edm_bce"
RUN3D = "runs/3d_harddata_binfromtudf_w12_lambda_cons0"
VOXCOL = "#b22222"
PLN_TRAIN, PLN_LDM = "#8a8a8a", "#2c7fb8"


def gen_2d(device, n, seed):
    vae, cfg = load_vae2d(f"{RUN2D}/../case0_vae/VAE_config.yml",
                          f"{RUN2D}/../case0_vae/UnetVAE.pt", device)
    ldm, _ = load2d(f"{RUN2D}/LDM_ema.pt", f"{RUN2D}/CondEncoder_ema.pt",
                    [1, 2, 4], 32, 1, device)
    st = yaml.safe_load(open(f"{RUN2D}/latent_stats.yml"))
    lm, sd, ls = st["latent_mean"], st["sigma_data"], tuple(st["latent_shape"])
    pre = Pre2d(ldm, sigma_data=sd).to(device).eval()
    torch.manual_seed(seed)
    z = sample2d(pre, None, (n, *ls), device, w_cfg=1.0, w_dps=0.0, num_steps=32)
    with torch.no_grad():
        img = vae_decode(vae, cfg, z + lm)[:, 0].cpu().numpy()
    return img            # (n,128,128) in [0,1]


def gen_3d(device, n, seed):
    vae, cfg = load_vae3d("runs/3d_vae_binfromtudf/VAE_config.yml",
                          "runs/3d_vae_binfromtudf/UnetVAE.pt", device, ndim=3)
    ldm, _ = load3d(f"{RUN3D}/LDM_ema.pt", f"{RUN3D}/CondEncoder_ema.pt",
                    128, [1, 2, 4, 8], 32, 1, 32, device)
    st = yaml.safe_load(open(f"{RUN3D}/latent_stats.yml"))
    lm, sd, ls = st["latent_mean"], st["sigma_data"], tuple(st["latent_shape"])
    pre = Pre3d(ldm, sigma_data=sd).to(device).eval()
    torch.manual_seed(seed)
    z = sample3d(pre, None, (n, *ls), device, w_cfg=1.0, w_dps=0.0, num_steps=32)
    with torch.no_grad():
        vol = vae_decode(vae, cfg, z + lm)[:, 0].cpu().numpy()
    return (vol > 0.5).astype(np.float32)


def pick_2d(imgs, k, target_fv, seed):
    """closest-to-target density, then a little diversity."""
    fv = np.array([100.0 * (im > 0.5).mean() for im in imgs])
    order = np.argsort(np.abs(fv - target_fv))
    return order[:k]


def pick_3d(vols, k, min_inliers=150):
    """thin sheets (high surf) with a real number of planes and sane density."""
    surf = np.array([surface_frac(v > 0.5) for v in vols])
    fv = np.array([100.0 * (v > 0.5).mean() for v in vols])
    pl = np.array([len(reconstruct_binary(v, min_inliers=min_inliers)[0]) for v in vols])
    ok = (fv > 17) & (fv < 33) & (pl >= 6)
    idx = np.where(ok)[0]
    if len(idx) < k:
        idx = np.arange(len(vols))
    idx = idx[np.argsort(-surf[idx])]           # thinnest first
    return idx[:k], surf, fv, pl


def _frame3d(ax):
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_xlim(0, 32); ax.set_ylim(0, 32); ax.set_zlim(32, 0)
    try:
        ax.set_box_aspect((1, 1, 1), zoom=1.4)
    except TypeError:
        ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=18, azim=-60); ax.grid(False)
    for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
        pane.pane.set_edgecolor((0.5, 0.5, 0.5, 0.4)); pane.pane.fill = False


def render_planes_panel(ax, vol, color, min_inliers=150, alpha=0.6):
    polys, _ = reconstruct_binary(vol, min_inliers=min_inliers)
    if polys:
        ax.add_collection3d(Poly3DCollection([_to_plot(p) for p in polys], alpha=alpha,
                                             facecolor=color, edgecolor="k", linewidths=0.3))
    _frame3d(ax)


def render_vox(ax, vol, color=VOXCOL):
    ax.voxels(vol.transpose(1, 2, 0) > 0.5, facecolors=color, edgecolor=(0, 0, 0, 0.08),
              shade=True)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_xlim(0, 32); ax.set_ylim(0, 32); ax.set_zlim(32, 0)
    try:
        ax.set_box_aspect((1, 1, 1), zoom=1.4)      # fill the panel, cut whitespace
    except TypeError:
        ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=18, azim=-60); ax.grid(False)
    for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
        pane.pane.set_edgecolor((0.5, 0.5, 0.5, 0.4)); pane.pane.fill = False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--n2d", type=int, default=6)
    p.add_argument("--n3d", type=int, default=4)
    p.add_argument("--pool2d", type=int, default=24)
    p.add_argument("--pool3d", type=int, default=32)
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--render3d", type=str, default="planes", choices=["voxel", "planes"])
    p.add_argument("--held_start", type=int, default=5000,
                   help="3D reference row draws from data/3D_binary_gt50_10000.npy[held_start:] "
                        "(5000 = held-out val half; LDM was trained on [:5000]).")
    p.add_argument("--save_path", type=str, default=f"{RUN3D}/fig_uncond_grid.png")
    args = p.parse_args()
    set_deterministic(True)
    dev = args.device

    # ---- 2D ----  reference row = held-out VALIDATION data (disjoint from training)
    data2 = load_fracture_data("data/val/val_fractures_(30_to_60)_(128_128)_2000.npy",
                               n=2000, seed=1)[:, 0].numpy()
    fv2_train = 100.0 * (data2 > 0.5).mean()
    rng = np.random.RandomState(args.seed)
    band = np.where((np.abs(100.0 * (data2 > 0.5).reshape(len(data2), -1).mean(1) - fv2_train)
                     < 3.0))[0]
    tr2_idx = rng.choice(band, args.n2d, replace=False)
    tr2 = data2[tr2_idx]
    print(f"2D train fracvol {fv2_train:.1f}%   picked {args.n2d} training + generating "
          f"{args.pool2d} uncond", flush=True)
    gen2_pool = gen_2d(dev, args.pool2d, args.seed)
    g2_idx = pick_2d(gen2_pool, args.n2d, fv2_train, args.seed)
    gen2 = gen2_pool[g2_idx]

    # ---- 3D ----  reference row = held-out VALIDATION half [5000:] (LDM trained on [:5000])
    data3 = (np.load("data/3D_binary_gt50_10000.npy") > 0.5).astype(np.float32)[args.held_start:]
    samp3 = data3[np.random.RandomState(1).choice(len(data3), 48, replace=False)]
    t3_pick, s_tr, fv_tr, pl_tr = pick_3d(samp3, args.n3d)
    tr3 = samp3[t3_pick]
    print(f"3D train picked planes={pl_tr[t3_pick]} surf={np.round(s_tr[t3_pick],2)}",
          flush=True)
    gen3_pool = gen_3d(dev, args.pool3d, args.seed)
    g3_pick, s_g, fv_g, pl_g = pick_3d(gen3_pool, args.n3d)
    gen3 = gen3_pool[g3_pick]
    print(f"3D gen   picked planes={pl_g[g3_pick]} surf={np.round(s_g[g3_pick],2)} "
          f"fracvol={np.round(fv_g[g3_pick],0)}", flush=True)

    # ---- figure: 4 rows x 12 col-units (2D panel=2u, 3D panel=3u) ----
    fig = plt.figure(figsize=(13.5, 9.2))
    gs = GridSpec(4, 12, figure=fig, height_ratios=[2, 2, 3, 3],
                  left=0.11, right=0.99, top=0.98, bottom=0.02,
                  hspace=0.06, wspace=0.06)
    labels = ["Validation\n(Reference)", "LDM", "Validation\n(Reference)", "LDM"]
    yc = [0.875, 0.635, 0.36, 0.11]
    for y, lab in zip(yc, labels):
        fig.text(0.045, y, lab, ha="center", va="center", fontsize=15)

    for j in range(args.n2d):                       # rows 1-2, 2D
        for r, imgs in ((0, tr2), (1, gen2)):
            ax = fig.add_subplot(gs[r, 2 * j:2 * j + 2])
            ax.imshow(imgs[j] > 0.5, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
    for j in range(args.n3d):                       # rows 3-4, 3D
        for r, vols, col in ((2, tr3, PLN_TRAIN), (3, gen3, PLN_LDM)):
            ax = fig.add_subplot(gs[r, 3 * j:3 * j + 3], projection="3d")
            if args.render3d == "planes":
                render_planes_panel(ax, vols[j], col)
            else:
                render_vox(ax, vols[j])

    fig.savefig(args.save_path, dpi=150)
    print("Saved:", args.save_path, flush=True)


if __name__ == "__main__":
    main()
