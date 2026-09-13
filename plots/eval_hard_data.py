"""
Figures 8 & 10 reproduction: conditional realizations constrained by sparse
hard data via CGAN → LDM-SR pipeline.

4-row layout: Hard data / CGAN Conditioning / Realization / Data Fitting

Run from fracture_ldm_reproduce/:
    # Continuous hard data, 9 wells (Figure 8)
    python plots/eval_hard_data.py \
        --cgan_run_dir runs/cgan \
        --ldm_sr_run_dir runs/ldm_sr \
        --n_cols 6 --device cuda:0

    # Discrete (binary) hard data, 9 wells (Figure 10)
    python plots/eval_hard_data.py \
        --cgan_run_dir runs/cgan \
        --ldm_sr_run_dir runs/ldm_sr \
        --discrete --n_cols 6 --device cuda:0
"""

import sys
from pathlib import Path
_ROOT  = Path(__file__).resolve().parent.parent
_PLOTS = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_PLOTS))

import argparse
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from eval_utils import load_yaml, load_vae, load_fracture_data, generate_conditional
from dataset import fine2coarse
from Modules import Unet_SR


class CoarseGenerator(nn.Module):
    """Matches train_cgan.py CoarseGenerator exactly (including architecture)."""
    def __init__(self, hidden_size=9, ngf=32, dropout=0.2, noise=True):
        super().__init__()
        self.noise = noise
        self.main = nn.Sequential(
            nn.ConvTranspose2d(hidden_size * 2, ngf * 16, 4, 1, 0, 0, bias=False),
            nn.BatchNorm2d(ngf * 16), nn.ReLU(inplace=True), nn.Dropout(p=dropout),
            nn.ConvTranspose2d(ngf * 16, ngf * 8, 3, 2, 1, 1, bias=False),
            nn.BatchNorm2d(ngf * 8),  nn.ReLU(inplace=True), nn.Dropout(p=dropout),
            nn.ConvTranspose2d(ngf * 8, ngf * 4, 3, 2, 1, 1, bias=False),
            nn.BatchNorm2d(ngf * 4),  nn.ReLU(inplace=True), nn.Dropout(p=dropout),
            nn.Conv2d(ngf * 4, 1, 1), nn.Sigmoid(),
        )

    def forward(self, x, device):
        if self.noise:
            x = torch.cat((x, torch.randn_like(x, device=device)), dim=1)
        return self.main(x.view(x.size(0), -1, 1, 1))


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cgan_run_dir",   type=str, required=True)
    p.add_argument("--ldm_sr_run_dir", type=str, required=True)
    p.add_argument("--n_cols",         type=int, default=6)
    p.add_argument("--threshold",      type=float, default=0.5)
    p.add_argument("--discrete",       action="store_true",
                   help="Binary hard data input → Figure 10; default continuous → Figure 8")
    p.add_argument("--device",         type=str, default="cuda:0")
    p.add_argument("--seed",           type=int, default=101)
    p.add_argument("--save_path",      type=str, default=None)
    return p.parse_args()


def main():
    args = get_args()
    cgan_dir   = _ROOT / args.cgan_run_dir
    ldm_sr_dir = _ROOT / args.ldm_sr_run_dir
    device     = args.device

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cgan_cfg   = load_yaml(cgan_dir   / "CGAN_config.yml")
    ldm_sr_cfg = load_yaml(ldm_sr_dir / "LDM_SR_config.yml")

    obs_idx = cgan_cfg.get("obs_idx") or [
        16 // (cgan_cfg.get("nobs", 3) + 1) * (i + 1)
        for i in range(cgan_cfg.get("nobs", 3))
    ]
    n_obs = len(obs_idx) ** 2

    # Load CGAN generator
    generator = CoarseGenerator(hidden_size=n_obs)
    ckpt_name = f"CGAN_{cgan_cfg.get('upscale_mode', 'Average_rescale')}.pt"
    generator.load_state_dict(torch.load(cgan_dir / ckpt_name, map_location=device))
    generator.to(device).eval()

    # Load VAE + LDM-SR
    vae, vae_cfg = load_vae(ldm_sr_cfg["vae_config"], ldm_sr_cfg["vae_checkpoint"], device)
    ldm_sr = Unet_SR(dim=128, channels=ldm_sr_cfg["channels"], dim_mults=(1, 2, 4))
    ldm_sr.load_state_dict(torch.load(ldm_sr_dir / "LDM_SR.pt", map_location=device))
    ldm_sr.to(device).eval()

    n = args.n_cols
    data   = load_fracture_data(cgan_cfg["data_path"], n=n, seed=args.seed).to(device)
    coarse = fine2coarse(data,
                         mode=cgan_cfg.get("upscale_mode", "Average_rescale"),
                         coarse_size=cgan_cfg.get("coarse_size", 16))

    # Sparse hard-data map (non-zero only at obs_idx × obs_idx)
    hard_data_map = torch.zeros_like(coarse)
    for i in obs_idx:
        for j in obs_idx:
            hard_data_map[:, :, i, j] = coarse[:, :, i, j]
    if args.discrete:
        hard_data_map[hard_data_map > 0.5] = 1.
        hard_data_map[hard_data_map <= 0.5] = 0.

    # Extract hard-data values for CGAN input (always binarized — matches training)
    hd = hard_data_map[:, :, obs_idx, :][:, :, :, obs_idx].reshape(n, -1, 1, 1)
    hd_input = hd.clone()
    hd_input[hd_input > 0.5] = 1.
    hd_input[hd_input <= 0.5] = 0.

    with torch.no_grad():
        conditioning = generator(hd_input, device)

    realization = generate_conditional(ldm_sr, vae, vae_cfg, conditioning, device=device)
    realization[realization > args.threshold] = 1.
    realization[realization <= args.threshold] = 0.

    real_coarse = fine2coarse(realization,
                              mode=ldm_sr_cfg.get("upscale_mode", "Average"),
                              coarse_size=16)

    fig, axes = plt.subplots(4, n, figsize=(n * 2.2, 9))
    xobs = [i for i in obs_idx for _ in obs_idx]
    yobs = [j for _ in obs_idx for j in obs_idx]

    for i in range(n):
        im0 = axes[0, i].imshow(hard_data_map[i, 0].cpu().numpy(),
                                cmap="jet", vmin=0, vmax=1)
        axes[0, i].scatter(yobs, xobs, s=20, facecolors="none",
                           edgecolors="w", linewidth=1)

        im1 = axes[1, i].imshow(conditioning[i, 0].cpu().detach().numpy(),
                                cmap="jet", vmin=0, vmax=1)

        axes[2, i].imshow(realization[i, 0].cpu().numpy(), cmap="binary_r", vmin=0, vmax=1)

        obs_v  = [coarse[i, 0, x, y].item() for x in obs_idx for y in obs_idx]
        pred_v = [real_coarse[i, 0, x, y].item() for x in obs_idx for y in obs_idx]
        axes[3, i].plot(obs_v, pred_v, ".", color="red", markersize=6)
        axes[3, i].plot([-0.1, 1.1], [-0.1, 1.1], "-", color="black", linewidth=0.8)
        axes[3, i].set_aspect("equal")
        axes[3, i].set_xticks([]); axes[3, i].set_yticks([])
        axes[3, i].set_xlabel("observation", fontsize=7)
        axes[3, i].set_ylabel("prediction",  fontsize=7)
        axes[3, i].set_title("Data Fitting", fontsize=7)

    for r in range(3):
        for c in range(n):
            axes[r, c].axis("off")

    for r, lbl in enumerate(["Hard data", "Conditioning", "Realization"]):
        axes[r, 0].set_title(lbl, loc="left", fontsize=9)

    cbar_ax0 = fig.add_axes([0.92, 0.70, 0.013, 0.22])
    cbar_ax1 = fig.add_axes([0.92, 0.44, 0.013, 0.22])
    fig.colorbar(im0, cax=cbar_ax0)
    fig.colorbar(im1, cax=cbar_ax1)
    plt.subplots_adjust(wspace=0.06, hspace=0.12, left=0.09, right=0.90)

    tag = "discrete" if args.discrete else "continuous"
    fig_dir = "fig10_hard_data_discrete" if args.discrete else "fig8_hard_data_continuous"
    out_path = (
        Path(args.save_path) if args.save_path
        else _ROOT / "figures" / fig_dir / f"hard_data_{tag}_{n_obs}wells.png"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"Saved → {out_path}")


if __name__ == "__main__":
    main()
