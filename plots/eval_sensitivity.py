"""
Figure 7 reproduction: sensitivity of conditional realizations to noise added
to the coarse-resolution conditioning.

Run from fracture_ldm_reproduce/:
    python plots/eval_sensitivity.py --run_dir runs/ldm_sr --device cuda:0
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

from eval_utils import load_yaml, load_vae, load_fracture_data, generate_conditional
from dataset import fine2coarse
from Modules import Unet_SR


NOISE_LEVELS_DEFAULT = [0.01, 0.025, 0.05, 0.1, 0.25, 0.5]


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir",      type=str,  required=True)
    p.add_argument("--noise_levels", nargs="+", type=float, default=NOISE_LEVELS_DEFAULT)
    p.add_argument("--case_indices", nargs="+", type=int,   default=[0, 1, 2])
    p.add_argument("--threshold",    type=float, default=0.5)
    p.add_argument("--device",       type=str,  default="cuda:0")
    p.add_argument("--seed",         type=int,  default=101)
    p.add_argument("--save_path",    type=str,  default=None)
    return p.parse_args()


def main():
    args = get_args()
    run_dir = _ROOT / args.run_dir
    device  = args.device

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = load_yaml(run_dir / "LDM_SR_config.yml")
    vae, vae_cfg = load_vae(cfg["vae_config"], cfg["vae_checkpoint"], device)

    ldm_sr = Unet_SR(dim=128, channels=cfg["channels"], dim_mults=(1, 2, 4))
    ldm_sr.load_state_dict(torch.load(run_dir / "LDM_SR.pt", map_location=device))
    ldm_sr.to(device).eval()

    all_data = load_fracture_data(cfg["data_path"], seed=args.seed)
    cases = all_data[args.case_indices].to(device)
    n_cases = len(args.case_indices)
    noise_levels = args.noise_levels

    ref_ctx = fine2coarse(cases,
                          mode=cfg.get("upscale_mode", "Average"),
                          coarse_size=cfg.get("coarse_size", 16))

    # Reference realizations (no noise)
    ref_samples = generate_conditional(ldm_sr, vae, vae_cfg, ref_ctx, device=device)
    ref_samples[ref_samples > args.threshold] = 1.
    ref_samples[ref_samples <= args.threshold] = 0.

    # Realizations per noise level
    noisy_samples, noisy_ctxs = [], []
    for s in noise_levels:
        ctx = (ref_ctx + torch.randn_like(ref_ctx) * s).clamp(0., 1.)
        samp = generate_conditional(ldm_sr, vae, vae_cfg, ctx, device=device)
        samp[samp > args.threshold] = 1.
        samp[samp <= args.threshold] = 0.
        noisy_samples.append(samp)
        noisy_ctxs.append(ctx)

    n_cols = 1 + len(noise_levels)
    n_rows = n_cases * 2

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2, n_rows * 2))

    for ci in range(n_cases):
        rr = ci * 2   # realization row
        cr = ci * 2 + 1  # conditioning row

        axes[rr, 0].imshow(cases[ci, 0].cpu().numpy(),   cmap="binary_r", vmin=0, vmax=1)
        axes[cr, 0].imshow(ref_ctx[ci, 0].cpu().numpy(), cmap="jet",      vmin=0, vmax=1)

        for j, (samp, ctx) in enumerate(zip(noisy_samples, noisy_ctxs)):
            axes[rr, j+1].imshow(samp[ci, 0].cpu().numpy(), cmap="binary_r", vmin=0, vmax=1)
            axes[cr, j+1].imshow(ctx[ci, 0].cpu().numpy(),  cmap="jet",      vmin=0, vmax=1)

    col_labels = ["Reference"] + [str(s) for s in noise_levels]
    for j, lbl in enumerate(col_labels):
        axes[0, j].set_title(lbl, fontsize=8)
    for ci in range(n_cases):
        axes[ci*2,     0].set_ylabel(f"Case {ci+1}",  fontsize=8)
        axes[ci*2 + 1, 0].set_ylabel("Conditioning",  fontsize=8)

    for ax in axes.flat:
        ax.axis("off")

    fig.subplots_adjust(right=0.88, wspace=0.04, hspace=0.08)
    cbar_ax = fig.add_axes([0.90, 0.15, 0.015, 0.7])
    sm = plt.cm.ScalarMappable(cmap="jet", norm=plt.Normalize(0, 1))
    fig.colorbar(sm, cax=cbar_ax)
    fig.text(0.5, 0.98, "Noise Level (std)", ha="center", va="top", fontsize=11)

    out_path = (
        Path(args.save_path) if args.save_path
        else _ROOT / "figures" / "fig7_sensitivity" / "sensitivity.png"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"Saved → {out_path}")


if __name__ == "__main__":
    main()
