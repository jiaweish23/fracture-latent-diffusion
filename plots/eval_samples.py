"""
Figure 2 reproduction: grid of training samples vs unconditional LDM samples.

2D cases render as binary images; the 3D case renders marching-cubes isosurfaces.

Run from fracture_ldm_reproduce/:
    python plots/eval_samples.py --run_dir runs/case1_ldm --device cuda:0   # 2D
    python plots/eval_samples.py --run_dir runs/case2_ldm --device cuda:0   # 2D
    python plots/eval_samples.py --run_dir runs/case3_ldm --device cuda:0   # 2D
    python plots/eval_samples.py --run_dir runs/3d_ldm    --device cuda:0   # 3D
"""

import sys
from pathlib import Path
_ROOT  = Path(__file__).resolve().parent.parent   # fracture_ldm_reproduce/
_PLOTS = Path(__file__).resolve().parent           # plots/
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_PLOTS))

import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import torch

from eval_utils import load_yaml, load_vae, load_fracture_data, generate_unconditional
from dataset import FractureDataset


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir",   type=str, required=True,
                   help="Relative to fracture_ldm_reproduce/, e.g. runs/case1_ldm")
    p.add_argument("--n_cols",    type=int, default=6)
    p.add_argument("--device",    type=str, default="cuda:0")
    p.add_argument("--seed",      type=int, default=101)
    p.add_argument("--binarize_threshold", type=float, default=0.2,
                   help="3D only: binarize training volumes as (x > threshold).")
    p.add_argument("--save_path", type=str, default=None)
    return p.parse_args()


def _render_iso(ax, vol, title, color, level=0.5):
    """Render a marching-cubes isosurface of a 3D volume array (D, H, W)."""
    from skimage import measure
    vol = np.asarray(vol)
    n = vol.shape[0]
    try:
        verts, faces, _, _ = measure.marching_cubes(vol, level=level)
        mesh = Poly3DCollection(verts[faces], alpha=0.6)
        mesh.set_facecolor(color)
        mesh.set_edgecolor("none")
        ax.add_collection3d(mesh)
    except (ValueError, RuntimeError):
        pass  # empty/flat volume: nothing to surface
    ax.set_xlim(0, n); ax.set_ylim(0, n); ax.set_zlim(0, n)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(20, 35)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_title(title, fontsize=9)


def build_ldm(cfg, ndim, run_dir, device):
    if ndim == 3:
        from models.dim3.Modules import Unet
    else:
        from models.dim2.Modules import Unet
    dim_mults = tuple(cfg.get("dim_mults", (1, 2, 4, 8) if ndim == 3 else (1, 2, 4)))
    ldm = Unet(dim=128, channels=cfg["channels"], dim_mults=dim_mults)
    ldm.load_state_dict(torch.load(run_dir / "LDM.pt", map_location=device))
    ldm.to(device).eval()
    return ldm


def plot_2d(data, samples, n, out_path):
    fig, axes = plt.subplots(2, n, figsize=(n * 2.2, 4.4))
    for i in range(n):
        axes[0, i].imshow(data[i, 0].cpu().numpy(),    cmap="binary_r", vmin=0, vmax=1)
        axes[1, i].imshow(samples[i, 0].cpu().numpy(), cmap="binary_r", vmin=0, vmax=1)
        for r in range(2):
            axes[r, i].axis("off")
    axes[0, 0].set_title("Training", loc="left", fontsize=10)
    axes[1, 0].set_title("LDM",      loc="left", fontsize=10)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close("all")


def plot_3d(data, samples, n, out_path):
    fig = plt.figure(figsize=(n * 2.2, 4.8))
    for i in range(n):
        ax = fig.add_subplot(2, n, i + 1, projection="3d")
        _render_iso(ax, data[i, 0].cpu().numpy(),
                    "Training" if i == 0 else "", "steelblue")
        ax = fig.add_subplot(2, n, i + 1 + n, projection="3d")
        _render_iso(ax, samples[i, 0].cpu().numpy(),
                    "LDM" if i == 0 else "", "indianred")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close("all")


def main():
    args = get_args()
    run_dir = _ROOT / args.run_dir
    device  = args.device

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = load_yaml(run_dir / "LDM_config.yml")
    vae, vae_cfg = load_vae(cfg["vae_config"], cfg["vae_checkpoint"], device)
    ndim = vae_cfg.get("ndim", 2)

    ldm = build_ldm(cfg, ndim, run_dir, device)

    if ndim == 3:
        ds = FractureDataset(cfg["data_path"],
                             binarize_threshold=args.binarize_threshold, ndim=3)
        idx = np.random.choice(len(ds), args.n_cols, replace=False)
        data = torch.stack([ds[i] for i in idx]).to(device)
    else:
        data = load_fracture_data(cfg["data_path"], n=args.n_cols, seed=args.seed).to(device)

    samples = generate_unconditional(
        ldm, vae, vae_cfg, n_samples=args.n_cols,
        batch_size=args.n_cols, device=device,
    ).to(device)
    samples[samples > 0.5] = 1.
    samples[samples <= 0.5] = 0.

    case_name = run_dir.name   # e.g. "case1_ldm" / "3d_ldm"
    out_path = (
        Path(args.save_path) if args.save_path
        else _ROOT / "figures" / "fig2_samples" / f"{case_name}.png"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if ndim == 3:
        plot_3d(data, samples, args.n_cols, out_path)
    else:
        plot_2d(data, samples, args.n_cols, out_path)
    print(f"Saved → {out_path}")


if __name__ == "__main__":
    main()
