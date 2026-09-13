"""
Figure 3 reproduction: porosity box plot, two-point correlation, chord length CDF.

Requires porespy: pip install porespy

Run from fracture_ldm_reproduce/:
    python plots/eval_statistics.py --run_dir runs/case1_ldm --n_samples 1000 --device cuda:0
    python plots/eval_statistics.py --run_dir runs/case1_ldm --n_samples 10000  # paper setting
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
import porespy as ps

from eval_utils import load_yaml, load_vae, load_fracture_data, generate_unconditional
from Modules import Unet


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir",    type=str, required=True)
    p.add_argument("--n_samples",  type=int, default=1000,
                   help="Samples to generate (paper uses 10000)")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--threshold",  type=float, default=0.5)
    p.add_argument("--device",     type=str, default="cuda:0")
    p.add_argument("--seed",       type=int, default=101)
    p.add_argument("--save_path",  type=str, default=None)
    return p.parse_args()


X_PLOT = [10, 20, 30, 40, 50, 60]


def calc_porosity(data_np):
    return np.array([ps.metrics.porosity(data_np[i]) for i in range(len(data_np))])


def calc_two_point(data_np):
    probs = []
    for i in range(len(data_np)):
        res = ps.metrics.two_point_correlation(data_np[i])
        probs.append(np.array(res.probability))
    x = np.array(ps.metrics.two_point_correlation(data_np[0]).distance)
    return x, np.vstack(probs)


def calc_chord_cdf(data_np):
    cdfs_x, cdfs_y = [], []
    for i in range(len(data_np)):
        im = ps.filters.apply_chords(1 - data_np[i], axis=0)
        res = ps.metrics.chord_length_distribution(im=im, bins=100, log=True)
        cdfs_x.append(np.array(res.cdf))
        cx = np.array(res.LogL)

        im = ps.filters.apply_chords(1 - data_np[i], axis=1)
        res = ps.metrics.chord_length_distribution(im=im, bins=100, log=True)
        cdfs_y.append(np.array(res.cdf))
        cy = np.array(res.LogL)
    return cx, np.vstack(cdfs_x), cy, np.vstack(cdfs_y)


def plot_with_ci(ax, x, y_mat, color, label):
    mean = np.mean(y_mat, axis=0)
    ci   = 1.96 * np.std(y_mat, axis=0)
    ax.plot(x, mean, color=color, linestyle="--", label=label)
    for idx in X_PLOT:
        if idx < len(mean):
            ax.errorbar(x[idx], mean[idx], yerr=ci[idx],
                        fmt="none", color=color, capsize=3, linewidth=1)


def main():
    args = get_args()
    run_dir = _ROOT / args.run_dir
    device  = args.device
    n       = args.n_samples

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = load_yaml(run_dir / "LDM_config.yml")
    vae, vae_cfg = load_vae(cfg["vae_config"], cfg["vae_checkpoint"], device)

    ldm = Unet(dim=128, channels=cfg["channels"], dim_mults=(1, 2, 4))
    ldm.load_state_dict(torch.load(run_dir / "LDM.pt", map_location=device))
    ldm.to(device).eval()

    print(f"Loading {n} training samples …")
    train_np = load_fracture_data(cfg["data_path"], n=n, seed=args.seed)[:, 0].numpy()
    train_np[train_np > args.threshold] = 1.
    train_np[train_np <= args.threshold] = 0.

    print(f"Generating {n} LDM samples …")
    ldm_np = generate_unconditional(
        ldm, vae, vae_cfg, n_samples=n,
        batch_size=args.batch_size, device=device,
    )[:, 0].numpy()
    ldm_np[ldm_np > args.threshold] = 1.
    ldm_np[ldm_np <= args.threshold] = 0.

    print("Computing statistics …")
    por_train  = calc_porosity(train_np)
    por_ldm    = calc_porosity(ldm_np)
    x_tp, y_tp_train = calc_two_point(train_np)
    _,    y_tp_ldm   = calc_two_point(ldm_np)
    cx, cdf_cx_train, cy, cdf_cy_train = calc_chord_cdf(train_np)
    _,  cdf_cx_ldm,   _,  cdf_cy_ldm  = calc_chord_cdf(ldm_np)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # Porosity box plot
    axes[0, 0].boxplot([por_train, por_ldm], labels=["Training data", "LDM"])
    axes[0, 0].set_ylabel("Porosity")
    axes[0, 0].set_ylim(0, 0.5)
    axes[0, 0].set_title("Porosity box plot")

    # Two-point correlation
    ax = axes[0, 1]
    ax.plot(x_tp, np.mean(y_tp_train, 0), "b--", label="Training data")
    for idx in X_PLOT:
        if idx < len(x_tp):
            ax.errorbar(x_tp[idx], np.mean(y_tp_train, 0)[idx],
                        yerr=1.96*np.std(y_tp_train,0)[idx],
                        fmt="none", color="b", capsize=3)
    ax.plot(x_tp, np.mean(y_tp_ldm, 0), color="darkorange", label="LDM")
    for idx in X_PLOT:
        if idx < len(x_tp):
            ax.errorbar(x_tp[idx], np.mean(y_tp_ldm, 0)[idx],
                        yerr=1.96*np.std(y_tp_ldm,0)[idx],
                        fmt="none", color="darkorange", capsize=3)
    ax.set_xlabel("distance"); ax.set_ylabel("correlation")
    ax.set_title("Two point correlation function"); ax.legend()

    # Chord CDF x
    plot_with_ci(axes[1, 0], cx, cdf_cx_train, "b", "Training data")
    plot_with_ci(axes[1, 0], cx, cdf_cx_ldm,   "r", "LDM")
    axes[1, 0].set_xlabel("chord length")
    axes[1, 0].set_ylabel("Cumulative Density Function")
    axes[1, 0].set_title("x-direction"); axes[1, 0].legend()

    # Chord CDF y
    plot_with_ci(axes[1, 1], cy, cdf_cy_train, "b", "Training data")
    plot_with_ci(axes[1, 1], cy, cdf_cy_ldm,   "r", "LDM")
    axes[1, 1].set_xlabel("chord length")
    axes[1, 1].set_ylabel("Cumulative Density Function")
    axes[1, 1].set_title("y-direction"); axes[1, 1].legend()

    plt.tight_layout()

    case_name = run_dir.name
    out_path = (
        Path(args.save_path) if args.save_path
        else _ROOT / "figures" / "fig3_statistics" / f"{case_name}_n{n}.png"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"Saved → {out_path}")


if __name__ == "__main__":
    main()
