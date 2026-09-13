"""Re-render the unconditional-vs-conditioned comparison as fitted fracture planes.

Reads the volumes cached by plots/fig_uncond_vs_cond_report.py, so nothing is re-sampled
and the two figures show exactly the same realizations.

Why a second rendering: at 30% fracture volume, ax.voxels + alpha compositing turns ANY
volume into an opaque block -- the real reference (23%, thin sheets, surf 0.91) reads as a
grey brick in the voxel figure too.  Fitting planes is the DFN representation the work is
actually about and makes the sheets legible.

Read the two figures together, not separately.  The plane fit is a FIT: RANSAC merges what
it can into planar patches, so it flatters a blobby field -- it is the right picture for
"how many fractures and where", and the wrong picture for "how clean is the raw output".
Plane counts are printed per panel so the density difference stays visible as a number.

    python plots/fig_uncond_vs_cond_planes.py
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from plots.binary_to_planes import reconstruct_binary, render_planes, C_HIT, C_MISS, C_OBS
from plots.sweep_harddata_3d_binary import surface_frac

RUN = "runs/3d_harddata_binfromtudf_w12"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=str, default=f"{RUN}/fig_uncond_vs_cond.npz")
    p.add_argument("--save_path", type=str, default=f"{RUN}/fig_uncond_vs_cond_planes.png")
    p.add_argument("--alpha", type=float, default=0.55)
    p.add_argument("--min_inliers", type=int, default=150,
                   help="unified plane-fit threshold; 250 dropped visibly-present sheets on "
                        "blobbier volumes (see plots/diag_plane_threshold.py)")
    args = p.parse_args()

    z = np.load(args.cache)
    refv, uncond, cond = z["ref"], z["uncond"], z["cond"]
    wells, obs_f = z["wells"], z["obs_f"]
    w_cfg, w_dps = float(z["w_cfg"]), float(z["w_dps"])

    # Per-panel numbers swing hugely at n=4 (unconditional spans 10-31% while its population
    # mean is 25.5%), so each row label carries the mean.
    rows = [(uncond, f"unconditional\nmean fracvol {100*(uncond>0.5).mean():.1f}%",
             "#2c7fb8", False),
            (cond, f"hard-data conditioned\nmean fracvol {100*(cond>0.5).mean():.1f}%",
             "#2c7fb8", True)]
    n_gen = uncond.shape[0]
    ncol = 1 + n_gen
    fig = plt.figure(figsize=(3.3 * ncol, 3.7 * 2))

    ref_polys, _ = reconstruct_binary(refv, min_inliers=args.min_inliers)
    print(f"reference: {len(ref_polys)} planes, fracvol {100*(refv>0.5).mean():.0f}%",
          flush=True)

    for i, (g, lab, color, show_wells) in enumerate(rows):
        ax = fig.add_subplot(2, ncol, i * ncol + 1, projection="3d")
        render_planes(ax, ref_polys,
                      f"reference (real)\n{len(ref_polys)} planes   "
                      f"fracvol {100*(refv>0.5).mean():.0f}%",
                      "#9a9a9a", wells, obs_f, [C_OBS] * len(obs_f), args.alpha)
        ax.text2D(-0.10, 0.5, lab, transform=ax.transAxes, fontsize=11, rotation=90,
                  va="center", ha="center", fontweight="bold")
        for j in range(n_gen):
            vv = g[j]
            polys, _ = reconstruct_binary(vv, min_inliers=args.min_inliers)
            t = (f"{len(polys)} planes   fracvol {100*(vv>0.5).mean():.0f}%   "
                 f"surf {surface_frac(vv > 0.5):.2f}")
            ax = fig.add_subplot(2, ncol, i * ncol + 2 + j, projection="3d")
            if show_wells:
                hit = vv[obs_f[:, 0], obs_f[:, 1], obs_f[:, 2]] > 0.5
                render_planes(ax, polys,
                              f"realization {j+1}   well {100*hit.mean():.0f}%\n{t}",
                              color, wells, obs_f, np.where(hit, C_HIT, C_MISS),
                              args.alpha)
            else:
                render_planes(ax, polys, f"realization {j+1}\n{t}", color,
                              alpha=args.alpha)
            print(f"  row{i+1} gen{j+1}: {len(polys):2d} planes  "
                  f"fracvol {100*(vv>0.5).mean():5.1f}%", flush=True)

    fig.legend(handles=[Line2D([], [], color="#0570b0", lw=2.4, label="borehole"),
                        Line2D([], [], marker="o", ls="", color=C_OBS,
                               label="fracture observation (reference)"),
                        Line2D([], [], marker="o", ls="", color=C_HIT, label="honoured"),
                        Line2D([], [], marker="o", ls="", color=C_MISS, label="missed")],
               loc="lower center", ncol=4, fontsize=10, frameon=False)
    fig.suptitle(f"Unconditional vs hard-data-conditioned realizations, fitted fracture "
                 f"planes   (w_cfg={w_cfg:g}, w_dps={w_dps:g}; same realizations as the "
                 f"voxel figure)", fontsize=13)
    fig.tight_layout(rect=[0.015, 0.05, 1, 0.94])
    fig.savefig(args.save_path, dpi=140)
    print("\nSaved:", args.save_path, flush=True)


if __name__ == "__main__":
    main()
