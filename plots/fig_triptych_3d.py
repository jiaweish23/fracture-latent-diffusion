"""All-three-representations figure for the hard-data-conditioned realizations.

One reference + N conditioned realizations (from the selected cache), each shown three ways
stacked in columns:

  row 1  voxel   -- raw 3D occupancy (opaque at ~25% density; the weakest view)
  row 2  planes  -- fitted DFN fracture planes (the clean 3D representation)
  row 3  slice through borehole 1  -- raw occupancy cross-section, observation hit/miss
  row 4  slice through borehole 2  -- same, second well

Reads plots/select_realizations_3d.py's cache, so these are the SAME samples as the plane
and slice figures -- nothing is re-sampled.

    python plots/fig_triptych_3d.py --n_gen 4
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from plots.fig_uncond_vs_cond_report import render
from plots.binary_to_planes import reconstruct_binary, render_planes
from plots.sweep_harddata_3d_binary import surface_frac

RUN = "runs/3d_harddata_binfromtudf_w12_lambda_cons0"
C_HIT, C_MISS, C_OBS, C_WELL = "#1a9850", "#d73027", "#2c3e50", "#0570b0"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=str, default=f"{RUN}/fig_selected.npz")
    p.add_argument("--save_path", type=str, default=f"{RUN}/fig_triptych.png")
    p.add_argument("--n_gen", type=int, default=4)
    p.add_argument("--alpha_vox", type=float, default=0.25)
    p.add_argument("--alpha_pln", type=float, default=0.35)
    # Plane-fit sensitivity: min_inliers=250 (the default) drops fractures smaller than a
    # ~16x16 patch, so visibly-present sheets go unreconstructed.  Lower it to recover them;
    # the reference stays at 8 planes down to ~120, then starts inventing, which bounds it.
    p.add_argument("--min_inliers", type=int, default=150)
    p.add_argument("--merge_ang", type=float, default=0.96)
    p.add_argument("--merge_off", type=float, default=3.5)
    args = p.parse_args()

    z = np.load(args.cache)
    refv, cond = z["ref"], z["cond"][:args.n_gen]
    wells, obs_f = z["wells"], z["obs_f"]
    w_cfg, w_dps = float(z["w_cfg"]), float(z["w_dps"])
    n = len(cond)
    ncol = 1 + n
    cmap = ListedColormap(["#ffffff", "#2c7fb8"])

    rkw = dict(min_inliers=args.min_inliers, merge_ang=args.merge_ang,
               merge_off=args.merge_off)
    ref_polys, _ = reconstruct_binary(refv, **rkw)
    cond_polys = [reconstruct_binary(v, **rkw)[0] for v in cond]

    fig = plt.figure(figsize=(3.1 * ncol, 3.4 * 4))
    rlabels = ["voxel", "fitted planes",
               f"slice: well 1 (h={wells[0][0]})", f"slice: well 2 (h={wells[1][0]})"]

    panels = [(refv, ref_polys, None)] + [(cond[j], cond_polys[j], j) for j in range(n)]

    for k, (vol, polys, j) in enumerate(panels):
        is_ref = j is None
        hit = None if is_ref else vol[obs_f[:, 0], obs_f[:, 1], obs_f[:, 2]] > 0.5
        title0 = "reference (real)" if is_ref else f"realization {j+1}"
        wsat = "" if is_ref else f"   well {100*hit.mean():.0f}%"

        # row 1: voxel
        ax = fig.add_subplot(4, ncol, 0 * ncol + k + 1, projection="3d")
        face = "#9a9a9a" if is_ref else "#2c7fb8"
        oc = [C_OBS] * len(obs_f) if is_ref else np.where(hit, C_HIT, C_MISS)
        render(ax, vol, f"{title0}{wsat}\nfracvol {100*(vol>0.5).mean():.0f}%  "
               f"surf {surface_frac(vol>0.5):.2f}", face, args.alpha_vox, wells, obs_f, oc)

        # row 2: planes
        ax = fig.add_subplot(4, ncol, 1 * ncol + k + 1, projection="3d")
        render_planes(ax, polys, f"{len(polys)} planes", face, wells, obs_f, oc,
                      args.alpha_pln)

        # rows 3-4: one slice per borehole
        for r, (h, w) in enumerate(wells):
            ax = fig.add_subplot(4, ncol, (2 + r) * ncol + k + 1)
            ax.imshow(vol[:, h, :] > 0.5, cmap=cmap, vmin=0, vmax=1,
                      interpolation="nearest", origin="upper")
            ax.axvline(w, color=C_WELL, lw=2.0, alpha=0.9)
            on = obs_f[obs_f[:, 1] == h]
            c = [C_OBS] * len(on) if is_ref else np.where(
                vol[on[:, 0], on[:, 1], on[:, 2]] > 0.5, C_HIT, C_MISS)
            ax.scatter([w] * len(on), on[:, 0], c=c, s=30, zorder=5,
                       edgecolors="k", linewidths=0.5)
            ax.set_title(f"slice fracvol {100*(vol[:,h,:]>0.5).mean():.0f}%", fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])

    # row labels on the leftmost panel of each row.  Axes are created column-major (all 4
    # rows of the reference column first), so the reference column is fig.axes[0:4].
    for r, lab in enumerate(rlabels):
        ax = fig.axes[r]
        if r < 2:
            ax.text2D(-0.14, 0.5, lab, transform=ax.transAxes, fontsize=11, rotation=90,
                      va="center", ha="center", fontweight="bold")
        else:
            ax.set_ylabel(lab, fontsize=11, fontweight="bold")

    fig.legend(handles=[Line2D([], [], color=C_WELL, lw=2.4, label="borehole"),
                        Line2D([], [], marker="o", ls="", color=C_OBS,
                               label="fracture observation (reference)"),
                        Line2D([], [], marker="o", ls="", color=C_HIT, label="honoured"),
                        Line2D([], [], marker="o", ls="", color=C_MISS, label="missed")],
               loc="lower center", ncol=4, fontsize=10, frameon=False)
    fig.suptitle(f"Hard-data-conditioned realizations, three representations   "
                 f"(w_cfg={w_cfg:g}, w_dps={w_dps:g})", fontsize=13)
    fig.tight_layout(rect=[0.02, 0.04, 1, 0.96])
    fig.savefig(args.save_path, dpi=140)
    print("Saved:", args.save_path, flush=True)


if __name__ == "__main__":
    main()
