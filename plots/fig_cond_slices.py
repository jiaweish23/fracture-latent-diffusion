"""Cross-sections of the hard-data-conditioned realizations, one slice plane per borehole.

The 3D voxel and plane renderings both hide the thing the density argument is about: at 30%
fracture volume every 3D view is an opaque pile, and the plane fit smooths whatever it can
into flat patches.  A slice does neither -- it is raw occupancy, so sheet thickness and the
spacing between sheets are directly countable.

Volumes are (D,H,W) with boreholes along axis 0.  For a well at (h,w) the plane x=h contains
the whole borehole, so `vol[:, h, :]` is a depth x W image with the well as a vertical line
at column w, and every fracture observation on that well lies exactly in the picture.

Reads the cache written by plots/fig_uncond_vs_cond_report.py, so these are the same
realizations as the other two figures and nothing is re-sampled.

    python plots/fig_cond_slices.py                 # conditioned row
    python plots/fig_cond_slices.py --arm uncond    # same planes, unconditional row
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

RUN = "runs/3d_harddata_binfromtudf_w12"
C_HIT, C_MISS, C_OBS, C_WELL = "#1a9850", "#d73027", "#2c3e50", "#0570b0"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=str, default=f"{RUN}/fig_uncond_vs_cond.npz")
    p.add_argument("--arm", choices=["cond", "uncond"], default="cond")
    p.add_argument("--save_path", type=str, default=None)
    args = p.parse_args()

    z = np.load(args.cache)
    refv, g = z["ref"], z[args.arm]
    wells, obs_f = z["wells"], z["obs_f"]
    w_cfg, w_dps = float(z["w_cfg"]), float(z["w_dps"])
    save = args.save_path or f"{RUN}/fig_{args.arm}_slices.png"

    n_gen = g.shape[0]
    ncol = 1 + n_gen
    nrow = len(wells)
    cmap = ListedColormap(["#ffffff", "#2c7fb8"])
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.9 * ncol, 3.1 * nrow), squeeze=False)

    for i, (h, w) in enumerate(wells):
        on_plane = obs_f[obs_f[:, 1] == h]            # observations lying in this slice
        panels = [("reference (real)", refv, None)] + \
                 [(f"realization {j+1}", g[j], j) for j in range(n_gen)]
        for k, (name, vol, j) in enumerate(panels):
            ax = axes[i][k]
            ax.imshow(vol[:, h, :] > 0.5, cmap=cmap, vmin=0, vmax=1,
                      interpolation="nearest", origin="upper")
            ax.axvline(w, color=C_WELL, lw=2.0, alpha=0.9)
            if j is None:
                c = [C_OBS] * len(on_plane)
            else:
                hit = vol[on_plane[:, 0], on_plane[:, 1], on_plane[:, 2]] > 0.5
                c = np.where(hit, C_HIT, C_MISS)
            ax.scatter([w] * len(on_plane), on_plane[:, 0], c=c, s=34, zorder=5,
                       edgecolors="k", linewidths=0.5)
            frac = 100.0 * (vol[:, h, :] > 0.5).mean()
            ax.set_title(f"{name}\nslice fracvol {frac:.0f}%", fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
        axes[i][0].set_ylabel(f"well {i+1}\nplane h={h}, borehole w={w}", fontsize=9)

    arm = (f"hard-data conditioned (w_cfg={w_cfg:g}, w_dps={w_dps:g})"
           if args.arm == "cond" else "unconditional")
    fig.legend(handles=[Line2D([], [], color=C_WELL, lw=2.0, label="borehole"),
                        Line2D([], [], marker="o", ls="", color=C_OBS,
                               label="fracture observation (reference)"),
                        Line2D([], [], marker="o", ls="", color=C_HIT, label="honoured"),
                        Line2D([], [], marker="o", ls="", color=C_MISS, label="missed")],
               loc="lower center", ncol=4, fontsize=10, frameon=False)
    fig.suptitle(f"{arm}: vertical cross-sections through each borehole   "
                 f"(depth downward, raw occupancy -- no plane fitting)", fontsize=13)
    fig.tight_layout(rect=[0, 0.05, 1, 0.92], h_pad=2.4)
    fig.savefig(save, dpi=140)

    for i, (h, w) in enumerate(wells):
        cells = "  ".join(f"{100*(v[:, h, :] > 0.5).mean():5.1f}%"
                          for v in [refv] + list(g))
        print(f"well {i+1} (h={h:2d}, w={w:2d}) slice fracvol   ref+gen: {cells}", flush=True)
    print("\nSaved:", save, flush=True)


if __name__ == "__main__":
    main()
