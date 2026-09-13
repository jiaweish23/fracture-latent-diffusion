"""Reconstruct DFN planes from a BINARY fracture field (no TUDF needed).

The existing grad(T)-RANSAC (plots/eval_recon_tudf_3d.py) uses the field gradient ONLY to
attach a normal to each fracture voxel; the RANSAC, merging and polygon fit downstream work
on a point cloud + normals and are field-agnostic.  A binary field has a degenerate
gradient, but the normal can be estimated directly from the point cloud by local PCA: for
each fracture voxel, the smallest-eigenvalue eigenvector of the covariance of its neighbours
is the local sheet normal.  Everything after that is unchanged.

This makes the binary arm comparable to the TUDF arm on the metric the paper cares about
(plane count / plane geometry), and it doubles as a blob diagnostic: a genuine thin sheet
gives a sharp, well-conditioned normal, a solid blob does not (planarity ~ 0).

    python plots/binary_to_planes.py --device cuda:1 --n_gen 3
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.lines import Line2D
import numpy as np
import torch
import yaml
from scipy.spatial import ConvexHull, cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from train_ldm import load_vae
from plots.eval_utils import set_deterministic
from plots.eval_harddata_3d import load_ldm_and_encoder, generate_conditioned_edm_3d
from plots.sweep_harddata_3d_binary import surface_frac
from train_ldm_harddata_edm_3d import build_well_inputs_3d

RUN = "runs/3d_harddata_binfromtudf_w12"
C_HIT, C_MISS, C_OBS = "#1a9850", "#d73027", "#2c3e50"


def pca_normals(pts, radius=2.0, min_nb=6):
    """Local-PCA normal per point + planarity (1 - l0/l_mean); planarity ~1 on a clean
    sheet, ~0 inside an isotropic blob.  Replaces grad(T) for a binary field."""
    tree = cKDTree(pts)
    nn = np.zeros_like(pts)
    planar = np.zeros(len(pts))
    for i, nb in enumerate(tree.query_ball_point(pts, radius)):
        if len(nb) < min_nb:
            nn[i] = (1.0, 0.0, 0.0)
            continue
        q = pts[nb] - pts[nb].mean(0)
        w, v = np.linalg.eigh(q.T @ q / len(nb))
        nn[i] = v[:, 0]                       # smallest eigenvalue -> sheet normal
        planar[i] = 1.0 - w[0] / (w.mean() + 1e-9)
    nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-9
    return nn, planar


def _fit(ip):
    c0 = ip.mean(0); _, _, vt = np.linalg.svd(ip - c0, full_matrices=False)
    e1, e2 = vt[0], vt[1]
    proj = np.stack([(ip - c0) @ e1, (ip - c0) @ e2], 1)
    ring = proj[ConvexHull(proj).vertices]
    return c0 + ring[:, :1] * e1 + ring[:, 1:] * e2


def reconstruct_binary(vol, level=0.5, radius=2.0, angle=0.90, dist=2.2,
                       min_inliers=150, merge_ang=0.96, merge_off=3.5):
    """Same RANSAC/merge/fit as eval_recon_tudf_3d.reconstruct, with PCA normals."""
    pts = np.argwhere(vol > level).astype(float)
    if len(pts) < min_inliers:
        return [], np.nan
    nn, planar = pca_normals(pts, radius)
    mean_planarity = float(planar.mean())
    clusters, rng = [], np.random.RandomState(0)
    while len(pts) >= min_inliers and len(clusters) < 40:
        best, bn = None, None
        for _ in range(300):
            i = rng.randint(len(pts)); nh = nn[i]; ch = nh @ pts[i]
            inl = (np.abs(pts @ nh - ch) < dist) & (np.abs(nn @ nh) > angle)
            if best is None or inl.sum() > best.sum():
                best, bn = inl, nh
        if best.sum() < min_inliers:
            break
        clusters.append([pts[best], bn, bn @ pts[best].mean(0)])
        pts, nn = pts[~best], nn[~best]
    merged = []
    for ip, n, off in clusters:
        hit = next((m for m in merged if abs(n @ m[1]) > merge_ang
                    and abs(off - np.sign(n @ m[1]) * m[2]) < merge_off), None)
        if hit:
            hit[0] = np.vstack([hit[0], ip])
        else:
            merged.append([ip, n, off])
    out = []
    for ip, n, off in merged:
        try:
            out.append(_fit(ip))
        except Exception:
            pass
    return out, mean_planarity


# Volumes are (D,H,W) with the boreholes running along axis 0 (train script builds them as
# `col_count = frac.sum(dim=1)`, one column per (h,w)).  ax.voxels maps axis 0 -> x, which
# would draw the wells HORIZONTAL.  Plotting the transpose (H,W,D) sends the borehole axis
# to z, so wells stand upright and z reads as depth.
def _to_plot(pts_dhw):
    """(d,h,w) array coords -> (x,y,z) plot coords, matching vol.transpose(1,2,0)."""
    return pts_dhw[:, [1, 2, 0]]


def _frame(ax, title, D=32):
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_xlim(0, 32); ax.set_ylim(0, 32); ax.set_zlim(D, 0)   # depth increases downward
    ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=18, azim=-60); ax.grid(False)


def _draw_wells(ax, wells, obs_dhw=None, obs_c=None, D=32):
    for (h, w) in wells:                       # vertical borehole at (x=h, y=w)
        ax.plot([h + 0.5, h + 0.5], [w + 0.5, w + 0.5], [0, D],
                color="#0570b0", lw=2.0, alpha=1.0, zorder=20)
    if obs_dhw is not None and len(obs_dhw):
        q = _to_plot(obs_dhw) + 0.5
        ax.scatter(q[:, 0], q[:, 1], q[:, 2], c=obs_c, s=40, depthshade=False,
                   edgecolors="k", linewidths=0.4, zorder=30)


def render_planes(ax, polys, title, color, wells=(), obs=None, obs_c=None,
                  alpha=0.55):
    _frame(ax, title)
    if polys:
        ax.add_collection3d(Poly3DCollection([_to_plot(p) for p in polys], alpha=alpha,
                                             facecolor=color, edgecolor="k",
                                             linewidths=0.3))
    _draw_wells(ax, wells, obs, obs_c)


def render_voxels(ax, vol, title, color, wells=(), obs=None, obs_c=None, level=0.5,
                  alpha=0.85):
    """The raw binary occupancy the planes were extracted FROM (ParaView-threshold style)."""
    _frame(ax, title)
    ax.voxels(vol.transpose(1, 2, 0) > level, facecolors=color, shade=True, alpha=alpha)
    _draw_wells(ax, wells, obs, obs_c)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", type=str, default="cuda:1")
    p.add_argument("--n_gen", type=int, default=3)
    p.add_argument("--w_cfg", type=float, default=1.0)
    p.add_argument("--w_dps", type=float, default=0.5)
    p.add_argument("--num_steps", type=int, default=32)
    p.add_argument("--plane_alpha", type=float, default=0.55,
                   help="DFN polygon opacity; matplotlib 3D has no depth compositing,\n                         so opaque planes hide observation markers behind them")
    p.add_argument("--voxel_alpha", type=float, default=0.85)
    p.add_argument("--radius", type=float, default=2.0)
    p.add_argument("--min_inliers", type=int, default=150,
                   help="unified plane-fit threshold across all plane-count scripts; "
                        "250 dropped visibly-present sheets (see diag_plane_threshold.py)")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--save_path", type=str, default=f"{RUN}/binary_to_planes.png")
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
    refv = ref[0, 0].cpu().numpy()

    torch.manual_seed(args.seed)
    vm, mk = build_well_inputs_3d(ref, 2, device, beta=1.0, well_margin=4)
    mkn = mk[0, 0].cpu().numpy() > 0.5
    vmn = vm[0, 0].cpu().numpy() > 0.5
    wells = [tuple(x) for x in np.argwhere(mkn.any(axis=0))]      # (h,w)
    obs_f = np.argwhere(mkn & vmn)                                # (d,h,w) fracture obs

    torch.manual_seed(args.seed)
    gen = generate_conditioned_edm_3d(ldm, enc, vae, vae_cfg, vm, mk, args.n_gen, device,
                                      args.w_cfg, args.w_dps, args.num_steps,
                                      lm, sd, ls)[:, 0].cpu().numpy()

    # VAE round trip of the reference = the ceiling this pipeline can reach
    with torch.no_grad():
        mu, _ = vae.encode(ref)
        recon = vae.decode(mu.reshape(1, *ls))[0, 0].cpu().numpy()

    items = [("reference (real)", refv, "#606060"),
             ("VAE recon (ceiling)", recon, "#4a9a4a")]
    items += [(f"LDM gen {j+1}", gen[j], "#2c7fb8") for j in range(args.n_gen)]

    n = len(items)
    fig = plt.figure(figsize=(3.2 * n, 7.2))
    print(f"ref idx={idx}   radius={args.radius}  min_inliers={args.min_inliers}\n",
          flush=True)
    print(f"{'field':<22} {'fracvol':>8} {'surf':>7} {'planarity':>10} {'planes':>7}",
          flush=True)
    for k, (name, v, c) in enumerate(items):
        polys, planarity = reconstruct_binary(v, radius=args.radius,
                                              min_inliers=args.min_inliers)
        print(f"{name:<22} {100*(v>0.5).mean():7.1f}% {surface_frac(v>0.5):7.3f} "
              f"{planarity:10.3f} {len(polys):7d}", flush=True)
        if name.startswith("LDM"):                       # colour observations by hit/miss
            hit = v[obs_f[:, 0], obs_f[:, 1], obs_f[:, 2]] > 0.5
            oc = np.where(hit, C_HIT, C_MISS)
            sat = f"   frac-well {100*hit.mean():.0f}%"
        else:
            oc, sat = [C_OBS] * len(obs_f), ""
        ax = fig.add_subplot(2, n, k + 1, projection="3d")
        render_voxels(ax, v, f"{name}\nfracvol {100*(v>0.5).mean():.0f}%  "
                             f"surf {surface_frac(v>0.5):.2f}{sat}", c,
                      wells, obs_f, oc, alpha=args.voxel_alpha)
        if k == 0:
            ax.text2D(-0.12, 0.5, "binary field", rotation=90, va="center",
                      ha="center", transform=ax.transAxes, fontsize=11,
                      fontweight="bold")
        ax = fig.add_subplot(2, n, n + k + 1, projection="3d")
        render_planes(ax, polys, f"{len(polys)} planes  planarity {planarity:.2f}", c,
                      wells, obs_f, oc, alpha=args.plane_alpha)
        if k == 0:
            ax.text2D(-0.12, 0.5, "reconstructed DFN", rotation=90, va="center",
                      ha="center", transform=ax.transAxes, fontsize=11,
                      fontweight="bold")
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=C_OBS,
                               label="fracture observation (reference)"),
                        Line2D([], [], marker="o", ls="", color=C_HIT, label="hit"),
                        Line2D([], [], marker="o", ls="", color=C_MISS, label="miss"),
                        Line2D([], [], color="#0570b0", label="vertical borehole")],
               loc="lower center", ncol=4, fontsize=10, frameon=False)
    fig.suptitle("Binary field vs reconstructed DFN (local-PCA normals + RANSAC)   "
                 f"w_cfg={args.w_cfg:g}, w_dps={args.w_dps:g}", fontsize=12)
    fig.tight_layout(rect=[0.015, 0.05, 1, 0.95])
    fig.savefig(args.save_path, dpi=130)
    print("\nSaved:", args.save_path, flush=True)


if __name__ == "__main__":
    main()
