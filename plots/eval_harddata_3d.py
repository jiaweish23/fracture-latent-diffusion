"""
Hard-data conditioning evaluation for the 3D EDM LDM (Fig 8 / Fig 10, 3D portion).

Mirrors plots/eval_harddata.py but for 3D vertical-borehole wells.  Generates
CFG+DPS-conditioned realizations from runs/3d_harddata_edm and produces:

  1. overview_isosurface.png  -- reference + generated volumes as fracture
     isosurfaces (marching cubes at level 0.5).  Scatter clouds were rejected
     (too cluttered at ~6% over 32^3); see runs/3d_harddata_viz/.
  2. wells_verification.png    -- per-well depth strips (each borehole = a 32-deep
     column).  Observed fracture voxels: green=hit / red=miss; observed matrix
     voxels: light gray=ok / orange=false-fracture.  Directly shows hard-data
     satisfaction along each borehole.
  3. satisfaction.png          -- per-sample fracture-voxel% and matrix-voxel%
     bars (reported SEPARATELY so the rare fracture hits are not hidden by the
     abundant matrix observations), plus the aggregate in the title.

Reproduction:
  python plots/eval_harddata_3d.py --config configs/3d_harddata_edm_eval.yml
or with explicit flags (see get_args).  The frozen VAE is runs/3d_vae_tversky.

Recommended operating point (matches the 2D EDM+BCE recipe): w_cfg=3, w_dps=4,
num_steps=32.  DPS is full strength.
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dataset import FractureDataset
from train_ldm import load_yaml, load_vae, encode
from plots.eval_utils import vae_decode
from models.dim3.Modules import Unet_SR
from models.dim3.CondEncoder import CondEncoder3D
from models.dim3.Sampling_EDM import EDMPrecondCond, edm_sample_cfg_dps, clone_model
from train_ldm_harddata_edm_3d import build_well_inputs_3d

# satisfaction colour scheme (consistent with runs/3d_harddata_viz/)
C_HIT   = "#1a9850"   # observed fracture, generated fracture  (hit)
C_MISS  = "#d73027"   # observed fracture, generated matrix    (miss)
C_FALSE = "#fdae61"   # observed matrix,   generated fracture  (false fracture)
C_OK    = "#e8e8e8"   # observed matrix,   generated matrix    (ok, muted)
C_HARD  = "#2c3e50"   # hard-data column: observed fracture    (ground-truth, navy)
C_GEN   = "#1a9850"   # realization column: generated fracture (green)


# --------------------------------------------------------------------------- #
#  loading
# --------------------------------------------------------------------------- #
def load_ldm_and_encoder(ldm_ckpt, enc_ckpt, dim, dim_mults, cond_hidden_dim,
                         channels, image_size, device):
    ldm = Unet_SR(dim=dim, channels=channels, dim_mults=tuple(dim_mults))
    ldm.load_state_dict(torch.load(ldm_ckpt, map_location=device))
    ldm.to(device).eval()

    enc = CondEncoder3D(hidden_dim=cond_hidden_dim, image_size=image_size)
    enc.load_state_dict(torch.load(enc_ckpt, map_location=device))
    enc.to(device).eval()
    return ldm, enc


def load_reference_volume(data_path, binarize_threshold, seed, device):
    """One binarized 3D reference volume (1,1,D,H,W) matching training preprocessing."""
    ds = FractureDataset(data_path, binarize_threshold=binarize_threshold, ndim=3)
    idx = int(np.random.RandomState(seed).randint(len(ds)))
    x = ds[idx]
    if x.dim() == 3:        # (D,H,W) -> (1,D,H,W)
        x = x.unsqueeze(0)
    return x.unsqueeze(0).to(device), idx   # (1,1,D,H,W)


# --------------------------------------------------------------------------- #
#  satisfaction
# --------------------------------------------------------------------------- #
def verify_hard_data(generated, value_map, mask, threshold=0.5):
    """Per-voxel satisfaction at well voxels, split fracture vs matrix.
    Works for any ndim (indexes mask.bool()).  Returns (mf, mb, nf, nb)."""
    gen_b = (generated > threshold).float()
    obs_b = (value_map > threshold).float()
    wl = mask.bool()
    match = (gen_b[wl] == obs_b[wl])
    is_frac = obs_b[wl].bool()
    nf = int(is_frac.sum().item())
    nb = int((~is_frac).sum().item())
    mf = int(match[is_frac].sum().item()) if nf > 0 else 0
    mb = int(match[~is_frac].sum().item()) if nb > 0 else 0
    return mf, mb, nf, nb


# --------------------------------------------------------------------------- #
#  generation
# --------------------------------------------------------------------------- #
def generate_conditioned_edm_3d(ldm, enc, vae, vae_cfg, value_map, mask,
                                 n_samples, device, w_cfg, w_dps, num_steps,
                                 latent_mean, sigma_data, latent_shape,
                                 dps_balanced=False):
    """CFG + DPS conditional Heun sampling (3D).  Returns (n,1,D,H,W) in data space."""
    precond = EDMPrecondCond(clone_model(ldm).to(device), sigma_data=sigma_data).to(device)
    with torch.no_grad():
        ctx = enc(value_map, mask).expand(n_samples, -1, -1, -1, -1)
    vmr = value_map.expand(n_samples, -1, -1, -1, -1)
    mkr = mask.expand(n_samples, -1, -1, -1, -1)
    z = edm_sample_cfg_dps(
        precond, ctx, (n_samples, *latent_shape), device,
        vae=vae, vae_decode_fn=lambda zz: vae_decode(vae, vae_cfg, zz),
        value_map=vmr, mask=mkr, latent_mean=latent_mean,
        w_cfg=w_cfg, w_dps=w_dps, num_steps=num_steps,
        dps_balanced=dps_balanced,
    )
    with torch.no_grad():
        return vae_decode(vae, vae_cfg, z + latent_mean)


# --------------------------------------------------------------------------- #
#  plotting
# --------------------------------------------------------------------------- #
def _clean_small_components(vol, level=0.5, min_cc_size=0):
    """Figures-only cosmetic filter: zero out fracture blobs smaller than min_cc_size
    voxels (26-connectivity), keeping ALL larger planes (a DFN has many disconnected
    fractures, so this is a size threshold, NOT a strict largest-component keep).
    min_cc_size <= 0 disables it. Does not touch satisfaction stats."""
    if min_cc_size <= 0:
        return vol
    from scipy.ndimage import label
    binary = vol > level
    lab, n = label(binary, structure=np.ones((3, 3, 3)))   # 26-connectivity
    if n == 0:
        return vol
    sizes = np.bincount(lab.ravel())
    keep = np.zeros_like(binary)
    for cc in range(1, n + 1):
        if sizes[cc] >= min_cc_size:
            keep |= (lab == cc)
    return np.where(keep, vol, 0.0)


def _isosurface(ax, vol, level=0.5, color="#444444", alpha=0.9):
    """Plot a fracture isosurface; fall back gracefully if the volume is empty."""
    from skimage.measure import marching_cubes
    if (vol > level).sum() < 8:                # too sparse for a surface
        zs, ys, xs = np.where(vol > level)
        ax.scatter(xs, ys, zs, c=color, s=3, alpha=alpha)
        return
    try:
        verts, faces, _, _ = marching_cubes(vol, level=level)
        ax.plot_trisurf(verts[:, 2], verts[:, 1], faces, verts[:, 0],
                        color=color, alpha=alpha, linewidth=0, antialiased=False)
    except Exception:
        zs, ys, xs = np.where(vol > level)
        ax.scatter(xs, ys, zs, c=color, s=3, alpha=alpha)


def plot_overview_isosurface(ref_vol, gen_vols, out_path, n_show=5, min_cc_size=0):
    """Reference + first n_show generated volumes as fracture isosurfaces."""
    n = min(n_show, gen_vols.shape[0])
    D = ref_vol.shape[0]
    fig = plt.figure(figsize=(3.2 * (n + 1), 3.6))
    titles = ["Reference"] + [f"Gen {i+1}" for i in range(n)]
    vols = [ref_vol] + [gen_vols[i] for i in range(n)]
    colors = ["#c0392b"] + ["#2c3e50"] * n
    for j, (vol, title, col) in enumerate(zip(vols, titles, colors)):
        ax = fig.add_subplot(1, n + 1, j + 1, projection="3d")
        vol = vol if j == 0 else _clean_small_components(vol, 0.5, min_cc_size)
        _isosurface(ax, vol, level=0.5, color=col, alpha=0.85)
        ax.set_xlim(0, D); ax.set_ylim(0, D); ax.set_zlim(0, D)
        ax.set_title(title, fontsize=12, fontweight="bold" if j == 0 else "normal")
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        ax.view_init(elev=20, azim=-60)
    plt.tight_layout()
    fig.savefig(str(out_path), dpi=120, bbox_inches="tight")
    plt.close("all")
    print(f"Saved: {out_path}")


def plot_realizations_3d(gen_vols, value_map, mask, out_path, n_show=5, threshold=0.5,
                         min_cc_size=0):
    """3D fracture-plane connectivity for several realizations, with the boreholes and
    observed fracture voxels overlaid so plane coherence can be judged against the hard
    data.  Each panel: realization isosurface (teal) + vertical borehole lines (gray) +
    observed fracture voxels (red dots)."""
    vm = value_map[0, 0].cpu().numpy()
    mk = mask[0, 0].cpu().numpy()
    D = gen_vols.shape[1]
    footprint = np.argwhere(mk.any(axis=0))                 # (n_wells, 2) -> (h, w)
    obs_frac = np.argwhere((vm > threshold) & (mk > 0.5))   # observed fracture voxels (z,h,w)

    n = min(n_show, gen_vols.shape[0])
    fig = plt.figure(figsize=(3.4 * n, 3.8))
    for j in range(n):
        ax = fig.add_subplot(1, n, j + 1, projection="3d")
        vol = _clean_small_components(gen_vols[j], threshold, min_cc_size)
        _isosurface(ax, vol, level=threshold, color="#2c7fb8", alpha=0.35)
        for (h, w) in footprint:                            # boreholes as vertical lines
            ax.plot([w, w], [h, h], [0, D], color="#666666", lw=1.0, alpha=0.9)
        if len(obs_frac):                                   # observed fracture obs
            ax.scatter(obs_frac[:, 2], obs_frac[:, 1], obs_frac[:, 0],
                       c="#d73027", s=160, depthshade=False,
                       edgecolors="black", linewidths=0.8, zorder=10)
        ax.set_xlim(0, D); ax.set_ylim(0, D); ax.set_zlim(0, D)
        ax.set_title(f"Realization {j+1}", fontsize=11)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        ax.view_init(elev=20, azim=-60)
    handles = [Patch(facecolor="#2c7fb8", label="generated fracture plane"),
               Line2D([0], [0], color="#999999", lw=1.2, label="borehole"),
               Line2D([0], [0], marker="o", color="none", markerfacecolor="#d73027",
                      markeredgecolor="black", markersize=11,
                      label="observed fracture voxel")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9,
               framealpha=0.7, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(str(out_path), dpi=120, bbox_inches="tight")
    plt.close("all")
    print(f"Saved: {out_path}")


def plot_wells_verification(sample_vols, value_map, mask, out_path, threshold=0.5,
                            n_real=3):
    """Per-well depth strips: each borehole shows one hard-data column (H) followed by
    n_real realization columns (R1..Rn), all thin and side by side, so the observation
    can be compared against several realizations at once. Every column is just
    fracture-vs-background; a navy H cell should line up with green cells across the R
    columns."""
    vm = value_map[0, 0].cpu().numpy()        # (D,H,W) observed values
    mk = mask[0, 0].cpu().numpy()             # (D,H,W) 1 at observed voxels
    gvs = sample_vols.cpu().numpy()           # (N,D,H,W) generated probabilities
    n_real = min(n_real, gvs.shape[0])
    gvs = gvs[:n_real]
    D = vm.shape[0]
    footprint = np.argwhere(mk.any(axis=0))   # (n_wells, 2) -> (h, w)
    n_wells = len(footprint)

    # H stays wide (like the original 2-column view); R1..Rn are packed thin to the right
    h_pos, wid_H = -0.34, 0.30
    r_pos = np.linspace(-0.02, 0.40, n_real)            # realization column centres
    wid_R = ((r_pos[1] - r_pos[0]) * 0.6) if n_real > 1 else 0.16   # thinner bars
    pos = np.concatenate([[h_pos], r_pos])
    col_labels = ["H"] + [f"R{r+1}" for r in range(n_real)]
    step = 1.3                                          # spacing between well groups

    fig, ax = plt.subplots(figsize=(max(8, 1.6 * step * n_wells), 7.5))
    hits = np.zeros(n_real, dtype=int); obs_tot = 0
    for k, (h, w) in enumerate(footprint):
        xc = k * step
        for d in range(D):
            if mk[d, h, w] < 0.5:
                continue
            obs = vm[d, h, w] > threshold
            # hard-data column (wide)
            ax.bar(xc + h_pos, 1, bottom=d, width=wid_H,
                   color=(C_HARD if obs else C_OK), edgecolor="none")
            # realization columns (thin)
            for r in range(n_real):
                gen = gvs[r, d, h, w] > threshold
                ax.bar(xc + r_pos[r], 1, bottom=d, width=wid_R,
                       color=(C_GEN if gen else C_OK), edgecolor="none")
                if obs and gen:
                    hits[r] += 1
            if obs:
                obs_tot += 1
    ax.set_xlim(-0.7, (n_wells - 1) * step + 0.7)
    ax.set_ylim(0, D)
    # minor ticks (H / R1.. just under the axis); major well labels pushed further down
    minor = np.concatenate([[k * step + p for p in pos] for k in range(n_wells)])
    ax.set_xticks(minor, minor=True)
    ax.set_xticklabels(col_labels * n_wells, minor=True, fontsize=9)
    ax.tick_params(axis="x", which="minor", pad=6, length=0)
    ax.set_xticks([k * step for k in range(n_wells)])
    ax.set_xticklabels([f"W{k+1} ({h},{w})" for k, (h, w) in enumerate(footprint)], fontsize=11)
    ax.tick_params(axis="x", which="major", pad=30, length=0)
    ax.set_xlabel(f"borehole (footprint h,w)   —   H = hard data, R1..R{n_real} = realizations",
                  fontsize=12, labelpad=12)
    ax.set_ylabel("depth (z)", fontsize=12)
    ax.tick_params(axis="y", labelsize=11)
    pct = ", ".join(f"R{r+1} {100.0*hits[r]/obs_tot:.0f}%" for r in range(n_real)) \
        if obs_tot > 0 else "n/a"
    ax.set_title(f"Hard data vs {n_real} realizations  |  fracture-voxel match: {pct}  "
                 f"(of {obs_tot} observed fracture voxels)", fontsize=13)
    legend = [Patch(facecolor=C_HARD, label="hard-data fracture (obs)"),
              Patch(facecolor=C_GEN,  label="realization fracture"),
              Patch(facecolor=C_OK,   label="background / matrix")]
    ax.legend(handles=legend, loc="upper right", fontsize=11, framealpha=0.85)
    plt.tight_layout()
    fig.savefig(str(out_path), dpi=120, bbox_inches="tight")
    plt.close("all")
    print(f"Saved: {out_path}")


def plot_satisfaction(samples, value_map, mask, out_path, threshold=0.5):
    """Per-sample fracture-voxel% and matrix-voxel% bars."""
    n = samples.size(0)
    ff, fb = [], []
    for i in range(n):
        mf, mb, nf, nb = verify_hard_data(samples[i:i+1], value_map, mask, threshold)
        ff.append(100.0 * mf / nf if nf > 0 else np.nan)
        fb.append(100.0 * mb / nb if nb > 0 else np.nan)
    x = np.arange(n)
    fig, ax = plt.subplots(figsize=(max(8, 0.25 * n), 4))
    ax.bar(x - 0.2, ff, width=0.4, color=C_HIT, alpha=0.85, label="fracture voxels")
    ax.bar(x + 0.2, fb, width=0.4, color="#4575b4", alpha=0.85, label="matrix voxels")
    ax.axhline(100.0, color="black", linestyle="--", linewidth=0.8)
    ax.set_ylim(0, 105)
    ax.set_xlabel("sample index"); ax.set_ylabel("satisfaction (%)")
    ax.set_title(f"Hard-data satisfaction  (mean fracture {np.nanmean(ff):.1f}%, "
                 f"matrix {np.nanmean(fb):.1f}%)")
    ax.legend()
    plt.tight_layout()
    fig.savefig(str(out_path), dpi=110, bbox_inches="tight")
    plt.close("all")
    print(f"Saved: {out_path}")


# --------------------------------------------------------------------------- #
#  main
# --------------------------------------------------------------------------- #
def get_args():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=str, default=None)
    pre_args, _ = pre.parse_known_args()
    cfg = load_yaml(pre_args.config) if pre_args.config else {}

    p = argparse.ArgumentParser()
    p.add_argument("--config",            type=str,   default=None)
    p.add_argument("--vae_config",        default=None)
    p.add_argument("--vae_ckpt",          default=None)
    p.add_argument("--ldm_ckpt",          default=None)
    p.add_argument("--enc_ckpt",          default=None)
    p.add_argument("--latent_stats",      default=None)
    p.add_argument("--data_path",         default=None)
    p.add_argument("--binarize_threshold", type=float, default=0.2)
    p.add_argument("--n_wells",           type=int,   default=9)
    p.add_argument("--well_beta",         type=float, default=1.0)
    p.add_argument("--n_samples",         type=int,   default=50)
    p.add_argument("--w_cfg",             type=float, default=3.0)
    p.add_argument("--w_dps",             type=float, default=4.0)
    p.add_argument("--num_steps",         type=int,   default=32)
    p.add_argument("--dim",               type=int,   default=128)
    p.add_argument("--dim_mults",         nargs="+",  type=int, default=[1, 2, 4, 8])
    p.add_argument("--channels",          type=int,   default=1)
    p.add_argument("--image_size",        type=int,   default=32)
    p.add_argument("--cond_hidden_dim",   type=int,   default=32)
    p.add_argument("--n_show",            type=int,   default=5)
    p.add_argument("--seed",              type=int,   default=42)
    p.add_argument("--device",            type=str,   default="cuda:1")
    p.add_argument("--out_dir",           type=str,   default="runs/3d_harddata_edm/eval")
    p.set_defaults(**cfg)
    args = p.parse_args()

    required = ["vae_config", "vae_ckpt", "ldm_ckpt", "enc_ckpt", "latent_stats", "data_path"]
    missing = [r for r in required if getattr(args, r) is None]
    if missing:
        p.error("missing required arg(s): " + ", ".join("--" + m for m in missing))
    return args


def main():
    args = get_args()
    np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = args.device
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "eval_config.yml", "w") as f:
        yaml.dump(vars(args), f)

    st = yaml.safe_load(open(args.latent_stats))
    latent_mean, sigma_data, latent_shape = (
        st["latent_mean"], st["sigma_data"], tuple(st["latent_shape"]))

    vae, vae_cfg = load_vae(args.vae_config, args.vae_ckpt, device, ndim=3)
    ldm, enc = load_ldm_and_encoder(args.ldm_ckpt, args.enc_ckpt, args.dim,
                                    args.dim_mults, args.cond_hidden_dim,
                                    args.channels, args.image_size, device)

    ref, ref_idx = load_reference_volume(args.data_path, args.binarize_threshold,
                                         args.seed, device)
    print(f"Reference volume idx={ref_idx}  shape={tuple(ref.shape)}")

    # vertical-borehole wells (deterministic given the seed)
    torch.manual_seed(args.seed)
    value_map, mask = build_well_inputs_3d(ref, args.n_wells, device, beta=args.well_beta)
    n_obs = int(mask.sum().item())
    n_obs_frac = int((value_map > 0.5).sum().item())
    print(f"Wells: {args.n_wells} boreholes, {n_obs} observed voxels "
          f"({n_obs_frac} fracture, {n_obs - n_obs_frac} matrix)")

    print(f"Generating {args.n_samples} samples  (w_cfg={args.w_cfg}, "
          f"w_dps={args.w_dps}, num_steps={args.num_steps}) …")
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    samples = generate_conditioned_edm_3d(
        ldm, enc, vae, vae_cfg, value_map, mask, args.n_samples, device,
        args.w_cfg, args.w_dps, args.num_steps, latent_mean, sigma_data, latent_shape)

    # aggregate satisfaction
    tmf = tmb = tnf = tnb = 0
    for i in range(args.n_samples):
        mf, mb, nf, nb = verify_hard_data(samples[i:i+1], value_map, mask)
        tmf += mf; tmb += mb; tnf += nf; tnb += nb
    pf = 100.0 * tmf / tnf if tnf else float("nan")
    pb = 100.0 * tmb / tnb if tnb else float("nan")
    po = 100.0 * (tmf + tmb) / (tnf + tnb) if (tnf + tnb) else float("nan")
    print(f"Fracture-voxel satisfaction : {pf:.1f}%  ({tmf}/{tnf})")
    print(f"Matrix-voxel satisfaction   : {pb:.1f}%  ({tmb}/{tnb})")
    print(f"Overall satisfaction        : {po:.1f}%  ({tmf+tmb}/{tnf+tnb})")

    # figures
    ref_vol = ref[0, 0].cpu().numpy()
    gen_vols = samples[:, 0].cpu().numpy()
    plot_overview_isosurface(ref_vol, gen_vols, out_dir / "overview_isosurface.png",
                             n_show=args.n_show)
    plot_realizations_3d(gen_vols, value_map, mask,
                         out_dir / "realizations_3d.png", n_show=args.n_show)
    plot_wells_verification(samples[:, 0], value_map, mask,
                            out_dir / "wells_verification.png", n_real=3)
    plot_satisfaction(samples, value_map, mask, out_dir / "satisfaction.png")

    # raw outputs + stats
    np.save(str(out_dir / "samples.npy"), samples.cpu().numpy())
    np.savez(str(out_dir / "well_map.npz"),
             value_map=value_map.cpu().numpy(), mask=mask.cpu().numpy(),
             ref=ref.cpu().numpy())
    with open(out_dir / "stats.txt", "w") as f:
        f.write(f"ref_idx={ref_idx}\nseed={args.seed}\nn_wells={args.n_wells}\n")
        f.write(f"well_beta={args.well_beta}\nn_samples={args.n_samples}\n")
        f.write(f"w_cfg={args.w_cfg}\nw_dps={args.w_dps}\nnum_steps={args.num_steps}\n")
        f.write(f"n_obs_frac={n_obs_frac}\nn_obs_matrix={n_obs - n_obs_frac}\n")
        f.write(f"frac_voxel_pct={pf:.2f}\nmatrix_voxel_pct={pb:.2f}\noverall_pct={po:.2f}\n")
    print("Done.")


if __name__ == "__main__":
    main()
