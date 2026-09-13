"""w_cfg x w_dps sweep for the BINARY hard-data arm (runs/3d_harddata_binfromtudf).

The binary arm was never swept; its (w_cfg=3, w_dps=4) operating point is INHERITED
from the 2D EDM+BCE recipe and is not validated here.  The DPS measurement is a
residual-normalized MSE on the decoded occupancy (see edm_sample_cfg_dps), the SAME
normalized form the TUDF plane arm uses -- and there the useful w_dps was 256-512.
The effective step is  w_dps * (VAE-decoder Jacobian grad) / ||resid|| , whose scale is
set by the 3D decoder Jacobian, so the 2D value 4 cannot be trusted.  We therefore
bracket both the inherited low regime and the plane-arm high regime.

Metric: fracture / matrix well-voxel satisfaction (no orientation), pooled over
n_refs x n_samples per cell.  fracvol% (global density) is tracked to flag distortion
when w_dps is cranked.  The (w_cfg=0, w_dps=0) cell is the pure unconditional floor.

    python plots/sweep_harddata_3d_binary.py --device cuda:0 \
        --out_dir runs/3d_harddata_binfromtudf/sweep_multiref

Reuses the binary conditioning path and satisfaction metric from eval_harddata_3d.py.
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from train_ldm import load_vae, load_yaml
from train_ldm_harddata_edm_3d import build_well_inputs_3d
from plots.eval_utils import set_deterministic
from plots.eval_harddata_3d import (
    load_ldm_and_encoder, generate_conditioned_edm_3d, verify_hard_data,
)


def surface_frac(occ):
    """Fraction of fracture voxels touching an empty 6-neighbour: thin sheet ~0.9,
    solid blob low.  Tracked next to satisfaction so a cell that only hits the wells by
    over-painting fracture is visible as a geometry loss, not scored as a win."""
    o = occ.astype(bool)
    n = np.zeros(o.shape, dtype=np.int8)
    for ax in range(o.ndim):
        for sh in (1, -1):
            n += np.roll(o, sh, axis=ax)
    tot = o.sum()
    return float(1.0 - (o & (n == 6)).sum() / tot) if tot else float("nan")


def build_ref(data, ridx, args, device):
    """One binary reference volume + its own vertical-borehole well layout."""
    ref = torch.from_numpy(data[ridx]).float().reshape(1, 1, 32, 32, 32).to(device)
    torch.manual_seed(args.seed + ridx)          # per-ref deterministic well layout
    value_map, mask = build_well_inputs_3d(ref, args.n_wells, device, beta=args.well_beta,
                                           well_margin=args.well_margin)
    return ref, value_map, mask


def grid_heatmap(out_dir, wcs, wds, M, uncond):
    panels = [("frac",    "fracture well-voxel %", "%.0f", "viridis"),
              ("matrix",  "matrix well-voxel %",   "%.0f", "viridis"),
              ("fracvol", "global fracvol %",      "%.1f", "cividis")]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 3.8))
    for ax, (key, title, fmt, cmap) in zip(axes, panels):
        A = M[key]
        im = ax.imshow(A, cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(wds))); ax.set_xticklabels([f"{w:g}" for w in wds])
        ax.set_yticks(range(len(wcs))); ax.set_yticklabels([f"{w:g}" for w in wcs])
        ax.set_xlabel("w_dps"); ax.set_ylabel("w_cfg"); ax.set_title(title, fontsize=10)
        for i in range(A.shape[0]):
            for j in range(A.shape[1]):
                if not np.isnan(A[i, j]):
                    ax.text(j, i, fmt % A[i, j], ha="center", va="center",
                            fontsize=8, color="w")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("Binary hard-data: w_cfg x w_dps sweep   "
                 f"(uncond floor: frac {uncond['frac']:.0f}%, matrix {uncond['matrix']:.0f}%, "
                 f"fracvol {uncond['fracvol']:.1f}%)", fontsize=11)
    fig.tight_layout(); fig.savefig(out_dir / "sweep_heatmap.png", dpi=130); plt.close(fig)


def run_grid(args, out_dir, ldm, enc, vae, vae_cfg, device,
             latent_mean, sigma_data, latent_shape, data):
    wcs, wds = args.w_cfg_sweep, args.w_dps_sweep
    ridxs = np.random.RandomState(args.seed).choice(len(data), args.n_refs, replace=False)
    refs = [build_ref(data, int(r), args, device) for r in ridxs]
    train_fracvol = 100.0 * (data > 0.5).mean()   # density anchor (NOT the uncond floor,
                                                  # which is under-dense: plane deficit)

    n_obs_f = sum(int((vm > 0.5).sum()) for _, vm, _ in refs)
    n_obs_m = sum(int(((mk > 0.5) & (vm <= 0.5)).sum()) for _, vm, mk in refs)
    print(f"\n2D grid  w_cfg={wcs}  w_dps={wds}  n_refs={args.n_refs}  "
          f"n_samples/ref={args.n_samples}  (= {args.n_refs*args.n_samples}/cell)", flush=True)
    print(f"pooled observed voxels: {n_obs_f} fracture, {n_obs_m} matrix", flush=True)
    print(f"{'w_cfg':>6} {'w_dps':>6} {'frac%':>7} {'matrix%':>8} {'overall%':>9} "
          f"{'fracvol%':>9} {'surf':>9}", flush=True)

    keys = ["frac", "matrix", "overall", "fracvol", "surf"]
    M = {k: np.full((len(wcs), len(wds)), np.nan) for k in keys}
    uncond = {}
    rows = []
    for gi, wc in enumerate(wcs):
        for hj, wd in enumerate(wds):
            tmf = tmb = tnf = tnb = 0
            fvs, sfs = [], []
            for ref, vm, mk in refs:
                torch.manual_seed(args.seed)
                s = generate_conditioned_edm_3d(
                    ldm, enc, vae, vae_cfg, vm, mk, args.n_samples, device,
                    wc, wd, args.num_steps, latent_mean, sigma_data, latent_shape,
                    dps_balanced=args.dps_balanced)
                for i in range(len(s)):
                    mf, mb, nf, nb = verify_hard_data(s[i:i+1], vm, mk)
                    tmf += mf; tmb += mb; tnf += nf; tnb += nb
                fvs.extend(((s > 0.5).float().mean((1, 2, 3, 4)).cpu().numpy() * 100).tolist())
                sfs.extend([surface_frac(v) for v in (s[:, 0] > 0.5).cpu().numpy()])
            pf = 100.0 * tmf / tnf if tnf else float("nan")
            pm = 100.0 * tmb / tnb if tnb else float("nan")
            po = 100.0 * (tmf + tmb) / (tnf + tnb) if (tnf + tnb) else float("nan")
            fv, sf = float(np.mean(fvs)), float(np.nanmean(sfs))
            for k, v in zip(keys, [pf, pm, po, fv, sf]):
                M[k][gi, hj] = v
            if wc == 0.0 and wd == 0.0:
                uncond = dict(frac=pf, matrix=pm, fracvol=fv)
            print(f"{wc:6.1f} {wd:6.1f} {pf:7.1f} {pm:8.1f} {po:9.1f} {fv:9.2f} {sf:9.3f}",
                  flush=True)
            rows.append((wc, wd, pf, pm, po, fv, sf))

    if not uncond:
        uncond = dict(frac=float("nan"), matrix=float("nan"), fracvol=float("nan"))
    with open(out_dir / "sweep.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["w_cfg", "w_dps", "frac_pct", "matrix_pct", "overall_pct",
                    "fracvol_pct", "surface_frac"])
        w.writerows(rows)
    np.savez(out_dir / "sweep.npz", w_cfg=np.array(wcs), w_dps=np.array(wds),
             n_refs=args.n_refs, n_samples=args.n_samples, ref_idx=ridxs, **M)
    grid_heatmap(out_dir, wcs, wds, M, uncond)

    # recommend: best fracture+matrix among cells whose global density stays within
    # +-25% of the TRAINING density (anchoring on the under-dense uncond floor would
    # wrongly penalize CFG for correcting the plane-deficit; so we anchor on train)
    band = 0.25 * train_fracvol
    best = None
    for (wc, wd, pf, pm, po, fv, sf) in rows:
        if np.isnan(pf):
            continue
        if abs(fv - train_fracvol) > band:
            continue
        score = pf + pm                       # balance fracture recall and matrix
        if best is None or score > best[0]:
            best = (score, wc, wd, pf, pm, fv)
    print(f"\nWrote {out_dir}/sweep.csv, sweep.npz, sweep_heatmap.png", flush=True)
    print(f"[density anchor] training fracvol {train_fracvol:.1f}%  "
          f"(uncond floor {uncond['fracvol']:.1f}%, under-dense = plane deficit)", flush=True)
    if best:
        print(f"[recommend] w_cfg={best[1]:g} w_dps={best[2]:g}  ->  frac {best[3]:.1f}%  "
              f"matrix {best[4]:.1f}%  fracvol {best[5]:.1f}%  "
              f"(density within +-25% of training {train_fracvol:.1f}%)", flush=True)
    else:
        print(f"[recommend] no cell kept density within +-25% of training "
              f"{train_fracvol:.1f}%; inspect sweep.csv directly", flush=True)


def get_args():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=str, default=None)
    pre_args, _ = pre.parse_known_args()
    cfg = load_yaml(pre_args.config) if pre_args.config else {}

    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--vae_config", default="runs/3d_vae_binfromtudf/VAE_config.yml")
    p.add_argument("--vae_ckpt",   default="runs/3d_vae_binfromtudf/UnetVAE.pt")
    p.add_argument("--ldm_ckpt",   default="runs/3d_harddata_binfromtudf/LDM_ema.pt")
    p.add_argument("--enc_ckpt",   default="runs/3d_harddata_binfromtudf/CondEncoder_ema.pt")
    p.add_argument("--latent_stats", default="runs/3d_harddata_binfromtudf/latent_stats.yml")
    p.add_argument("--data_path",  default="data/3D_binary_gt50_5000.npy")
    p.add_argument("--n_wells",    type=int,   default=9)
    p.add_argument("--well_beta",  type=float, default=1.0)
    p.add_argument("--well_margin", type=int,  default=0)
    p.add_argument("--dps_balanced", action="store_true",
                   help="weight fracture/matrix observations equally in DPS (matches training)")   # match training (w12 uses 4)
    p.add_argument("--n_refs",     type=int,   default=6)
    p.add_argument("--n_samples",  type=int,   default=6)
    p.add_argument("--num_steps",  type=int,   default=32)
    p.add_argument("--w_cfg_sweep", nargs="+", type=float, default=[0.0, 3.0, 5.0])
    p.add_argument("--w_dps_sweep", nargs="+", type=float,
                   default=[0.0, 4.0, 16.0, 64.0, 128.0, 256.0])
    p.add_argument("--dim",             type=int, default=128)
    p.add_argument("--dim_mults",       nargs="+", type=int, default=[1, 2, 4, 8])
    p.add_argument("--channels",        type=int, default=1)
    p.add_argument("--image_size",      type=int, default=32)
    p.add_argument("--cond_hidden_dim", type=int, default=32)
    p.add_argument("--seed",   type=int, default=42)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--out_dir", type=str,
                   default="runs/3d_harddata_binfromtudf/sweep_multiref")
    p.set_defaults(**cfg)
    return p.parse_args()


def main():
    args = get_args()
    np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = args.device
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "sweep_args.yml", "w") as f:
        yaml.dump(vars(args), f)

    st = yaml.safe_load(open(args.latent_stats))
    latent_mean, sigma_data, latent_shape = (
        st["latent_mean"], st["sigma_data"], tuple(st["latent_shape"]))

    vae, vae_cfg = load_vae(args.vae_config, args.vae_ckpt, device, ndim=3)
    ldm, enc = load_ldm_and_encoder(args.ldm_ckpt, args.enc_ckpt, args.dim,
                                    args.dim_mults, args.cond_hidden_dim,
                                    args.channels, args.image_size, device)
    data = np.load(args.data_path).astype(np.float32)

    run_grid(args, out_dir, ldm, enc, vae, vae_cfg, device,
             latent_mean, sigma_data, latent_shape, data)


if __name__ == "__main__":
    main()
