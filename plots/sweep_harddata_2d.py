"""w_cfg x w_dps sweep for the 2D hard-data arm (runs/case0_harddata_edm_bce).

The 2D arm had only ONE CFG+DPS eval point on record (w_cfg=3, w_dps=4 -> 99.9%),
with no w_dps sweep and no DPS-off ablation, so it was never possible to say whether
DPS or CFG carried the satisfaction.  This grids both.

The 2D DPS uses the SAME sum-normalized measurement ||(decode-y)*mask||^2 with
rnorm=||resid|| as the 3D binary arm (binfromtudf), so 2D w_dps is on the SAME scale
and the two sweeps are directly comparable.

Metric: fracture-well / background-well satisfaction (points, 2D), pooled over
n_refs x n_samples per cell.  fracvol% (global density) tracks distortion.  The
(w_cfg=0, w_dps=0) cell is the pure unconditional floor.

    python plots/sweep_harddata_2d.py --device cuda:0 \
        --out_dir runs/case0_harddata_edm_bce/sweep_multiref

Reuses the 2D conditioning path / well sampler / metric from plots/eval_harddata.py.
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

from plots.eval_utils import load_vae, load_fracture_data, load_yaml
from plots.eval_harddata import (
    load_ldm_and_encoder, sample_wells_from_image, generate_conditioned_edm,
    verify_hard_data,
)


def build_ref(data, ridx, args, device):
    """One reference image + its own well set (frac_ratio-balanced, per-ref seed)."""
    x = data[ridx:ridx + 1].to(device)                 # (1,1,H,W) in {0,1}
    torch.manual_seed(args.seed + ridx)                # per-ref deterministic wells
    value_map, mask, _, _ = sample_wells_from_image(
        x, args.n_wells, device, frac_ratio=args.frac_ratio)
    return x, value_map, mask


def grid_heatmap(out_dir, wcs, wds, M, uncond):
    panels = [("frac",    "fracture-well %", "%.0f", "viridis"),
              ("bg",      "background-well %", "%.0f", "viridis"),
              ("fracvol", "global fracvol %", "%.1f", "cividis")]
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
    fig.suptitle("2D hard-data: w_cfg x w_dps sweep   "
                 f"(uncond floor: frac {uncond['frac']:.0f}%, bg {uncond['bg']:.0f}%, "
                 f"fracvol {uncond['fracvol']:.1f}%)", fontsize=11)
    fig.tight_layout(); fig.savefig(out_dir / "sweep_heatmap.png", dpi=130); plt.close(fig)


def run_grid(args, out_dir, ldm, enc, vae, vae_cfg, device,
             latent_mean, sigma_data, latent_shape, data):
    wcs, wds = args.w_cfg_sweep, args.w_dps_sweep
    ridxs = np.random.RandomState(args.seed).choice(len(data), args.n_refs, replace=False)
    refs = [build_ref(data, int(r), args, device) for r in ridxs]
    train_fracvol = 100.0 * (data > 0.5).float().mean().item()   # density anchor

    n_obs_f = sum(int((vm > 0.5).sum()) for _, vm, _ in refs)
    n_obs_b = sum(int(((mk > 0.5) & (vm <= 0.5)).sum()) for _, vm, mk in refs)
    print(f"\n2D grid  w_cfg={wcs}  w_dps={wds}  n_refs={args.n_refs}  "
          f"n_samples/ref={args.n_samples}  (= {args.n_refs*args.n_samples}/cell)", flush=True)
    print(f"pooled observed wells: {n_obs_f} fracture, {n_obs_b} background", flush=True)
    print(f"{'w_cfg':>6} {'w_dps':>6} {'frac%':>7} {'bg%':>7} {'overall%':>9} "
          f"{'fracvol%':>9}", flush=True)

    keys = ["frac", "bg", "overall", "fracvol"]
    M = {k: np.full((len(wcs), len(wds)), np.nan) for k in keys}
    uncond = {}
    rows = []
    for gi, wc in enumerate(wcs):
        for hj, wd in enumerate(wds):
            tmf = tmb = tnf = tnb = 0
            fvs = []
            for x, vm, mk in refs:
                torch.manual_seed(args.seed)
                s = generate_conditioned_edm(
                    ldm, enc, vae, vae_cfg, vm, mk, args.n_samples, device,
                    wc, wd, args.num_steps, latent_mean, sigma_data, latent_shape)
                for i in range(len(s)):
                    mf, mb, nf, nb = verify_hard_data(s[i:i+1], vm, mk)
                    tmf += mf; tmb += mb; tnf += nf; tnb += nb
                fvs.extend(((s > 0.5).float().mean((1, 2, 3)).cpu().numpy() * 100).tolist())
            pf = 100.0 * tmf / tnf if tnf else float("nan")
            pb = 100.0 * tmb / tnb if tnb else float("nan")
            po = 100.0 * (tmf + tmb) / (tnf + tnb) if (tnf + tnb) else float("nan")
            fv = float(np.mean(fvs))
            for k, v in zip(keys, [pf, pb, po, fv]):
                M[k][gi, hj] = v
            if wc == 0.0 and wd == 0.0:
                uncond = dict(frac=pf, bg=pb, fracvol=fv)
            print(f"{wc:6.1f} {wd:6.1f} {pf:7.1f} {pb:7.1f} {po:9.1f} {fv:9.2f}", flush=True)
            rows.append((wc, wd, pf, pb, po, fv))

    if not uncond:
        uncond = dict(frac=float("nan"), bg=float("nan"), fracvol=float("nan"))
    with open(out_dir / "sweep.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["w_cfg", "w_dps", "frac_pct", "bg_pct", "overall_pct", "fracvol_pct"])
        w.writerows(rows)
    np.savez(out_dir / "sweep.npz", w_cfg=np.array(wcs), w_dps=np.array(wds),
             n_refs=args.n_refs, n_samples=args.n_samples, ref_idx=ridxs, **M)
    grid_heatmap(out_dir, wcs, wds, M, uncond)

    band = 0.25 * train_fracvol
    best = None
    for (wc, wd, pf, pb, po, fv) in rows:
        if np.isnan(pf):
            continue
        if abs(fv - train_fracvol) > band:
            continue
        score = pf + pb
        if best is None or score > best[0]:
            best = (score, wc, wd, pf, pb, fv)
    print(f"\nWrote {out_dir}/sweep.csv, sweep.npz, sweep_heatmap.png", flush=True)
    print(f"[density anchor] training fracvol {train_fracvol:.1f}%  "
          f"(uncond floor {uncond['fracvol']:.1f}%)", flush=True)
    if best:
        print(f"[recommend] w_cfg={best[1]:g} w_dps={best[2]:g}  ->  frac {best[3]:.1f}%  "
              f"bg {best[4]:.1f}%  fracvol {best[5]:.1f}%  "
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
    p.add_argument("--vae_config", default="runs/case0_vae/VAE_config.yml")
    p.add_argument("--vae_ckpt",   default="runs/case0_vae/UnetVAE.pt")
    p.add_argument("--ldm_ckpt",   default="runs/case0_harddata_edm_bce/LDM_ema.pt")
    p.add_argument("--enc_ckpt",   default="runs/case0_harddata_edm_bce/CondEncoder_ema.pt")
    p.add_argument("--latent_stats", default="runs/case0_harddata_edm_bce/latent_stats.yml")
    p.add_argument("--data_path",  default="data/fractures_(30_to_60)_(128_128)_10000.npy")
    p.add_argument("--n_wells",    type=int,   default=9)
    p.add_argument("--frac_ratio", type=float, default=0.5)
    p.add_argument("--n_refs",     type=int,   default=8)
    p.add_argument("--n_samples",  type=int,   default=8)
    p.add_argument("--num_steps",  type=int,   default=32)
    p.add_argument("--w_cfg_sweep", nargs="+", type=float, default=[0.0, 1.0, 3.0, 5.0])
    p.add_argument("--w_dps_sweep", nargs="+", type=float,
                   default=[0.0, 2.0, 4.0, 8.0, 16.0, 64.0])
    p.add_argument("--dim_mults",       nargs="+", type=int, default=[1, 2, 4])
    p.add_argument("--channels",        type=int, default=1)
    p.add_argument("--cond_hidden_dim", type=int, default=32)
    p.add_argument("--seed",   type=int, default=42)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--out_dir", type=str,
                   default="runs/case0_harddata_edm_bce/sweep_multiref")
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

    vae, vae_cfg = load_vae(args.vae_config, args.vae_ckpt, device)
    ldm, enc = load_ldm_and_encoder(args.ldm_ckpt, args.enc_ckpt, args.dim_mults,
                                    args.cond_hidden_dim, args.channels, device)
    data = load_fracture_data(args.data_path)          # (N,1,128,128) in {0,1}

    run_grid(args, out_dir, ldm, enc, vae, vae_cfg, device,
             latent_mean, sigma_data, latent_shape, data)


if __name__ == "__main__":
    main()
