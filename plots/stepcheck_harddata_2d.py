"""num_steps check for the 2D hard-data arm at a FIXED (w_cfg, w_dps).

Tests the hypothesis that raising the EDM step count lets DPS close the last few
points of hard-data satisfaction at w_cfg=1 (on-distribution, quality-preserving)
WITHOUT resorting to w_cfg>1 (which distorts the density marginal).  DPS applies one
gradient correction per step, so more steps = more corrections; but ODE integration
saturates ~32-64 steps and extra DPS pulls can overshoot density, so we watch fracvol.

Same multiref口径 as plots/sweep_harddata_2d.py (n_refs x n_samples), so num_steps=32
should reproduce that sweep's (w_cfg, w_dps) cell.

    python plots/stepcheck_harddata_2d.py --device cuda:1 --w_cfg 1 --w_dps 2 \
        --num_steps_sweep 32 64 128 256 \
        --out_dir runs/case0_harddata_edm_bce/stepcheck_wcfg1_wdps2
"""
import argparse
import csv
import sys
from pathlib import Path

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
    x = data[ridx:ridx + 1].to(device)
    torch.manual_seed(args.seed + ridx)
    value_map, mask, _, _ = sample_wells_from_image(
        x, args.n_wells, device, frac_ratio=args.frac_ratio)
    return x, value_map, mask


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vae_config", default="runs/case0_vae/VAE_config.yml")
    p.add_argument("--vae_ckpt",   default="runs/case0_vae/UnetVAE.pt")
    p.add_argument("--ldm_ckpt",   default="runs/case0_harddata_edm_bce/LDM_ema.pt")
    p.add_argument("--enc_ckpt",   default="runs/case0_harddata_edm_bce/CondEncoder_ema.pt")
    p.add_argument("--latent_stats", default="runs/case0_harddata_edm_bce/latent_stats.yml")
    p.add_argument("--data_path",  default="data/fractures_(30_to_60)_(128_128)_10000.npy")
    p.add_argument("--n_wells",    type=int, default=9)
    p.add_argument("--frac_ratio", type=float, default=0.5)
    p.add_argument("--n_refs",     type=int, default=8)
    p.add_argument("--n_samples",  type=int, default=8)
    p.add_argument("--w_cfg",      type=float, default=1.0)
    p.add_argument("--w_dps",      type=float, default=2.0)
    p.add_argument("--num_steps_sweep", nargs="+", type=int, default=[32, 64, 128, 256])
    p.add_argument("--dim_mults",       nargs="+", type=int, default=[1, 2, 4])
    p.add_argument("--channels",        type=int, default=1)
    p.add_argument("--cond_hidden_dim", type=int, default=32)
    p.add_argument("--seed",   type=int, default=42)
    p.add_argument("--device", type=str, default="cuda:1")
    p.add_argument("--out_dir", type=str,
                   default="runs/case0_harddata_edm_bce/stepcheck_wcfg1_wdps2")
    args = p.parse_args()

    np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = args.device
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    st = yaml.safe_load(open(args.latent_stats))
    latent_mean, sigma_data, latent_shape = (
        st["latent_mean"], st["sigma_data"], tuple(st["latent_shape"]))

    vae, vae_cfg = load_vae(args.vae_config, args.vae_ckpt, device)
    ldm, enc = load_ldm_and_encoder(args.ldm_ckpt, args.enc_ckpt, args.dim_mults,
                                    args.cond_hidden_dim, args.channels, device)
    data = load_fracture_data(args.data_path)
    train_fracvol = 100.0 * (data > 0.5).float().mean().item()

    ridxs = np.random.RandomState(args.seed).choice(len(data), args.n_refs, replace=False)
    refs = [build_ref(data, int(r), args, device) for r in ridxs]

    print(f"fixed w_cfg={args.w_cfg}  w_dps={args.w_dps}   n_refs={args.n_refs}  "
          f"n_samples/ref={args.n_samples}  (= {args.n_refs*args.n_samples}/point)")
    print(f"training fracvol = {train_fracvol:.1f}%")
    print(f"{'steps':>6} {'frac%':>7} {'bg%':>7} {'overall%':>9} {'fracvol%':>9}", flush=True)

    rows = []
    for ns in args.num_steps_sweep:
        tmf = tmb = tnf = tnb = 0
        fvs = []
        for x, vm, mk in refs:
            torch.manual_seed(args.seed)
            s = generate_conditioned_edm(
                ldm, enc, vae, vae_cfg, vm, mk, args.n_samples, device,
                args.w_cfg, args.w_dps, ns, latent_mean, sigma_data, latent_shape)
            for i in range(len(s)):
                mf, mb, nf, nb = verify_hard_data(s[i:i+1], vm, mk)
                tmf += mf; tmb += mb; tnf += nf; tnb += nb
            fvs.extend(((s > 0.5).float().mean((1, 2, 3)).cpu().numpy() * 100).tolist())
        pf = 100.0 * tmf / tnf if tnf else float("nan")
        pb = 100.0 * tmb / tnb if tnb else float("nan")
        po = 100.0 * (tmf + tmb) / (tnf + tnb) if (tnf + tnb) else float("nan")
        fv = float(np.mean(fvs))
        print(f"{ns:6d} {pf:7.1f} {pb:7.1f} {po:9.1f} {fv:9.2f}", flush=True)
        rows.append((ns, pf, pb, po, fv))

    with open(out_dir / "stepcheck.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["num_steps", "frac_pct", "bg_pct", "overall_pct", "fracvol_pct"])
        w.writerows(rows)
    print(f"\ntraining fracvol {train_fracvol:.1f}%   wrote {out_dir}/stepcheck.csv")


if __name__ == "__main__":
    main()
