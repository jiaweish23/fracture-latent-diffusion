"""2D consistency-loss ablation: lambda_cons=0 vs 0.1, satisfaction AND density,
pooled over many references so the number does not depend on one well layout.

Prints, per model: fracture/background/overall well satisfaction (pooled voxel-pairs
over refs x gen) and mean generated fracvol vs the real-reference fracvol (the density
side of the trade-off that mattered in 3D).

  python plots/eval_harddata_2d_ablation.py --device cuda:0
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from plots.eval_utils import load_vae, load_fracture_data, set_deterministic
from plots.eval_harddata import (load_ldm_and_encoder, sample_wells_from_image,
                                 generate_conditioned_edm, verify_hard_data)

DATA = "data/fractures_(30_to_60)_(128_128)_10000.npy"
MODELS = {
    "lambda=0.1": "runs/case0_harddata_edm_bce",
    "lambda=0":   "runs/case0_harddata_edm_lambda0",
}


def eval_model(run, vae, vae_cfg, data, refs, wells, args, device):
    ldm, enc = load_ldm_and_encoder(f"{run}/LDM_ema.pt", f"{run}/CondEncoder_ema.pt",
                                    [1, 2, 4], 32, 1, device)
    st = yaml.safe_load(open(f"{run}/latent_stats.yml"))
    lm, sd, ls = st["latent_mean"], st["sigma_data"], tuple(st["latent_shape"])
    tmf = tmb = tnf = tnb = 0
    fvs = []
    for (vm, mk) in wells:
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        samp = generate_conditioned_edm(ldm, enc, vae, vae_cfg, vm, mk,
                                        args.n_gen, device, args.w_cfg, args.w_dps,
                                        args.num_steps, lm, sd, ls)
        for i in range(args.n_gen):
            mf, mb, nf, nb = verify_hard_data(samp[i:i+1], vm, mk)
            tmf += mf; tmb += mb; tnf += nf; tnb += nb
        fvs.append((samp > 0.5).float().mean(dim=(1, 2, 3)).cpu().numpy() * 100)
    fvs = np.concatenate(fvs)
    return dict(frac=100*tmf/tnf, bg=100*tmb/tnb, overall=100*(tmf+tmb)/(tnf+tnb),
                pf=(tmf, tnf), pb=(tmb, tnb),
                fv_mean=fvs.mean(), fv_std=fvs.std())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--n_refs", type=int, default=10)
    p.add_argument("--n_gen", type=int, default=20)
    p.add_argument("--n_wells", type=int, default=9)
    p.add_argument("--frac_ratio", type=float, default=0.5)
    p.add_argument("--w_cfg", type=float, default=3.0)
    p.add_argument("--w_dps", type=float, default=4.0)
    p.add_argument("--num_steps", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    set_deterministic(True)
    device = args.device

    vae, vae_cfg = load_vae("runs/case0_vae/VAE_config.yml",
                            "runs/case0_vae/UnetVAE.pt", device)

    data = load_fracture_data(DATA, n=2000, seed=1)
    rng = np.random.RandomState(args.seed)
    ref_idx = rng.choice(len(data), args.n_refs, replace=False)
    refs = data[ref_idx].to(device)
    real_fv = (refs > 0.5).float().mean(dim=(1, 2, 3)).cpu().numpy() * 100

    # fixed well layout per reference (shared across both models)
    wells = []
    for i in range(args.n_refs):
        torch.manual_seed(args.seed + i)
        np.random.seed(args.seed + i)
        vm, mk, _, _ = sample_wells_from_image(refs[i:i+1], args.n_wells, device,
                                               frac_ratio=args.frac_ratio)
        wells.append((vm, mk))

    print(f"refs={args.n_refs}  gen/ref={args.n_gen}  wells={args.n_wells}  "
          f"w_cfg={args.w_cfg} w_dps={args.w_dps}  steps={args.num_steps}")
    print(f"real reference fracvol = {real_fv.mean():.1f} +- {real_fv.std():.1f}%\n")
    print(f"{'model':<12}{'frac%':>8}{'bg%':>8}{'overall%':>10}{'gen fracvol%':>16}")
    for name, run in MODELS.items():
        r = eval_model(run, vae, vae_cfg, data, refs, wells, args, device)
        print(f"{name:<12}{r['frac']:>8.1f}{r['bg']:>8.1f}{r['overall']:>10.1f}"
              f"{r['fv_mean']:>11.1f} +- {r['fv_std']:.1f}", flush=True)
        print(f"            pairs frac {r['pf'][0]}/{r['pf'][1]}  bg {r['pb'][0]}/{r['pb'][1]}")


if __name__ == "__main__":
    main()
