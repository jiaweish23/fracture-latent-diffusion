"""Wall-clock timing for 2D sampling, to make the paper's Table (tab:timing) 2D rows
reproducible (they were previously inherited numbers with no script).

Mirrors plots/time_sampling_3d.py.  Deterministic cuDNN, N=32 Heun steps, featured 2D
hard-data run (case0_harddata_edm_bce) at its operating point (w_cfg=3, w_dps=4).

  Uncond.        context=None  ->  one denoiser eval per Heun sub-step, no DPS.
  Cond (CFG+DPS) w_cfg=3, w_dps=4  ->  CFG (two evals) + per-step DPS back-prop.

    python plots/time_sampling_2d.py --device cuda:0
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from plots.eval_utils import load_vae, load_fracture_data, vae_decode, set_deterministic
from plots.eval_harddata import (load_ldm_and_encoder, sample_wells_from_image,
                                 generate_conditioned_edm)
from models.dim2.Sampling_EDM import EDMPrecondCond, edm_sample_cfg_dps

RUN = "runs/case0_harddata_edm_bce"


def timed(fn, reps):
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return min(ts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--vae_config", type=str, default="runs/case0_vae/VAE_config.yml")
    p.add_argument("--vae_ckpt", type=str, default="runs/case0_vae/UnetVAE.pt")
    p.add_argument("--ldm", type=str, default=f"{RUN}/LDM_ema.pt")
    p.add_argument("--cond", type=str, default=f"{RUN}/CondEncoder_ema.pt")
    p.add_argument("--latent_stats", type=str, default=f"{RUN}/latent_stats.yml")
    p.add_argument("--data", type=str,
                   default="data/fractures_(30_to_60)_(128_128)_10000.npy")
    p.add_argument("--w_cfg", type=float, default=3.0)
    p.add_argument("--w_dps", type=float, default=4.0)
    p.add_argument("--num_steps", type=int, default=32)
    p.add_argument("--n_wells", type=int, default=9)
    p.add_argument("--frac_ratio", type=float, default=0.5)
    p.add_argument("--batches", type=int, nargs="+", default=[100, 200])
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    set_deterministic(True)
    device = args.device

    vae, vae_cfg = load_vae(args.vae_config, args.vae_ckpt, device)
    ldm, enc = load_ldm_and_encoder(args.ldm, args.cond, [1, 2, 4], 32, 1, device)
    st = yaml.safe_load(open(args.latent_stats))
    lm, sd, ls = st["latent_mean"], st["sigma_data"], tuple(st["latent_shape"])

    # one reference + well layout for the conditioned timing
    ref = load_fracture_data(args.data, n=1, seed=args.seed)[0:1].to(device)
    torch.manual_seed(args.seed)
    vm, mk, _, _ = sample_wells_from_image(ref, args.n_wells, device,
                                           frac_ratio=args.frac_ratio)

    precond = EDMPrecondCond(ldm, sigma_data=sd).to(device).eval()

    def uncond(n):
        torch.manual_seed(args.seed)
        z = edm_sample_cfg_dps(precond, None, (n, *ls), device,
                               w_cfg=1.0, w_dps=0.0, num_steps=args.num_steps)
        with torch.no_grad():
            vae_decode(vae, vae_cfg, z + lm)

    def cond(n):
        torch.manual_seed(args.seed)
        generate_conditioned_edm(ldm, enc, vae, vae_cfg, vm, mk, n, device,
                                 args.w_cfg, args.w_dps, args.num_steps, lm, sd, ls)

    print(f"2D sampling timing  (deterministic, {args.num_steps} Heun steps, "
          f"w_cfg={args.w_cfg:g}, w_dps={args.w_dps:g}, min of {args.reps} reps)\n", flush=True)
    print(f"{'mode':<16}{'batch':>6}{'total(s)':>10}{'per-realz(ms)':>15}", flush=True)
    for name, fn in (("Uncond.", uncond), ("Cond (CFG+DPS)", cond)):
        fn(4)  # warmup / allocator
        for b in args.batches:
            t = timed(lambda: fn(b), args.reps)
            print(f"{name:<16}{b:>6}{t:>10.2f}{1000*t/b:>15.1f}", flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
