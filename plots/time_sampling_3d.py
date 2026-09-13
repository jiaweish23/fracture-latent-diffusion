"""Wall-clock timing for 3D sampling, to fill the paper's Table (tab:timing) 3D rows.

Two modes, measured to match how the paper actually samples (deterministic cuDNN, N=32
Heun steps, featured lambda_cons=0 run at its operating point):

  Uncond.        context=None  ->  ONE denoiser eval per Heun sub-step, no DPS.
                 (This is the true unconditional cost. Note: running the sampler with a
                 present context and w_cfg=0 would instead cost TWO evals per sub-step,
                 because CFG evaluates both the conditional and unconditional denoiser.)
  Cond (CFG+DPS) w_cfg=5, w_dps=0.5  ->  CFG (two evals) + per-step DPS back-prop.

Reports min-over-reps total time and per-realization time for each batch size.

    python plots/time_sampling_3d.py --device cuda:0
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from train_ldm import load_vae
from plots.eval_utils import vae_decode, set_deterministic
from plots.eval_harddata_3d import load_ldm_and_encoder, generate_conditioned_edm_3d
from models.dim3.Sampling_EDM import EDMPrecondCond, edm_sample_cfg_dps
from train_ldm_harddata_edm_3d import build_well_inputs_3d

RUN = "runs/3d_harddata_binfromtudf_w12_lambda_cons0"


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
    p.add_argument("--ldm", type=str, default=f"{RUN}/LDM_ema.pt")
    p.add_argument("--cond", type=str, default=f"{RUN}/CondEncoder_ema.pt")
    p.add_argument("--w_cfg", type=float, default=5.0)
    p.add_argument("--w_dps", type=float, default=0.5)
    p.add_argument("--num_steps", type=int, default=32)
    p.add_argument("--batches", type=int, nargs="+", default=[32, 64])
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    set_deterministic(True)
    device = args.device

    vae, vae_cfg = load_vae("runs/3d_vae_binfromtudf/VAE_config.yml",
                            "runs/3d_vae_binfromtudf/UnetVAE.pt", device, ndim=3)
    ldm, enc = load_ldm_and_encoder(args.ldm, args.cond, 128, [1, 2, 4, 8], 32, 1, 32, device)
    st = yaml.safe_load(open(f"{RUN}/latent_stats.yml"))
    lm, sd, ls = st["latent_mean"], st["sigma_data"], tuple(st["latent_shape"])

    # one reference + well layout for the conditioned timing
    data = (np.load("data/3D_binary_gt50_5000.npy") > 0.5).astype(np.float32)
    ref = torch.from_numpy(data[2653]).reshape(1, 1, 32, 32, 32).to(device)
    torch.manual_seed(args.seed)
    vm, mk = build_well_inputs_3d(ref, 2, device, beta=1.0, well_margin=4)

    precond = EDMPrecondCond(ldm, sigma_data=sd).to(device).eval()

    def uncond(n):
        torch.manual_seed(args.seed)
        z = edm_sample_cfg_dps(precond, None, (n, *ls), device,
                               w_cfg=1.0, w_dps=0.0, num_steps=args.num_steps)
        with torch.no_grad():
            vae_decode(vae, vae_cfg, z + lm)

    def cond(n):
        torch.manual_seed(args.seed)
        generate_conditioned_edm_3d(ldm, enc, vae, vae_cfg, vm, mk, n, device,
                                    args.w_cfg, args.w_dps, args.num_steps, lm, sd, ls)

    print(f"3D sampling timing  (deterministic, {args.num_steps} Heun steps, "
          f"w_cfg={args.w_cfg:g}, w_dps={args.w_dps:g}, min of {args.reps} reps)\n", flush=True)
    print(f"{'mode':<16}{'batch':>6}{'total(s)':>10}{'per-realz(ms)':>15}", flush=True)
    for name, fn in (("Uncond.", uncond), ("Cond (CFG+DPS)", cond)):
        fn(2)  # warmup / allocator
        for b in args.batches:
            t = timed(lambda: fn(b), args.reps)
            print(f"{name:<16}{b:>6}{t:>10.2f}{1000*t/b:>15.1f}", flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
