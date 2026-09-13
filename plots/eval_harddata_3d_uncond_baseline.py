"""Unconditional baseline for the 3D hard-data satisfaction number.

Mirrors eval_harddata_3d_table.py EXACTLY (same featured model, same 10 references, same
vertical-borehole observations built by build_well_inputs_3d), but the volumes are generated
UNCONDITIONALLY (blank context, context=None) instead of conditioned on the wells. Scoring
each unconditional volume against a reference's borehole observations gives the "chance"
satisfaction a network reaches with no conditioning -- the contrast for the 85.7% conditioned
number, replacing the deleted uncond-vs-cond figure.

    python plots/eval_harddata_3d_uncond_baseline.py --device cuda:0 --n_refs 10 --n_gen 10
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from train_ldm import load_vae
from plots.eval_harddata_3d import load_ldm_and_encoder
from plots.eval_utils import vae_decode, set_deterministic
from train_ldm_harddata_edm_3d import build_well_inputs_3d
from models.dim3.Sampling_EDM import EDMPrecondCond, edm_sample_cfg_dps

RUN = "runs/3d_harddata_binfromtudf_w12_lambda_cons0"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--ldm", default=f"{RUN}/LDM_ema.pt")
    p.add_argument("--cond", default=f"{RUN}/CondEncoder_ema.pt")
    p.add_argument("--n_wells", type=int, default=2)
    p.add_argument("--well_margin", type=int, default=4)
    p.add_argument("--n_refs", type=int, default=10)
    p.add_argument("--n_gen", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data", default="data/3D_binary_gt50_5000.npy")
    p.add_argument("--held_start", type=int, default=0,
                   help="restrict reference sampling to indices >= this offset (use 5000 with the "
                        "full 10000-volume file to draw references only from the held-out val half).")
    args = p.parse_args()
    set_deterministic(True)
    device = args.device

    vae, vae_cfg = load_vae("runs/3d_vae_binfromtudf/VAE_config.yml",
                            "runs/3d_vae_binfromtudf/UnetVAE.pt", device, ndim=3)
    ldm, enc = load_ldm_and_encoder(args.ldm, args.cond, 128, [1, 2, 4, 8], 32, 1, 32, device)
    st = yaml.safe_load(open(f"{RUN}/latent_stats.yml"))
    lm, sd, ls = st["latent_mean"], st["sigma_data"], tuple(st["latent_shape"])
    pre = EDMPrecondCond(ldm, sigma_data=sd).to(device).eval()

    data = (np.load(args.data).astype(np.float32) > 0.5).astype(np.float32)
    ridx = np.random.RandomState(args.seed).choice(
        np.arange(args.held_start, len(data)), args.n_refs, replace=False)

    f_match = f_total = m_match = m_total = 0
    fvols = []
    for r in ridx:
        ref = torch.from_numpy(data[int(r)]).reshape(1, 1, 32, 32, 32).to(device)
        torch.manual_seed(args.seed + int(r))
        vm, mk = build_well_inputs_3d(ref, args.n_wells, device, beta=1.0,
                                      well_margin=args.well_margin)
        m = mk[0, 0].cpu().numpy() > 0.5
        v = vm[0, 0].cpu().numpy() > 0.5
        obs_f = np.argwhere(m & v)
        obs_m = np.argwhere(m & ~v)

        # UNCONDITIONAL generation (context=None) -- volumes never see the wells
        torch.manual_seed(args.seed + int(r))
        z = edm_sample_cfg_dps(pre, None, (args.n_gen, *ls), device,
                               w_cfg=1.0, w_dps=0.0, num_steps=32)
        with torch.no_grad():
            gen = vae_decode(vae, vae_cfg, z + lm)[:, 0].cpu().numpy()

        for k in range(len(gen)):
            g = gen[k]
            f_match += int((g[obs_f[:, 0], obs_f[:, 1], obs_f[:, 2]] > 0.5).sum())
            f_total += len(obs_f)
            m_match += int((g[obs_m[:, 0], obs_m[:, 1], obs_m[:, 2]] <= 0.5).sum())
            m_total += len(obs_m)
            fvols.append(100.0 * (g > 0.5).mean())
        print(f"ref {int(r):5d}  {len(obs_f):3d} frac / {len(obs_m):3d} matrix obs  done", flush=True)

    fvols = np.array(fvols)
    print(f"\nUNCONDITIONAL baseline: {args.n_refs} refs x {args.n_gen} gen = "
          f"{args.n_refs*args.n_gen} volumes  (context=None, scored against the same boreholes)\n")
    print(f"  Fracture wells  {f_match:6d}/{f_total:<6d}  {100.0*f_match/f_total:5.1f}%")
    print(f"  Matrix   wells  {m_match:6d}/{m_total:<6d}  {100.0*m_match/m_total:5.1f}%")
    print(f"  Overall         {f_match+m_match:6d}/{f_total+m_total:<6d}  "
          f"{100.0*(f_match+m_match)/(f_total+m_total):5.1f}%")
    print(f"  gen fracvol     {fvols.mean():.1f} +/- {fvols.std():.1f} %")


if __name__ == "__main__":
    main()
