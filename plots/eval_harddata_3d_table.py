"""Paper-grade 3D hard-data satisfaction table (multi-reference).

The single-reference pool in select_realizations_3d.py is right for the FIGURE (its
selected subset and its reported pool come from one batch), but a single reference is a
weak basis for the headline number: 3D fracture-well satisfaction has real spread across
references (~+-10%), so one reference can be lucky or unlucky.  This script therefore pools
voxel-pairs over n_refs references x n_gen realizations, mirroring the 2D table
(tab:hd_satisfaction), and reports fracture-well and matrix-well satisfaction separately.

Satisfaction definitions are identical to select_realizations_3d.py:
  obs_f = well cells that are FRACTURE in the reference  (m & v)     -> match if gen  > 0.5
  obs_m = well cells that are MATRIX   in the reference  (m & ~v)    -> match if gen <= 0.5
so the numbers here are directly comparable to the cached figure pool.

Defaults point at the FEATURED lambda_cons=0 3D run at its operating point (w_cfg=5,
w_dps=0.5), NOT the lambda=0.1 ablation that several other 3D scripts hard-code.

    python plots/eval_harddata_3d_table.py --device cuda:0 --n_refs 10 --n_gen 10
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from train_ldm import load_vae
from plots.eval_utils import set_deterministic
from plots.eval_harddata_3d import load_ldm_and_encoder, generate_conditioned_edm_3d
from plots.sweep_harddata_3d_binary import surface_frac

from train_ldm_harddata_edm_3d import build_well_inputs_3d

RUN = "runs/3d_harddata_binfromtudf_w12_lambda_cons0"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--ldm", type=str, default=f"{RUN}/LDM_ema.pt")
    p.add_argument("--cond", type=str, default=f"{RUN}/CondEncoder_ema.pt")
    p.add_argument("--w_cfg", type=float, default=5.0)
    p.add_argument("--w_dps", type=float, default=0.5)
    p.add_argument("--num_steps", type=int, default=32)
    p.add_argument("--n_wells", type=int, default=2)
    p.add_argument("--well_margin", type=int, default=4)
    p.add_argument("--n_refs", type=int, default=10)
    p.add_argument("--n_gen", type=int, default=10, help="realizations per reference")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data", type=str, default="data/3D_binary_gt50_5000.npy")
    p.add_argument("--held_start", type=int, default=0,
                   help="restrict reference sampling to indices >= this offset (use 5000 with the "
                        "full 10000-volume file to draw references only from the held-out val half).")
    p.add_argument("--out_dir", type=str, default=f"{RUN}/harddata_table")
    args = p.parse_args()
    set_deterministic(True)
    device = args.device
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    vae, vae_cfg = load_vae("runs/3d_vae_binfromtudf/VAE_config.yml",
                            "runs/3d_vae_binfromtudf/UnetVAE.pt", device, ndim=3)
    ldm, enc = load_ldm_and_encoder(args.ldm, args.cond, 128, [1, 2, 4, 8], 32, 1, 32, device)
    st = yaml.safe_load(open(f"{RUN}/latent_stats.yml"))
    lm, sd, ls = st["latent_mean"], st["sigma_data"], tuple(st["latent_shape"])

    data = np.load(args.data).astype(np.float32)
    data = (data > 0.5).astype(np.float32)
    ridx = np.random.RandomState(args.seed).choice(
        np.arange(args.held_start, len(data)), args.n_refs, replace=False)

    # pooled voxel-pair counters (mirrors the 2D matches/total table)
    f_match = f_total = m_match = m_total = 0
    per_sat_f, per_sat_m, per_fvol = [], [], []
    rows = []

    for r in ridx:
        refv = data[int(r)]
        ref = torch.from_numpy(refv).reshape(1, 1, 32, 32, 32).to(device)
        torch.manual_seed(args.seed + int(r))
        vm, mk = build_well_inputs_3d(ref, args.n_wells, device, beta=1.0,
                                      well_margin=args.well_margin)
        m = mk[0, 0].cpu().numpy() > 0.5
        v = vm[0, 0].cpu().numpy() > 0.5
        obs_f = np.argwhere(m & v)          # fracture observations
        obs_m = np.argwhere(m & ~v)         # matrix observations

        torch.manual_seed(args.seed + int(r))
        gen = generate_conditioned_edm_3d(ldm, enc, vae, vae_cfg, vm, mk, args.n_gen,
                                          device, args.w_cfg, args.w_dps, args.num_steps,
                                          lm, sd, ls)[:, 0].cpu().numpy()

        for k in range(len(gen)):
            g = gen[k]
            hit_f = (g[obs_f[:, 0], obs_f[:, 1], obs_f[:, 2]] > 0.5)
            hit_m = (g[obs_m[:, 0], obs_m[:, 1], obs_m[:, 2]] <= 0.5)
            f_match += int(hit_f.sum()); f_total += len(obs_f)
            m_match += int(hit_m.sum()); m_total += len(obs_m)
            sf = 100.0 * hit_f.mean(); sm = 100.0 * hit_m.mean()
            fv = 100.0 * (g > 0.5).mean()
            per_sat_f.append(sf); per_sat_m.append(sm); per_fvol.append(fv)
            rows.append([int(r), k, len(obs_f), len(obs_m), sf, sm, fv])
        print(f"ref {int(r):5d}  {len(obs_f):3d} frac / {len(obs_m):3d} matrix obs  "
              f"x {args.n_gen} gen  done", flush=True)

    with open(out / "harddata_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ref_idx", "gen_k", "n_frac_obs", "n_matrix_obs",
                    "sat_frac_pct", "sat_matrix_pct", "fracvol_pct"])
        w.writerows(rows)

    per_sat_f = np.array(per_sat_f); per_sat_m = np.array(per_sat_m)
    per_fvol = np.array(per_fvol)
    o_match, o_total = f_match + m_match, f_total + m_total

    print(f"\n{args.n_refs} references x {args.n_gen} realizations = {len(rows)} realizations"
          f"   (w_cfg={args.w_cfg:g}, w_dps={args.w_dps:g}, {args.num_steps} steps)\n",
          flush=True)
    print("pooled voxel-pairs (this is the table):", flush=True)
    print(f"  Fracture wells  {f_match:6d}/{f_total:<6d}  {100.0*f_match/f_total:5.1f}%",
          flush=True)
    print(f"  Matrix   wells  {m_match:6d}/{m_total:<6d}  {100.0*m_match/m_total:5.1f}%",
          flush=True)
    print(f"  Overall         {o_match:6d}/{o_total:<6d}  {100.0*o_match/o_total:5.1f}%",
          flush=True)
    print(f"\nper-realization mean +/- std (for the prose):", flush=True)
    print(f"  fracture satisfaction  {per_sat_f.mean():5.1f} +/- {per_sat_f.std():4.1f} %",
          flush=True)
    print(f"  matrix   satisfaction  {per_sat_m.mean():5.1f} +/- {per_sat_m.std():4.1f} %",
          flush=True)
    print(f"  fracvol                {per_fvol.mean():5.1f} +/- {per_fvol.std():4.1f} %",
          flush=True)
    print(f"\nWrote {out}/harddata_table.csv", flush=True)


if __name__ == "__main__":
    main()
