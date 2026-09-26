"""Generate a pool of hard-data-conditioned realizations, rank them, and cache a selected
subset for the paper figures -- so qualitative selection and quantitative reporting come
from the SAME batch.

Figure convention (see the discussion in the thread): a realization *display* figure may
show a few representative samples, but every reported number (satisfaction, density, ...)
must come from the un-selected full pool.  This script does both in one pass:

  * generates --n_pool conditioned realizations from ONE reference + ONE well layout
  * prints the full-pool mean +/- std of fracture / matrix satisfaction, fracvol, surf
    -- THIS is the honest number to quote; it is computed over every sample, no picking
  * ranks the pool by fracture-observation satisfaction (tie-break: surf, i.e. thin sheets)
    and writes the top --n_select to a cache that fig_uncond_vs_cond_report.py --from_cache
    and fig_uncond_vs_cond_planes.py read directly

The unconditional partner of each kept sample travels with it (same initial noise, same
column) so the comparison figure keeps its "identical noise per column" property.

    python plots/select_realizations_3d.py --device cuda:0 \
        --ldm  runs/3d_harddata_binfromtudf_w12_lambda_cons0/LDM_ema.pt \
        --cond runs/3d_harddata_binfromtudf_w12_lambda_cons0/CondEncoder_ema.pt \
        --w_cfg 5 --w_dps 0.5 --n_pool 32 --n_select 6

Then render (no GPU, no re-sampling):
    python plots/fig_uncond_vs_cond_report.py --from_cache --cache <the .npz below>
    python plots/fig_uncond_vs_cond_planes.py            --cache <the .npz below>
"""
import argparse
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


def gen_row(ldm, enc, vae, vae_cfg, vm, mk, n, device, wc, wd, steps,
            lm, sd, ls, seed, batch):
    """n realizations reseeded once to `seed`, drawn in chunks of `batch` so a large pool
    fits in memory.  The RNG stream continues across chunks, so calling this twice with the
    same seed (once for uncond, once for cond) noise-pairs sample j between the two rows."""
    torch.manual_seed(seed)
    out, done = [], 0
    while done < n:
        b = min(batch, n - done)
        out.append(generate_conditioned_edm_3d(ldm, enc, vae, vae_cfg, vm, mk, b, device,
                                               wc, wd, steps, lm, sd, ls)[:, 0].cpu().numpy())
        done += b
    return np.concatenate(out, 0)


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
    p.add_argument("--n_pool", type=int, default=32, help="samples generated + reported over")
    p.add_argument("--n_select", type=int, default=6, help="top samples cached for the figure")
    p.add_argument("--gen_batch", type=int, default=8)
    p.add_argument("--select", choices=["rank", "density", "pick"], default="rank",
                   help="how to choose the cached subset for the qualitative figure: "
                        "'rank' = top by fracture-satisfaction then surf (default); "
                        "'density' = spread evenly over fracture volume among candidates "
                        "with satisfaction >= --honor_min; "
                        "'pick' = use exactly the pool indices given in --pick.")
    p.add_argument("--honor_min", type=float, default=0.0,
                   help="min fracture-well satisfaction (%%) a sample must reach to be a "
                        "candidate for --select density (default 0 = no filter).")
    p.add_argument("--pick", type=int, nargs="+", default=None,
                   help="pool indices to cache, in the column order given (for --select pick). "
                        "Indices refer to the printed 'pool#' ids.")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--ref_idx", type=int, default=None,
                   help="use this reference volume index (default: random pick from --seed). "
                        "Choosing a representative reference for the qualitative figure is fine "
                        "because the reported number lives in the multi-ref table, not here.")
    p.add_argument("--data", type=str, default="data/3D_binary_gt50_5000.npy")
    p.add_argument("--held_start", type=int, default=0,
                   help="restrict the random reference pick to indices >= this offset "
                        "(use 5000 with the full 10000-volume file to draw the reference "
                        "only from the held-out validation half). Ignored if --ref_idx is set.")
    p.add_argument("--cache", type=str, default=f"{RUN}/fig_selected.npz")
    args = p.parse_args()
    set_deterministic(True)
    device = args.device

    vae, vae_cfg = load_vae("runs/3d_vae_binfromtudf/VAE_config.yml",
                            "runs/3d_vae_binfromtudf/UnetVAE.pt", device, ndim=3)
    ldm, enc = load_ldm_and_encoder(args.ldm, args.cond, 128, [1, 2, 4, 8], 32, 1, 32, device)
    st = yaml.safe_load(open(f"{RUN}/latent_stats.yml"))
    lm, sd, ls = st["latent_mean"], st["sigma_data"], tuple(st["latent_shape"])

    data = np.load(args.data).astype(np.float32)
    data = (data > 0.5).astype(np.float32)
    idx = args.ref_idx if args.ref_idx is not None \
        else int(np.random.RandomState(args.seed).randint(args.held_start, len(data)))
    refv = data[idx]
    ref = torch.from_numpy(refv).reshape(1, 1, 32, 32, 32).to(device)

    torch.manual_seed(args.seed)
    vm, mk = build_well_inputs_3d(ref, args.n_wells, device, beta=1.0,
                                  well_margin=args.well_margin)
    m = mk[0, 0].cpu().numpy() > 0.5
    v = vm[0, 0].cpu().numpy() > 0.5
    wells = np.argwhere(m.any(axis=0))
    obs_f = np.argwhere(m & v)          # well cells that are fracture in the reference
    obs_m = np.argwhere(m & ~v)         # well cells that are matrix in the reference
    print(f"ref idx={idx}   {len(wells)} wells, {len(obs_f)} fracture / {len(obs_m)} "
          f"matrix observations\n", flush=True)

    uncond = gen_row(ldm, enc, vae, vae_cfg, vm, mk, args.n_pool, device, 0.0, 0.0,
                     args.num_steps, lm, sd, ls, args.seed, args.gen_batch)
    cond = gen_row(ldm, enc, vae, vae_cfg, vm, mk, args.n_pool, device, args.w_cfg,
                   args.w_dps, args.num_steps, lm, sd, ls, args.seed, args.gen_batch)

    # Per-sample metrics on the conditioned pool.
    sat_f = np.array([100.0 * (v[obs_f[:, 0], obs_f[:, 1], obs_f[:, 2]] > 0.5).mean()
                      for v in cond])
    sat_m = np.array([100.0 * (cond[k][obs_m[:, 0], obs_m[:, 1], obs_m[:, 2]] <= 0.5).mean()
                      for k in range(len(cond))])
    fvol = np.array([100.0 * (v > 0.5).mean() for v in cond])
    surf = np.array([surface_frac(v > 0.5) for v in cond])

    # Rank: satisfaction first, thin sheets (high surf) as tie-break.  Both "high is better",
    # so sort by a lexicographic key without mixing their units into one arbitrary score.
    order = sorted(range(len(cond)), key=lambda k: (sat_f[k], surf[k]), reverse=True)

    # Which samples go INTO THE FIGURE (display only; every reported number still comes from
    # the full pool below).  Three modes -- see --select.
    if args.select == "pick":
        if not args.pick:
            raise SystemExit("--select pick requires --pick i j k ... (pool indices)")
        bad = [k for k in args.pick if k < 0 or k >= len(cond)]
        if bad:
            raise SystemExit(f"--pick indices out of range 0..{len(cond)-1}: {bad}")
        keep = list(args.pick)                       # user's exact order = column order
    elif args.select == "density":
        cand = [k for k in range(len(cond)) if sat_f[k] >= args.honor_min]
        if len(cand) < args.n_select:
            print(f"WARNING: only {len(cand)} samples with satisfaction >= {args.honor_min}%; "
                  f"lowering the bar to fill {args.n_select} columns.", flush=True)
            cand = sorted(range(len(cond)), key=lambda k: -sat_f[k])[:max(args.n_select, len(cand))]
        cand = sorted(cand, key=lambda k: fvol[k])   # by fracture volume, low -> high
        used, keep = set(), []                       # evenly spread over the volume range
        for q in np.linspace(0, 1, args.n_select):
            i = int(round(q * (len(cand) - 1)))
            while i in used:
                i = (i + 1) % len(cand)
            used.add(i); keep.append(cand[i])
        keep = sorted(keep, key=lambda k: fvol[k])   # ascending-density columns
    else:  # rank (default, original behaviour)
        keep = order[:args.n_select]

    print("full pool (report these, computed over ALL {} samples, no selection):".format(
        args.n_pool), flush=True)
    print(f"  fracture satisfaction  {sat_f.mean():5.1f} +/- {sat_f.std():4.1f} %", flush=True)
    print(f"  matrix   satisfaction  {sat_m.mean():5.1f} +/- {sat_m.std():4.1f} %", flush=True)
    print(f"  fracvol                {fvol.mean():5.1f} +/- {fvol.std():4.1f} %", flush=True)
    print(f"  surf                   {surf.mean():5.2f} +/- {surf.std():4.2f}", flush=True)
    print(f"  reference: fracvol {100*(refv>0.5).mean():.1f}%  surf "
          f"{surface_frac(refv>0.5):.2f}\n", flush=True)

    print(f"ranked pool (fracture-sat, then surf); --select {args.select} "
          f"marks the {args.n_select} in the figure:", flush=True)
    print("  rank  pool#   frac-sat  matrix-sat   fracvol    surf   selected", flush=True)
    sel = set(keep)
    for r, k in enumerate(order):
        print(f"  {r+1:4d}  {k:4d}   {sat_f[k]:6.1f}%   {sat_m[k]:7.1f}%   "
              f"{fvol[k]:6.1f}%   {surf[k]:5.2f}   {'  <--' if k in sel else ''}", flush=True)

    print(f"\nfigure columns ({args.select}), in order:", flush=True)
    for r, k in enumerate(keep):
        print(f"  col{r+1}  pool#{k:<3d} fracvol {fvol[k]:4.1f}%  frac-sat {sat_f[k]:5.1f}%",
              flush=True)

    keep = np.array(keep)
    np.savez_compressed(args.cache, ref=refv, uncond=uncond[keep], cond=cond[keep],
                        wells=wells, obs_f=obs_f, ref_idx=idx,
                        w_cfg=args.w_cfg, w_dps=args.w_dps,
                        pool_cond=cond, pool_uncond=uncond, pool_obs_m=obs_m,
                        pool_sat_f=sat_f, pool_sat_m=sat_m, pool_fvol=fvol,
                        pool_surf=surf, keep_idx=keep)
    print(f"\nCached: {args.cache}", flush=True)
    print("  selected subset -> keys 'cond'/'uncond' (for the figure scripts)", flush=True)
    print("  full pool + per-sample metrics -> keys 'pool_*' (for the quantitative claim)",
          flush=True)


if __name__ == "__main__":
    main()
