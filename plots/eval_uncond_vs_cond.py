"""Does the hard-data conditioning cause the blobs?  Same noise, three conditioning levels.

The 24-realization statistics showed the model satisfies wells by adding VOLUME rather
than by placing sheets (corr(frac_well, fracvol) = +0.561, corr(fracvol, surface_frac)
= -0.923).  eval_cond_causes_blob.py already reported this as aggregate numbers; this
script shows the SAME latent noise carried through three levels so the difference is
attributable to conditioning alone and nothing else:

  row 1  w_cfg=0, w_dps=0     unconditional -- the sampler returns D_u and the context
                              is arithmetically discarded (D_u + w_cfg*(D_c - D_u))
  row 2  w_cfg=1, w_dps=0     conditional, CFG only
  row 3  w_cfg=1, w_dps=0.5   the operating point (CFG + DPS)

Every row is seeded identically before sampling, so column j of all three rows starts
from the same initial x = randn * sigma_max.  Any change down a column is conditioning.

Caveat this cannot remove: w_cfg=0 is the unconditional BRANCH of a model whose weights
were shaped by the consistency loss on the 90% of steps that kept their context.  It is
not a model trained without hard data -- that is the separate lambda_cons=0 run.

    python plots/eval_uncond_vs_cond.py --device cuda:1 --n_gen 4
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from train_ldm import load_vae
from plots.eval_utils import set_deterministic
from plots.eval_harddata_3d import load_ldm_and_encoder, generate_conditioned_edm_3d
from plots.sweep_harddata_3d_binary import surface_frac
from plots.binary_to_planes import reconstruct_binary
from plots.eval_w12_realizations_wells import render, C_HIT, C_MISS, C_OBS
from train_ldm_harddata_edm_3d import build_well_inputs_3d

RUN = "runs/3d_harddata_binfromtudf_w12"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", type=str, default="cuda:1")
    p.add_argument("--n_gen", type=int, default=4)
    p.add_argument("--num_steps", type=int, default=32)
    p.add_argument("--n_wells", type=int, default=2)
    p.add_argument("--well_margin", type=int, default=4)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--alpha", type=float, default=0.18)
    p.add_argument("--min_inliers", type=int, default=150,
                   help="unified plane-fit threshold; 250 dropped visibly-present sheets on "
                        "blobbier volumes (see plots/diag_plane_threshold.py)")
    p.add_argument("--ldm", type=str, default=f"{RUN}/snapshots/LDM_ema_ep500.pt")
    p.add_argument("--cond", type=str, default=f"{RUN}/snapshots/CondEncoder_ema_ep500.pt")
    p.add_argument("--save_path", type=str, default=f"{RUN}/uncond_vs_cond.png")
    p.add_argument("--nondeterministic", action="store_true")
    args = p.parse_args()
    set_deterministic(not args.nondeterministic)
    device = args.device

    vae, vae_cfg = load_vae("runs/3d_vae_binfromtudf/VAE_config.yml",
                            "runs/3d_vae_binfromtudf/UnetVAE.pt", device, ndim=3)
    ldm, enc = load_ldm_and_encoder(args.ldm, args.cond, 128, [1, 2, 4, 8], 32, 1, 32, device)
    st = yaml.safe_load(open(f"{RUN}/latent_stats.yml"))
    lm, sd, ls = st["latent_mean"], st["sigma_data"], tuple(st["latent_shape"])

    data = np.load("data/3D_binary_gt50_5000.npy").astype(np.float32)
    data = (data > 0.5).astype(np.float32)
    idx = int(np.random.RandomState(args.seed).randint(len(data)))
    refv = data[idx]
    ref = torch.from_numpy(refv).reshape(1, 1, 32, 32, 32).to(device)

    torch.manual_seed(args.seed)
    vm, mk = build_well_inputs_3d(ref, args.n_wells, device, beta=1.0,
                                  well_margin=args.well_margin)
    m = mk[0, 0].cpu().numpy() > 0.5
    v = vm[0, 0].cpu().numpy() > 0.5
    wells = np.argwhere(m.any(axis=0))
    obs_f = np.argwhere(m & v)
    print(f"ref idx={idx}  wells={len(wells)}  fracture obs={len(obs_f)}\n", flush=True)

    rows = [(0.0, 0.0, "unconditional\n(w_cfg=0)"),
            (1.0, 0.0, "conditional, CFG only\n(w_cfg=1, w_dps=0)"),
            (1.0, 0.5, "operating point\n(w_cfg=1, w_dps=0.5)")]

    gens, stats = [], []
    for wc, wd, _ in rows:
        torch.manual_seed(args.seed)            # identical initial noise for every row
        g = generate_conditioned_edm_3d(ldm, enc, vae, vae_cfg, vm, mk, args.n_gen,
                                        device, wc, wd, args.num_steps, lm, sd, ls
                                        )[:, 0].cpu().numpy()
        gens.append(g)
        s = []
        for j in range(args.n_gen):
            occ = g[j] > 0.5
            hit = g[j][obs_f[:, 0], obs_f[:, 1], obs_f[:, 2]] > 0.5
            polys, planarity = reconstruct_binary(g[j], min_inliers=args.min_inliers)
            s.append(dict(hit=hit, frac_well=100 * hit.mean(), fracvol=100 * occ.mean(),
                          surf=surface_frac(occ), planes=len(polys), planarity=planarity))
        stats.append(s)

    rp, rpl = reconstruct_binary(refv, min_inliers=args.min_inliers)
    print(f"{'row':<34} {'frac-well':>10} {'fracvol':>9} {'surf':>7} "
          f"{'planes':>7} {'planarity':>10}", flush=True)
    print(f"{'reference (real data)':<34} {100.0:9.1f}% {100*(refv>0.5).mean():8.1f}% "
          f"{surface_frac(refv > 0.5):7.3f} {len(rp):7d} {rpl:10.3f}", flush=True)
    for (wc, wd, lab), s in zip(rows, stats):
        tag = lab.replace("\n", " ")
        print(f"{tag:<34} {np.mean([x['frac_well'] for x in s]):9.1f}% "
              f"{np.mean([x['fracvol'] for x in s]):8.1f}% "
              f"{np.mean([x['surf'] for x in s]):7.3f} "
              f"{np.mean([x['planes'] for x in s]):7.1f} "
              f"{np.mean([x['planarity'] for x in s]):10.3f}", flush=True)

    ncol = 1 + args.n_gen
    fig = plt.figure(figsize=(3.2 * ncol, 3.5 * len(rows)))
    for i, ((wc, wd, lab), g, s) in enumerate(zip(rows, gens, stats)):
        ax = fig.add_subplot(len(rows), ncol, i * ncol + 1, projection="3d")
        render(ax, refv, f"reference\nfracvol {100*(refv>0.5).mean():.0f}%  "
                         f"surf {surface_frac(refv>0.5):.2f}", "#9a9a9a", wells,
               obs_f, C_OBS, alpha=args.alpha)
        ax.text2D(-0.12, 0.5, lab, transform=ax.transAxes, fontsize=11, rotation=90,
                  va="center", ha="center", fontweight="bold")
        for j in range(args.n_gen):
            ax = fig.add_subplot(len(rows), ncol, i * ncol + 2 + j, projection="3d")
            cols = np.where(s[j]["hit"], C_HIT, C_MISS)
            render(ax, g[j], f"frac-well {s[j]['frac_well']:.0f}%   "
                             f"fracvol {s[j]['fracvol']:.0f}%\n"
                             f"surf {s[j]['surf']:.2f}   planes {s[j]['planes']}",
                   "#2c7fb8", wells, obs_f, cols, alpha=args.alpha)

    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=C_OBS,
                               label="fracture observation (reference)"),
                        Line2D([], [], marker="o", ls="", color=C_HIT, label="hit"),
                        Line2D([], [], marker="o", ls="", color=C_MISS, label="miss"),
                        Line2D([], [], color="#0570b0", label="borehole")],
               loc="lower center", ncol=4, fontsize=10, frameon=False)
    fig.suptitle(f"unconditional vs conditional -- identical initial noise per column   "
                 f"{args.num_steps} steps, {args.n_wells} wells   ref idx {idx}", fontsize=13)
    fig.tight_layout(rect=[0.02, 0.04, 1, 0.95])
    fig.savefig(args.save_path, dpi=125)
    print("\nSaved:", args.save_path, flush=True)


if __name__ == "__main__":
    main()
