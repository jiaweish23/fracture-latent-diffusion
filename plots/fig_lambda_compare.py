"""Four-row comparison of the two hard-data models: lambda_cons=0.1 (main) vs 0 (ablation).

The proper eval showed the consistency loss is what buys fracture satisfaction (77% vs 55%)
AND what inflates density (conditioning adds +6.4 fracvol at lambda=0.1 but only +0.5 at
lambda=0).  This figure shows that trade-off directly:

  row 1  lambda=0.1  unconditional
  row 2  lambda=0.1  conditioned      <- honours the wells, but denser / blobbier
  row 3  lambda=0    unconditional
  row 4  lambda=0    conditioned      <- clean density, but misses more observations

One reference, one well layout, and identical initial noise per column across ALL four
rows, so every difference down a column is the model + conditioning and nothing else.

    python plots/fig_lambda_compare.py --device cuda:0 --n_gen 4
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
from train_ldm_harddata_edm_3d import build_well_inputs_3d
from plots.fig_uncond_vs_cond_report import render, C_HIT, C_MISS, C_OBS

MAIN = "runs/3d_harddata_binfromtudf_w12"
LAM0 = "runs/3d_harddata_binfromtudf_w12_lambda_cons0"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--n_gen", type=int, default=4)
    p.add_argument("--w_cfg", type=float, default=1.0)
    p.add_argument("--w_dps", type=float, default=0.5)
    p.add_argument("--num_steps", type=int, default=32)
    p.add_argument("--n_wells", type=int, default=2)
    p.add_argument("--well_margin", type=int, default=4)
    p.add_argument("--alpha", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--cache", type=str, default=f"{MAIN}/fig_lambda_compare.npz")
    p.add_argument("--from_cache", action="store_true")
    p.add_argument("--save_path", type=str, default=f"{MAIN}/fig_lambda_compare.png")
    args = p.parse_args()
    set_deterministic(True)
    device = args.device

    models = [("lambda_cons=0.1", MAIN), ("lambda_cons=0", LAM0)]

    if args.from_cache:
        z = np.load(args.cache)
        refv, wells, obs_f = z["ref"], z["wells"], z["obs_f"]
        gens = {k: z[k] for k in z.files if k.endswith(("_u", "_c"))}
    else:
        vae, vae_cfg = load_vae("runs/3d_vae_binfromtudf/VAE_config.yml",
                                "runs/3d_vae_binfromtudf/UnetVAE.pt", device, ndim=3)
        st = yaml.safe_load(open(f"{MAIN}/latent_stats.yml"))   # identical across the two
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

        gens = {}
        for tag, run in models:
            ldm, enc = load_ldm_and_encoder(f"{run}/LDM_ema.pt", f"{run}/CondEncoder_ema.pt",
                                            128, [1, 2, 4, 8], 32, 1, 32, device)
            for suff, (wc, wd) in [("_u", (0.0, 0.0)), ("_c", (args.w_cfg, args.w_dps))]:
                torch.manual_seed(args.seed)       # identical initial noise per column
                gens[tag + suff] = generate_conditioned_edm_3d(
                    ldm, enc, vae, vae_cfg, vm, mk, args.n_gen, device, wc, wd,
                    args.num_steps, lm, sd, ls)[:, 0].cpu().numpy()
            del ldm, enc
            torch.cuda.empty_cache()
        np.savez_compressed(args.cache, ref=refv, wells=wells, obs_f=obs_f, **gens)
        print("Cached:", args.cache, flush=True)

    n_gen = next(iter(gens.values())).shape[0]
    ncol = 1 + n_gen
    rows = [("lambda_cons=0.1  unconditional", "lambda_cons=0.1_u", False),
            ("lambda_cons=0.1  conditioned", "lambda_cons=0.1_c", True),
            ("lambda_cons=0  unconditional", "lambda_cons=0_u", False),
            ("lambda_cons=0  conditioned", "lambda_cons=0_c", True)]
    fig = plt.figure(figsize=(3.3 * ncol, 3.5 * len(rows)))

    for i, (lab, key, show_wells) in enumerate(rows):
        g = gens[key]
        ax = fig.add_subplot(len(rows), ncol, i * ncol + 1, projection="3d")
        render(ax, refv, f"reference (real)\nfracvol {100*(refv>0.5).mean():.0f}%   "
                         f"surf {surface_frac(refv > 0.5):.2f}", "#9a9a9a", args.alpha,
               wells, obs_f, [C_OBS] * len(obs_f))
        ax.text2D(-0.12, 0.5, lab + f"\nmean fracvol {100*(g>0.5).mean():.1f}%",
                  transform=ax.transAxes, fontsize=10, rotation=90, va="center",
                  ha="center", fontweight="bold")
        for j in range(n_gen):
            vv = g[j]
            t = f"fracvol {100*(vv>0.5).mean():.0f}%   surf {surface_frac(vv>0.5):.2f}"
            ax = fig.add_subplot(len(rows), ncol, i * ncol + 2 + j, projection="3d")
            if show_wells:
                hit = vv[obs_f[:, 0], obs_f[:, 1], obs_f[:, 2]] > 0.5
                render(ax, vv, f"realization {j+1}   well {100*hit.mean():.0f}%\n{t}",
                       "#2c7fb8", args.alpha, wells, obs_f, np.where(hit, C_HIT, C_MISS))
            else:
                render(ax, vv, f"realization {j+1}\n{t}", "#2c7fb8", args.alpha)

    fig.legend(handles=[Line2D([], [], color="#0570b0", lw=2.4, label="borehole"),
                        Line2D([], [], marker="o", ls="", color=C_OBS,
                               label="fracture observation (reference)"),
                        Line2D([], [], marker="o", ls="", color=C_HIT, label="honoured"),
                        Line2D([], [], marker="o", ls="", color=C_MISS, label="missed")],
               loc="lower center", ncol=4, fontsize=10, frameon=False)
    fig.suptitle(f"Consistency-loss ablation: lambda=0.1 vs lambda=0   "
                 f"(w_cfg={args.w_cfg:g}, w_dps={args.w_dps:g}; identical noise per column)",
                 fontsize=13)
    fig.tight_layout(rect=[0.02, 0.03, 1, 0.96])
    fig.savefig(args.save_path, dpi=140)
    print("Saved:", args.save_path, flush=True)
    for _, key, _ in rows:
        g = gens[key]
        print(f"  {key:22s} mean fracvol {100*(g>0.5).mean():5.1f}%  "
              f"per-gen "+" ".join(f"{100*(v>0.5).mean():.0f}" for v in g), flush=True)


if __name__ == "__main__":
    main()
