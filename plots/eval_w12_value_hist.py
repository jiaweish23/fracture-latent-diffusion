"""Distribution of raw decoded voxel VALUES (pre-threshold) for w12 realizations.

The decoder ends in a sigmoid, so values live in [0,1].  A clean binary generator
puts nearly all mass at ~0 and ~1 (like the reference).  Mass piled in the middle
(0.2-0.8) is the "mushy" signature that thickens/blurs thin fracture sheets after
the >0.5 threshold.  We compare reference (true 0/1) vs w12 at both operating points.

    python plots/eval_w12_value_hist.py --device cuda:0 --n_gen 8
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from train_ldm import load_vae
from plots.eval_harddata_3d import load_ldm_and_encoder, generate_conditioned_edm_3d
from train_ldm_harddata_edm_3d import build_well_inputs_3d

RUN = "runs/3d_harddata_binfromtudf_w12"
OP = [dict(w_cfg=1.0, w_dps=4.0, tag="w_cfg=1 w_dps=4", c="#2c7fb8"),
      dict(w_cfg=3.0, w_dps=0.0, tag="w_cfg=3 w_dps=0", c="#b8562c")]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--n_gen", type=int, default=8)
    p.add_argument("--n_wells", type=int, default=2)
    p.add_argument("--well_margin", type=int, default=4)
    p.add_argument("--num_steps", type=int, default=32)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--save_path", type=str, default=f"{RUN}/w12_value_hist.png")
    args = p.parse_args()
    device = args.device

    vae, vae_cfg = load_vae("runs/3d_vae_binfromtudf/VAE_config.yml",
                            "runs/3d_vae_binfromtudf/UnetVAE.pt", device, ndim=3)
    ldm, enc = load_ldm_and_encoder(f"{RUN}/LDM_ema.pt", f"{RUN}/CondEncoder_ema.pt",
                                    128, [1, 2, 4, 8], 32, 1, 32, device)
    st = yaml.safe_load(open(f"{RUN}/latent_stats.yml"))
    lm, sd, ls = st["latent_mean"], st["sigma_data"], tuple(st["latent_shape"])

    data = np.load("data/3D_binary_gt50_5000.npy").astype(np.float32)
    data = (data > 0.5).astype(np.float32)
    rs = np.random.RandomState(args.seed)
    idx = int(rs.randint(len(data)))
    ref = torch.from_numpy(data[idx]).reshape(1, 1, 32, 32, 32).to(device)
    ref_vals = data[rs.choice(len(data), args.n_gen, replace=False)].ravel()

    torch.manual_seed(args.seed)
    vm, mk = build_well_inputs_3d(ref, args.n_wells, device, beta=1.0,
                                  well_margin=args.well_margin)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    bins = np.linspace(0, 1, 51)

    # reference (true binary)
    axes[0].hist(ref_vals, bins=bins, color="#606060", log=True)
    axes[0].set_title(f"reference (true 0/1)  frac={100*ref_vals.mean():.1f}%", fontsize=10)

    for k, op in enumerate(OP):
        torch.manual_seed(args.seed)
        gen = generate_conditioned_edm_3d(ldm, enc, vae, vae_cfg, vm, mk, args.n_gen,
                                          device, op["w_cfg"], op["w_dps"],
                                          args.num_steps, lm, sd, ls)[:, 0].cpu().numpy().ravel()
        mid = 100.0 * ((gen > 0.2) & (gen < 0.8)).mean()   # mushy-middle fraction
        frac = 100.0 * (gen > 0.5).mean()
        print(f"{op['tag']}: frac(>0.5)={frac:.1f}%  mushy(0.2-0.8)={mid:.2f}%  "
              f"mean={gen.mean():.3f}", flush=True)
        ax = axes[k + 1]
        ax.hist(gen, bins=bins, color=op["c"], log=True)
        ax.set_title(f"{op['tag']}\nfrac(>0.5)={frac:.1f}%  mushy(0.2-0.8)={mid:.2f}%",
                     fontsize=10)

    for ax in axes:
        ax.set_xlabel("decoded voxel value"); ax.set_ylabel("count (log)")
        ax.axvline(0.5, color="k", ls="--", lw=0.8, alpha=0.6)
    fig.suptitle(f"w12 decoded-value distribution ({args.n_gen} vols, {args.n_wells} wells, "
                 f"{args.num_steps} steps)  -- log-y", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    Path(args.save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.save_path, dpi=125)
    print("Saved:", args.save_path)


if __name__ == "__main__":
    main()
