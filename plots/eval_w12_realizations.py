"""Realization quality for the w12 (1-2 well, margin=4) binary hard-data LDM.

Two rows = two operating points at the SAME reference + well layout (2 wells, margin=4):
  row 0: w_cfg=1, w_dps=4  (density-honest: fracvol ~28% near training 25%)
  row 1: w_cfg=3, w_dps=0  (max satisfaction: frac ~88% but over-dense ~38%)
Each row: reference | gen1 | gen2 | ...  drawn as ParaView-threshold voxels.

    python plots/eval_w12_realizations.py --device cuda:0 --n_gen 3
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
OP = [dict(w_cfg=1.0, w_dps=4.0, tag="w_cfg=1 w_dps=4  (density-honest)", face="#2c7fb8"),
      dict(w_cfg=3.0, w_dps=0.0, tag="w_cfg=3 w_dps=0  (max satisfaction)", face="#b8562c")]


def render(ax, vol, title, face, level=0.5, wells=None):
    ax.voxels(vol > level, facecolors=face, alpha=1.0, shade=True)
    if wells is not None:
        D = vol.shape[0]
        for (h, w) in wells:
            ax.plot([w, w], [h, h], [0, D], color="#222", lw=1.0, alpha=0.8)
    ax.set_xlim(0, 32); ax.set_ylim(0, 32); ax.set_zlim(0, 32)
    ax.set_box_aspect((1, 1, 1))
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([]); ax.grid(False)
    ax.view_init(elev=22, azim=-60)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--n_gen", type=int, default=3)
    p.add_argument("--n_wells", type=int, default=2)
    p.add_argument("--well_margin", type=int, default=4)
    p.add_argument("--num_steps", type=int, default=32)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--save_path", type=str, default=f"{RUN}/w12_realizations.png")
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
    idx = int(np.random.RandomState(args.seed).randint(len(data)))
    ref = torch.from_numpy(data[idx]).reshape(1, 1, 32, 32, 32).to(device)
    ref_fv = 100.0 * (data > 0.5).mean()

    torch.manual_seed(args.seed)
    vm, mk = build_well_inputs_3d(ref, args.n_wells, device, beta=1.0,
                                  well_margin=args.well_margin)
    wells = np.argwhere(mk[0, 0].cpu().numpy().any(axis=0))

    ncol = 1 + args.n_gen
    fig = plt.figure(figsize=(3.1 * ncol, 3.1 * len(OP)))
    for r, op in enumerate(OP):
        torch.manual_seed(args.seed)
        gen = generate_conditioned_edm_3d(ldm, enc, vae, vae_cfg, vm, mk, args.n_gen,
                                          device, op["w_cfg"], op["w_dps"],
                                          args.num_steps, lm, sd, ls)[:, 0].cpu().numpy()
        gfv = [100.0 * (g > 0.5).mean() for g in gen]
        print(f"{op['tag']}: ref idx={idx} fv={ref_fv:.1f}%  gen fv={np.mean(gfv):.1f}%",
              flush=True)
        ax = fig.add_subplot(len(OP), ncol, r * ncol + 1, projection="3d")
        render(ax, ref[0, 0].cpu().numpy(), f"reference  {ref_fv:.0f}%", "#606060", wells=wells)
        ax.text2D(-0.18, 0.5, op["tag"], rotation=90, va="center", ha="center",
                  transform=ax.transAxes, fontsize=9, fontweight="bold")
        for j in range(args.n_gen):
            ax = fig.add_subplot(len(OP), ncol, r * ncol + 2 + j, projection="3d")
            render(ax, gen[j], f"gen {j+1}  {gfv[j]:.0f}%", op["face"], wells=wells)

    fig.suptitle(f"w12 (1-2 well training, margin=4) realizations  "
                 f"{args.n_wells} wells, {args.num_steps} steps  "
                 f"(ParaView threshold > 0.5)", fontsize=11)
    fig.tight_layout(rect=[0.02, 0, 1, 0.96])
    Path(args.save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.save_path, dpi=125)
    print("Saved:", args.save_path)


if __name__ == "__main__":
    main()
