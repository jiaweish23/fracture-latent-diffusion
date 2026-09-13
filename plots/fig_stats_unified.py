"""Figure 3 (statistics), rebuilt with the SAME featured binary models as Figure 2.

Purely UNCONDITIONAL comparison of held-out VALIDATION data vs LDM samples, on the
three PoreSpy metrics used in the paper: porosity, two-point correlation, chord-length
CDF.  The real reference is held out (unseen by the LDM) so the comparison measures
generalization, not memorization of the training set.

Unified models (blank context, unconditional):
  2D : runs/case0_harddata_edm_bce            (lambda=0.1)  val val_fractures_(30_to_60)...(2000)
  3D : runs/3d_harddata_binfromtudf_w12_lambda_cons0 (lambda=0)  real 3D_binary_gt50_10000[5000:]
run exactly as in fig_uncond_grid.py (context=None -> pure unconditional EDM sampling).

Layout: 2 rows (2D, 3D) x 3 cols (porosity box, two-point correlation, chord CDF).

    python plots/fig_stats_unified.py --device cuda:0 --n_gen 2000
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
import porespy as ps

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from plots.eval_utils import load_vae as load_vae2d, vae_decode, set_deterministic, load_fracture_data
from plots.eval_harddata import load_ldm_and_encoder as load2d
from models.dim2.Sampling_EDM import EDMPrecondCond as Pre2d, edm_sample_cfg_dps as sample2d
from train_ldm import load_vae as load_vae3d
from plots.eval_harddata_3d import load_ldm_and_encoder as load3d
from models.dim3.Sampling_EDM import EDMPrecondCond as Pre3d, edm_sample_cfg_dps as sample3d

RUN2D = "runs/case0_harddata_edm_bce"
RUN3D = "runs/3d_harddata_binfromtudf_w12_lambda_cons0"
# REAL reference = held-out VALIDATION (not training data), so the comparison
# measures generalization rather than memorization. 2D uses a disjoint 2000-image
# val set; 3D uses the last 5000 of the 10000-volume set (the LDM trained on the
# first 5000, so this half is unseen). See README data-provenance table.
VAL2D = "data/val/val_fractures_(30_to_60)_(128_128)_2000.npy"
DATA3D_FULL = "data/3D_binary_gt50_10000.npy"   # take [HELD3D_START:] as held-out val
HELD3D_START = 5000                             # LDM trained on first 5000
REAL, LDM = "#333333", "#2c7fb8"        # grey real, blue LDM


# ---------------- unconditional generation (chunked, load once) ----------------
def gen_2d(device, n, chunk, seed):
    vae, cfg = load_vae2d(f"{RUN2D}/../case0_vae/VAE_config.yml",
                          f"{RUN2D}/../case0_vae/UnetVAE.pt", device)
    ldm, _ = load2d(f"{RUN2D}/LDM_ema.pt", f"{RUN2D}/CondEncoder_ema.pt", [1, 2, 4], 32, 1, device)
    st = yaml.safe_load(open(f"{RUN2D}/latent_stats.yml"))
    lm, sd, ls = st["latent_mean"], st["sigma_data"], tuple(st["latent_shape"])
    pre = Pre2d(ldm, sigma_data=sd).to(device).eval()
    out = []
    for i in range(0, n, chunk):
        b = min(chunk, n - i)
        torch.manual_seed(seed + i)
        z = sample2d(pre, None, (b, *ls), device, w_cfg=1.0, w_dps=0.0, num_steps=32)
        with torch.no_grad():
            img = vae_decode(vae, cfg, z + lm)[:, 0].cpu().numpy()
        out.append((img > 0.5).astype(np.float32))
        print(f"  2D gen {i+b}/{n}", flush=True)
    return np.concatenate(out)


def gen_3d(device, n, chunk, seed):
    vae, cfg = load_vae3d("runs/3d_vae_binfromtudf/VAE_config.yml",
                          "runs/3d_vae_binfromtudf/UnetVAE.pt", device, ndim=3)
    ldm, _ = load3d(f"{RUN3D}/LDM_ema.pt", f"{RUN3D}/CondEncoder_ema.pt",
                    128, [1, 2, 4, 8], 32, 1, 32, device)
    st = yaml.safe_load(open(f"{RUN3D}/latent_stats.yml"))
    lm, sd, ls = st["latent_mean"], st["sigma_data"], tuple(st["latent_shape"])
    pre = Pre3d(ldm, sigma_data=sd).to(device).eval()
    out = []
    for i in range(0, n, chunk):
        b = min(chunk, n - i)
        torch.manual_seed(seed + i)
        z = sample3d(pre, None, (b, *ls), device, w_cfg=1.0, w_dps=0.0, num_steps=32)
        with torch.no_grad():
            vol = vae_decode(vae, cfg, z + lm)[:, 0].cpu().numpy()
        out.append((vol > 0.5).astype(np.float32))
        print(f"  3D gen {i+b}/{n}", flush=True)
    return np.concatenate(out)


# ---------------- PoreSpy metrics (reused from eval_statistics) ----------------
def calc_porosity(d):
    return np.array([ps.metrics.porosity(d[i]) for i in range(len(d))])


def calc_two_point(d):
    probs = []
    for i in range(len(d)):
        r = ps.metrics.two_point_correlation(d[i])
        probs.append(np.array(r.probability))
    x = np.array(ps.metrics.two_point_correlation(d[0]).distance)
    L = min(len(p) for p in probs)
    return x[:L], np.vstack([p[:L] for p in probs])


def calc_chord_cdf(d, axis=0):
    cdfs, Lref = [], None
    for i in range(len(d)):
        im = ps.filters.apply_chords(1 - d[i], axis=axis)
        r = ps.metrics.chord_length_distribution(im=im, bins=100, log=True)
        cdfs.append(np.array(r.cdf)); Lref = np.array(r.LogL)
    L = min(len(c) for c in cdfs)
    return Lref[:L], np.vstack([c[:L] for c in cdfs])


def plot_ci(ax, x, y, color, label, marks):
    m = y.mean(0); ci = 1.96 * y.std(0)
    ax.plot(x, m, color=color, linestyle="--", label=label)
    for idx in marks:
        if idx < len(m):
            ax.errorbar(x[idx], m[idx], yerr=ci[idx], fmt="none", color=color,
                        capsize=3, linewidth=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--n_gen", type=int, default=2000)
    p.add_argument("--n_real2d", type=int, default=2000)   # val set has 2000
    p.add_argument("--n_real3d", type=int, default=5000)   # held-out [5000:] has 5000
    p.add_argument("--chunk2d", type=int, default=500)
    p.add_argument("--chunk3d", type=int, default=200)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--save_path", default=f"{RUN3D}/fig_stats_unified.png")
    args = p.parse_args()
    set_deterministic(True)
    dev = args.device

    # ---- data (real) ----
    print("loading real 2D/3D ...", flush=True)
    real2 = load_fracture_data(VAL2D, n=args.n_real2d, seed=1)[:, 0].numpy()
    real2 = (real2 > 0.5).astype(np.float32)
    d3full = np.load(DATA3D_FULL)
    held3 = d3full[HELD3D_START:]                          # unseen by the LDM
    real3 = (held3[:args.n_real3d] > 0.5).astype(np.float32)

    # ---- generate (unconditional) ----
    print("generating unconditional 2D ...", flush=True)
    gen2 = gen_2d(dev, args.n_gen, args.chunk2d, args.seed)
    print("generating unconditional 3D ...", flush=True)
    gen3 = gen_3d(dev, args.n_gen, args.chunk3d, args.seed)

    # ---- stats ----
    print("computing PoreSpy stats ...", flush=True)
    por2r, por2g = calc_porosity(real2), calc_porosity(gen2)
    por3r, por3g = calc_porosity(real3), calc_porosity(gen3)
    tx2, tp2r = calc_two_point(real2); _, tp2g = calc_two_point(gen2)
    tx3, tp3r = calc_two_point(real3); _, tp3g = calc_two_point(gen3)
    cx2, cc2r = calc_chord_cdf(real2, 0); _, cc2g = calc_chord_cdf(gen2, 0)
    cx3, cc3r = calc_chord_cdf(real3, 0); _, cc3g = calc_chord_cdf(gen3, 0)

    # ---- figure 2x3 ----
    fig, ax = plt.subplots(2, 3, figsize=(13.5, 8))
    marks2 = list(range(5, len(tx2), max(1, len(tx2) // 8)))
    marks3 = list(range(3, len(tx3), max(1, len(tx3) // 6)))

    for row, (pr, pg, txr, tpr, tpg, cxr, ccr, ccg, mk, tag) in enumerate([
        (por2r, por2g, tx2, tp2r, tp2g, cx2, cc2r, cc2g, marks2, "2D"),
        (por3r, por3g, tx3, tp3r, tp3g, cx3, cc3r, cc3g, marks3, "3D")]):
        # fracture fraction box (2D: area fraction, 3D: volume fraction)
        frac_name   = "Fracture area fraction" if tag == "2D" else "Fracture volume fraction"
        frac_ylabel = "area fraction"          if tag == "2D" else "volume fraction"
        bp = ax[row, 0].boxplot([pr, pg], labels=["Real (val)", "LDM"], patch_artist=True,
                                widths=0.5, showfliers=False)
        for patch, c in zip(bp["boxes"], [REAL, LDM]):
            patch.set_facecolor(c); patch.set_alpha(0.5)
        ax[row, 0].set_ylabel(f"{tag}\n\n{frac_ylabel}", fontsize=12)
        ax[row, 0].set_title(frac_name)
        # two-point
        plot_ci(ax[row, 1], txr, tpr, REAL, "Real (val)", mk)
        plot_ci(ax[row, 1], txr, tpg, LDM, "LDM", mk)
        ax[row, 1].set_xlabel("distance (voxels)"); ax[row, 1].set_ylabel("probability")
        ax[row, 1].set_title("Two-point correlation" if row == 0 else "")
        ax[row, 1].legend(fontsize=9)
        # chord CDF
        ax[row, 2].plot(cxr, ccr.mean(0), color=REAL, linestyle="--", label="Real (val)")
        ax[row, 2].plot(cxr, ccg.mean(0), color=LDM, linestyle="--", label="LDM")
        ax[row, 2].set_xlabel("chord length (log)"); ax[row, 2].set_ylabel("CDF")
        ax[row, 2].set_title("Chord length distribution" if row == 0 else "")
        ax[row, 2].legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(args.save_path, dpi=150)
    print("Saved:", args.save_path, flush=True)
    print(f"[porosity] 2D real {por2r.mean():.4f} gen {por2g.mean():.4f} | "
          f"3D real {por3r.mean():.4f} gen {por3g.mean():.4f}", flush=True)


if __name__ == "__main__":
    main()
