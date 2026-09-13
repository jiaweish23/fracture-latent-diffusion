"""
Evaluate hard-data-conditioned LDM: generate realizations given well observations.

Usage:
  python plots/eval_harddata.py \
    --vae_config  runs/case1_vae/VAE_config.yml \
    --vae_ckpt    runs/case1_vae/UnetVAE.pt \
    --ldm_ckpt    runs/case1_harddata/LDM.pt \
    --enc_ckpt    runs/case1_harddata/CondEncoder.pt \
    --data_path   data/frac_d(150_to_151)_l(10_20)_a_(0_180)_n_10000.npy \
    --n_wells     9 \
    --n_samples   100 \
    --out_dir     runs/case1_harddata/eval
"""

import argparse
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from plots.eval_utils import load_vae, load_fracture_data, vae_decode
from models.dim2.CondEncoder import CondEncoder
from models.dim2.Modules import Unet_SR
from models.dim2.Sampling import p_sample_ddim_loop, timesteps
from tqdm.auto import tqdm


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def load_ldm_and_encoder(ldm_ckpt, enc_ckpt, dim_mults, cond_hidden_dim,
                          channels, device):
    ldm = Unet_SR(dim=128, channels=channels, dim_mults=tuple(dim_mults))
    ldm.load_state_dict(torch.load(ldm_ckpt, map_location=device))
    ldm.to(device).eval()

    enc = CondEncoder(hidden_dim=cond_hidden_dim, image_size=128)
    enc.load_state_dict(torch.load(enc_ckpt, map_location=device))
    enc.to(device).eval()

    return ldm, enc


def sample_wells_from_image(x, n_wells, device, frac_ratio=None):
    """Extract n_wells observations from a single image x (1,1,H,W).

    frac_ratio: fraction forced onto fracture pixels; None = purely random.
    """
    H, W = x.shape[-2], x.shape[-1]
    img = x[0, 0]

    if frac_ratio is None:
        rows = torch.randint(0, H, (n_wells,), device=device)
        cols = torch.randint(0, W, (n_wells,), device=device)
    else:
        n_frac = int(n_wells * frac_ratio)
        n_bg   = n_wells - n_frac
        frac_locs = (img > 0.5).nonzero(as_tuple=False)
        bg_locs   = (img <= 0.5).nonzero(as_tuple=False)

        if n_frac > 0 and len(frac_locs) >= n_frac:
            idx = torch.randperm(len(frac_locs), device=device)[:n_frac]
            r_f, c_f = frac_locs[idx, 0], frac_locs[idx, 1]
        else:
            r_f = torch.randint(0, H, (n_frac,), device=device)
            c_f = torch.randint(0, W, (n_frac,), device=device)

        if n_bg > 0 and len(bg_locs) >= n_bg:
            idx = torch.randperm(len(bg_locs), device=device)[:n_bg]
            r_b, c_b = bg_locs[idx, 0], bg_locs[idx, 1]
        else:
            r_b = torch.randint(0, H, (n_bg,), device=device)
            c_b = torch.randint(0, W, (n_bg,), device=device)

        rows = torch.cat([r_f, r_b]) if n_frac > 0 and n_bg > 0 \
               else (r_f if n_bg == 0 else r_b)
        cols = torch.cat([c_f, c_b]) if n_frac > 0 and n_bg > 0 \
               else (c_f if n_bg == 0 else c_b)

    value_map = torch.zeros(1, 1, H, W, device=device)
    mask      = torch.zeros(1, 1, H, W, device=device)
    value_map[0, 0, rows, cols] = img[rows, cols]
    mask[0, 0, rows, cols] = 1.0
    return value_map, mask, rows, cols


def verify_hard_data(generated, value_map, mask, threshold=0.5):
    """Check hard-data satisfaction at well locations after thresholding.

    Returns:
        n_match_frac, n_match_bg : matches at fracture-value wells / bg wells
        n_frac, n_bg             : total fracture wells / background wells
    """
    gen_binary = (generated > threshold).float()   # (1,1,H,W)
    obs_binary = (value_map  > threshold).float()  # 1=fracture, 0=bg
    well_locs  = mask.bool()

    # per-well match: generated agrees with observation
    match        = (gen_binary[well_locs] == obs_binary[well_locs])  # (n_wells,)
    is_frac_well = obs_binary[well_locs].bool()                       # True = fracture well

    n_frac       = is_frac_well.sum().item()
    n_bg         = (~is_frac_well).sum().item()
    n_match_frac = match[is_frac_well].sum().item()  if n_frac > 0 else 0
    n_match_bg   = match[~is_frac_well].sum().item() if n_bg   > 0 else 0

    return n_match_frac, n_match_bg, n_frac, n_bg


@torch.no_grad()
def generate_conditioned(ldm, enc, vae, vae_cfg, value_map, mask,
                          n_samples, device, guidance_scale=1.0):
    """Generate n_samples conditioned on the given well observations."""
    context = enc(value_map, mask)          # (1, 1, 16, 16)
    context = context.expand(n_samples, -1, -1, -1)

    if guidance_scale > 1.0:
        uncond = torch.zeros_like(context)
    else:
        uncond = None

    z = torch.tensor(
        p_sample_ddim_loop(
            ldm,
            shape=(n_samples, 1, 16, 16),
            Guided=True,
            c=context,
            unconditional_guidance_scale=guidance_scale,
            unconditional_conditioning=uncond,
        )[-1],
    ).float().to(device)

    return vae_decode(vae, vae_cfg, z)      # (n_samples, 1, 128, 128)


def generate_conditioned_dps(ldm, enc, vae, vae_cfg, value_map, mask,
                              n_samples, device, guidance_scale=1.0,
                              dps_weight=1.0):
    """DPS: at each DDIM step apply gradient correction toward well observations.

    At each step t:
      1. predict eps_hat (with optional CFG)
      2. compute pred_x0 = (z_t - sqrt(1-ᾱ_t)*eps_hat) / sqrt(ᾱ_t)
      3. decode pred_x0 → x_0_hat in pixel space
      4. loss = MSE(x_0_hat[well_locs], y[well_locs])
      5. grad = d(loss)/d(z_t)   [flows through frozen VAE decode]
      6. z_{t-1} = DDIM_step(z_t) - dps_weight * grad
    """
    from models.dim2.Sampling import alphas_cumprod, alphas_cumprod_prev, timesteps

    context = enc(value_map, mask).expand(n_samples, -1, -1, -1)  # (n,1,16,16)

    obs_binary   = (value_map > 0.5).float()
    well_locs_ex = mask.bool().expand(n_samples, -1, -1, -1)
    obs_ex       = obs_binary.expand(n_samples, -1, -1, -1)

    z = torch.randn(n_samples, 1, 16, 16, device=device)

    for i in tqdm(reversed(range(timesteps)), desc='DPS sampling', total=timesteps):
        t        = torch.full((n_samples,), i, device=device, dtype=torch.long)
        a_t      = alphas_cumprod[i].to(device)
        a_t_prev = alphas_cumprod_prev[i].to(device)

        # ---- forward pass with gradient tracking ----
        with torch.enable_grad():
            z_in = z.detach().requires_grad_(True)

            if guidance_scale > 1.0:
                uncond  = torch.zeros_like(context)
                x_in    = torch.cat([z_in] * 2)
                t_in    = torch.cat([t]    * 2)
                c_in    = torch.cat([uncond, context])
                e_u, e_c = ldm(x_in, t_in, c_in).chunk(2)
                eps_hat  = e_u + guidance_scale * (e_c - e_u)
            else:
                eps_hat = ldm(z_in, t, context)

            pred_x0 = (z_in - (1 - a_t).sqrt() * eps_hat) / a_t.sqrt()
            x_0_hat = vae.decode(pred_x0)                       # (n,1,128,128)

            loss = torch.nn.functional.mse_loss(
                x_0_hat[well_locs_ex], obs_ex[well_locs_ex]
            )
            grad = torch.autograd.grad(loss, z_in)[0]

        # ---- DDIM step + DPS correction (no grad needed) ----
        with torch.no_grad():
            e     = eps_hat.detach()
            p_x0  = (z - (1 - a_t).sqrt() * e) / a_t.sqrt()
            z     = a_t_prev.sqrt() * p_x0 + (1 - a_t_prev).sqrt() * e
            z     = z - dps_weight * grad.detach()

    with torch.no_grad():
        return vae_decode(vae, vae_cfg, z)


def generate_conditioned_mpgd(ldm, enc, vae, vae_cfg, value_map, mask,
                               n_samples, device, guidance_scale=1.0,
                               mpgd_weight=1.0):
    """MPGD: gradient correction w.r.t. z_0_hat (manifold-preserving).

    At each DDIM step t:
      1. Predict eps_hat (with optional CFG)
      2. Compute z_0_hat = (z_t - sqrt(1-ᾱ_t)*eps_hat) / sqrt(ᾱ_t)
      3. Compute grad of MSE loss w.r.t. z_0_hat (only through VAE decode)
      4. Correct: z_0_hat -= mpgd_weight * grad
      5. DDIM step: z_{t-1} = sqrt(ᾱ_{t-1})*z_0_hat_corrected + sqrt(1-ᾱ_{t-1})*eps_hat
    """
    from models.dim2.Sampling import alphas_cumprod, alphas_cumprod_prev, timesteps

    context = enc(value_map, mask).expand(n_samples, -1, -1, -1)

    obs_binary   = (value_map > 0.5).float()
    well_locs_ex = mask.bool().expand(n_samples, -1, -1, -1)
    obs_ex       = obs_binary.expand(n_samples, -1, -1, -1)

    z = torch.randn(n_samples, 1, 16, 16, device=device)

    for i in tqdm(reversed(range(timesteps)), desc='MPGD sampling', total=timesteps):
        t        = torch.full((n_samples,), i, device=device, dtype=torch.long)
        a_t      = alphas_cumprod[i].to(device)
        a_t_prev = alphas_cumprod_prev[i].to(device)

        with torch.no_grad():
            if guidance_scale > 1.0:
                uncond  = torch.zeros_like(context)
                x_in    = torch.cat([z] * 2)
                t_in    = torch.cat([t] * 2)
                c_in    = torch.cat([uncond, context])
                e_u, e_c = ldm(x_in, t_in, c_in).chunk(2)
                eps_hat  = e_u + guidance_scale * (e_c - e_u)
            else:
                eps_hat = ldm(z, t, context)

            z_0_hat = (z - (1 - a_t).sqrt() * eps_hat) / a_t.sqrt()

        # gradient w.r.t. z_0_hat (only through VAE decode)
        with torch.enable_grad():
            z_0_g = z_0_hat.detach().requires_grad_(True)
            x_0_hat = vae.decode(z_0_g)
            loss = torch.nn.functional.mse_loss(
                x_0_hat[well_locs_ex], obs_ex[well_locs_ex]
            )
            grad_z0 = torch.autograd.grad(loss, z_0_g)[0]

        with torch.no_grad():
            z_0_corr = z_0_hat - mpgd_weight * grad_z0
            z = a_t_prev.sqrt() * z_0_corr + (1 - a_t_prev).sqrt() * eps_hat

    with torch.no_grad():
        return vae_decode(vae, vae_cfg, z)


# ---------------------------------------------------------------------------
# plotting
# ---------------------------------------------------------------------------

def generate_conditioned_edm(ldm, enc, vae, vae_cfg, value_map, mask,
                             n_samples, device, w_cfg, w_dps, num_steps,
                             latent_mean, sigma_data, latent_shape):
    """EDM-framework conditioning: CFG (w_cfg) + DPS (w_dps) via the unified
    Heun sampler.  `ldm` is the raw Unet_SR (EDM denoiser, EMA weights); it is
    wrapped in EDMPrecondCond here.  Returns samples (n,1,128,128) in data space,
    matching the DDPM generate_* functions so all downstream code is shared.
    """
    from models.dim2.Sampling_EDM import (
        EDMPrecondCond, edm_sample_cfg_dps, clone_model,
    )
    precond = EDMPrecondCond(clone_model(ldm).to(device), sigma_data=sigma_data).to(device)
    with torch.no_grad():
        ctx = enc(value_map, mask).expand(n_samples, -1, -1, -1)
    vmr = value_map.expand(n_samples, -1, -1, -1)
    mkr = mask.expand(n_samples, -1, -1, -1)
    z = edm_sample_cfg_dps(
        precond, ctx, (n_samples, *latent_shape), device,
        vae=vae, vae_decode_fn=lambda zz: vae_decode(vae, vae_cfg, zz),
        value_map=vmr, mask=mkr, latent_mean=latent_mean,
        w_cfg=w_cfg, w_dps=w_dps, num_steps=num_steps,
    )
    return vae_decode(vae, vae_cfg, z + latent_mean)


def plot_realizations(ref_image, value_map, mask, samples, rows, cols,
                       out_path, n_show=9):
    """Plot reference + generated samples with color-coded well markers.

    Red filled circle  = fracture well (observed value = 1)
    Blue filled circle = matrix well   (observed value = 0)
    """
    rows_c = rows.cpu()
    cols_c = cols.cpu()

    # classify each well by its observed value
    obs_vals  = value_map[0, 0, rows_c, cols_c].cpu()
    is_frac   = obs_vals > 0.5                         # bool tensor

    def scatter_wells(ax, s=60):
        if is_frac.any():
            ax.scatter(cols_c[is_frac],  rows_c[is_frac],
                       c="red",  s=s, marker="x", linewidths=1.5,
                       label="fracture well", zorder=5)
        if (~is_frac).any():
            ax.scatter(cols_c[~is_frac], rows_c[~is_frac],
                       c="deepskyblue", s=s, marker="x", linewidths=1.5,
                       label="matrix well", zorder=5)

    # layout: reference in first cell, samples fill the rest
    n_total = n_show + 1
    n_cols  = 5
    n_rows  = (n_total + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(n_cols * 3.5, n_rows * 4.2))
    axes = axes.flat

    # reference image
    ax = next(axes)
    ax.imshow(ref_image[0, 0].cpu(), cmap="gray", vmin=0, vmax=1)
    scatter_wells(ax, s=80)
    ax.legend(loc="upper right", fontsize=10, markerscale=0.9,
              framealpha=0.6)
    ax.set_title("Reference", fontsize=13, fontweight="bold")
    ax.axis("off")

    # generated samples
    for i in range(n_show):
        ax = next(axes)
        ax.imshow(samples[i, 0].cpu().numpy(), cmap="gray", vmin=0, vmax=1)
        scatter_wells(ax, s=60)
        ax.set_title(f"Gen {i+1}", fontsize=12)
        ax.axis("off")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout(pad=0.5, h_pad=2.5)
    fig.savefig(str(out_path), dpi=120, bbox_inches="tight")
    plt.close("all")
    print(f"Saved: {out_path}")


def plot_hard_data_satisfaction(samples, value_map, mask, out_path, threshold=0.5):
    """Bar chart showing fracture-well and background-well satisfaction per sample."""
    n = samples.size(0)
    fracs_frac, fracs_bg = [], []
    for i in range(n):
        mf, mb, nf, nb = verify_hard_data(samples[i:i+1], value_map, mask, threshold)
        fracs_frac.append(mf / nf if nf > 0 else float("nan"))
        fracs_bg.append(mb / nb   if nb > 0 else float("nan"))

    x = np.arange(n)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(x - 0.2, fracs_frac, width=0.4, color="tomato",    alpha=0.8, label="fracture wells")
    ax.bar(x + 0.2, fracs_bg,   width=0.4, color="steelblue", alpha=0.8, label="background wells")
    ax.axhline(1.0, color="black", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Sample index")
    ax.set_ylabel("Fraction satisfied")
    ax.set_title(f"Hard-data satisfaction (threshold={threshold})")
    ax.legend()
    plt.tight_layout()
    fig.savefig(str(out_path), dpi=100, bbox_inches="tight")
    plt.close("all")
    print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def get_args():
    # two-phase parse: a --config YAML supplies defaults so a full reproduction
    # is just `python plots/eval_harddata.py --config configs/<eval>.yml`
    # (CLI flags still override anything in the config).
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=str, default=None)
    pre_args, _ = pre.parse_known_args()
    cfg_defaults = load_yaml(pre_args.config) if pre_args.config else {}

    p = argparse.ArgumentParser()
    p.add_argument("--config",          type=str,   default=None,
                   help="YAML file supplying any of the args below (CLI overrides it)")
    p.add_argument("--vae_config",      default=None)
    p.add_argument("--vae_ckpt",        default=None)
    p.add_argument("--ldm_ckpt",        default=None)
    p.add_argument("--enc_ckpt",        default=None)
    p.add_argument("--data_path",       default=None)
    p.add_argument("--n_wells",         type=int,   default=9)
    p.add_argument("--n_samples",       type=int,   default=50)
    p.add_argument("--framework",       type=str,   default="ddpm",
                   choices=["ddpm", "edm"],
                   help="Diffusion framework: ddpm (DDIM sampler) or edm (Heun sampler)")
    p.add_argument("--guidance_scale",  type=float, default=1.0,
                   help="[ddpm] CFG scale; 1.0 = no extra guidance")
    # --- EDM-only (unified guidance names) ---
    p.add_argument("--w_cfg",           type=float, default=1.0,
                   help="[edm] CFG guidance scale (amplifies learned condition)")
    p.add_argument("--w_dps",           type=float, default=0.0,
                   help="[edm] DPS measurement step (enforces actual well values)")
    p.add_argument("--num_steps",       type=int,   default=32,
                   help="[edm] number of Heun sampling steps")
    p.add_argument("--latent_stats",    type=str,   default=None,
                   help="[edm] path to latent_stats.yml (latent_mean/sigma_data/latent_shape)")
    p.add_argument("--cond_hidden_dim", type=int,   default=32)
    p.add_argument("--dim_mults",       nargs="+",  type=int, default=[1, 2, 4])
    p.add_argument("--channels",        type=int,   default=1)
    p.add_argument("--seed",            type=int,   default=42)
    p.add_argument("--device",          type=str,   default="cuda:0")
    p.add_argument("--out_dir",         type=str,   default="runs/eval_harddata")
    p.add_argument("--frac_ratio",      type=float, default=None,
                   help="Fraction of wells on fracture pixels (None=random)")
    p.add_argument("--hard_override",   action="store_true",
                   help="Force well pixel values to observed values after generation")
    p.add_argument("--dps",             action="store_true",
                   help="Use Diffusion Posterior Sampling for hard data conditioning")
    p.add_argument("--dps_weight",      type=float, default=1.0,
                   help="Gradient step size for DPS correction")
    p.add_argument("--mpgd",            action="store_true",
                   help="Use Manifold-Preserving Guided Diffusion (grad w.r.t. z_0_hat)")
    p.add_argument("--mpgd_weight",     type=float, default=1.0,
                   help="Gradient step size for MPGD correction")
    p.add_argument("--allow_nondeterministic", action="store_true",
                   help="Disable deterministic mode (faster, but not bit-reproducible)")
    p.set_defaults(**cfg_defaults)
    args = p.parse_args()

    required = ["vae_config", "vae_ckpt", "ldm_ckpt", "enc_ckpt", "data_path"]
    missing = [r for r in required if getattr(args, r) is None]
    if missing:
        p.error("missing required arg(s) (supply via --config or CLI): "
                + ", ".join("--" + m for m in missing))
    if args.framework == "edm" and not args.latent_stats:
        p.error("--latent_stats is required when framework=edm")
    return args


def main():
    args = get_args()

    # ---- deterministic, bit-reproducible eval (unless explicitly disabled) ----
    import random as _random
    _random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    if not args.allow_nondeterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass
        print(f"[deterministic] seed={args.seed}, cudnn.deterministic=True "
              "(use --allow_nondeterministic to disable)")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device

    # save full eval config for reproducibility
    import yaml as _yaml
    with open(str(out_dir / "eval_config.yml"), "w") as _f:
        _yaml.dump(vars(args), _f)

    # load models
    vae, vae_cfg = load_vae(args.vae_config, args.vae_ckpt, device)
    ldm, enc = load_ldm_and_encoder(
        args.ldm_ckpt, args.enc_ckpt,
        args.dim_mults, args.cond_hidden_dim,
        args.channels, device,
    )

    # load one reference image to extract well observations from
    data = load_fracture_data(args.data_path, n=1, seed=args.seed)
    ref = data[0:1].to(device)   # (1,1,128,128)

    value_map, mask, rows, cols = sample_wells_from_image(
        ref, args.n_wells, device, frac_ratio=args.frac_ratio,
    )
    n_frac_wells = int(mask.bool().sum().item() * (args.frac_ratio or 0.0))  # approx
    obs_frac = (value_map > 0.5).sum().item()
    obs_bg   = int(mask.sum().item()) - obs_frac
    print(f"Well layout: {obs_frac} fracture wells, {obs_bg} background wells "
          f"(frac_ratio={args.frac_ratio})")

    print(f"Generating {args.n_samples} conditioned samples …")
    # re-seed so the sampling noise is fixed regardless of RNG used by well sampling
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    if args.framework == "edm":
        assert args.latent_stats, "--latent_stats is required for --framework edm"
        import yaml as _yaml_e
        _st = _yaml_e.safe_load(open(args.latent_stats))
        _lm, _sd, _lsh = _st["latent_mean"], _st["sigma_data"], tuple(_st["latent_shape"])
        print(f"Method: EDM CFG+DPS  (w_cfg={args.w_cfg}, w_dps={args.w_dps}, "
              f"num_steps={args.num_steps})")
        samples = generate_conditioned_edm(
            ldm, enc, vae, vae_cfg, value_map, mask,
            args.n_samples, device, args.w_cfg, args.w_dps, args.num_steps,
            _lm, _sd, _lsh,
        )
    elif args.dps:
        print(f"Method: DPS  (dps_weight={args.dps_weight})")
        samples = generate_conditioned_dps(
            ldm, enc, vae, vae_cfg, value_map, mask,
            args.n_samples, device, args.guidance_scale, args.dps_weight,
        )
    elif args.mpgd:
        print(f"Method: MPGD (mpgd_weight={args.mpgd_weight})")
        samples = generate_conditioned_mpgd(
            ldm, enc, vae, vae_cfg, value_map, mask,
            args.n_samples, device, args.guidance_scale, args.mpgd_weight,
        )
    else:
        samples = generate_conditioned(
            ldm, enc, vae, vae_cfg, value_map, mask,
            args.n_samples, device, args.guidance_scale,
        )

    # hard override: force well pixel values to observed binary values
    if args.hard_override:
        obs_binary   = (value_map > 0.5).float()           # (1,1,H,W)
        well_mask_ex = mask.bool().expand_as(samples)      # (n,1,H,W)
        obs_ex       = obs_binary.expand_as(samples)       # (n,1,H,W)
        samples      = samples.clone()
        samples[well_mask_ex] = obs_ex[well_mask_ex]
        print("Hard override applied: well pixels forced to observed values.")

    # verification — separate fracture wells from background wells
    tot_mf = tot_mb = tot_nf = tot_nb = 0
    for i in range(args.n_samples):
        mf, mb, nf, nb = verify_hard_data(samples[i:i+1], value_map, mask)
        tot_mf += mf; tot_mb += mb; tot_nf += nf; tot_nb += nb

    avg_frac = tot_mf / tot_nf if tot_nf > 0 else float("nan")
    avg_bg   = tot_mb / tot_nb if tot_nb > 0 else float("nan")
    avg_all  = (tot_mf + tot_mb) / (tot_nf + tot_nb) if (tot_nf + tot_nb) > 0 else float("nan")
    print(f"Fracture-well satisfaction : {avg_frac*100:.1f}%  ({tot_mf}/{tot_nf} pairs)")
    print(f"Background-well satisfaction: {avg_bg*100:.1f}%  ({tot_mb}/{tot_nb} pairs)")
    print(f"Overall satisfaction       : {avg_all*100:.1f}%  ({tot_mf+tot_mb}/{tot_nf+tot_nb} pairs)")

    plot_realizations(
        ref, value_map, mask, samples, rows, cols,
        out_dir / "realizations.png",
        n_show=min(9, args.n_samples),
    )
    plot_hard_data_satisfaction(
        samples, value_map, mask,
        out_dir / "satisfaction.png",
    )

    # save raw outputs
    np.save(str(out_dir / "samples.npy"), samples.cpu().numpy())

    # save well map for reproducibility
    np.savez(str(out_dir / "well_map.npz"),
             rows=rows.cpu().numpy(),
             cols=cols.cpu().numpy(),
             value_map=value_map.cpu().numpy(),
             mask=mask.cpu().numpy())

    # save satisfaction stats to text
    with open(str(out_dir / "stats.txt"), "w") as f:
        f.write(f"framework={args.framework}\n")
        f.write(f"seed={args.seed}\n")
        f.write(f"frac_ratio={args.frac_ratio}\n")
        f.write(f"n_wells={args.n_wells}\n")
        f.write(f"n_samples={args.n_samples}\n")
        if args.framework == "edm":
            f.write(f"w_cfg={args.w_cfg}\n")
            f.write(f"w_dps={args.w_dps}\n")
            f.write(f"num_steps={args.num_steps}\n")
        else:
            f.write(f"guidance_scale={args.guidance_scale}\n")
            f.write(f"dps={args.dps}\n")
            f.write(f"dps_weight={args.dps_weight}\n")
            f.write(f"mpgd={args.mpgd}\n")
            f.write(f"mpgd_weight={args.mpgd_weight}\n")
        f.write(f"n_frac_wells={obs_frac:.0f}\n")
        f.write(f"n_bg_wells={obs_bg:.0f}\n")
        f.write(f"frac_well_pct={avg_frac*100:.2f}\n")
        f.write(f"bg_well_pct={avg_bg*100:.2f}\n")
        f.write(f"overall_pct={avg_all*100:.2f}\n")
        f.write(f"frac_matches={tot_mf}\n")
        f.write(f"frac_total={tot_nf}\n")
        f.write(f"bg_matches={tot_mb}\n")
        f.write(f"bg_total={tot_nb}\n")

    print("Done.")


if __name__ == "__main__":
    main()
