"""
Train a hard-data-conditioned LDM using a jointly-trained CondEncoder.

Architecture:
  CondEncoder   : sparse well observations (B,2,128,128) -> context (B,1,16,16)
  Unet_SR       : DDPM denoising net, takes (z_t, t, context)
  VAE           : frozen encoder/decoder

Loss:
  total = mse(noise, eps_hat)  +  lambda_cons * mse(decode(z_0_hat)[wells], y[wells])

Usage:
  python train_ldm_harddata.py --config configs/case1_harddata.yml
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.optim import Adam
from torch.utils.data import DataLoader

from dataset import FractureDataset
from models.dim2.Modules import Unet_SR
from models.dim2.CondEncoder import CondEncoder
from models.dim2.VAE_Modules import UNetAE, UNetVAE
from models.dim2.Sampling import (
    q_sample, alphas_cumprod, extract, timesteps,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def get_args():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=str, default=None)
    pre_args, _ = pre.parse_known_args()

    defaults = {}
    if pre_args.config:
        defaults = load_yaml(pre_args.config)

    p = argparse.ArgumentParser()
    p.add_argument("--config",            type=str,   default=None)
    p.add_argument("--device",            type=str,   default="cuda:0")
    p.add_argument("--output_dir",        type=str,   default=None)
    p.add_argument("--channels",          type=int,   default=1)
    p.add_argument("--image_size",        type=int,   default=128)
    p.add_argument("--lr",                type=float, default=1e-5)
    p.add_argument("--epochs",            type=int,   default=1001)
    p.add_argument("--batchsize",         type=int,   default=32)
    p.add_argument("--data_path",         type=str,   default=None)
    p.add_argument("--seed",              type=int,   default=101)
    p.add_argument("--loss",              type=str,   default="l2",
                   choices=["l1", "l2", "huber"])
    p.add_argument("--save_every_epoch",  type=int,   default=100)
    p.add_argument("--vae_config",        type=str,   default=None)
    p.add_argument("--vae_checkpoint",    type=str,   default=None)
    p.add_argument("--dim_mults",         nargs="+",  type=int, default=[1, 2, 4])
    # --- hard data specific ---
    p.add_argument("--n_wells",           type=int,   default=9,
                   help="Number of well observations per sample")
    p.add_argument("--lambda_cons",       type=float, default=0.1,
                   help="Weight for the fine-resolution consistency loss")
    p.add_argument("--loss_cons",         type=str,   default="mse",
                   choices=["mse", "bce"],
                   help="Consistency loss type: mse or bce")
    p.add_argument("--cond_hidden_dim",   type=int,   default=32,
                   help="Hidden dim of CondEncoder")
    p.add_argument("--p_uncond",          type=float, default=0.1,
                   help="Prob of dropping condition (for CFG)")
    p.add_argument("--frac_ratio_dist",   type=str,   default="random",
                   choices=["random", "uniform", "beta_22", "beta_25", "fixed"],
                   help="Well sampling strategy: "
                        "random=purely random (original), "
                        "uniform=frac_ratio~U[0,1], "
                        "beta_22=Beta(2,2) peak@0.5, "
                        "beta_25=Beta(2,5) peak@~0.25, "
                        "fixed=use frac_ratio value")
    p.add_argument("--frac_ratio",        type=float, default=0.5,
                   help="Used only when frac_ratio_dist=fixed")
    p.add_argument("--ldm_checkpoint",    type=str,   default=None,
                   help="Optional: path to pretrained LDM weights to fine-tune from")
    p.set_defaults(**defaults)
    return p.parse_args()


def load_vae(vae_config_path, vae_checkpoint_path, device):
    cfg = load_yaml(vae_config_path)
    kwargs = dict(
        latent_dim=cfg["latent_dim"], out_channels=cfg["latent_channels"],
        dim=cfg["dim"], in_channels=cfg["channels"],
        dim_mults=cfg["dim_mults"], Downsample_type=cfg["Downsample_type"],
        flatten=cfg["flatten"], output_activation=cfg["output_activation"],
        embedding=cfg.get("embedding", True),
    )
    vae = UNetAE(**kwargs) if cfg["model_name"] == "UnetAE" else UNetVAE(**kwargs)
    vae.load_state_dict(torch.load(vae_checkpoint_path, map_location=device))
    for param in vae.parameters():
        param.requires_grad = False
    vae.to(device)
    vae.eval()
    return vae, cfg


def encode_z0(vae, vae_cfg, x):
    """Encode image to latent z_0 (no gradients needed)."""
    if vae_cfg["model_name"] == "UnetAE":
        return vae.encode(x)
    return vae.reparameterize(*vae.encode(x))


def sample_frac_ratio(dist: str, fixed: float = 0.5) -> float:
    """Sample a frac_ratio value according to the chosen distribution."""
    if dist == "random":
        return None                              # purely random, no stratification
    elif dist == "uniform":
        return float(np.random.uniform(0, 1))
    elif dist == "beta_22":
        return float(np.random.beta(2, 2))      # peak at 0.5
    elif dist == "beta_25":
        return float(np.random.beta(2, 5))      # peak at ~0.25
    elif dist == "fixed":
        return fixed
    raise ValueError(f"Unknown frac_ratio_dist: {dist}")


def build_well_inputs(x, n_wells, image_size, device, frac_ratio=None):
    """Sample well locations and build (value_map, mask) tensors.

    Args:
        frac_ratio: fraction of wells forced onto fracture pixels.
                    None = purely random (original behaviour).
    Returns:
        value_map : (B, 1, H, W) – fracture values at well pixels, 0 elsewhere
        mask      : (B, 1, H, W) – 1 at well pixels, 0 elsewhere
    """
    B = x.size(0)
    value_map = torch.zeros(B, 1, image_size, image_size, device=device)
    mask      = torch.zeros(B, 1, image_size, image_size, device=device)

    if frac_ratio is None:
        # original: purely random
        rows = torch.randint(0, image_size, (B, n_wells), device=device)
        cols = torch.randint(0, image_size, (B, n_wells), device=device)
        for b in range(B):
            value_map[b, 0, rows[b], cols[b]] = x[b, 0, rows[b], cols[b]]
            mask[b, 0, rows[b], cols[b]] = 1.0
    else:
        # stratified: n_frac wells from fracture pixels, rest from background
        n_frac = int(n_wells * frac_ratio)
        n_bg   = n_wells - n_frac
        for b in range(B):
            img = x[b, 0]                                         # (H, W)
            frac_locs = (img > 0.5).nonzero(as_tuple=False)      # (Nf, 2)
            bg_locs   = (img <= 0.5).nonzero(as_tuple=False)     # (Nb, 2)

            # fracture wells (fall back to random if not enough fracture pixels)
            if n_frac > 0 and len(frac_locs) >= n_frac:
                idx = torch.randperm(len(frac_locs), device=device)[:n_frac]
                r_f, c_f = frac_locs[idx, 0], frac_locs[idx, 1]
            else:
                r_f = torch.randint(0, image_size, (n_frac,), device=device)
                c_f = torch.randint(0, image_size, (n_frac,), device=device)

            # background wells
            if n_bg > 0 and len(bg_locs) >= n_bg:
                idx = torch.randperm(len(bg_locs), device=device)[:n_bg]
                r_b, c_b = bg_locs[idx, 0], bg_locs[idx, 1]
            else:
                r_b = torch.randint(0, image_size, (n_bg,), device=device)
                c_b = torch.randint(0, image_size, (n_bg,), device=device)

            rows = torch.cat([r_f, r_b]) if n_frac > 0 and n_bg > 0 \
                   else (r_f if n_bg == 0 else r_b)
            cols = torch.cat([c_f, c_b]) if n_frac > 0 and n_bg > 0 \
                   else (c_f if n_bg == 0 else c_b)

            value_map[b, 0, rows, cols] = img[rows, cols]
            mask[b, 0, rows, cols] = 1.0

    return value_map, mask


def p_losses(ldm, z_start, t, device, noise=None, loss_type="l2", context=None):
    if noise is None:
        noise = torch.randn_like(z_start)
    z_noisy = q_sample(x_start=z_start, t=t, noise=noise)
    eps_hat = ldm(z_noisy, t, context)
    if loss_type == "l1":
        ldm_loss = F.l1_loss(noise, eps_hat)
    elif loss_type == "l2":
        ldm_loss = F.mse_loss(noise, eps_hat)
    else:
        ldm_loss = F.smooth_l1_loss(noise, eps_hat)
    return z_noisy, eps_hat, ldm_loss


def consistency_loss(vae, z_t, eps_hat, t, value_map, mask, device, loss_type="mse"):
    """Decode predicted z_0 and compute pixel-space loss at well locations."""
    alpha_t = extract(alphas_cumprod, t, z_t.shape).to(device)  # (B,1,1,1)
    z_0_hat = (z_t - (1.0 - alpha_t).sqrt() * eps_hat) / alpha_t.sqrt()
    x_0_hat = vae.decode(z_0_hat)                               # (B,1,128,128)
    well_bool = mask.bool()
    if loss_type == "bce":
        return F.binary_cross_entropy(
            x_0_hat[well_bool].clamp(1e-6, 1 - 1e-6),
            value_map[well_bool],
        )
    return F.mse_loss(x_0_hat[well_bool], value_map[well_bool])


def plot_samples(epoch, decoded, output_dir, tag=""):
    fig, axes = plt.subplots(3, 3, figsize=(9, 9))
    for i, ax in enumerate(axes.flat):
        ax.imshow(decoded[i, 0].detach().cpu().numpy(), cmap="gray", vmin=0, vmax=1)
        ax.axis("off")
    plt.tight_layout()
    fig.savefig(str(output_dir / f"epoch-{epoch}{tag}.png"), dpi=80)
    plt.close("all")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    args = get_args()
    assert args.data_path is not None,    "data_path required"
    assert args.vae_config is not None,   "vae_config required"
    assert args.vae_checkpoint is not None, "vae_checkpoint required"

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.output_dir:
        output_dir = Path(args.output_dir)
    elif args.config:
        output_dir = Path("runs") / Path(args.config).stem
    else:
        output_dir = Path("runs") / "ldm_harddata"
    output_dir.mkdir(parents=True, exist_ok=True)

    device = args.device

    with open(output_dir / "config.yml", "w") as f:
        yaml.dump(vars(args), f)

    # --- models ---
    vae, vae_cfg = load_vae(args.vae_config, args.vae_checkpoint, device)

    cond_enc = CondEncoder(
        hidden_dim=args.cond_hidden_dim,
        image_size=args.image_size,
    ).to(device)

    ldm = Unet_SR(
        dim=128, channels=args.channels,
        dim_mults=tuple(args.dim_mults),
    ).to(device)

    if args.ldm_checkpoint:
        ldm.load_state_dict(torch.load(args.ldm_checkpoint, map_location=device))
        print(f"Loaded pretrained LDM from {args.ldm_checkpoint}")

    optimizer = Adam(
        list(ldm.parameters()) + list(cond_enc.parameters()),
        lr=args.lr,
    )

    # --- data ---
    dataset = FractureDataset(args.data_path)
    dataloader = DataLoader(dataset, batch_size=args.batchsize, shuffle=True)

    loss_log = open(output_dir / "loss.csv", "a")
    loss_log.write("epoch,step,ldm_loss,cons_loss,total_loss\n")

    for epoch in range(args.epochs):
        for step, batch in enumerate(dataloader):
            optimizer.zero_grad()
            x = batch.to(device)
            B = x.size(0)

            # encode to latent (frozen VAE, no grad needed)
            with torch.no_grad():
                z_0 = encode_z0(vae, vae_cfg, x)

            # sample frac_ratio for this batch, then build well inputs
            frac_ratio = sample_frac_ratio(args.frac_ratio_dist, args.frac_ratio)
            value_map, mask = build_well_inputs(
                x, args.n_wells, args.image_size, device, frac_ratio,
            )

            # CondEncoder: context (B,1,16,16)
            context = cond_enc(value_map, mask)

            # CFG dropout: blank context with prob p_uncond
            if args.p_uncond > 0:
                drop = torch.rand(B, device=device) < args.p_uncond
                context = context * (~drop).view(B, 1, 1, 1).float()

            # LDM forward
            t = torch.randint(0, timesteps, (B,), device=device).long()
            noise = torch.randn_like(z_0)
            z_t, eps_hat, ldm_l = p_losses(
                ldm, z_0, t, device, noise, args.loss, context,
            )

            # Fine-resolution consistency loss (gradients flow through frozen vae.decode)
            cons_l = consistency_loss(vae, z_t, eps_hat, t, value_map, mask, device, args.loss_cons)

            total = ldm_l + args.lambda_cons * cons_l
            total.backward()
            optimizer.step()

            if step % 50 == 0:
                print(
                    f"Epoch {epoch:4d} step {step:3d} | "
                    f"ldm {ldm_l.item():.5f}  cons {cons_l.item():.5f}  "
                    f"total {total.item():.5f}"
                )

            if epoch % args.save_every_epoch == 0 and step == 1:
                with torch.no_grad():
                    # decode current z_t estimate at t=0 for visualization
                    decoded = vae.decode(z_0[:9])
                plot_samples(epoch, decoded, output_dir, tag="-recon")

        loss_log.write(
            f"{epoch},{step},{ldm_l.item():.6f},{cons_l.item():.6f},{total.item():.6f}\n"
        )
        loss_log.flush()

    loss_log.close()
    torch.save(ldm.state_dict(), output_dir / "LDM.pt")
    torch.save(cond_enc.state_dict(), output_dir / "CondEncoder.pt")
    print(f"Saved to {output_dir}/")


if __name__ == "__main__":
    main()
