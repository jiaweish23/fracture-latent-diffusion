"""
Hard-data-conditioned EDM LDM (Route B on EDM).

Same imposition mechanism as the DDPM hard-data design:
  CondEncoder : sparse well obs (B,2,128,128) -> context (B,1,16,16)
  Unet_SR     : denoiser, context concatenated at the input
  VAE         : frozen
Loss:
  total = edm_loss(D_theta, z0)  +  lambda_cons * mse(decode(D_theta)[wells], y[wells])
where D_theta IS x0_hat (EDM denoiser), so no alpha_t reconstruction is needed.

Adds (vs the DDPM version): EDM preconditioning, log-normal sigma, EMA, grad clip,
LR warmup, latent standardization.  DPS guidance is layered on at inference.

Usage:
  python train_ldm_harddata_edm.py --config configs/case0_harddata_edm.yml --device cuda:0
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.optim import Adam
from torch.utils.data import DataLoader

from dataset import FractureDataset
from train_ldm import load_yaml, load_vae, encode
from train_ldm_harddata import build_well_inputs, sample_frac_ratio
from models.dim2.Modules import Unet_SR
from models.dim2.CondEncoder import CondEncoder
from models.dim2.Sampling_EDM import (
    EDMPrecondCond, edm_loss_cond, edm_sample_cond, EMA, clone_model,
)


def get_args():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=str, default=None)
    pre_args, _ = pre.parse_known_args()
    defaults = load_yaml(pre_args.config) if pre_args.config else {}

    p = argparse.ArgumentParser()
    p.add_argument("--config",            type=str,   default=None)
    p.add_argument("--device",            type=str,   default="cuda:0")
    p.add_argument("--output_dir",        type=str,   default=None)
    p.add_argument("--channels",          type=int,   default=1)
    p.add_argument("--image_size",        type=int,   default=128)
    p.add_argument("--dim",               type=int,   default=128)
    p.add_argument("--dim_mults",         nargs="+",  type=int, default=[1, 2, 4])
    p.add_argument("--lr",                type=float, default=2e-4)
    p.add_argument("--epochs",            type=int,   default=1001)
    p.add_argument("--batchsize",         type=int,   default=32)
    p.add_argument("--data_path",         type=str,   default=None)
    p.add_argument("--seed",              type=int,   default=101)
    p.add_argument("--save_every_epoch",  type=int,   default=50)
    p.add_argument("--vae_config",        type=str,   default=None)
    p.add_argument("--vae_checkpoint",    type=str,   default=None)
    # hard-data
    p.add_argument("--n_wells",           type=int,   default=9)
    p.add_argument("--lambda_cons",       type=float, default=0.1)
    p.add_argument("--loss_cons",         type=str,   default="mse",
                   choices=["mse", "bce"],
                   help="Fine-resolution consistency loss type at well pixels")
    p.add_argument("--cond_hidden_dim",   type=int,   default=32)
    p.add_argument("--p_uncond",          type=float, default=0.1)
    p.add_argument("--frac_ratio_dist",   type=str,   default="beta_25")
    p.add_argument("--frac_ratio",        type=float, default=0.5)
    # EDM
    p.add_argument("--sigma_data",        type=float, default=None)
    p.add_argument("--P_mean",            type=float, default=-1.2)
    p.add_argument("--P_std",             type=float, default=1.2)
    p.add_argument("--sigma_min",         type=float, default=0.002)
    p.add_argument("--sigma_max",         type=float, default=80.0)
    p.add_argument("--rho",               type=float, default=7.0)
    p.add_argument("--num_steps",         type=int,   default=32)
    p.add_argument("--ema_decay",         type=float, default=0.999)
    p.add_argument("--grad_clip",         type=float, default=1.0)
    p.add_argument("--warmup_steps",      type=int,   default=500)
    p.set_defaults(**defaults)
    return p.parse_args()


@torch.no_grad()
def monitor(epoch, precond_ema, cond_ema, vae, vae_cfg, x_ref, latent_shape,
            latent_mean, args, output_dir, device):
    """Conditional samples (no DPS) honouring wells taken from x_ref."""
    frac_ratio = sample_frac_ratio("beta_22")
    value_map, mask = build_well_inputs(x_ref, args.n_wells, args.image_size,
                                        device, frac_ratio)
    context = cond_ema(value_map, mask)
    z = edm_sample_cond(precond_ema, context, (x_ref.size(0), *latent_shape), device,
                        num_steps=args.num_steps, sigma_min=args.sigma_min,
                        sigma_max=args.sigma_max, rho=args.rho)
    img = vae.decode(z + latent_mean)[:, 0].cpu().numpy()
    fig, axes = plt.subplots(2, x_ref.size(0), figsize=(3 * x_ref.size(0), 6))
    gt = x_ref[:, 0].cpu().numpy()
    wl = mask[:, 0].cpu().numpy()
    for i in range(x_ref.size(0)):
        axes[0, i].imshow(gt[i], cmap="gray_r"); axes[0, i].set_xticks([]); axes[0, i].set_yticks([])
        ys, xs = np.where(wl[i] > 0)
        axes[0, i].scatter(xs, ys, c="red", s=8)
        if i == 0: axes[0, i].set_ylabel("GT + wells")
        axes[1, i].imshow(img[i] > 0.5, cmap="gray_r"); axes[1, i].set_xticks([]); axes[1, i].set_yticks([])
        axes[1, i].scatter(xs, ys, c="red", s=8)
        if i == 0: axes[1, i].set_ylabel("cond sample")
    plt.tight_layout(); fig.savefig(str(output_dir / f"epoch-{epoch}-hd.png"), dpi=100)
    plt.close("all")


def main():
    args = get_args()
    assert args.data_path and args.vae_config and args.vae_checkpoint
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    output_dir = Path(args.output_dir) if args.output_dir else Path("runs") / Path(args.config).stem
    output_dir.mkdir(parents=True, exist_ok=True)
    device = args.device
    with open(output_dir / "config.yml", "w") as f:
        yaml.dump(vars(args), f)

    dataset = FractureDataset(args.data_path, ndim=2)
    dataloader = DataLoader(dataset, batch_size=args.batchsize, shuffle=True)
    vae, vae_cfg = load_vae(args.vae_config, args.vae_checkpoint, device, ndim=2)

    # latent stats
    sums = sumsq = count = 0.0; latent_shape = None
    with torch.no_grad():
        for batch in dataloader:
            z = encode(vae, vae_cfg, batch.to(device))
            if latent_shape is None: latent_shape = tuple(z.shape[1:])
            sums += z.sum().item(); sumsq += (z ** 2).sum().item(); count += z.numel()
    latent_mean = sums / count
    latent_std = float(np.sqrt(max(sumsq / count - latent_mean ** 2, 1e-12)))
    sigma_data = args.sigma_data if args.sigma_data is not None else latent_std
    print(f"[latent] shape={latent_shape} mean={latent_mean:.4f} std={latent_std:.4f} -> sigma_data={sigma_data:.4f}")

    cond_enc = CondEncoder(hidden_dim=args.cond_hidden_dim, image_size=args.image_size).to(device)
    ldm = Unet_SR(dim=args.dim, channels=args.channels, dim_mults=tuple(args.dim_mults)).to(device)
    precond = EDMPrecondCond(ldm, sigma_data=sigma_data).to(device)

    ema_ldm = EMA(ldm, decay=args.ema_decay)
    ema_cond = EMA(cond_enc, decay=args.ema_decay)
    ldm_eval = clone_model(ldm).to(device); cond_eval = clone_model(cond_enc).to(device)
    precond_eval = EDMPrecondCond(ldm_eval, sigma_data=sigma_data).to(device)

    n_params = sum(p.numel() for p in ldm.parameters()) + sum(p.numel() for p in cond_enc.parameters())
    print(f"[model] EDM hard-data Unet_SR + CondEncoder  params={n_params/1e6:.1f}M")

    optimizer = Adam(list(ldm.parameters()) + list(cond_enc.parameters()), lr=args.lr)
    loss_log = open(output_dir / "loss", "a")

    x_ref = next(iter(dataloader))[:6].to(device)
    global_step = 0
    for epoch in range(args.epochs):
        for batch in dataloader:
            lr = args.lr * min(1.0, (global_step + 1) / max(1, args.warmup_steps))
            for g in optimizer.param_groups: g["lr"] = lr

            optimizer.zero_grad()
            x = batch.to(device)
            B = x.size(0)
            with torch.no_grad():
                z0 = encode(vae, vae_cfg, x) - latent_mean

            frac_ratio = sample_frac_ratio(args.frac_ratio_dist, args.frac_ratio)
            value_map, mask = build_well_inputs(x, args.n_wells, args.image_size, device, frac_ratio)
            context = cond_enc(value_map, mask)
            if args.p_uncond > 0:
                # CFG dropout: blank the context AND the wells together, so dropped
                # (unconditional) samples are never penalised by the consistency loss
                # for wells the model cannot see.
                keep = (torch.rand(B, device=device) >= args.p_uncond).view(B, 1, 1, 1).float()
                context = context * keep
                mask = mask * keep

            ldm_l, D = edm_loss_cond(precond, z0, context, P_mean=args.P_mean, P_std=args.P_std)
            x0_img = vae.decode(D + latent_mean)
            wb = mask.bool()
            if not wb.any():
                cons_l = x0_img.sum() * 0.0
            elif args.loss_cons == "bce":
                cons_l = F.binary_cross_entropy(
                    x0_img[wb].clamp(1e-6, 1 - 1e-6), value_map[wb])
            else:
                cons_l = F.mse_loss(x0_img[wb], value_map[wb])
            total = ldm_l + args.lambda_cons * cons_l
            total.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                list(ldm.parameters()) + list(cond_enc.parameters()), args.grad_clip)
            optimizer.step()
            ema_ldm.update(ldm); ema_cond.update(cond_enc)
            global_step += 1

        loss_log.write(f"{epoch} {ldm_l.item():.6f} {cons_l.item():.6f} {float(grad_norm):.4f}\n")
        loss_log.flush()
        if epoch % 20 == 0:
            print(f"Epoch {epoch}  ldm {ldm_l.item():.5f}  cons {cons_l.item():.5f}  "
                  f"grad {float(grad_norm):.3f}  lr {lr:.2e}", flush=True)

        if epoch % args.save_every_epoch == 0:
            ema_ldm.copy_to(ldm_eval); ema_cond.copy_to(cond_eval)
            monitor(epoch, precond_eval, cond_eval, vae, vae_cfg, x_ref,
                    latent_shape, latent_mean, args, output_dir, device)
            if epoch > 0:
                torch.save(ldm.state_dict(), output_dir / "LDM.pt")
                torch.save(ema_ldm.state_dict(), output_dir / "LDM_ema.pt")
                torch.save(cond_enc.state_dict(), output_dir / "CondEncoder.pt")
                torch.save(ema_cond.state_dict(), output_dir / "CondEncoder_ema.pt")
                with open(output_dir / "latent_stats.yml", "w") as f:
                    yaml.dump(dict(latent_mean=latent_mean, sigma_data=sigma_data,
                                   latent_shape=list(latent_shape)), f)

    ema_ldm.copy_to(ldm_eval); ema_cond.copy_to(cond_eval)
    torch.save(ldm.state_dict(), output_dir / "LDM.pt")
    torch.save(ema_ldm.state_dict(), output_dir / "LDM_ema.pt")
    torch.save(cond_enc.state_dict(), output_dir / "CondEncoder.pt")
    torch.save(ema_cond.state_dict(), output_dir / "CondEncoder_ema.pt")
    with open(output_dir / "latent_stats.yml", "w") as f:
        yaml.dump(dict(latent_mean=latent_mean, sigma_data=sigma_data,
                       latent_shape=list(latent_shape)), f)
    loss_log.close()
    print(f"Saved hard-data EDM model to {output_dir}/")


if __name__ == "__main__":
    main()
