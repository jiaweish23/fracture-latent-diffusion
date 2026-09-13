"""
Route B: train a 3D Latent Diffusion Model using the EDM formulation
(Karras et al. 2022) in the frozen Tversky-VAE latent space.

Physically separate from train_ldm.py (the reproducible DDPM/Route-A baseline),
which is left untouched. Key differences vs Route A:
  - EDM preconditioning (x0-denoiser) instead of epsilon-prediction
  - log-normal sigma sampling + EDM loss weighting (no fixed timestep grid)
  - Heun 2nd-order ODE sampler (tens of steps, not 1000)
  - EMA of the weights (decay 0.9999) — sampling/eval uses the EMA model
  - principled latent standardization (subtract mean; sigma_data = latent std)

Usage:
    python train_ldm_edm.py --config configs/3d_ldm_edm.yml --device cuda:0
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import torch
import yaml
from torch.optim import Adam
from torch.utils.data import DataLoader

from dataset import FractureDataset
from train_ldm import load_yaml, load_vae, encode          # reuse Route-A helpers
# Unet is imported in main() per --ndim; the EDM module is dimension-agnostic.
from models.dim2.Sampling_EDM import (
    EDMPrecond, edm_loss, edm_sample, EMA, clone_model,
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
    p.add_argument("--ndim",              type=int,   default=3, choices=[2, 3])
    p.add_argument("--channels",          type=int,   default=1)
    p.add_argument("--dim",               type=int,   default=128)
    p.add_argument("--dim_mults",         nargs="+",  type=int, default=[1, 2, 4, 8])
    p.add_argument("--lr",                type=float, default=1e-4)
    p.add_argument("--epochs",            type=int,   default=1001)
    p.add_argument("--batchsize",         type=int,   default=32)
    p.add_argument("--data_path",         type=str,   default=None)
    p.add_argument("--binarize_threshold", type=float, default=0.2)
    p.add_argument("--seed",              type=int,   default=101)
    p.add_argument("--save_every_epoch",  type=int,   default=50)
    p.add_argument("--vae_config",        type=str,   default=None)
    p.add_argument("--vae_checkpoint",    type=str,   default=None)
    # EDM hyperparameters (Karras defaults)
    p.add_argument("--sigma_data",        type=float, default=None,
                   help="If None, measured from the latent std at startup.")
    p.add_argument("--P_mean",            type=float, default=-1.2)
    p.add_argument("--P_std",             type=float, default=1.2)
    p.add_argument("--sigma_min",         type=float, default=0.002)
    p.add_argument("--sigma_max",         type=float, default=80.0)
    p.add_argument("--rho",               type=float, default=7.0)
    p.add_argument("--num_steps",         type=int,   default=32)
    p.add_argument("--ema_decay",         type=float, default=0.999)
    p.add_argument("--grad_clip",         type=float, default=1.0,
                   help="Max grad-norm; clips the tiny-sigma gradient spikes that diverge EDM.")
    p.add_argument("--warmup_steps",      type=int,   default=500,
                   help="Linear LR warmup over the first N optimizer steps.")
    p.set_defaults(**defaults)
    return p.parse_args()


def _render_iso(ax, vol, color, level=0.5):
    from skimage import measure
    vol = np.asarray(vol); n = vol.shape[0]
    try:
        v, f, _, _ = measure.marching_cubes(vol, level=level)
        m = Poly3DCollection(v[f], alpha=0.6)
        m.set_facecolor(color); m.set_edgecolor("none")
        ax.add_collection3d(m)
    except (ValueError, RuntimeError):
        pass
    ax.set_xlim(0, n); ax.set_ylim(0, n); ax.set_zlim(0, n)
    ax.set_box_aspect((1, 1, 1)); ax.view_init(20, 35)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])


@torch.no_grad()
def sample_and_plot(epoch, precond_ema, vae, vae_cfg, latent_shape, latent_mean,
                    args, output_dir, device):
    z = edm_sample(precond_ema, (9, *latent_shape), device,
                   num_steps=args.num_steps, sigma_min=args.sigma_min,
                   sigma_max=args.sigma_max, rho=args.rho)
    z = z + latent_mean                                    # undo centering
    x = vae.decode(z)
    vols = (x[:, 0].cpu().numpy() > 0.5).astype(float)
    fig = plt.figure(figsize=(12, 12))
    for i in range(9):
        if args.ndim == 3:
            ax = fig.add_subplot(3, 3, i + 1, projection="3d")
            _render_iso(ax, vols[i], "indianred")
        else:
            ax = fig.add_subplot(3, 3, i + 1)
            ax.imshow(vols[i], cmap="gray_r"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"frac={vols[i].mean() * 100:.1f}%", fontsize=9)
    plt.tight_layout()
    fig.savefig(str(output_dir / f"epoch-{epoch}-edm.png"), dpi=110)
    plt.close("all")


def main():
    args = get_args()
    assert args.data_path and args.vae_config and args.vae_checkpoint

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    output_dir = Path(args.output_dir) if args.output_dir else Path("runs") / Path(args.config).stem
    output_dir.mkdir(parents=True, exist_ok=True)
    device = args.device

    with open(output_dir / "LDM_config.yml", "w") as f:
        yaml.dump(vars(args), f)

    if args.ndim == 3:
        from models.dim3.Modules import Unet
    else:
        from models.dim2.Modules import Unet

    dataset = FractureDataset(args.data_path,
                              binarize_threshold=args.binarize_threshold, ndim=args.ndim)
    dataloader = DataLoader(dataset, batch_size=args.batchsize, shuffle=True)

    vae, vae_cfg = load_vae(args.vae_config, args.vae_checkpoint, device, ndim=args.ndim)

    # --- measure latent statistics (mean for centering, std -> sigma_data) ---
    sums = sumsq = count = 0.0
    latent_shape = None
    with torch.no_grad():
        for batch in dataloader:
            z = encode(vae, vae_cfg, batch.to(device))
            if latent_shape is None:
                latent_shape = tuple(z.shape[1:])
            sums += z.sum().item(); sumsq += (z ** 2).sum().item()
            count += z.numel()
    latent_mean = sums / count
    latent_std = float(np.sqrt(max(sumsq / count - latent_mean ** 2, 1e-12)))
    sigma_data = args.sigma_data if args.sigma_data is not None else latent_std
    print(f"[latent] shape={latent_shape}  mean={latent_mean:.4f}  "
          f"std={latent_std:.4f}  -> sigma_data={sigma_data:.4f}")

    # --- model + EDM preconditioning + EMA ---
    model = Unet(dim=args.dim, channels=args.channels, dim_mults=tuple(args.dim_mults)).to(device)
    precond = EDMPrecond(model, sigma_data=sigma_data).to(device)
    ema = EMA(model, decay=args.ema_decay)
    ema_model = clone_model(model).to(device)
    precond_ema = EDMPrecond(ema_model, sigma_data=sigma_data).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] EDM {args.ndim}D Unet  dim={args.dim} mults={tuple(args.dim_mults)}  "
          f"params={n_params/1e6:.1f}M")

    optimizer = Adam(model.parameters(), lr=args.lr)
    loss_log = open(output_dir / "loss", "a")

    global_step = 0
    for epoch in range(args.epochs):
        for batch in dataloader:
            # linear LR warmup
            lr = args.lr * min(1.0, (global_step + 1) / max(1, args.warmup_steps))
            for g in optimizer.param_groups:
                g["lr"] = lr

            optimizer.zero_grad()
            with torch.no_grad():
                z = encode(vae, vae_cfg, batch.to(device)) - latent_mean
            loss = edm_loss(precond, z, P_mean=args.P_mean, P_std=args.P_std)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            ema.update(model)
            global_step += 1

        loss_log.write(f"{epoch} {loss.item():.6f} {float(grad_norm):.4f}\n"); loss_log.flush()
        if epoch % 20 == 0:
            print(f"Epoch {epoch}  loss: {loss.item():.6f}  grad_norm: {float(grad_norm):.3f}  lr: {lr:.2e}", flush=True)

        if epoch % args.save_every_epoch == 0:
            ema.copy_to(ema_model)
            sample_and_plot(epoch, precond_ema, vae, vae_cfg, latent_shape,
                            latent_mean, args, output_dir, device)
            if epoch > 0:
                torch.save(model.state_dict(), output_dir / "LDM.pt")
                torch.save(ema.state_dict(), output_dir / "LDM_ema.pt")
                # persist latent stats needed for sampling
                with open(output_dir / "latent_stats.yml", "w") as f:
                    yaml.dump(dict(latent_mean=latent_mean, sigma_data=sigma_data,
                                   latent_shape=list(latent_shape)), f)

    ema.copy_to(ema_model)
    torch.save(model.state_dict(), output_dir / "LDM.pt")
    torch.save(ema.state_dict(), output_dir / "LDM_ema.pt")
    with open(output_dir / "latent_stats.yml", "w") as f:
        yaml.dump(dict(latent_mean=latent_mean, sigma_data=sigma_data,
                       latent_shape=list(latent_shape)), f)
    loss_log.close()
    print(f"Saved EDM model to {output_dir/'LDM.pt'} and LDM_ema.pt")


if __name__ == "__main__":
    main()
