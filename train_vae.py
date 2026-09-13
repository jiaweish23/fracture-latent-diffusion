"""
Train a VAE or AE to compress fracture images into a latent space.

Usage:
    python train_vae.py --config configs/case1_vae.yml          # 2D
    python train_vae.py --config configs/3d_vae.yml  --ndim 3  # 3D
"""

import argparse
import os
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
    p.add_argument("--config",           type=str,   default=None)
    p.add_argument("--device",           type=str,   default="cuda:0")
    p.add_argument("--ndim",             type=int,   default=2, choices=[2, 3])
    p.add_argument("--output_dir",       type=str,   default=None)
    p.add_argument("--model_name",       type=str,   default="UnetVAE",
                   choices=["UnetAE", "UnetVAE"])
    p.add_argument("--channels",         type=int,   default=1)
    p.add_argument("--latent_channels",  type=int,   default=1)
    p.add_argument("--image_size",       type=int,   default=128)
    p.add_argument("--latent_dim",       type=int,   default=256)
    p.add_argument("--dim",              type=int,   default=32)
    p.add_argument("--dim_mults",        nargs="+",  type=int, default=[1, 2, 4])
    p.add_argument("--kld_weight",       type=float, default=1e-6)
    p.add_argument("--lr",               type=float, default=1e-4)
    p.add_argument("--epochs",           type=int,   default=1001)
    p.add_argument("--batchsize",        type=int,   default=32)
    p.add_argument("--seed",             type=int,   default=13)
    p.add_argument("--flatten",          type=bool,  default=False)
    p.add_argument("--embedding",        type=bool,  default=True)
    p.add_argument("--output_activation",type=str,   default="Sigmoid")
    p.add_argument("--Downsample_type",  type=str,   default="Stride Convolution")
    p.add_argument("--data_path",        type=str,   required=False, default=None)
    p.add_argument("--save_every_epoch", type=int,   default=100)
    p.add_argument("--loss_type",        type=str,   default="l2",
                   choices=["l2", "BCEloss", "dice", "tversky"])
    p.add_argument("--binarize_threshold", type=float, default=None,
                   help="If set, binarize data as (x > threshold). For 3D plane data.")
    p.add_argument("--raw", type=bool, default=False,
                   help="Load a continuous [0,1] field (e.g. TUDF) as-is, no clipping/binarize.")
    p.add_argument("--tversky_alpha",    type=float, default=0.3,
                   help="Tversky FP weight (alpha<beta favors recall)")
    p.add_argument("--tversky_beta",     type=float, default=0.7,
                   help="Tversky FN weight")
    p.add_argument("--Load_Model",       type=bool,  default=False)
    p.add_argument("--Load_Model_Name",  type=str,   default="")
    p.set_defaults(**defaults)
    return p.parse_args()


def build_model(args):
    if args.ndim == 3:
        from models.dim3.VAE_Modules import UNetAE, UNetVAE
    else:
        from models.dim2.VAE_Modules import UNetAE, UNetVAE

    kwargs = dict(
        latent_dim=args.latent_dim,
        out_channels=args.latent_channels,
        dim=args.dim,
        in_channels=args.channels,
        dim_mults=args.dim_mults,
        Downsample_type=args.Downsample_type,
        flatten=args.flatten,
        output_activation=args.output_activation,
    )
    if args.ndim == 2:
        kwargs["embedding"] = args.embedding

    if args.model_name == "UnetAE":
        return UNetAE(**kwargs)
    return UNetVAE(**kwargs)


def _mid_slice(volume):
    """Return middle Z-slice of a 3D volume tensor (C, D, H, W) → (H, W)."""
    return volume[0, volume.shape[1] // 2].cpu().numpy()


def _render_iso(ax, volume, title, color, level=0.5):
    """Render a marching-cubes isosurface of a 3D volume tensor (C, D, H, W)."""
    from skimage import measure
    vol = volume[0].detach().cpu().numpy()
    n = vol.shape[0]
    try:
        verts, faces, _, _ = measure.marching_cubes(vol, level=level)
        mesh = Poly3DCollection(verts[faces], alpha=0.6)
        mesh.set_facecolor(color)
        mesh.set_edgecolor("none")
        ax.add_collection3d(mesh)
    except (ValueError, RuntimeError):
        pass  # empty/flat volume: nothing to surface
    ax.set_xlim(0, n); ax.set_ylim(0, n); ax.set_zlim(0, n)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(20, 35)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_title(title)


def _iou(recon, batch):
    p = (recon > 0.5).float()
    g = (batch > 0.5).float()
    inter = (p * g).sum()
    return (inter / (p.sum() + g.sum() - inter + 1e-6)).item()


def plot_func(epoch, batch, batch_recon, output_dir, model_name, ndim=2):
    mse = torch.nn.MSELoss()
    if ndim == 3:
        fig = plt.figure(figsize=(12, 6))
        for i in range(4):
            ax = fig.add_subplot(2, 4, i + 1, projection="3d")
            _render_iso(ax, batch[i], "Real", "steelblue")
            ax = fig.add_subplot(2, 4, i + 5, projection="3d")
            iou = _iou(batch_recon[i, 0], batch[i, 0])
            _render_iso(ax, batch_recon[i], f"Recon (IoU:{iou:.3f})", "indianred")
        plt.tight_layout()
        fig.savefig(str(output_dir / f"epoch-{epoch}-recon.png"), dpi=120)
        plt.close("all")
        return
    fig, axes = plt.subplots(nrows=2, ncols=4, figsize=(12, 6))
    for i in range(4):
        img = batch[i, 0].detach().cpu().numpy()
        rec = batch_recon[i, 0].detach().cpu().numpy()
        axes[0, i].pcolormesh(img, cmap="jet", vmin=0., vmax=1.)
        axes[0, i].set_title("Real")
        rmse = torch.sqrt(mse(batch_recon[i, 0], batch[i, 0])).item()
        im = axes[1, i].pcolormesh(rec, cmap="jet", vmin=0., vmax=1.)
        axes[1, i].set_title(f"Recon (RMSE:{rmse:.4f})")
    fig.colorbar(im)
    plt.tight_layout()
    fig.savefig(str(output_dir / f"epoch-{epoch}-recon.png"))
    plt.close("all")


def plot_func_vae(epoch, batch, batch_recon, samples, output_dir, ndim=2):
    mse = torch.nn.MSELoss()
    if ndim == 3:
        fig = plt.figure(figsize=(12, 9))
        for i in range(4):
            ax = fig.add_subplot(3, 4, i + 1, projection="3d")
            _render_iso(ax, batch[i], "Real", "steelblue")
            ax = fig.add_subplot(3, 4, i + 5, projection="3d")
            iou = _iou(batch_recon[i, 0], batch[i, 0])
            _render_iso(ax, batch_recon[i], f"Recon (IoU:{iou:.3f})", "indianred")
            ax = fig.add_subplot(3, 4, i + 9, projection="3d")
            _render_iso(ax, samples[i], "Sample", "seagreen")
        plt.tight_layout()
        fig.savefig(str(output_dir / f"epoch-{epoch}-vae.png"), dpi=120)
        plt.close("all")
        return
    fig, axes = plt.subplots(nrows=3, ncols=4, figsize=(12, 9))
    for i in range(4):
        img = batch[i, 0].detach().cpu().numpy()
        rec = batch_recon[i, 0].detach().cpu().numpy()
        smp = samples[i, 0].detach().cpu().numpy()
        axes[0, i].pcolormesh(img, cmap="jet", vmin=0., vmax=1.)
        axes[0, i].set_title("Real")
        rmse = torch.sqrt(mse(batch_recon[i, 0], batch[i, 0])).item()
        im = axes[1, i].pcolormesh(rec, cmap="jet", vmin=0., vmax=1.)
        axes[1, i].set_title(f"Recon (RMSE:{rmse:.4f})")
        axes[2, i].pcolormesh(smp, cmap="jet", vmin=0., vmax=1.)
        axes[2, i].set_title("Sample")
    fig.colorbar(im)
    plt.tight_layout()
    fig.savefig(str(output_dir / f"epoch-{epoch}-vae.png"))
    plt.close("all")


def main():
    args = get_args()
    assert args.data_path is not None, "data_path is required (set in config or --data_path)"

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.output_dir:
        output_dir = Path(args.output_dir)
    elif args.config:
        output_dir = Path("runs") / Path(args.config).stem
    else:
        output_dir = Path("runs") / "experiment"
    output_dir.mkdir(parents=True, exist_ok=True)

    device = args.device

    with open(output_dir / "VAE_config.yml", "w") as f:
        yaml.dump(vars(args), f)

    dataset = FractureDataset(args.data_path,
                              binarize_threshold=args.binarize_threshold,
                              ndim=args.ndim, raw=args.raw)
    dataloader = DataLoader(dataset, batch_size=args.batchsize, shuffle=True)

    model = build_model(args)
    if args.Load_Model and args.Load_Model_Name:
        model.load_state_dict(torch.load(args.Load_Model_Name))
    model.to(device)

    optimizer = Adam(model.parameters(), lr=args.lr)
    config = vars(args)

    loss_file = open(output_dir / "loss", "a")

    for epoch in range(args.epochs):
        for step, batch in enumerate(dataloader):
            optimizer.zero_grad()
            batch = batch.to(device)

            out = model(batch)
            loss_info = model.loss_function(*out, **config)
            loss = loss_info["loss"]

            if step % 200 == 0:
                print(f"Epoch {epoch} step {step}  loss: {loss.item():.6f}")

            loss.backward()
            optimizer.step()

            if epoch % args.save_every_epoch == 0 and step == 1:
                with torch.no_grad():
                    if args.model_name == "UnetVAE":
                        samples = model.sample(4)
                        plot_func_vae(epoch, batch, out[0], samples, output_dir, args.ndim)
                    else:
                        plot_func(epoch, batch, out[0], output_dir, args.model_name, args.ndim)

        del batch, out

        if epoch == 0:
            loss_file.write("  ".join(loss_info.keys()) + "\n")
        loss_file.write(f"{epoch}  " + "  ".join(f"{v.item():.6f}" for v in loss_info.values()) + "\n")
        loss_file.flush()

        # periodic checkpoint so training can be early-stopped without losing weights
        if epoch > 0 and epoch % args.save_every_epoch == 0:
            torch.save(model.state_dict(), output_dir / f"{args.model_name}.pt")
            print(f"[checkpoint] saved {args.model_name}.pt at epoch {epoch}", flush=True)

    loss_file.close()
    torch.save(model.state_dict(), output_dir / f"{args.model_name}.pt")
    print(f"Saved model to {output_dir / args.model_name}.pt")


if __name__ == "__main__":
    main()
