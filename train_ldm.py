"""
Train an unconditional Latent Diffusion Model (LDM) in the VAE latent space.

Usage:
    python train_ldm.py --config configs/case1_ldm.yml           # 2D
    python train_ldm.py --config configs/3d_ldm.yml  --ndim 3   # 3D
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import torch
import torch.nn.functional as F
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
    p.add_argument("--config",            type=str,   default=None)
    p.add_argument("--device",            type=str,   default="cuda:0")
    p.add_argument("--ndim",              type=int,   default=2, choices=[2, 3])
    p.add_argument("--output_dir",        type=str,   default=None)
    p.add_argument("--channels",          type=int,   default=1)
    p.add_argument("--lr",                type=float, default=1e-5)
    p.add_argument("--epochs",            type=int,   default=1001)
    p.add_argument("--batchsize",         type=int,   default=32)
    p.add_argument("--data_path",         type=str,   default=None)
    p.add_argument("--seed",              type=int,   default=101)
    p.add_argument("--loss",              type=str,   default="l2",
                   choices=["l1", "l2", "huber"])
    p.add_argument("--save_every_epoch",  type=int,   default=100)
    p.add_argument("--binarize_threshold", type=float, default=None,
                   help="If set, binarize data as (x > threshold). Use 0.2 for 3D plane data.")
    p.add_argument("--rescale_z",         type=bool,  default=False)
    p.add_argument("--vae_config",        type=str,   default=None)
    p.add_argument("--vae_checkpoint",    type=str,   default=None)
    p.add_argument("--dim_mults",         nargs="+",  type=int, default=[1, 2, 4])
    p.add_argument("--Load_Model",        type=bool,  default=False)
    p.add_argument("--Load_Model_Name",   type=str,   default="")
    p.set_defaults(**defaults)
    return p.parse_args()


def get_modules(ndim):
    if ndim == 3:
        from models.dim3.Modules import Unet
        from models.dim3.VAE_Modules import UNetAE, UNetVAE
        from models.dim3.Sampling import q_sample, sample, timesteps
    else:
        from models.dim2.Modules import Unet
        from models.dim2.VAE_Modules import UNetAE, UNetVAE
        from models.dim2.Sampling import q_sample, sample, timesteps
    return Unet, UNetAE, UNetVAE, q_sample, sample, timesteps


def load_vae(vae_config_path, vae_checkpoint_path, device, ndim=2):
    if ndim == 3:
        from models.dim3.VAE_Modules import UNetAE, UNetVAE
    else:
        from models.dim2.VAE_Modules import UNetAE, UNetVAE

    cfg = load_yaml(vae_config_path)
    kwargs = dict(
        latent_dim=cfg["latent_dim"], out_channels=cfg["latent_channels"],
        dim=cfg["dim"], in_channels=cfg["channels"],
        dim_mults=cfg["dim_mults"], Downsample_type=cfg["Downsample_type"],
        flatten=cfg["flatten"], output_activation=cfg["output_activation"],
    )
    if ndim == 2:
        kwargs["embedding"] = cfg.get("embedding", True)

    vae = UNetAE(**kwargs) if cfg["model_name"] == "UnetAE" else UNetVAE(**kwargs)
    vae.load_state_dict(torch.load(vae_checkpoint_path, map_location=device))
    for p in vae.parameters():
        p.requires_grad = False
    vae.to(device)
    vae.eval()
    return vae, cfg


def encode(vae, vae_cfg, batch):
    if vae_cfg["model_name"] == "UnetAE":
        return vae.encode(batch)
    return vae.reparameterize(*vae.encode(batch))


def p_losses(model, x_start, t, device, q_sample_fn, noise=None, loss_type="l2"):
    if noise is None:
        noise = torch.randn_like(x_start, device=device)
    x_noisy = q_sample_fn(x_start=x_start, t=t, noise=noise)
    predicted = model(x_noisy, t)
    if loss_type == "l1":
        return F.l1_loss(noise, predicted)
    elif loss_type == "l2":
        return F.mse_loss(noise, predicted)
    return F.smooth_l1_loss(noise, predicted)


def _render_iso(ax, vol, color, level=0.5):
    """Marching-cubes isosurface of a 3D volume array (D, H, W)."""
    from skimage import measure
    vol = np.asarray(vol)
    n = vol.shape[0]
    try:
        verts, faces, _, _ = measure.marching_cubes(vol, level=level)
        mesh = Poly3DCollection(verts[faces], alpha=0.6)
        mesh.set_facecolor(color); mesh.set_edgecolor("none")
        ax.add_collection3d(mesh)
    except (ValueError, RuntimeError):
        pass
    ax.set_xlim(0, n); ax.set_ylim(0, n); ax.set_zlim(0, n)
    ax.set_box_aspect((1, 1, 1)); ax.view_init(20, 35)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])


def plot(epoch, samples, output_dir, tag="", ndim=2):
    if ndim == 3 and tag == "-x":
        # decoded volumes: render isosurfaces (binarized at 0.5)
        fig = plt.figure(figsize=(12, 12))
        for i in range(9):
            ax = fig.add_subplot(3, 3, i + 1, projection="3d")
            _render_iso(ax, (samples[i, 0].cpu().detach().numpy() > 0.5).astype(float),
                        "indianred")
        plt.tight_layout()
        fig.savefig(str(output_dir / f"epoch-{epoch}{tag}.png"), dpi=110)
        plt.close("all")
        return
    fig, axes = plt.subplots(3, 3, figsize=(12, 6))
    for i, ax in enumerate(axes.flat):
        img = samples[i, 0].cpu().detach().numpy()
        if ndim == 3:
            img = img[img.shape[0] // 2]  # latent mid-slice (tag="-z")
        ax.imshow(img, cmap="jet")
    fig.colorbar(axes.flat[-1].images[0])
    plt.tight_layout()
    fig.savefig(str(output_dir / f"epoch-{epoch}{tag}.png"))
    plt.close("all")


def main():
    args = get_args()
    assert args.data_path is not None, "data_path required"
    assert args.vae_config is not None, "vae_config required"
    assert args.vae_checkpoint is not None, "vae_checkpoint required"

    ndim = args.ndim
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.output_dir:
        output_dir = Path(args.output_dir)
    elif args.config:
        output_dir = Path("runs") / Path(args.config).stem
    else:
        output_dir = Path("runs") / "ldm"
    output_dir.mkdir(parents=True, exist_ok=True)

    device = args.device

    with open(output_dir / "LDM_config.yml", "w") as f:
        yaml.dump(vars(args), f)

    Unet, UNetAE, UNetVAE, q_sample, sample, timesteps = get_modules(ndim)

    dataset = FractureDataset(args.data_path,
                              binarize_threshold=args.binarize_threshold, ndim=ndim)
    dataloader = DataLoader(dataset, batch_size=args.batchsize, shuffle=True)

    model = Unet(dim=128, channels=args.channels, dim_mults=tuple(args.dim_mults))
    if args.Load_Model and args.Load_Model_Name:
        model.load_state_dict(torch.load(args.Load_Model_Name))
    model.to(device)

    vae, vae_cfg = load_vae(args.vae_config, args.vae_checkpoint, device, ndim)

    std = 1.0
    if args.rescale_z:
        variances = []
        with torch.no_grad():
            for batch in dataloader:
                z = encode(vae, vae_cfg, batch.to(device))
                variances.append(torch.std(z).item())
        std = float(np.mean(variances))

    optimizer = Adam(model.parameters(), lr=args.lr)
    loss_log = open(output_dir / "loss", "a")

    for epoch in range(args.epochs):
        for step, batch in enumerate(dataloader):
            optimizer.zero_grad()
            batch = batch.to(device)

            with torch.no_grad():
                z = encode(vae, vae_cfg, batch)
                if vae_cfg.get("flatten", False):
                    h = int(np.sqrt(vae_cfg["latent_dim"]))
                    z = z.reshape(-1, 1, h, h)
                if args.rescale_z:
                    z = z / std

            t = torch.randint(0, timesteps, (batch.size(0),), device=device).long()
            loss = p_losses(model, z, t, device, q_sample, loss_type=args.loss)

            if step % 50 == 0:
                print(f"Epoch {epoch} step {step}  loss: {loss.item():.6f}")

            loss.backward()
            optimizer.step()

            if epoch % args.save_every_epoch == 0 and step == 1:
                with torch.no_grad():
                    if ndim == 3:
                        s = sample(model, z.shape)
                    else:
                        s = sample(model, image_size=z.size(-1), batch_size=9, channels=args.channels)
                    s_t = torch.Tensor(s[-1]).float().to(device)
                    plot(epoch, s_t, output_dir, tag="-z", ndim=ndim)

                    if args.rescale_z:
                        s_t = s_t * std
                    if vae_cfg.get("flatten", False):
                        s_t = s_t.reshape(-1, vae_cfg["latent_dim"])
                    decoded = vae.decode(s_t)
                    plot(epoch, decoded, output_dir, tag="-x", ndim=ndim)

        loss_log.write(f"{epoch} {loss.item():.6f}\n")
        loss_log.flush()

        if epoch % args.save_every_epoch == 0 and epoch > 0:
            torch.save(model.state_dict(), output_dir / "LDM.pt")
            torch.save(model.state_dict(), output_dir / f"LDM_epoch{epoch}.pt")

    loss_log.close()
    torch.save(model.state_dict(), output_dir / "LDM.pt")
    print(f"Saved to {output_dir / 'LDM.pt'}")


if __name__ == "__main__":
    main()
