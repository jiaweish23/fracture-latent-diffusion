"""Shared helpers for evaluation/plot scripts."""

import numpy as np
import torch
import yaml

from Modules import Unet, Unet_SR
from VAE_Modules import UNetAE, UNetVAE


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def load_vae(vae_config_path, vae_checkpoint_path, device):
    """Build and load a frozen VAE from saved config + checkpoint.

    Supports both 2D (ndim=2, default) and 3D (ndim=3) configs.
    The config file should contain ndim=3 to select the 3D architecture.
    """
    cfg = load_yaml(vae_config_path)
    ndim = cfg.get("ndim", 2)

    if ndim == 3:
        from models.dim3.VAE_Modules import UNetAE as _UNetAE, UNetVAE as _UNetVAE
    else:
        _UNetAE, _UNetVAE = UNetAE, UNetVAE

    kwargs = dict(
        latent_dim=cfg["latent_dim"], out_channels=cfg["latent_channels"],
        dim=cfg["dim"], in_channels=cfg["channels"],
        dim_mults=cfg["dim_mults"], Downsample_type=cfg["Downsample_type"],
        flatten=cfg["flatten"], output_activation=cfg["output_activation"],
    )
    if ndim == 2:
        kwargs["embedding"] = cfg.get("embedding", True)

    vae = _UNetAE(**kwargs) if cfg["model_name"] == "UnetAE" else _UNetVAE(**kwargs)
    vae.load_state_dict(torch.load(vae_checkpoint_path, map_location=device))
    for p in vae.parameters():
        p.requires_grad = False
    vae.to(device)
    vae.eval()
    return vae, cfg


def vae_decode(vae, vae_cfg, z):
    if vae_cfg.get("flatten", False):
        z = z.reshape(-1, vae_cfg["latent_dim"])
    return vae.decode(z)


def load_fracture_data(data_path, n=None, seed=None):
    """Load, threshold, and optionally subsample a fracture dataset."""
    if seed is not None:
        np.random.seed(seed)
    data = np.load(data_path)
    data[data > 3] = 1.
    data[data < 0.5] = 0.
    if n is not None and n < len(data):
        idx = np.random.choice(len(data), n, replace=False)
        data = data[idx]
    data = torch.from_numpy(data).float()
    if data.dim() < 4:
        data = data.unsqueeze(1)
    return data


LATENT_SIZE_2D = 16
LATENT_SIZE_3D = 8   # 32x32x32 input → 2 stride-2 ops → 8x8x8


@torch.no_grad()
def generate_unconditional(ldm, vae, vae_cfg, n_samples, batch_size=32, device="cuda:0"):
    """Generate n_samples unconditional realizations via DDIM."""
    ndim = vae_cfg.get("ndim", 2)
    if ndim == 3:
        from models.dim3.Sampling import p_sample_ddim_loop
        latent_shape = (1, LATENT_SIZE_3D, LATENT_SIZE_3D, LATENT_SIZE_3D)
    else:
        from models.dim2.Sampling import p_sample_ddim_loop
        latent_shape = (1, LATENT_SIZE_2D, LATENT_SIZE_2D)

    samples = []
    for start in range(0, n_samples, batch_size):
        b = min(batch_size, n_samples - start)
        z = torch.tensor(
            p_sample_ddim_loop(ldm, shape=(b, *latent_shape))[-1],
        ).float().to(device)
        x = vae_decode(vae, vae_cfg, z)
        samples.append(x.cpu())
    return torch.cat(samples, dim=0)


@torch.no_grad()
def generate_conditional(ldm_sr, vae, vae_cfg, context, device="cuda:0"):
    """Generate one batch of conditional realizations via DDIM (2D only)."""
    from models.dim2.Sampling import p_sample_ddim_loop
    b = context.size(0)
    z = torch.tensor(
        p_sample_ddim_loop(ldm_sr, shape=(b, 1, LATENT_SIZE_2D, LATENT_SIZE_2D),
                           Guided=True, c=context)[-1],
    ).float().to(device)
    return vae_decode(vae, vae_cfg, z)


def set_deterministic(enabled=True):
    """Make DPS sampling reproducible.

    DPS backprops through the frozen VAE decoder, and conv3d backward on CUDA accumulates
    with atomicAdd; float addition is not associative, so the reduction order -- and the
    result -- changes run to run.  Measured on runs/3d_harddata_binfromtudf_w12: two
    identical-seed generations differed in 14400 voxels (11% of the volume).  Forward-only
    sampling (w_dps=0) is already bitwise deterministic, so this only matters with DPS.
    cudnn.deterministic restores bitwise reproducibility (verified max|diff| = 0) at a
    modest speed cost; it selects different algorithms, so absolute numbers shift slightly
    versus previously recorded non-deterministic runs.
    """
    torch.backends.cudnn.deterministic = bool(enabled)
    torch.backends.cudnn.benchmark = False
