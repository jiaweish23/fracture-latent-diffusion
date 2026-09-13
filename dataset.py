import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms


class FractureDataset(Dataset):
    def __init__(self, data_path, binarize_threshold=None, ndim=2, raw=False):
        data = np.load(data_path)
        if raw:
            # continuous field already in [0,1] (e.g. TUDF) -> load as-is, no clipping
            # (the else-branch below would zero the 0..0.5 halo)
            data = data.astype("float32")
        elif binarize_threshold is not None:
            # voxelized 2D planes -> crisp binary network (3D case)
            data = (data > binarize_threshold).astype("float32")
        else:
            data[data > 3] = 1.
            data[data < 0.5] = 0.
        data = torch.from_numpy(data).float()
        # ensure shape (N, 1, *spatial): 2D -> (N,1,H,W), 3D -> (N,1,D,H,W)
        while data.dim() < ndim + 2:
            data = data.unsqueeze(1)
        self.K = data

    def __len__(self):
        return len(self.K)

    def __getitem__(self, idx):
        return self.K[idx]


def fine2coarse(fine, mode="Average", coarse_size=16):
    """Downsample a batch of fine-resolution images to coarse_size x coarse_size."""
    if mode in ("Average", "Average_rescale"):
        block_size = fine.size(-1) // coarse_size
        coarse = torch.zeros(fine.size(0), 1, coarse_size, coarse_size, device=fine.device)
        for i in range(coarse_size):
            for j in range(coarse_size):
                sub = fine[:, 0,
                           i * block_size:(i + 1) * block_size,
                           j * block_size:(j + 1) * block_size]
                coarse[:, 0, i, j] = torch.mean(sub, dim=(-2, -1))
        if mode == "Average_rescale":
            for i in range(fine.size(0)):
                mn, mx = coarse[i].min(), coarse[i].max()
                coarse[i] = (coarse[i] - mn) / (mx - mn + 1e-8) * 2.0
                coarse[i] = coarse[i].clamp(0., 1.)
    elif mode == "Bicubic":
        transform = transforms.Resize(
            (coarse_size, coarse_size),
            interpolation=transforms.InterpolationMode.BICUBIC)
        coarse = transform(fine).clamp(0., 1.)
    elif mode == "Nearest":
        transform = transforms.Resize(
            (coarse_size, coarse_size),
            interpolation=transforms.InterpolationMode.NEAREST)
        coarse = transform(fine)
    else:
        raise ValueError(f"Unknown upscale mode: {mode}")
    return coarse


class FractureDatasetWithContext(Dataset):
    """Returns (fine_image, coarse_context) pairs for the LDM-SR training."""

    def __init__(self, data_path, context_path=None, upscale_mode="Average", coarse_size=16):
        data = np.load(data_path)
        data[data > 3] = 1.
        data[data < 0.5] = 0.
        data = torch.from_numpy(data).float()
        if data.dim() < 4:
            data = data.unsqueeze(1)

        if context_path is not None:
            context = torch.from_numpy(np.load(context_path)).float()
        else:
            context = fine2coarse(data, mode=upscale_mode, coarse_size=coarse_size)

        self.K = data
        self.c = context.float()

    def __len__(self):
        return len(self.K)

    def __getitem__(self, idx):
        return self.K[idx], self.c[idx]


class CoarseContextDataset(Dataset):
    """Dataset for Train_CGAN_Create_Coarse_Context (the paper CGAN).

    Converts fine images to coarse (16x16), then returns (coarse_image, mask)
    where mask=0 at the nobs×nobs hard-data observation locations.
    """

    def __init__(self, data_path, obs_idx, upscale_mode="Average_rescale", coarse_size=16):
        data = np.load(data_path)
        b = data.shape[0]
        data[data > 3] = 1.
        data[data < 0.5] = 0.
        data = torch.from_numpy(data).float()
        if data.dim() < 4:
            data = data.unsqueeze(1)

        coarse = fine2coarse(data, mode=upscale_mode, coarse_size=coarse_size)

        mask = torch.ones(coarse_size, coarse_size)
        for i in obs_idx:
            for j in obs_idx:
                mask[i, j] = 0.
        mask = mask.unsqueeze(0).repeat(b, 1, 1, 1)

        self.K = coarse.float()
        self.Mask = mask.long()

    def __len__(self):
        return len(self.K)

    def __getitem__(self, idx):
        return self.K[idx], self.Mask[idx]
