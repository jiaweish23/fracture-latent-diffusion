"""
Hard-data-conditioned 3D EDM LDM (Route B on EDM, 3D).

Unified model (same as the 2D case0_harddata_edm_bce design):
  CondEncoder3D : sparse vertical-well obs (B,2,32,32,32) -> context (B,1,8,8,8)
  Unet_SR (3D)  : EDM denoiser, context concatenated at the input
  VAE           : frozen 3d_vae_tversky (binary fracture latent, 1x8x8x8)

Wells are VERTICAL BOREHOLES: each well is a full depth column at a footprint (h,w),
placed with a beta-bias toward fracture-rich columns (beta~1 = light bias).  See
runs/3d_harddata_viz/ for the design rationale.

Loss:
  total = edm_loss(D, z0) + lambda_cons * class_balanced_BCE(decode(D)[wells], y[wells])
The consistency term averages the fracture-voxel and matrix-voxel BCE separately so the
rare fracture observations are not drowned by the many matrix observations.

CFG: p_uncond dropout blanks context AND mask together (dropped samples = unconditional,
never penalised by consistency).  DPS is layered on at inference (edm_sample_cfg_dps).

Built on the proven-stable 3d_ldm_edm recipe (grad_clip=1.0, ema_decay=0.999, lr warmup)
to avoid the divergence seen in runs/3d_ldm_edm_diverged.

Usage:
  python train_ldm_harddata_edm_3d.py --config configs/3d_harddata_edm.yml --device cuda:0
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
from models.dim3.Modules import Unet_SR
from models.dim3.CondEncoder import CondEncoder3D
from models.dim3.Sampling_EDM import (
    EDMPrecondCond, edm_loss_cond, edm_sample_cond, EMA, clone_model,
)


def build_well_inputs_3d(x, n_wells, device, beta=1.0, eps=0.5, thr=0.5, well_margin=0):
    """Vertical-borehole wells.  x: (B,1,D,H,W) binarized volume.
    Depth axis = dim 2; footprint = (H, W).  Each well is a full depth column.
    Placement bias: P(column (h,w)) proportional to (frac_count + eps) ** beta
      beta=0  -> uniform random; beta~1 -> light bias to fracture-rich columns.
    well_margin>0 forbids columns within `well_margin` voxels of any (H,W) edge, so
      wells avoid the truncated / non-representative boundary (central region only).
    Returns value_map, mask  (B,1,D,H,W)."""
    B, _, D, H, W = x.shape
    value_map = torch.zeros_like(x)
    mask = torch.zeros_like(x)
    frac = (x[:, 0] > thr).float()                 # (B,D,H,W)
    col_count = frac.sum(dim=1)                    # (B,H,W) frac voxels per column
    valid = None
    if well_margin > 0:
        m = well_margin
        valid = torch.zeros(H, W, device=device)
        valid[m:H - m, m:W - m] = 1.0
        valid = valid.reshape(-1)
    for b in range(B):
        w = (col_count[b].reshape(-1) + eps) ** beta
        if valid is not None:
            w = w * valid                          # zero out border columns
        w = w / w.sum()
        n_avail = int((w > 0).sum().item())
        idx = torch.multinomial(w, min(n_wells, n_avail), replacement=False)
        hi = (idx // W).long()
        wi = (idx % W).long()
        value_map[b, 0, :, hi, wi] = x[b, 0, :, hi, wi]
        mask[b, 0, :, hi, wi] = 1.0
    return value_map, mask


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
    p.add_argument("--image_size",        type=int,   default=32)
    p.add_argument("--dim",               type=int,   default=128)
    p.add_argument("--dim_mults",         nargs="+",  type=int, default=[1, 2, 4, 8])
    p.add_argument("--lr",                type=float, default=2e-4)
    p.add_argument("--epochs",            type=int,   default=1001)
    p.add_argument("--batchsize",         type=int,   default=32)
    p.add_argument("--data_path",         type=str,   default=None)
    p.add_argument("--binarize_threshold", type=float, default=0.2)
    p.add_argument("--seed",              type=int,   default=101)
    p.add_argument("--save_every_epoch",  type=int,   default=50)
    p.add_argument("--vae_config",        type=str,   default=None)
    p.add_argument("--vae_checkpoint",    type=str,   default=None)
    # hard-data
    p.add_argument("--n_wells",           type=int,   default=9)
    p.add_argument("--n_wells_min",       type=int,   default=None,
                   help="if set with --n_wells_max, draw n_wells uniformly in [min,max] "
                        "per batch (else fixed --n_wells)")
    p.add_argument("--n_wells_max",       type=int,   default=None)
    p.add_argument("--well_margin",       type=int,   default=0,
                   help="forbid wells within this many voxels of any (H,W) edge (0=off)")
    p.add_argument("--well_beta",         type=float, default=1.0,
                   help="placement bias toward fracture-rich columns (0=uniform)")
    p.add_argument("--resume",            type=str,   default=None,
                   help="dir with LDM/CondEncoder/train_state to resume from")
    p.add_argument("--keep_snapshots",    action="store_true",
                   help="also save epoch-tagged EMA copies under snapshots/ (~1.5GB each)")
    p.add_argument("--lambda_cons",       type=float, default=0.1)
    p.add_argument("--loss_cons",         type=str,   default="bce",
                   choices=["mse", "bce"])
    p.add_argument("--cond_hidden_dim",   type=int,   default=32)
    p.add_argument("--p_uncond",          type=float, default=0.1)
    # EDM (proven-stable recipe)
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


def class_balanced_cons(x0_img, value_map, mask, loss_cons):
    """Average the fracture-voxel and matrix-voxel consistency separately so rare
    fracture observations are not drowned by the many matrix observations."""
    wb = mask.bool()
    if not wb.any():
        return x0_img.sum() * 0.0
    pred = x0_img[wb].clamp(1e-6, 1 - 1e-6)
    gt = value_map[wb]
    fm = gt > 0.5
    mm = ~fm
    terms = []
    loss_fn = (lambda a, b: F.binary_cross_entropy(a, b)) if loss_cons == "bce" \
        else (lambda a, b: F.mse_loss(a, b))
    if fm.any():
        terms.append(loss_fn(pred[fm], gt[fm]))
    if mm.any():
        terms.append(loss_fn(pred[mm], gt[mm]))
    return sum(terms) / len(terms)


@torch.no_grad()
def surface_frac(occ):
    """Fraction of occupied voxels touching an empty 6-neighbour.  Thin sheets -> ~0.9,
    solid blobs -> low.  This is the quantity that exposes the plane->blob failure, and
    the training LOSS is insensitive to it, so it must be tracked separately."""
    o = occ.astype(bool)
    n = np.zeros(o.shape, dtype=np.int8)
    for ax in range(o.ndim):
        for sh in (1, -1):
            n += np.roll(o, sh, axis=ax)
    tot = o.sum()
    return float(1.0 - (o & (n == 6)).sum() / tot) if tot else float("nan")


def monitor(epoch, precond_ema, cond_ema, vae, vae_cfg, x_ref, latent_shape,
            latent_mean, args, output_dir, device):
    """Conditional samples (no DPS) honouring wells from x_ref; save mid-depth slices.

    The well layout AND the sampling noise are reseeded to args.seed every call, so
    epoch-to-epoch differences reflect the MODEL and not the noise draw; the RNG state is
    restored afterwards so training itself is unaffected.  Generative metrics are appended
    to metrics.csv -- without them the only convergence signal is the denoising loss, which
    is dominated by mid/high-sigma noise levels and barely reflects sheet placement.
    """
    rng_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    torch.manual_seed(args.seed)
    value_map, mask = build_well_inputs_3d(x_ref, args.n_wells, device, beta=args.well_beta,
                                           well_margin=args.well_margin)
    context = cond_ema(value_map, mask)
    torch.manual_seed(args.seed)
    z = edm_sample_cond(precond_ema, context, (x_ref.size(0), *latent_shape), device,
                        num_steps=args.num_steps, sigma_min=args.sigma_min,
                        sigma_max=args.sigma_max, rho=args.rho)
    img = vae.decode(z + latent_mean)[:, 0].cpu().numpy()       # (B,D,H,W)
    gt = x_ref[:, 0].cpu().numpy()
    wl = mask[:, 0].cpu().numpy()

    # ---- generative metrics (fixed seed => comparable across epochs) ----
    gen = img > 0.5
    vmn = value_map[:, 0].cpu().numpy()
    obs_f, obs_m = (wl > 0.5) & (vmn > 0.5), (wl > 0.5) & (vmn <= 0.5)
    m_frac = 100.0 * (gen & obs_f).sum() / max(obs_f.sum(), 1)
    m_matx = 100.0 * (~gen & obs_m).sum() / max(obs_m.sum(), 1)
    m_fv = 100.0 * gen.mean()
    m_sf = float(np.mean([surface_frac(g) for g in gen]))
    mpath = output_dir / "metrics.csv"
    if not mpath.exists():
        mpath.write_text("epoch,fracvol_pct,surface_frac,well_frac_pct,well_matrix_pct\n")
    with open(mpath, "a") as f:
        f.write(f"{epoch},{m_fv:.3f},{m_sf:.4f},{m_frac:.2f},{m_matx:.2f}\n")
    print(f"  [monitor ep{epoch}] fracvol {m_fv:.1f}%  surface_frac {m_sf:.3f}  "
          f"well frac {m_frac:.1f}%  matrix {m_matx:.1f}%", flush=True)

    torch.set_rng_state(rng_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state_all(cuda_state)
    zc = gt.shape[1] // 2                                       # mid-depth slice
    n = x_ref.size(0)
    fig, axes = plt.subplots(2, n, figsize=(3 * n, 6))
    for i in range(n):
        axes[0, i].imshow(gt[i, zc] > 0.5, cmap="gray_r"); axes[0, i].set_xticks([]); axes[0, i].set_yticks([])
        ys, xs = np.where(wl[i, zc] > 0)
        axes[0, i].scatter(xs, ys, c="red", s=10)
        if i == 0: axes[0, i].set_ylabel(f"GT z={zc}")
        axes[1, i].imshow(img[i, zc] > 0.5, cmap="gray_r"); axes[1, i].set_xticks([]); axes[1, i].set_yticks([])
        axes[1, i].scatter(xs, ys, c="red", s=10)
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

    dataset = FractureDataset(args.data_path,
                              binarize_threshold=args.binarize_threshold, ndim=3)
    dataloader = DataLoader(dataset, batch_size=args.batchsize, shuffle=True)
    vae, vae_cfg = load_vae(args.vae_config, args.vae_checkpoint, device, ndim=3)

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
    print(f"[latent] shape={latent_shape} mean={latent_mean:.4f} std={latent_std:.4f} "
          f"-> sigma_data={sigma_data:.4f}", flush=True)

    cond_enc = CondEncoder3D(hidden_dim=args.cond_hidden_dim, image_size=args.image_size).to(device)
    ldm = Unet_SR(dim=args.dim, channels=args.channels, dim_mults=tuple(args.dim_mults)).to(device)
    precond = EDMPrecondCond(ldm, sigma_data=sigma_data).to(device)

    ema_ldm = EMA(ldm, decay=args.ema_decay)
    ema_cond = EMA(cond_enc, decay=args.ema_decay)
    ldm_eval = clone_model(ldm).to(device); cond_eval = clone_model(cond_enc).to(device)
    precond_eval = EDMPrecondCond(ldm_eval, sigma_data=sigma_data).to(device)

    n_params = sum(p.numel() for p in ldm.parameters()) + sum(p.numel() for p in cond_enc.parameters())
    print(f"[model] EDM 3D hard-data Unet_SR + CondEncoder3D  params={n_params/1e6:.1f}M", flush=True)

    optimizer = Adam(list(ldm.parameters()) + list(cond_enc.parameters()), lr=args.lr)
    loss_log = open(output_dir / "loss", "a")

    x_ref = next(iter(dataloader))[:6].to(device)
    global_step = 0
    start_epoch = 0
    if args.resume:
        r = Path(args.resume)
        ldm.load_state_dict(torch.load(r / "LDM.pt", map_location=device))
        cond_enc.load_state_dict(torch.load(r / "CondEncoder.pt", map_location=device))
        ema_ldm.load_state_dict(torch.load(r / "LDM_ema.pt", map_location=device))
        ema_cond.load_state_dict(torch.load(r / "CondEncoder_ema.pt", map_location=device))
        stt = torch.load(r / "train_state.pt", map_location=device)
        optimizer.load_state_dict(stt["optimizer"])
        global_step = stt["global_step"]; start_epoch = stt["epoch"] + 1
        print(f"[resume] from {r} at epoch {start_epoch} (global_step {global_step})", flush=True)
    for epoch in range(start_epoch, args.epochs):
        for batch in dataloader:
            lr = args.lr * min(1.0, (global_step + 1) / max(1, args.warmup_steps))
            for g in optimizer.param_groups: g["lr"] = lr

            optimizer.zero_grad()
            x = batch.to(device)
            B = x.size(0)
            with torch.no_grad():
                z0 = encode(vae, vae_cfg, x) - latent_mean

            if args.n_wells_min is not None and args.n_wells_max is not None:
                nw = int(torch.randint(args.n_wells_min, args.n_wells_max + 1, (1,)).item())
            else:
                nw = args.n_wells
            value_map, mask = build_well_inputs_3d(x, nw, device, beta=args.well_beta,
                                                   well_margin=args.well_margin)
            context = cond_enc(value_map, mask)
            if args.p_uncond > 0:
                keep = (torch.rand(B, device=device) >= args.p_uncond).view(B, 1, 1, 1, 1).float()
                context = context * keep
                mask = mask * keep

            ldm_l, D = edm_loss_cond(precond, z0, context, P_mean=args.P_mean, P_std=args.P_std)
            x0_img = vae.decode(D + latent_mean)
            cons_l = class_balanced_cons(x0_img, value_map, mask, args.loss_cons)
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
                torch.save({"optimizer": optimizer.state_dict(),
                            "global_step": global_step, "epoch": epoch},
                           output_dir / "train_state.pt")
                if args.keep_snapshots:      # epoch-tagged EMA copies, so an epoch sweep
                    snap = output_dir / "snapshots"   # can be re-evaluated afterwards
                    snap.mkdir(exist_ok=True)
                    torch.save(ema_ldm.state_dict(), snap / f"LDM_ema_ep{epoch}.pt")
                    torch.save(ema_cond.state_dict(), snap / f"CondEncoder_ema_ep{epoch}.pt")
                with open(output_dir / "latent_stats.yml", "w") as f:
                    yaml.dump(dict(latent_mean=latent_mean, sigma_data=sigma_data,
                                   latent_shape=list(latent_shape)), f)

    ema_ldm.copy_to(ldm_eval); ema_cond.copy_to(cond_eval)
    torch.save(ldm.state_dict(), output_dir / "LDM.pt")
    torch.save(ema_ldm.state_dict(), output_dir / "LDM_ema.pt")
    torch.save(cond_enc.state_dict(), output_dir / "CondEncoder.pt")
    torch.save(ema_cond.state_dict(), output_dir / "CondEncoder_ema.pt")
    torch.save({"optimizer": optimizer.state_dict(),
                "global_step": global_step, "epoch": args.epochs - 1},
               output_dir / "train_state.pt")
    with open(output_dir / "latent_stats.yml", "w") as f:
        yaml.dump(dict(latent_mean=latent_mean, sigma_data=sigma_data,
                       latent_shape=list(latent_shape)), f)
    loss_log.close()
    print(f"Saved hard-data EDM 3D model to {output_dir}/", flush=True)


if __name__ == "__main__":
    main()
