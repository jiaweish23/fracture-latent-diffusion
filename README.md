# Latent Diffusion Modeling of 2D and 3D Fracture Networks with Sparse Observation Conditioning

Code and pretrained models for the paper
*"Latent Diffusion Modeling of Two- and Three-dimensional Fracture Networks with
Sparse Observation Conditioning."*

A variational autoencoder compresses a binary fracture-occupancy field
(128×128 in 2D, 32³ in 3D) into a compact spatial latent, and an EDM-formulation
latent diffusion model learns that latent distribution. Sparse well observations are
imposed at fine resolution through a learned conditioning encoder, classifier-free
guidance (CFG), and diffusion posterior sampling (DPS).

## Repository layout
```
├── models/               # network definitions
│   ├── dim2/             # 2D: VAE, EDM denoiser (Unet_SR), conditioning encoder, EDM sampler
│   └── dim3/             # 3D counterparts
├── configs/              # training configs (2D case0–case3, 3D)
├── plots/                # evaluation / figure / table scripts
├── train_vae.py          # VAE training (--ndim 2 or 3)
├── train_ldm.py          # unconditional latent diffusion
├── train_ldm_harddata_edm.py     # 2D hard-data conditioned LDM (EDM)
├── train_ldm_harddata_edm_3d.py  # 3D hard-data conditioned LDM (EDM)
├── dataset.py
├── environment.yml
└── download_checkpoints.sh   # fetch pretrained checkpoints (GitHub Release)
```
`runs/` (checkpoints) is **not** in git — fetch it with the script below. The datasets
(`data/`) are not redistributed here; see **Datasets** below.

## Setup
```bash
git clone https://github.com/jiaweish23/fracture-latent-diffusion.git
cd fracture-latent-diffusion
conda env create -f environment.yml      # creates env "fracture-ldm"
conda activate fracture-ldm

./download_checkpoints.sh                 # -> runs/   (~3.3 GB, via GitHub Release)
```
> The datasets are not included in this repository (see **Datasets** below); the
> commands under *Reproducing the results* assume the `.npy` files are placed under `data/`.

## Pretrained models
| Dimension | VAE | Conditional LDM (featured) | Ablation |
|---|---|---|---|
| 2D | `runs/case0_vae` | `runs/case0_harddata_edm_bce` (λcons=0.1) | `runs/case0_harddata_edm_lambda0` (λcons=0) |
| 3D | `runs/3d_vae_binfromtudf` | `runs/3d_harddata_binfromtudf_w12_lambda_cons0` (λcons=0) | `runs/3d_harddata_binfromtudf_w12` (λcons=0.1) |

(2D cases 1–3 `runs/case{1,2,3}_{vae,ldm}` are used for the statistics/flow comparisons.)
Operating point: 2D `w_cfg=3, w_dps=4`; 3D `w_cfg=5, w_dps=0.5`; both with `N=32` Heun steps.

## Reproducing the results
```bash
PY=python   # inside the conda env

# 2D hard-data satisfaction (Table 4: 99.2 / 99.8 / 99.6 %)
$PY plots/eval_harddata.py --framework edm \
    --vae_config runs/case0_vae/VAE_config.yml --vae_ckpt runs/case0_vae/UnetVAE.pt \
    --ldm_ckpt runs/case0_harddata_edm_bce/LDM_ema.pt --enc_ckpt runs/case0_harddata_edm_bce/CondEncoder_ema.pt \
    --latent_stats runs/case0_harddata_edm_bce/latent_stats.yml \
    --data_path "data/val/val_fractures_(30_to_60)_(128_128)_2000.npy" \
    --frac_ratio 0.5 --n_wells 9 --n_samples 100 --w_cfg 3 --w_dps 4 --num_steps 32 --seed 42 \
    --out_dir runs/case0_harddata_edm_bce/eval_val

# 3D hard-data satisfaction (Table 5: 86.2 / 82.9 / 84.2 %) + unconditional baseline (26.7 / 54.1 %)
$PY plots/eval_harddata_3d_table.py --device cuda:0 --data data/3D_binary_gt50_10000.npy --held_start 5000 --seed 42 --n_refs 10 --n_gen 10
$PY plots/eval_harddata_3d_uncond_baseline.py --device cuda:0 --data data/3D_binary_gt50_10000.npy --held_start 5000 --seed 42 --n_refs 10 --n_gen 10

# consistency-loss ablation (Table 6): 2D both λ; 3D λ=0.1 arm
$PY plots/eval_harddata_2d_ablation.py --device cuda:0 --n_refs 10 --n_gen 20
$PY plots/eval_harddata_3d_table.py --device cuda:0 --data data/3D_binary_gt50_10000.npy --held_start 5000 --seed 42 --n_refs 10 --n_gen 10 \
    --ldm runs/3d_harddata_binfromtudf_w12/LDM_ema.pt --cond runs/3d_harddata_binfromtudf_w12/CondEncoder_ema.pt \
    --out_dir runs/3d_harddata_binfromtudf_w12/harddata_table_lambda01

# statistics (Fig. 3: area/volume fraction, two-point correlation, chord length) + plane counts
$PY plots/fig_stats_unified.py --device cuda:0 --n_gen 2000

# unconditional realization grid (Fig. 2) and 3D triptych (Fig. 7)
$PY plots/fig_uncond_grid.py --device cuda:0
$PY plots/select_realizations_3d.py --device cuda:0 --data data/3D_binary_gt50_10000.npy --held_start 5000 --seed 11 --n_pool 32 --n_select 4 \
    --ldm runs/3d_harddata_binfromtudf_w12_lambda_cons0/LDM_ema.pt --cond runs/3d_harddata_binfromtudf_w12_lambda_cons0/CondEncoder_ema.pt --w_cfg 5 --w_dps 0.5
$PY plots/fig_triptych_3d.py --cache runs/3d_harddata_binfromtudf_w12_lambda_cons0/fig_selected.npz --n_gen 4

# sampling timings (Table 7)
$PY plots/time_sampling_2d.py --device cuda:0
$PY plots/time_sampling_3d.py --device cuda:0
```

## Datasets
The datasets are not distributed with this repository. The 2D networks are line-segment
fractures rasterized on a 128×128 grid; the 3D networks were generated with
[dfnWorks](https://github.com/lanl/dfnWorks) and rasterized onto a 32³ binary grid
(generation parameters are given in the paper). The exact `.npy` arrays used for the paper
are available from the authors on request. Place them under `data/` following the paths in
the commands above.

## Not included
The reservoir-simulation / gas-production comparison (paper Fig. 5 and Table 3) uses the
external MATLAB **MRST OpenShale** module with Line-Segment-Detector fracture extraction, and
is not part of this repository.

## Citation
```
(to be added upon publication)
```
