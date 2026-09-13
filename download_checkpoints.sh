#!/usr/bin/env bash
# =============================================================================
# Fetch the pretrained model checkpoints (~3.3 GB) that are NOT stored in git.
# They are distributed as assets on a GitHub *Release* of this repository
# (GitHub allows up to 2 GB per release asset, vs a 100 MB limit inside the repo).
#
# Usage (after cloning, from the repo root):
#     ./download_checkpoints.sh
#
# Override the source if you forked / renamed:
#     REPO=youruser/yourrepo TAG=checkpoints ./download_checkpoints.sh
# =============================================================================
set -euo pipefail

REPO="${REPO:-jiaweish23/fracture-latent-diffusion}"    # set by the repo owner (see README)
TAG="${TAG:-checkpoints}"                     # Release tag holding the assets

ASSETS=(checkpoints_2d.tar checkpoints_3d_featured.tar checkpoints_3d_ablation.tar)

cd "$(dirname "$0")"
mkdir -p runs

for a in "${ASSETS[@]}"; do
  echo ">> $a"
  if command -v gh >/dev/null 2>&1; then
    gh release download "$TAG" --repo "$REPO" --pattern "$a" --dir . --clobber
  else
    curl -L -o "$a" "https://github.com/${REPO}/releases/download/${TAG}/${a}"
  fi
  tar -xf "$a" && rm -f "$a"
done

echo "Done. Checkpoints extracted under runs/"
ls -d runs/*/ 2>/dev/null
