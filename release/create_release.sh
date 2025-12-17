#!/usr/bin/env bash
# create_release.sh - generate a clean tarball excluding large files
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")" && pwd)/.."
OUT="neural-cath-clean.tar.gz"
EXCLUDES=("--exclude=data" "--exclude=checkpoints" "--exclude=outputs" "--exclude=pdb_data" "--exclude=*.npy" "--exclude=*.npz" "--exclude=*.pt" "--exclude=*.pth" "--exclude=*.ckpt")

echo "Creating clean release tarball: $OUT"
cd "$ROOT_DIR"
tar czf "$OUT" "${EXCLUDES[@]}" .
echo "Done: $OUT"
