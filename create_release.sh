#!/usr/bin/env bash
set -euo pipefail

# Creates a tar.gz release that excludes large data and model files/directories.
OUT=neural-cath-clean.tar.gz

EXCLUDES=(
  "./data"
  "./models"
  "./checkpoints"
  "./outputs"
  "./pdb_data"
  "*.npy"
  "*.npz"
  "*.pt"
  "*.pth"
  "*.ckpt"
)

# Build --exclude args
ARGS=()
for e in "${EXCLUDES[@]}"; do
  ARGS+=(--exclude="$e")
done

# Create archive from current directory contents (excluding release package itself)
# Exclude the generated tar if re-running
ARGS+=(--exclude="${OUT}")

echo "Creating $OUT (excluding big files)..."
# Use GNU tar syntax
tar czf "$OUT" "${ARGS[@]}" .

echo "Created $OUT"
