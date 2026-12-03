#!/bin/bash
#SBATCH --job-name=large-datasets-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#
# Ristretto on the two full-size datasets of run.jl, on one GPU (one host thread). Run
# large_datasets.sh --prepare first, so the cases are cached.
#
#   benchmark/slurm/submit.sh --production benchmark/large_datasets/large_datasets_gpu.sh [run.jl args...]
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(pwd)}/benchmark/slurm/common.sh"

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
# GPUEnv writes its overlay into the active environment's directory: a copy of the environment of
# this job's own, at the same depth (the relative [sources] path to Ristretto resolves the same).
ENV_DIR="$REPO_ROOT/benchmark/comparison_gpu_${SLURM_JOB_ID:-local}"
rm -rf "$ENV_DIR"; mkdir -p "$ENV_DIR"
cp benchmark/comparison/Project.toml benchmark/comparison/Manifest.toml "$ENV_DIR/"
[ -f benchmark/comparison/LocalPreferences.toml ] && cp benchmark/comparison/LocalPreferences.toml "$ENV_DIR/"
trap 'rm -rf "$ENV_DIR"' EXIT
"$JULIA_BIN" --project="$ENV_DIR" -t 1 benchmark/large_datasets/run.jl --device=cuda "$@"
