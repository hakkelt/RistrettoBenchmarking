#!/bin/bash
# Runs rho_sweep.jl on one GPU; results under benchmark/ttv_convergence/results/<job>/.
#SBATCH --job-name=ttv-rho-sweep
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
source "$REPO_ROOT/benchmark/slurm/common.sh"
OUT="$REPO_ROOT/benchmark/ttv_convergence/results/${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"
cd "$REPO_ROOT"
nvidia-smi -L
TTV_OUT="$OUT/rho_sweep.tsv" "$JULIA_BIN" --project=benchmark/comparison -t 1 benchmark/ttv_convergence/rho_sweep.jl
