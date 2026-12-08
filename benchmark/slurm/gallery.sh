#!/bin/bash
#SBATCH --job-name=ristretto-gallery
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#
# Images for the site's gallery: the accuracy-race section once on one GPU (every toolkit with a GPU
# path) and once on 8 CPU threads for MIRT, which has none. Each row that reaches its target writes its
# image to benchmark/gallery/images/<job id>/{gpu,cpu}/ (see save_image in
# benchmark/comparison/scripts/_shared.jl).
#
#   benchmark/slurm/submit.sh gallery.sh
#
# The timings of this job are not results: its run files are moved out of
# benchmark/comparison/results/runs/ into the image directory at the end, so merge_results.jl never
# sees them.
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(pwd)}/benchmark/slurm/common.sh"

IMG="$REPO_ROOT/benchmark/gallery/images/${SLURM_JOB_ID:-local}"
RUNS="$REPO_ROOT/benchmark/comparison/results/runs"
mkdir -p "$IMG/runs"
STAMP="$IMG/.start"; touch "$STAMP"

ENV_DIR="$REPO_ROOT/benchmark/comparison_gpu_${SLURM_JOB_ID:-local}"
rm -rf "$ENV_DIR"; mkdir -p "$ENV_DIR"
cp benchmark/comparison/Project.toml benchmark/comparison/Manifest.toml "$ENV_DIR/"
[ -f benchmark/comparison/LocalPreferences.toml ] && cp benchmark/comparison/LocalPreferences.toml "$ENV_DIR/"
move_runs() { find "$RUNS" -type f -newer "$STAMP" -exec mv -t "$IMG/runs/" {} + || true; rm -rf "$ENV_DIR"; }
trap move_runs EXIT

RISTRETTO_BENCH_IMAGE_DIR="$IMG/cpu" "$JULIA_BIN" --project=benchmark/comparison -t 8 \
    benchmark/comparison/scripts/run_all.jl --threads=8 --sections=accuracy_race --data=all --frameworks=mirt \
    > "$IMG/cpu.log" 2>&1 &
CPU=$!
RISTRETTO_BENCH_IMAGE_DIR="$IMG/gpu" "$JULIA_BIN" --project="$ENV_DIR" -t 1 \
    benchmark/comparison/scripts/run_all.jl --threads=1 --device=cuda --sections=accuracy_race --data=all
wait $CPU
