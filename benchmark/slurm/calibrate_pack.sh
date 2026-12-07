#!/bin/bash
#SBATCH --job-name=calibrate-pack
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#
# Several λ calibrations (benchmark/comparison/scripts/calibrate_lambda.jl) side by side in one job,
# one worker process per line of the file given as the first argument. A line starting with `cuda`
# runs on one of the job's GPUs (taken in turn) from one host thread, as calibrate_gpu.sh does; any
# other line runs on the host at one thread. `NAME=value` words right after the kind set environment
# variables of that worker (`LAMBDA_SHARD`, say); the rest of the line goes to calibrate_lambda.jl:
#
#   cuda --cases=real_2d_multichannel_radial --data=real --methods=tv
#   cpu  --cases=real_2d_multichannel_radial --data=real --methods=tv_pd --frameworks=bart
#   cpu  LAMBDA_SHARD=0/2 --cases=real_3d_multichannel_cartesian --data=real --methods=tv --frameworks=sigpy
#
# Each worker gets `WORKER_CORES` physical cores (environment, default 1) and as many threads; at most
# `MAX_WORKERS` (environment, default: as many as the cores allow) run at a time, and a line waits for
# free cores. More cores per worker suit a partition that grants memory per core when a worker needs
# more memory than one core brings. A job without GPUs runs `cpu` lines only:
#
#   sbatch --partition=<CPU partition> --exclusive --mem=<a node's memory> --gres=none --time=03:00:00 \
#       --output=benchmark/results/slurm/%x_%j.txt benchmark/slurm/calibrate_pack.sh lines.txt
#
# Calibration measures only errors, never times, so workers may share a node and a GPU.
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(pwd)}/benchmark/slurm/common.sh"

ngpu=0
# A node with GPUs but none allocated to the job has nvidia-smi, which then lists no GPU.
if command -v nvidia-smi >/dev/null; then
    ngpu=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU' || true)
    [ "$ngpu" -gt 0 ] && nvidia-smi --query-gpu=index,name,memory.total --format=csv
fi
# One physical core per worker: _setup.jl pins a process's threads to the first CPUs it may use, so
# workers sharing the job's whole CPU list would all run on its first core.
mapfile -t cores < <(
    allowed=$(taskset -cp $$ | sed 's/.*: //')
    lscpu -p=CPU,CORE | grep -v '^#' | while IFS=, read -r cpu core; do
        for r in ${allowed//,/ }; do
            lo=${r%-*}; hi=${r#*-}
            if [ "$cpu" -ge "$lo" ] && [ "$cpu" -le "$hi" ]; then echo "$core $cpu"; break; fi
        done
    done | sort -n -k1,1 -k2,2 | awk '!seen[$1]++ {print $2}'
)
echo "cores: ${cores[*]}"
per=${WORKER_CORES:-1}
# Core groups of `per` cores each, comma-joined for taskset; leftover cores stay idle.
groups=()
for ((j = 0; j + per <= ${#cores[@]}; j += per)); do
    groups+=("$(IFS=,; echo "${cores[*]:j:per}")")
done
[ "${#groups[@]}" -gt 0 ] || { echo "### fewer than WORKER_CORES=$per cores in the job" >&2; exit 1; }
LOG_DIR="benchmark/results/slurm/calibrate-pack_${SLURM_JOB_ID:-local}"
mkdir -p "$LOG_DIR"
dirs=()
trap 'rm -rf "${dirs[@]}"' EXIT
max_workers=${MAX_WORKERS:-${#groups[@]}}
[ "$max_workers" -le "${#groups[@]}" ] || max_workers=${#groups[@]}
declare -A core_of   # worker pid -> its core group
free=("${groups[@]:0:$max_workers}")
status=0
# Waits for one worker to end and puts its cores back into `free` (polled: `wait -n -p` needs bash 5.1).
reap() {
    local p
    while true; do
        for p in "${!core_of[@]}"; do
            kill -0 "$p" 2>/dev/null && continue
            wait "$p" || status=1
            free+=("${core_of[$p]}")
            unset "core_of[$p]"
            return
        done
        sleep 5
    done
}
i=0; g=0
# A worker's one CPU may be an SMT sibling (when the job holds only that half of a core), which
# _setup.jl would otherwise refuse; with one worker per core no other thread shares it.
export RISTRETTO_BENCH_ALLOW_SMT=1
while read -r kind args; do
    [ -z "$kind" ] && continue
    case "$kind" in \#*) continue ;; esac
    if [ "$kind" = cuda ] && [ "$ngpu" -eq 0 ]; then
        echo "### a cuda line in a job without GPUs: $args" >&2; exit 1
    fi
    wenv=()
    while [[ "$args" =~ ^([A-Z_][A-Z_0-9]*=[^[:space:]]*)[[:space:]]+(.*)$ ]]; do
        wenv+=("${BASH_REMATCH[1]}"); args=${BASH_REMATCH[2]}
    done
    i=$((i + 1))
    [ "${#free[@]}" -gt 0 ] || reap
    cpu=${free[0]}; free=("${free[@]:1}")
    if [ "$kind" = cuda ]; then
        # GPUEnv writes its overlay into the environment's directory: one copy per worker.
        env_dir="$REPO_ROOT/benchmark/comparison_gpu_${SLURM_JOB_ID:-local}_$i"
        rm -rf "$env_dir"; mkdir -p "$env_dir"; dirs+=("$env_dir")
        cp benchmark/comparison/Project.toml benchmark/comparison/Manifest.toml "$env_dir/"
        [ -f benchmark/comparison/LocalPreferences.toml ] && cp benchmark/comparison/LocalPreferences.toml "$env_dir/"
        # shellcheck disable=SC2086
        env ${wenv[@]+"${wenv[@]}"} CUDA_VISIBLE_DEVICES=$((g % ngpu)) OMP_NUM_THREADS=1 taskset -c "$cpu" "$JULIA_BIN" --project="$env_dir" -t 1 \
            benchmark/comparison/scripts/calibrate_lambda.jl --threads=1 --device=cuda $args \
            > "$LOG_DIR/worker$i.log" 2>&1 &
        g=$((g + 1))
    else
        # shellcheck disable=SC2086
        env ${wenv[@]+"${wenv[@]}"} CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=$per taskset -c "$cpu" "$JULIA_BIN" --project=benchmark/comparison -t "$per" \
            benchmark/comparison/scripts/calibrate_lambda.jl --threads="$per" $args \
            > "$LOG_DIR/worker$i.log" 2>&1 &
    fi
    core_of[$!]=$cpu
    echo "worker $i ($kind, CPUs $cpu): ${wenv[*]} $args"
done < "$1"
while [ "${#core_of[@]}" -gt 0 ]; do reap; done
exit $status
