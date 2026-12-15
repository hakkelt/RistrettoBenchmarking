#!/bin/bash
# Hardware-event counts of comparison rows, one toolbox per process (count_row.jl under perfcount).
# The counts are per process and its threads, so they do not depend on other jobs on the node; the
# wall times recorded next to them are only a check that counting did not slow the rows down.
#
#   benchmark/slurm/submit.sh ../simd_counters/counters.sh
#
# Each process runs on a slot of COUNTER_SLOT_CORES (default 8) cores of the allocation, as many side by
# side as there are slots. COUNTER_TASKS (an extended regular expression) keeps the tasks of TASKS
# whose line matches it;
# COUNTER_THREADS lists the thread counts (default "1 8"); COUNTER_TOOLKITS the toolboxes (default
# all six); COUNTER_BART_BUILDS names extra BART binaries, as label=path pairs, each counted as one
# more toolbox `bart:<label>` next to every BART row; COUNTER_RISTRETTO_TARGETS names Julia code generation targets
# (`julia -C`, e.g. "x86-64") for Ristretto, each counted as one more toolbox `ristretto@<target>`,
# compiled into a depot of its own (COUNTER_DEPOT_ROOT/<target>, placed first) so the default
# target's compiled cache is neither reused nor replaced.
#
# COUNTER_PLACEMENT=numa (for an exclusive node, as in benchmark/slurm/matrix.sh) makes every usable
# NUMA domain one slot instead: a process gets the domain's physical cores (one CPU per core) and
# its memory, whatever its thread count, so the wall times are comparable with the published rows.
# COUNTER_EXTRAS names a script run first, alone on a slot of its own, with the result directory as
# its argument, for further timings that need the same quiet node.
#
#   benchmark/slurm/submit.sh --production --time=03:00:00 --mem=248000M ../simd_counters/counters.sh
#   (with COUNTER_PLACEMENT=numa and the other settings exported, and --exclusive added by the caller)
#
#SBATCH --job-name=simd_counters
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=01:00:00
set -u
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
source "$REPO_ROOT/benchmark/slurm/common.sh"

HERE="$REPO_ROOT/benchmark/simd_counters"
OUT="$HERE/results/${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"
lscpu > "$OUT/lscpu.txt"
PAPI=/opt/cray/pe/papi/7.1.0.4
[ -x "$HERE/perfcount" ] || gcc -O2 -o "$HERE/perfcount" "$HERE/perfcount.c" -I$PAPI/include -L$PAPI/lib64 -lpfm -Wl,-rpath,$PAPI/lib64 || exit 1

# case method toolboxes (those that have the row; see `supports` in _toolkits.jl)
ALL6=ristretto,bart,sigpy,mrireco,mirt,mrpro
TASKS=(
    "shepp_logan_3d_8ch_cartesian tv ristretto,bart,sigpy"
    "torso_cine_8ch_radial lowrank $ALL6"
    "torso_cine_8ch_cartesian lowrank $ALL6"
    "shepp_logan_3d_8ch_cartesian cgsense $ALL6"
    "shepp_logan_2d_8ch_radial tv ristretto,bart,sigpy"
    "shepp_logan_2d_8ch_radial cgsense $ALL6"
    "shepp_logan_2d_8ch_cartesian atv ristretto,bart,sigpy,mrireco"
    "shepp_logan_2d_8ch_cartesian tv ristretto,bart,sigpy"
    "shepp_logan_2d_8ch_cartesian wavelet ristretto,bart,sigpy,mrireco,mrpro"
    "shepp_logan_2d_8ch_cartesian cgsense $ALL6"
    "shepp_logan_multislice_8ch_cartesian tv ristretto,bart,sigpy"
    "real_2d_multichannel_radial tv ristretto,bart,sigpy"
    "real_multislice_multichannel_cartesian tv ristretto,bart,sigpy"
    "real_3d_multichannel_cartesian tv ristretto,bart,sigpy"
    "real_cine_multichannel_cartesian lowrank $ALL6"
)
if [ -n "${COUNTER_TASKS:-}" ]; then
    mapfile -t TASKS < <(printf '%s\n' "${TASKS[@]}" | grep -E "$COUNTER_TASKS")
fi
read -ra THREADS <<<"${COUNTER_THREADS:-1 8}"
read -ra TOOLKITS <<<"${COUNTER_TOOLKITS:-ristretto bart sigpy mrireco mirt mrpro}"
read -ra BART_BUILDS <<<"${COUNTER_BART_BUILDS:-}"
read -ra TARGETS <<<"${COUNTER_RISTRETTO_TARGETS:-}"
BASE_DEPOT="${JULIA_DEPOT_PATH:-}"
DEPOT_ROOT="${COUNTER_DEPOT_ROOT:-/scratch/c_mrrecon/julia_depot_cpu_targets}"
for target in "${TARGETS[@]}"; do
    mkdir -p "$DEPOT_ROOT/$target"
    # Unset, JULIA_DEPOT_PATH leaves a trailing ':' here, which appends Julia's default depots.
    JULIA_DEPOT_PATH="$DEPOT_ROOT/$target:$BASE_DEPOT" "$JULIA_BIN" -C "$target" --project=benchmark/comparison \
        -e 'using Pkg; Pkg.precompile()' > "$OUT/precompile_$target.log" 2>&1 || { echo "### precompiling for $target failed"; exit 1; }
done

# Processes run side by side, each on SLOT_CORES cores of its own (taskset), or on a NUMA domain of
# its own (numactl); the counts are per process, so neighbours change only the wall times.
declare -a SLOT_CPUS SLOT_DOMAIN
if [ "${COUNTER_PLACEMENT:-cores}" = numa ]; then
    for d in $(usable_numa_domains); do
        cpus=()
        for c in $(numactl --hardware | sed -n "s/^node $d cpus: //p"); do
            # The first CPU of each physical core only: an SMT sibling would share the core.
            sib=$(cut -d, -f1 "/sys/devices/system/cpu/cpu$c/topology/thread_siblings_list")
            [ "${sib%%-*}" = "$c" ] && cpus+=("$c")
        done
        SLOT_CPUS+=("$(IFS=,; echo "${cpus[*]}")")
        SLOT_DOMAIN+=("$d")
    done
    SLOT_CORES=$(awk -F, '{print NF}' <<<"${SLOT_CPUS[0]:-}")
else
    SLOT_CORES=${COUNTER_SLOT_CORES:-8}
    CPUS=()
    for r in $(taskset -cp $$ | sed 's/.*: //; s/,/ /g'); do
        for ((c = ${r%-*}; c <= ${r#*-}; c++)); do CPUS+=("$c"); done
    done
    for ((s = 0; s < ${#CPUS[@]} / SLOT_CORES; s++)); do
        SLOT_CPUS+=("$(IFS=,; echo "${CPUS[*]:$((s * SLOT_CORES)):$SLOT_CORES}")")
    done
fi
NSLOTS=${#SLOT_CPUS[@]}
[ "$NSLOTS" -ge 1 ] || { echo "### no slot of $SLOT_CORES cores" >&2; exit 1; }
declare -A SLOT_PID
# Runs a command on slot $1: bound to its cores, and to its domain's memory under numa placement.
on_slot() {
    local s=$1; shift
    if [ -n "${SLOT_DOMAIN[$s]:-}" ]; then
        numactl --physcpubind="${SLOT_CPUS[$s]}" --membind="${SLOT_DOMAIN[$s]}" "$@"
    else
        taskset -c "${SLOT_CPUS[$s]}" "$@"
    fi
}
free_slot() {
    while true; do
        for ((s = 0; s < NSLOTS; s++)); do
            local pid=${SLOT_PID[$s]:-}
            if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then echo "$s"; return; fi
        done
        sleep 2
    done
}
echo "### $NSLOTS slots of $SLOT_CORES cores (${COUNTER_PLACEMENT:-cores} placement)"
for ((s = 0; s < NSLOTS; s++)); do echo "### slot $s: cpus ${SLOT_CPUS[$s]} domain ${SLOT_DOMAIN[$s]:-}"; done

PERFCOUNT="$HERE/perfcount"
run_counted() { # label, command...
    local label=$1; shift
    rm -f "$OUT/$label.cnt" "$OUT/$label.cnt.regions"
    "$PERFCOUNT" -o "$OUT/$label.cnt" -- "$@" > "$OUT/$label.log" 2>&1
    echo "### $label exit $?"
}

# One task: label, toolbox spec, threads, case, method. Runs in the background.
count_one() {
    local label=$1 tk=$2 nt=$3 case=$4 method=$5
    local common=(--threads="$nt" --case="$case" --method="$method" --meta="$OUT/$label.json")
    case "$tk" in
        mrireco)
            local jobs="$OUT/$label.jobs.jls"
            RISTRETTO_BENCH_MRIRECO_JOBS="$OUT/$label.mrireco_jobs" "$JULIA_BIN" --project=benchmark/comparison -t "$nt" \
                "$HERE/count_row.jl" --toolkit=mrireco "${common[@]}" --mrireco-jobs="$jobs" \
                --mrireco-results="$OUT/mrireco_runs" > "$OUT/$label.prepare.log" 2>&1 ||
                { echo "### $label: preparing the MRIReco job failed"; return; }
            run_counted "$label" "$JULIA_BIN" --project=benchmark/mrireco -t "$nt" \
                benchmark/comparison/scripts/mrireco/run_section.jl "$jobs" ;;
        ristretto@*)
            local target=${tk#ristretto@}
            run_counted "$label" env JULIA_DEPOT_PATH="$DEPOT_ROOT/$target:$BASE_DEPOT" \
                "$JULIA_BIN" -C "$target" --project=benchmark/comparison -t "$nt" "$HERE/count_row.jl" \
                --toolkit=ristretto "${common[@]}" ;;
        bart:*)
            local build=${tk#bart:}
            run_counted "$label" env RISTRETTO_BENCH_BART_OPENBLAS="${build#*=}" \
                "$JULIA_BIN" --project=benchmark/comparison -t "$nt" "$HERE/count_row.jl" --toolkit=bart "${common[@]}" ;;
        *)
            run_counted "$label" "$JULIA_BIN" --project=benchmark/comparison -t "$nt" "$HERE/count_row.jl" \
                --toolkit="$tk" "${common[@]}" ;;
    esac
}

if [ -n "${COUNTER_EXTRAS:-}" ]; then
    s=$(free_slot)
    ( on_slot "$s" env JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_BIN="$JULIA_BIN" \
        bash "$COUNTER_EXTRAS" "$OUT" > "$OUT/extras.log" 2>&1
      echo "### extras exit $?" ) &
    SLOT_PID[$s]=$!
    echo "### started extras on slot $s"
fi

for nt in "${THREADS[@]}"; do
    [ "$nt" -le "$SLOT_CORES" ] || { echo "### $nt threads exceed a slot of $SLOT_CORES cores" >&2; exit 1; }
done
# Task by task, every thread count in turn: the TASKS list is ordered with the longest rows first.
for t in "${TASKS[@]}"; do
    for nt in "${THREADS[@]}"; do
        set -- $t
        case=$1; method=$2; have=",$3,"
        specs=()
        for tk in "${TOOLKITS[@]}"; do
            [[ "$have" == *",$tk,"* ]] || continue
            specs+=("$tk")
            if [ "$tk" = ristretto ]; then for target in "${TARGETS[@]}"; do specs+=("ristretto@$target"); done; fi
            if [ "$tk" = bart ]; then for b in "${BART_BUILDS[@]}"; do specs+=("bart:$b"); done; fi
        done
        for tk in "${specs[@]}"; do
            name=${tk%%=*}
            label="${case}_${method}_${nt}t_${name//[:\/@]/_}"
            s=$(free_slot)
            # The subshell binds itself to the slot; every process it starts inherits that.
            ( export JULIA_NUM_THREADS=$nt OMP_NUM_THREADS=$nt OPENBLAS_NUM_THREADS=$nt
              export -f count_one run_counted
              export OUT HERE PERFCOUNT JULIA_BIN DEPOT_ROOT BASE_DEPOT
              on_slot "$s" bash -c 'count_one "$@"' _ "$label" "$tk" "$nt" "$case" "$method" ) &
            SLOT_PID[$s]=$!
            echo "### started $label on slot $s"
        done
    done
done
wait
echo "### done"
