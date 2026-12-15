#!/bin/bash
# Timings that run next to the counter rows on the same exclusive node, alone on a NUMA domain
# (see COUNTER_EXTRAS in counters.sh). Argument: the result directory.
#
# - Load time of `using Ristretto`, 15 interleaved rounds, for each checkout in
#   EXTRAS_LOAD_TIME_PROJECTS ("label=dir label=dir ...").
# - A bare N × N × 8 FFT under FFTW ESTIMATE and MEASURE (benchmark/fftw_planning/bare_fft.jl).
set -u
OUT=$1
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
"$JULIA_BIN" --startup-file=no --project=benchmark/comparison benchmark/fftw_planning/bare_fft.jl "$OUT/bare_fft.tsv"
echo "### bare_fft exit $?"
read -ra PROJECTS <<<"${EXTRAS_LOAD_TIME_PROJECTS:-}"
if [ "${#PROJECTS[@]}" -gt 0 ]; then
    benchmark/load_time/load_time.sh "$OUT/load_time.tsv" 15 "${PROJECTS[@]}"
    echo "### load_time exit $?"
fi
