#!/bin/bash
# Load time of `using Ristretto` in fresh processes, for several Ristretto checkouts, interleaved.
#
#   benchmark/load_time/load_time.sh OUT.tsv RUNS label=project_dir [label=project_dir ...]
#
# Each project directory is a Ristretto checkout whose own environment is instantiated. One
# untimed `using Ristretto` per checkout precompiles it for this machine first. Then RUNS rounds
# follow, each loading every checkout once in a fresh process, in turn, so that slow drifts of the
# machine affect all checkouts alike. Each line of OUT.tsv holds the label, the round, the
# `@elapsed` of `using Ristretto` in seconds, and whether SparseArrays and SuiteSparse_jll were
# loaded afterwards.
set -u
OUT=$1; RUNS=$2; shift 2
JULIA_BIN="${JULIA_BIN:-julia}"
CODE='t = @elapsed using Ristretto
loaded(name, uuid) = haskey(Base.loaded_modules, Base.PkgId(Base.UUID(uuid), name))
print(t, "\t", loaded("SparseArrays", "2f01184e-e22b-5df5-ae63-d93ebab69eaf"), "\t",
      loaded("SuiteSparse_jll", "bea87d4a-7f5b-5778-9afe-8cc45184846c"))'
for spec in "$@"; do
    "$JULIA_BIN" --startup-file=no --project="${spec#*=}" -e 'using Ristretto' > /dev/null 2>&1 ||
        { echo "### precompiling ${spec%%=*} failed" >&2; exit 1; }
done
printf 'label\tround\tseconds\tsparsearrays_loaded\tsuitesparse_loaded\tcommit\n' > "$OUT"
for ((r = 1; r <= RUNS; r++)); do
    for spec in "$@"; do
        dir=${spec#*=}
        line=$("$JULIA_BIN" --startup-file=no --project="$dir" -e "$CODE" 2>/dev/null)
        printf '%s\t%d\t%s\t%s\n' "${spec%%=*}" "$r" "$line" "$(git -C "$dir" rev-parse --short HEAD)" >> "$OUT"
    done
done
