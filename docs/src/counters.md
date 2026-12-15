# Hardware counters

How much arithmetic each toolbox does per iteration, and how fast its processor cores get through it.
Each row of the comparison is run again at its fixed iteration count (20 for ADMM and FISTA, 10 for
CG-SENSE) under hardware event counters: floating-point operations retired by the SSE and AVX units,
SSE/AVX instructions, all instructions, and core cycles. The counts cover the toolbox's process and
all its threads, and the mean of the timed runs is divided by the iteration count. One process runs
per NUMA domain of an exclusive `cpu` node (AMD EPYC 7763, Zen 3), job 15917782. The multi-slice and
real-data rows were counted later, at 1 thread only, in the same way (job 15924661), with Ristretto at
92fe12f9, whose ADMM starts its split at the z-update of the start image: one more proximal step per
solve, which changes the counts per iteration by less than 0.1%.

The comparison is iteration-matched: a row's counts are for the same number of iterations in every
toolbox, not for the same accuracy. A toolbox's cost to reach the accuracy race's target is its
count per iteration times the iterations it needs in the race ([Time to accuracy](accuracy.md)).

Besides the published builds, Ristretto runs with Julia's generic `x86-64` code-generation target
(SSE2 only, no AVX), and BART with three rebuilds of its v1.0.01 source: with the published flags,
and for Zen 3 (`-march=znver3`) at `-O2` and `-O3`.

Data: [`results/counters.csv`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/results/counters.csv).

## 1 thread

```@eval
using Markdown; Markdown.parse(Main.Figures.counters_markdown(1))
```

- Ristretto does the fewest floating-point operations per iteration on most rows (up to 45% fewer than
  the next toolbox; MIRT does 4% fewer on 3D CG-SENSE, SigPy 2% fewer on radial cine low rank), and it
  needs the fewest cycles on every row, 1.5-10× fewer than the next toolbox. On the TV rows it retires
  about 5-6 operations per cycle, BART about 2 and SigPy about 1.3.
- With the generic `x86-64` target Ristretto's operation count stays the same but its cycles rise
  1.1-2.1×, most on the TV rows: its kernels depend on the AVX2 and FMA instructions the native
  target allows.
- BART's Zen 3 rebuilds need 3-10% fewer cycles than the published build, at slightly more
  operations.

## 8 threads

Cycles are summed over all threads, so a row that parallelizes well still shows more cycles per
iteration than at 1 thread: the extra cycles include the threads' synchronization and waiting.

```@eval
using Markdown; Markdown.parse(Main.Figures.counters_markdown(8))
```

!!! details "Counting"
    `benchmark/simd_counters/counters.sh` runs every row under `perfcount` (PAPI 7.1), which counts
    `RETIRED_SSE_AVX_FLOPS:ANY`, `RETIRED_MMX_FP_INSTRUCTIONS:SSE_INSTR`, `perf::INSTRUCTIONS` and
    `perf::CYCLES` for the process and its threads, between marks the harness sets around each timed
    run. A BART row's runs include starting the `bart` process; the counts of a process that starts and
    exits (`bart version`) are subtracted. On a multi-slice case BART runs one `pics` process per
slice, and a run's counts are the sum over its slices. `benchmark/simd_counters/summarize.jl` turns a job's
    counts into one row per run, and `benchmark/export_studies.jl` into `results/counters.csv`.
