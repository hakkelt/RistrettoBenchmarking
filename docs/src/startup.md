# Start-up

The other pages time warm solves. A user also pays to start: a BART call is a process, a Python toolbox
is imported, and a Julia toolbox compiles each solver on its first call. Fresh processes, one case
(Shepp–Logan 2D, 8 coils): ℓ₁-wavelet, 20 iterations, and CG-SENSE, 10 iterations.

![Import, set-up and first solve per toolbox](assets/figures/startup.svg)

Data: [`results/startup.csv`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/results/startup.csv).

The bars and the tick come from separate fresh processes; each number is the median of five.

- **start + import:** the wall time of a process that only starts the runtime and loads the toolbox
  (`julia -e "using Ristretto"`, `python -c "import sigpy"`, `bart version`).
- **set-up:** timed inside the solve script: reading the case from disk and building the toolbox's
  inputs (for Ristretto, the acquisition and the reconstruction method).
- **first solve:** timed inside the same script, compilation included.
- **one process doing it all (tick):** the wall time of one fresh process that starts, loads the
  toolbox, sets up, solves once and exits. Besides the three bars it also pays what none of them
  times: loading the libraries the script uses besides the toolbox, scoring the image against the
  reference, and shutting the process down. That is why the tick can sit past the end of the bar.

!!! details "Notes"
    The Julia rows assume precompiled packages. BART starts a process for every call, so its first and
    warm solves are the same. The first solve in a Julia session is two to three orders of magnitude slower
    than a warm one: it matters for a script that reconstructs one image, hardly for a session that
    reconstructs many. Scripts: [`benchmark/startup/`](https://github.com/hakkelt/RistrettoBenchmarking/tree/master/benchmark/startup).

## Precompile workload

Ristretto's first solve in a fresh process, with its precompile workload and without it (compiled into a
depot of its own).

![First solve with and without the precompile workload](assets/figures/first_solve.svg)

Data: [`results/first_solve.csv`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/results/first_solve.csv).

With the workload, `using Ristretto` takes 0.3-0.6 s longer and the first solve is 5-16 s shorter.

## Footprint

```@eval
using Markdown; Markdown.parse(Main.Figures.footprint_markdown())
```

A fresh `using Ristretto` (Julia 1.13.4, Ristretto 92fe12f9) loads neither SparseArrays nor
SuiteSparse, FFTW or MKL. Its only binary dependencies are those of Julia itself: OpenBLAS through
libblastrampoline, OpenLibm, OpenSpecFun and the compiler support libraries (libgfortran, libgomp,
libquadmath). The check is `benchmark/startup/loaded_libraries.jl`, which compares `Libdl.dllist()`
and `Base.loaded_modules` before and after `using Ristretto`. Its output is
[`benchmark/startup/loaded_libraries.json`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/benchmark/startup/loaded_libraries.json).
