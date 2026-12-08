# Start-up

The other pages time warm solves. A user also pays to start: a BART call is a process, a Python toolbox
is imported, and a Julia toolbox compiles each solver on its first call. Fresh processes, one case
(Shepp–Logan 2D, 8 coils): ℓ₁-wavelet, 20 iterations, and CG-SENSE, 10 iterations.

![Import, set-up and first solve per toolbox](assets/figures/startup.svg)

Data: [`results/startup.csv`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/results/startup.csv).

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

With the workload, `using Ristretto` takes 1.1-1.5 s longer and the first solve is 5-16 s shorter.

## Footprint

```@eval
using Markdown; Markdown.parse(Main.Figures.footprint_markdown())
```
