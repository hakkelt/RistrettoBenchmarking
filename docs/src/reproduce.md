# Reproduce

## Data behind the figures

| file | content |
|---|---|
| [`results/comparison/komondor.csv`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/results/comparison/komondor.csv) | every comparison row: backend, threads, case, method, toolbox, time, error, date, host |
| [`results/sizes.csv`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/results/sizes.csv), [`memory.csv`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/results/memory.csv) | problem size and peak memory |
| [`results/startup.csv`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/results/startup.csv), [`first_solve.csv`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/results/first_solve.csv) | start-up and precompile workload |
| [`results/thread_scaling.csv`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/results/thread_scaling.csv), [`kernels.csv`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/results/kernels.csv) | the 3D thread-scaling runs |
| [`results/ablation.csv`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/results/ablation.csv) | ablation |
| [`results/large.csv`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/results/large.csv) | large datasets |

The comparison CSV is merged by `merge_results.jl` from the run files each run of the suite writes
to `benchmark/comparison/results/runs/`, which keeps a row only when its run measured the versions in
[`benchmark/pins.toml`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/benchmark/pins.toml). The other CSVs are exported from the job directories
of each study by `benchmark/export_studies.jl`. Calibrated λ, ρ and race targets:
[`benchmark/comparison/results/lambda/`](https://github.com/hakkelt/RistrettoBenchmarking/tree/master/benchmark/comparison/results/lambda).

## Running

The repository pins the measured Ristretto as a submodule. With the toolboxes installed (see the
[README](https://github.com/hakkelt/RistrettoBenchmarking#readme) and the
[suite's README](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/benchmark/comparison/README.md)):

```sh
julia --project=benchmark/comparison -t 8 benchmark/comparison/scripts/run_all.jl --threads=8 --data=all
julia --project=benchmark/comparison benchmark/comparison/scripts/merge_results.jl
julia --project=docs benchmark/export_studies.jl
julia --project=docs docs/make.jl
```

On a SLURM cluster, `benchmark/slurm/matrix.sh` runs every thread count in its own NUMA domain; on a
workstation, `benchmark/local/run_comparison.sh` or `.ps1` pins each run to its own cores.

The [Images](images.md) come from `benchmark/slurm/gallery.sh`, which saves the images of the race
rows without adding rows to the results; `docs/gallery.jl` draws them into
`docs/src/assets/gallery/`, which is committed:

```sh
benchmark/slurm/submit.sh gallery.sh
julia --project=docs docs/gallery.jl benchmark/gallery/images/<job id>
```
