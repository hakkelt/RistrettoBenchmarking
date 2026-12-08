# Large datasets

Ristretto alone on two acquisitions too large for the comparison suite: a 3D knee and a multi-slice
radial breast series, at 1, 4, 8 and 16 threads (the four runs at the same time on one exclusive Komondor node, each
pinned to the cores of its own NUMA domain, its memory preferred but not bound there) and on an A100. λ is fixed per case and method. Results:
[`benchmark/large_datasets/results/`](https://github.com/hakkelt/RistrettoBenchmarking/tree/master/benchmark/large_datasets/results).

```@eval
Main.Tables.md(Main.Tables.large_markdown())
```

On the GPU, the breast series is solved jointly over its slices, while the CPU splits it into one task
per slice; the two therefore solve different problems and reach different errors.
