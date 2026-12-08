# Large datasets

Ristretto alone on a 3D knee (320 × 320 × 256, 8 coils) and a multi-slice radial breast series (83
slices, 16 coils), at 1, 4, 8 and 16 threads and on an A100. The four CPU runs share one exclusive node,
each pinned to its own NUMA domain. λ is fixed per case and method.

![Time against threads, with the A100 time as a dashed line](assets/figures/large.svg)

Data: [`results/large.csv`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/results/large.csv).

On the GPU the breast series is solved jointly over its slices; the CPU splits it into one task per
slice, so the two reach different errors. Raw files:
[`benchmark/large_datasets/results/`](https://github.com/hakkelt/RistrettoBenchmarking/tree/master/benchmark/large_datasets/results).
