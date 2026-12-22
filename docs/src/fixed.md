# Fixed iteration budget

Every method at a set iteration count, 8 threads. Times compare the work done at that count, not the
time to the same error; the error charts, one marker per toolbox, show how far each got (for the breast
radial case the error is the held-out k-space error). In the time charts the smallest value of each
case and method is in bold. GRAPPA is provided by Ristretto alone;
its rows are in the CSV.

## Adjoint

The zero-filled, coil-combined image of the Cartesian cases.

![Adjoint, time](assets/figures/budget_adjoint_cpu8_time.svg)

Data: [`results/comparison/komondor.csv`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/results/comparison/komondor.csv).

![Adjoint, error](assets/figures/budget_adjoint_cpu8_error.svg)

## Gridding

Density-compensated gridding of the radial cases.
![Gridding, time](assets/figures/budget_gridding_cpu8_time.svg)

Data: [`results/comparison/komondor.csv`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/results/comparison/komondor.csv).

![Gridding, error](assets/figures/budget_gridding_cpu8_error.svg)

## CG-SENSE

Unregularized iterative SENSE, 10 conjugate-gradient iterations.

![CG-SENSE, time](assets/figures/budget_cgsense_cpu8_time.svg)

Data: [`results/comparison/komondor.csv`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/results/comparison/komondor.csv).

![CG-SENSE, error](assets/figures/budget_cgsense_cpu8_error.svg)

## Static regularization

TV and anisotropic TV (ADMM, 20 iterations; PDHG, 200), TGV (ADMM, 20) and ℓ₁-wavelet (FISTA, 20) at each
toolbox's calibrated λ.

![Static regularization, time](assets/figures/budget_static_cpu8_time.svg)

Data: [`results/comparison/komondor.csv`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/results/comparison/komondor.csv).

![Static regularization, error](assets/figures/budget_static_cpu8_error.svg)

## Dynamic regularization

Low rank, locally low rank, temporal TV and ℓ₁-wavelet on the cine cases.

![Dynamic regularization, time](assets/figures/budget_dynamic_cpu8_time.svg)

Data: [`results/comparison/komondor.csv`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/results/comparison/komondor.csv).

![Dynamic regularization, error](assets/figures/budget_dynamic_cpu8_error.svg)
