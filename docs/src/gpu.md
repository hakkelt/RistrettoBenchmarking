# GPU

One A100 40 GB, one host thread. A toolbox runs on the device where it can; a row is left out when its
solve would stay on the host, and MIRT has no GPU rows. Times include the copies to and from the device;
BART's also include its CUDA start-up. Ristretto solves the slices of a multi-slice case jointly on the
GPU and as one task per slice on the CPU, so its multi-slice errors differ between the two.

![Fixed-budget time on the GPU relative to the fastest toolbox](assets/figures/budget_relative_gpu.svg)

Data: [`results/comparison/komondor.csv`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/results/comparison/komondor.csv).

Each bar is the geometric mean, over the cases and methods of the fixed budget, of the toolbox's GPU
time divided by the fastest toolbox's GPU time on the same row; its label counts the rows it was
fastest on.

## Time to accuracy

![Time to accuracy on the GPU, relative to the fastest toolbox](assets/figures/race_relative_gpu.svg)

Data: [`results/comparison/komondor.csv`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/results/comparison/komondor.csv).

![Time to accuracy on the GPU per case and method](assets/figures/race_gpu.svg)

Data: [`results/comparison/komondor.csv`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/results/comparison/komondor.csv).

## Fixed iteration budget

!!! details "Adjoint"
    ![Adjoint, GPU time](assets/figures/budget_adjoint_gpu_time.svg)

    ![Adjoint, GPU error](assets/figures/budget_adjoint_gpu_error.svg)

!!! details "Gridding"
    ![Gridding, GPU time](assets/figures/budget_gridding_gpu_time.svg)

    ![Gridding, GPU error](assets/figures/budget_gridding_gpu_error.svg)

!!! details "CG-SENSE"
    ![CG-SENSE, GPU time](assets/figures/budget_cgsense_gpu_time.svg)

    ![CG-SENSE, GPU error](assets/figures/budget_cgsense_gpu_error.svg)

!!! details "Static regularization"
    ![Static regularization, GPU time](assets/figures/budget_static_gpu_time.svg)

    ![Static regularization, GPU error](assets/figures/budget_static_gpu_error.svg)

!!! details "Dynamic regularization"
    ![Dynamic regularization, GPU time](assets/figures/budget_dynamic_gpu_time.svg)

    ![Dynamic regularization, GPU error](assets/figures/budget_dynamic_gpu_error.svg)
