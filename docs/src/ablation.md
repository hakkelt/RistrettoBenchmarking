# Ablation

How much each of Ristretto's optimizations contributes to its speed. Each optimization is switched off
on its own, at run time, and the case is timed again; the speed-up the optimization gives is the time
without it divided by the time with it. Every variant runs in the same process as the default (one
NUMA domain, job 15697552), with the catalog's iterations and λ, not the calibrated ones of the
comparison.

![Speed-up each optimization gives, per case, with the geometric mean](assets/figures/ablation_summary.svg)

Data: [`results/ablation.csv`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/results/ablation.csv).

![Speed-up of every optimization on every case](assets/figures/ablation.svg)

Data: [`results/ablation.csv`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/results/ablation.csv).

A dash: the optimization cannot change that case (task splitting needs a case that splits into tasks;
threading inside a task needs more than one thread).

- **Threading inside a task** gives the most at 8 threads on cases that are one task: 1.6-1.7× on the
  3D cases, 2.4-4.2× on the radial and cine cases. On the multi-slice cases the 12 slice tasks already
  keep the threads busy, so it adds nothing.
- **Task splitting** (one task per slice) makes the multi-slice cases 1.2-1.3× faster at 1 thread and
  1.4-1.8× at 8 threads.
- **Operator fusion** gives 1.3-1.4× at 8 threads on the 3D and multi-slice TV cases, whose time goes
  into memory traffic, and little where the time is in the NFFT or the SVD (radial, cine).
- **FFTL instead of FFTW** (FFTW with `FFTW_MEASURE` plans and its wisdom kept): up to 1.5× at 1 thread,
  most on the radial and cine cases; at 8 threads within 5% except on the 2D radial and radial cine
  cases (1.2-1.3×).
- Differences below about 10% in rows under 100 ms (the 2D ℓ₁-wavelet case) are within run-to-run
  noise.

!!! details "Variants"
    - **threading inside a task** off: where the default splits the case into tasks, the tasks still run
      in parallel and each is serial; otherwise `threaded = false`.
    - **task splitting** off: `disable_task_splitting = true`; a multi-slice case is solved jointly
      instead of as one task per slice.
    - **operator fusion** off: `AbstractOperators.POINTWISE_FUSION[] = false`; each operator of a fusable
      chain runs on its own, through its own buffer.
    - **FFTL instead of FFTW**: the variant plans the Cartesian transforms and the Toeplitz normal
      operator's FFTs with FFTW; the NFFT's gridding passes keep FFTL.

The effect of the precompile workload is on [Start-up](startup.md).
