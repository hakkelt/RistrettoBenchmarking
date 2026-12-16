# Ablation

How much each of Ristretto's optimizations contributes to its speed. Each optimization is switched off
on its own, at run time, and the case is timed again; the speed-up the optimization gives is the time
without it divided by the time with it. Every variant runs in the same process as the default (one
NUMA domain, job 15954864), with the catalog's iteration count and Ristretto's calibrated λ and ADMM
penalty ρ from the comparison.

![Speed-up each optimization gives, per case, with the geometric mean](assets/figures/ablation_summary.svg)

Data: [`results/ablation.csv`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/results/ablation.csv).

![Speed-up of every optimization on every case](assets/figures/ablation.svg)

Data: [`results/ablation.csv`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/results/ablation.csv).

A dash: the optimization cannot change that case (task splitting needs a case that splits into tasks;
threading inside a task needs more than one thread).

- **Threading inside a task** gives the most at 8 threads on cases that are one task: 1.6-1.7× on the
  3D cases, 2.4-4.3× on the radial and cine cases. On the multi-slice cases the 12 slice tasks already
  keep the threads busy, so it adds nothing.
- **Task splitting** (one task per slice) makes the multi-slice cases 1.1-1.4× faster at 1 thread and
  1.4-1.9× at 8 threads.
- **Operator fusion** gives 1.3-1.4× at 8 threads on the 3D and multi-slice TV cases, whose time goes
  into memory traffic, and little where the time is in the NFFT or the SVD (radial, cine).
- **FFTL instead of FFTW** (FFTW with `FFTW_MEASURE` plans and its wisdom kept): up to 1.7× at 1 thread,
  most on the radial cases; at 8 threads within 10% except on the synthetic 2D radial and radial
  cine cases (1.2-1.3×).
- **Centering next to the DFT** (a sign alternation or phase ramp instead of `FFTShift`/`IFFTShift`
  operators, Cartesian cases only): 1.2-1.5× at 1 thread except on the 2D ℓ₁-wavelet case (1.1×); at
  8 threads 1.7-1.9× on the 3D and multi-slice cases and within 6% on the cine and 2D cases.
- **Toeplitz normal operator** (instead of NFFT' * NFFT, non-Cartesian cases only): 1.2-3.2× at
  1 thread, most on the radial cine case, and 1.2-2.3× at 8 threads, most on the synthetic 2D radial
  case.
- **Ristretto's NFFT tolerance** (instead of NFFT.jl's default, non-Cartesian cases only): within 7%.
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
    - **centering next to the DFT** off: the image is centered by `FFTShift`/`IFFTShift` operators
      around each DFT instead of a sign alternation or phase ramp.
    - **Toeplitz normal operator** off: the normal operator is `NFFT' * NFFT`.
    - **Ristretto's NFFT tolerance** off: every NFFT is planned for NFFT.jl's default relative error.

The effect of the precompile workload is on [Start-up](startup.md).
