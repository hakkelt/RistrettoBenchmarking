# Ablation

Ristretto with one design choice switched off at a time, each variant timed against the default in the
same process (one NUMA domain, job 15697552). Iterations and λ are the catalog defaults, not the
calibrated values of the comparison.

![Time of each variant over the default time](assets/figures/ablation.svg)

Data: [`results/ablation.csv`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/results/ablation.csv).

!!! details "Variants"
    - **no task splitting:** `disable_task_splitting = true`; a multi-slice case is solved jointly
      instead of as one task per slice.
    - **no fusion:** `AbstractOperators.POINTWISE_FUSION[] = false`; each operator of a fusable chain runs
      on its own, through its own buffer.
    - **no inner threading:** where the default splits a case into tasks, the tasks run in parallel and
      each is serial; otherwise `threaded = false`.
    - **FFTW instead of FFTL:** the Cartesian transforms through FFTW with `FFTW_MEASURE` plans, its
      wisdom kept from the warm-up; the NFFT keeps FFTL.

!!! details "What the runs show"
    - **Task splitting** pays most with a stopping tolerance, since each slice stops on its own.
    - **Fusion** matters for memory-bound cases (3D TV, multi-slice TV at 8 threads), not for the radial
      and cine cases, whose time is in the NFFT or the SVD.
    - Differences below about 10% in rows under 100 ms are within run-to-run noise.

The effect of the precompile workload is on [Start-up](startup.md).
