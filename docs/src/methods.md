# Method

The comparison suite in `benchmark/comparison/` reconstructs the same prepared cases with every
toolbox, from the same data, in one process (SigPy and MRpro through PythonCall, BART as a subprocess
per solve). The case catalog of the pinned Ristretto submodule prepares the cases.

```@eval
using Markdown; Markdown.parse(Main.Figures.cases_markdown())
```

!!! details "Error measures"
    - **Synthetic cases:** NRMSE of the magnitude image against the phantom.
    - **Real Cartesian cases:** NRMSE of the magnitude image against the reconstruction of the fully
      sampled acquisition.
    - **Radial breast case:** held-out k-space error. The acquisition keeps the first 128 of 288 spokes;
      an image is scored by how well it predicts the 160 left out: ‖W^½ (α A x − y)‖ / ‖W^½ y‖, with A the
      coil maps and NFFT, y the held-out samples, W their density weights and α a complex scale fitted on
      the acquired spokes. Measurement noise sets a floor near 0.44.

!!! details "Regularization weight"
    The toolboxes scale data and penalties differently, so one λ does not mean the same to all of them.
    `calibrate_lambda.jl` sweeps λ for every case, method and toolbox (30 iterations per solve) and, for
    ADMM, the penalty ρ. Ristretto's best error sets the operating point; every other toolbox gets the λ
    whose error is closest to it, on the ρ where it reaches its best error. ADMM converges to the same
    image for every ρ, so ρ only sets the speed, and the error after 30 iterations is often flat over a
    decade or more of ρ. Each toolbox's ADMM rows therefore run with the ρ that reaches the accuracy
    race's target at that λ in the fewest iterations, raced the same way as the race below: its ρ grid
    (five decades) and its best-accuracy ρ, then geometric midpoints around the winner down to a factor
    of 1.6, and a decade further where the winner lies on an edge. Among the ρ that reach the target at
    the same count, the one with the lowest error at that count wins. Where every ρ reaches the target
    in one iteration (the real single-coil 2D, 3D and multislice cases), that winner can lie a decade or more
    from the best-accuracy ρ. The values are in
    [`benchmark/comparison/results/lambda/`](https://github.com/hakkelt/RistrettoBenchmarking/tree/master/benchmark/comparison/results/lambda).

!!! details "Time to accuracy and fixed budget"
    An iteration does different work in different solvers (BART's ADMM `-i N` is a budget of about N
    normal-operator applications; a PDHG iteration applies the operator once, an ADMM iteration runs an
    inner CG). The **accuracy race** therefore finds, per toolbox, the smallest iteration count that
    reaches the target and reports its time. It climbs a ladder of counts (3, 5, 8, 12, 20, 30, 50; 5, 10,
    20, 40 for 3D and cine; 10 to 300 and 20 to 400 for PDHG and BART's ADMM) to the first rung that
    reaches the target, then bisects the counts between that rung and the one below it, so the count is
    exact to one iteration. The target is 1.10 × the worst toolbox's best calibrated error (1.01 × on the
    radial breast case, where the noise floor is close). The ADMM and PDHG rows of one TV share the larger
    of their two targets. The single-coil knee is left out of the race: its zero-filled image is already
    within 3% of the best regularized error.

    The **fixed budget** runs every method at a set count (10 for CG-SENSE, 20 for ADMM and FISTA, 200
    for PDHG); times there compare solvers that reach different errors.

!!! details "Timing"
    - The fastest of three runs after one warm-up, from data on the host to an image on the host; on the
      GPU the copies are included.
    - No FFTW wisdom is kept between runs, so every run pays its own FFT planning.
    - BART's time is the "Total Time" `pics` reports, without process start and file input/output. Its
      adjoint and gridding (`bart fft`, `bart nufft`) report no time and are not shown.
    - BART's GPU times include the CUDA start-up every `bart pics -g` process pays (a few hundred ms), so
      they bound its solve time from above.

!!! details "FFT planning"
    `FFTW_ESTIMATE` plans in well under a millisecond; `FFTW_MEASURE` times candidate algorithms
    (0.1-0.2 s per 2D transform, 1-1.5 s per 3D one) for a faster plan.

    - **BART:** `FFTW_ESTIMATE`; with `BART_USE_FFTW_WISDOM=1` it measures and saves wisdom files. The
      "BART (MEASURE)" series runs it that way, files emptied before every run, so every timed run
      pays the measuring. It is in the data next to the default BART series and on
      [Problem size and memory](sizes.md); the table below compares the two on the CPU (time with
      `ESTIMATE` ÷ time with `MEASURE`, geometric mean and range over the rows of a section).
    - **MRIReco.jl:** `FFTW_MEASURE`, wisdom kept in memory only, so it measures in every timed run.
    - **Ristretto:** FFTL, an FFT in pure Julia, for its Cartesian transforms and inside its NFFT; it
      does not call FFTW.
    - **SigPy and MRpro:** NumPy's and PyTorch's FFTs, with no measuring step. On the GPU, cuFFT.

    ```@eval
    using Markdown; Markdown.parse(Main.Figures.bart_measure_markdown())
    ```

!!! details "Threads and placement"
    Each thread count runs in a process bound to one NUMA domain (16 cores, local memory) of an
    exclusive node, threads pinned to physical cores (`benchmark/slurm/matrix.sh`). SigPy does not thread
    on the CPU and is timed at 1 thread only.

