# Problem size and memory

The 2D 8-coil Shepp–Logan case at n × n for n = 96 to 512 (255 is the odd size); the calibration
region, undersampling and coil maps scale with n, and λ of the ℓ₁-wavelet is calibrated per toolbox and
size. The lines join the even sizes; n = 255, the one odd size, is an open marker off the lines, since
an odd size can take a different FFT path. "BART (MEASURE)" is BART with `FFTW_MEASURE` planning, paid in every run.

![Time against image size](assets/figures/sizes_time.svg)

Data: [`results/sizes.csv`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/results/sizes.csv).

![Error and peak memory against image size](assets/figures/sizes_error_memory.svg)

Data: [`results/sizes.csv`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/results/sizes.csv), [`results/memory.csv`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/results/memory.csv).

!!! details "Runs"
    Ristretto: job 15709464 at `c501b69c`; the other toolboxes: job 15613084, at the versions on the
    [Overview](index.md). Peak memory is the peak resident set size (RSS: the most physical memory the process held at once) of one fresh process that loads, sets
    up and solves twice (BART: one solve per process); Ristretto in job 15709464, the others in job
    15661374. MRpro's wavelet needs even sizes, which the memory run does not pad to, so it has no n = 255
    point there. An earlier run of Ristretto's rows (job 15697555, same commit) agrees within 12% at 1 thread and differs by up
to 2.1× at 8 threads, so single 8-thread points of either run carry that much noise. Raw files:
[`benchmark/sizes/results/`](https://github.com/hakkelt/RistrettoBenchmarking/tree/master/benchmark/sizes/results).

!!! details "What the runs show"
    - **Power-of-two sizes under `FFTW_ESTIMATE`:** in BART and MIRT, 256² is slower than 320² at 1 thread,
      and 512² about 4× slower than 384² for 1.8× the pixels. FFTW's estimated plan is slow at these
      sizes (a 256² × 8 FFT: 17.1 ms with `ESTIMATE`, 1.9 ms with `MEASURE`). BART with `MEASURE`,
      Ristretto, SigPy and MRpro show no such step.
    - **Peak memory is mostly the runtime:** a Julia process needs 0.6-0.9 GB at 96², a Python one
      0.3-0.37 GB, BART tens of MB; from 96² to 512² each grows by 0.1-0.7 GB.

