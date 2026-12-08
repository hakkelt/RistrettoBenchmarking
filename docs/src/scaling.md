# Thread scaling

## Every toolbox, 1 to 16 threads

Each thread count in one NUMA domain ([Method](methods.md)). SigPy runs at 1 thread only.

![Time against threads per toolbox](assets/figures/scaling_threads.svg)

Data: [`results/comparison/komondor.csv`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/results/comparison/komondor.csv).

## One large reconstruction

Ristretto on the 3D case (Shepp–Logan, 128³, 8 coils): TV by ADMM (20 outer iterations of 10 CG steps)
and CG-SENSE (10 iterations). "One NUMA domain" is the placement of every other run; "spread" takes the
16 cores round-robin from four domains and interleaves the memory.

![Time against threads, one domain and spread](assets/figures/probe_threads.svg)

Data: [`results/thread_scaling.csv`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/results/thread_scaling.csv).

Each variant changes one thing in the default configuration:

![One-change variants at 16 threads](assets/figures/probe_variants.svg)

Data: [`results/thread_scaling.csv`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/results/thread_scaling.csv).

!!! details "What the runs show"
    - In one domain, TV takes 17.8 s at 4 threads and 18.3 s at 16; spread over four domains, the same
      16 threads take 12.6 s. CG-SENSE: 1.11 s and 1.12 s in one domain, 0.99 s spread.
    - Kernels on the case's arrays ([`results/kernels.csv`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/results/kernels.csv)): a threaded copy
      reaches 28 GB/s at 4 threads and 32 GB/s at 16 in one domain; the batched FFTL transform of the 8 coils
      takes 16.0 ms at 4 threads, 15.0 ms at 16 and 13.0 ms spread (FFTW: 19.1, 12.8 and 7.7 ms).
    - The normal operator runs each of the 8 coils as one task, so at 16 threads half of them idle there.
    - With nothing threaded, TV takes 30.3 s at 16 threads, the same as at 1 thread.
    - Not the cause: garbage collection (off: TV unchanged, CG-SENSE 13% faster), the FFT library (FFTW
      instead of FFTL: within 3%), the threaded TV gradient (serial: 2-3% slower in one domain, 10%
      slower spread). Running CG on threaded BLAS makes TV 2.1× slower.

