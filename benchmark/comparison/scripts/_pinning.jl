# Thread pinning and the threading environment of a comparison process, shared by the toolkit
# process (`_setup.jl`) and the MRIReco process (`mrireco/run_section.jl`), so both time their
# toolkits on the same cores under the same settings. It loads no toolkit.
#
# Expects `NUM_THREADS`, `USE_MKL` and `env_flag` (Ristretto's `benchmark/utils/config.jl`) to be
# defined, and MKL to be loaded already when `USE_MKL`.

using LinearAlgebra
using ThreadPinning
# Threads go only to allowed CPUs that are not SMT siblings: a sibling shares its core with another
# thread of the same run, which halves that core for both.
let
    # The allowed CPUs come from the kernel's list, not from `getaffinity()`: that mask has one slot per
    # ONLINE cpu, so with the SMT siblings offline (CPUs 0,2 online) it reports CPU 2 as CPU 1.
    # Elsewhere (Windows: benchmark/local/run_comparison.ps1) `getaffinity()` is the process mask.
    allowed = Int[]
    m = Sys.islinux() ? match(r"Cpus_allowed_list:\s*(\S+)", read("/proc/self/status", String)) : nothing
    if m !== nothing
        for part in split(m.captures[1], ',')
            lo, hi = occursin('-', part) ? split(part, '-') : (part, part)
            append!(allowed, parse(Int, lo):parse(Int, hi))
        end
    end
    isempty(allowed) && (allowed = findall(==(1), getaffinity()) .- 1)
    isempty(allowed) && (allowed = collect(0:(Threads.nthreads() - 1)))
    # RISTRETTO_BENCH_ALLOW_SMT=1 (benchmark/local/run_comparison.sh --smt) lets a run use SMT siblings,
    # to measure what hyperthreading buys; the run script also sets RISTRETTO_BENCH_PLACEMENT=shared so these results get a node class of their own.
    physical = env_flag("RISTRETTO_BENCH_ALLOW_SMT") ? allowed : filter(!ThreadPinning.ishyperthread, allowed)
    length(physical) >= Threads.nthreads() || error("only $(length(physical)) physical cores among the allowed CPUs $allowed, $(Threads.nthreads()) threads requested")
    global const PINNED_CPUS = physical[1:Threads.nthreads()]
end
if Sys.iswindows()
    # ThreadPinning cannot pin on Windows (it needs `sched_getcpu`). The process affinity mask
    # (run_comparison.ps1) already keeps the run on its own cores; within it, each default-pool thread
    # only gets its CPU as the *ideal* processor (`:static` runs iteration i on the i-th thread). A hard
    # SetThreadAffinityMask per thread made the 2D TV and PDHG rows 5-50x slower at 2 and 4 threads: a
    # pinned thread cannot move off a core that an OpenBLAS, FFTW or GC thread of the same process
    # occupies, so it waits out Windows' 15.6 ms scheduling quantum.
    Threads.@threads :static for i in 1:Threads.nthreads()
        h = ccall((:GetCurrentThread, "kernel32"), Ptr{Cvoid}, ())
        ccall((:SetThreadIdealProcessor, "kernel32"), UInt32, (Ptr{Cvoid}, UInt32), h, PINNED_CPUS[i]) == typemax(UInt32) &&
            error("SetThreadIdealProcessor to CPU $(PINNED_CPUS[i]) failed")
    end
else
    pinthreads(PINNED_CPUS)
end
# No `mkl_set_dynamic(0)`: timed with and without it, MKL's own dynamic adjustment measured the same.
const CPU_STR = join(PINNED_CPUS, ",")
@info "Julia threads pinned" CPU_STR

ENV["OMP_NUM_THREADS"] = string(NUM_THREADS)
ENV["OPENBLAS_NUM_THREADS"] = string(NUM_THREADS)
ENV["MKL_NUM_THREADS"] = string(NUM_THREADS)
ENV["GOMP_CPU_AFFINITY"] = CPU_STR
ENV["KMP_AFFINITY"] = "granularity=fine,proclist=[$CPU_STR],explicit"
ENV["OMP_PROC_BIND"] = "close"
ENV["OMP_PLACES"] = "{$CPU_STR}"

"""
    check_environment()

Fail loudly instead of silently benchmarking under an environment that does not match what was
requested. It is an assertion, run automatically by every section, because a mismatch silently
invalidates the numbers rather than crashing anything -- exactly the kind of thing this suite
exists to catch in a toolkit, not commit on its own.
"""
function check_environment()
    # Windows has no /proc: there the process affinity mask (run_comparison.ps1) is the allowed list.
    cpus_allowed = if Sys.iswindows()
        join(findall(==(1), getaffinity()) .- 1, ",")
    else
        let line = ""
            for l in eachline("/proc/self/status")
                startswith(l, "Cpus_allowed_list:") && (line = strip(split(l, ":")[2]))
            end
            line
        end
    end
    n_allowed = sum(
        r -> (p = split(r, "-"); length(p) == 1 ? 1 : parse(Int, p[2]) - parse(Int, p[1]) + 1),
        split(cpus_allowed, ","),
    )
    n_allowed < NUM_THREADS && error(
        "requested $NUM_THREADS threads but only $n_allowed CPUs are allowed " *
            "(Cpus_allowed_list=$cpus_allowed) -- the SLURM allocation does not cover what was " *
            "asked for; rerun with a matching --cpus-per-task",
    )
    Threads.nthreads() != NUM_THREADS && error(
        "requested $NUM_THREADS threads but Julia started with $(Threads.nthreads()) -- pass -t $NUM_THREADS",
    )
    BLAS.get_num_threads() != NUM_THREADS && error(
        "BLAS is pinned to $(BLAS.get_num_threads()) threads, not the requested $NUM_THREADS",
    )
    USE_MKL && get(ENV, "KMP_BLOCKTIME", "") != "0" && error(
        "MKL is enabled but KMP_BLOCKTIME is $(get(ENV, "KMP_BLOCKTIME", "unset")), not \"0\" -- " *
            "export it before starting Julia (see docs/src/high-level/performance.md); MKL's " *
            "worker threads will otherwise spin and crowd out the ones being measured",
    )
    return nothing
end
