# The MRIReco rows of one section process, in MRIReco's own environment:
#
#   julia --project=benchmark/mrireco -t N benchmark/comparison/scripts/mrireco/run_section.jl <jobs.jls>
#
# `run_all.jl` starts this after each section, with the job file the section's process wrote
# (`_mrireco_jobs.jl`): the device, threads and BLAS backend to run under, and one job per MRIReco
# row, with its case file, λ, ρ, iterations and label, and Ristretto's image of the row. Each job
# records its rows as a run file of its own, as the section's process does, with the same metadata,
# so a query cannot tell the two processes' rows apart by anything but the framework.
#
# Neither Ristretto nor the case catalog is loaded: the case comes from its file, and MRIReco's
# GPU stack (CUDA 5, GPUArrays 11) cannot share an environment with Ristretto's (see
# `_mrireco_jobs.jl`).
using Serialization: deserialize, serialize

const JOB_FILE = only(ARGS)
const JOBS = deserialize(JOB_FILE)
const META = JOBS.meta
const NUM_THREADS = META.threads
const DEVICE = META.device
const ON_GPU = DEVICE === :cuda
Threads.nthreads() == NUM_THREADS ||
    error("the section ran at $NUM_THREADS threads but this process has $(Threads.nthreads()) -- pass -t $NUM_THREADS")

include(joinpath(@__DIR__, "..", "..", "..", "..", "Ristretto", "benchmark", "utils", "config.jl"))
load_site_env!()

# CUDA.jl comes from a GPUEnv overlay of this environment, as in `_setup.jl`; nothing is loaded from
# the environment before it is active.
if ON_GPU
    using GPUEnv
    GPUEnv.activate(; include_cpu_backends = false, only_first = true, persist = true)
    using CUDA
    CUDA.functional() || error("--device=cuda but CUDA is not functional on $(gethostname())")
end
include(joinpath(@__DIR__, "..", "_pinning.jl"))
using FFTW
using JSON
using Printf
using Statistics
using MRIReco
using NFFT: plan_nfft

"""
    MRIRECO_BLAS_THREADS

The BLAS thread count MRIReco chose for itself, captured before this file overrides it.

`MRIReco.__init__` sets `BLAS.set_num_threads(1)` when `Threads.nthreads() > 1`
(MRIReco.jl:20-26 — the other branch is Windows-only). That is a deliberate choice by the
package under test, and the harness must not silently undo it: setting the count after `using MRIReco`
without putting MRIReco's choice back would time every MRIReco row at `NUM_THREADS`, while Ristretto
pins BLAS inside its own solve, so the two toolkits would run under different BLAS policies.

At `-t 1` on Linux MRIReco makes no choice at all, and OpenBLAS stays at its
`jl_effective_threads`-derived default — most of the node. That is not a policy to respect but a
known artifact: RegularizedLeastSquares makes ~30 BLAS-1 calls per ADMM outer iteration
(`norm`/`dot`/`rmul!` in `cg.jl` and the residual block), each spawning a full thread team over a
~9k-element vector, measured at 346 s for a TV solve that takes 1.08 s with BLAS pinned. So the
single-threaded case still gets `NUM_THREADS` (which is 1 there anyway).
"""
const MRIRECO_BLAS_THREADS = Threads.nthreads() > 1 ? BLAS.get_num_threads() : NUM_THREADS

"""
    MRIRECO_FFTW_THREADS

FFTW threads MRIReco's transforms are planned with: 1. MRIReco parallelises over coils itself — its
multi-coil encoding is a `DiagOp` of per-coil `FFTOp`s, applied on concurrent tasks by OhMyThreads'
`DynamicScheduler` — so a multithreaded plan only nests a second level of threads under the first.
That nesting also crashes: with 8 Julia threads and plans of more than one FFTW thread, the
concurrent executions fault in FFTW.jl's task callback (`EXCEPTION_ACCESS_VIOLATION` in
`spawn_apply` / `fftwf_threads_set_callback`, `FFTW/src/providers.jl:49`) on the 8-coil Cartesian
anisotropic-TV row, every run, and Julia's crash handler then deadlocks instead of exiting.
Measured on Windows, Julia 1.12, Xeon W-2245: 4 FFTW threads crashed on the first repetition, 1 passed
3 of 3; at 1, 2 and 4 Julia threads the row passed with `FFTW` at `NUM_THREADS`. See
[`MIRT_FFTW_THREADS`](@ref) for the same callback failing at 16 threads on Linux.
"""
const MRIRECO_FFTW_THREADS = 1

"""
    with_mrireco_blas(f)

Run `f()` with BLAS at [`MRIRECO_BLAS_THREADS`](@ref) — what MRIReco set for itself — and FFTW at
[`MRIRECO_FFTW_THREADS`](@ref), and restore the previous counts afterwards, including on exception.
It nests: `mrireco_run` wraps a whole row in it, plans built outside the timed region included, and
the timed calls inside wrap themselves again.

Every MRIReco call goes through this, so MRIReco is measured under its own threading policy
and Ristretto under its own, rather than both under whichever one happened to be set last.
"""
function with_mrireco_blas(f)
    blas, fftw = BLAS.get_num_threads(), FFTW.get_num_threads()
    blas == MRIRECO_BLAS_THREADS && fftw == MRIRECO_FFTW_THREADS && return f()
    BLAS.set_num_threads(MRIRECO_BLAS_THREADS)
    FFTW.set_num_threads(MRIRECO_FFTW_THREADS)
    try
        return f()
    finally
        BLAS.set_num_threads(blas)
        FFTW.set_num_threads(fftw)
    end
end

BLAS.set_num_threads(NUM_THREADS)
FFTW.set_num_threads(NUM_THREADS)
@info "BLAS/FFTW pinned" blas_threads = BLAS.get_num_threads() fftw_threads = FFTW.get_num_threads() mrireco_blas_threads = MRIRECO_BLAS_THREADS
check_environment()

"""
    BenchCase

The fields of the catalog's `BenchCase` (Ristretto's `benchmark/utils/cases.jl`), read back from a case
file (`case_file` in `_mrireco_jobs.jl`).
"""
Base.@kwdef struct BenchCase
    id::String
    family::Symbol
    trajectory::Symbol
    reference::Array{ComplexF32}
    smaps::Union{Nothing, Array{ComplexF32}}
    kspace::Array{ComplexF32}
    mask::Union{Nothing, BitArray} = nothing
    traj::Union{Nothing, Array{Float32}} = nothing
    dcf::Union{Nothing, Array{Float32}} = nothing
    image_size::Tuple{Vararg{Int}}
    heavy::Bool = false
    real::Bool = false
    source::String = "synthetic"
    analogue::String = id
    seed::Int = 0
end
ncoils(c::BenchCase) = size(c.kspace, c.family === :volume ? 4 : 3)

# The catalog's `mag_nrmse` (`benchmark/utils/noise.jl`): NRMSE of the magnitudes after scaling
# `|est|` to `‖|ref|‖`.
function mag_nrmse(est, ref)
    a, r = abs.(est), abs.(ref)
    a = a .* (norm(r) / norm(a))
    return norm(vec(a) .- vec(r)) / norm(vec(r))
end

include(joinpath(@__DIR__, "..", "..", "..", "..", "Ristretto", "benchmark", "utils", "harness.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "..", "Ristretto", "benchmark", "utils", "results_store.jl"))
using .ResultsStore: record_run
include(joinpath(@__DIR__, "..", "_shared.jl"))

const CMP_CTYPE = META.ctype
const CMP_CG_ITERS = META.cg_iters
# Only the fallback of a row without a calibrated ρ, which the job has already resolved.
const CMP_RHO = META.rho
const RUNS = Ref(3)
const WARMUP = Ref(1)
include(joinpath(@__DIR__, "..", "..", "..", "simd_counters", "Counters.jl"))
using .Counters: counting, counted_time_run
time_reconstruction(f; num_runs::Int = RUNS[]) = counting() ?
    counted_time_run(f; warmup = WARMUP[], runs = num_runs, before_each = FFTW.forget_wisdom) :
    time_run(f; warmup = WARMUP[], runs = num_runs)

include(joinpath(@__DIR__, "_toolkit.jl"))

struct BenchResult
    category::String
    method::String
    framework::String
    threads::Int
    time_ms::Float64
    nrmse_gt::Float64
    nrmse_ristretto::Float64
    case_id::String
    data_source::String
end

const FW = META.framework

function record(name, rows)
    path = record_run(
        name, META.backend, NUM_THREADS, rows; root = META.results_root,
        hostname = gethostname(), cpu_model = Sys.cpu_info()[1].model, cpu_threads = Sys.CPU_THREADS,
        julia_version = string(VERSION), julia_threads = Threads.nthreads(),
        blas_vendor = BLAS.get_config().loaded_libs[1].libname, bart_binary = "",
        pinned_cpus = CPU_STR, gpu = ON_GPU ? CUDA.name(CUDA.device()) : nothing,
        toolkit_versions = Dict("MRIReco" => string(pkgversion(MRIReco))), META.record...,
    )
    for r in rows
        @printf(
            "%-38s | %-26s | %-22s | %3d | %10.2f ms | %10.2e | %10.2e\n",
            r.case_id, r.method, r.framework, r.threads, r.time_ms, r.nrmse_gt, r.nrmse_ristretto
        )
    end
    @info "flushed run" path n = length(rows)
    return path
end

function release_device_memory()
    ON_GPU || return nothing
    GC.gc()
    CUDA.reclaim()
    return nothing
end

const CASES = Dict{String, BenchCase}()
load_case(path) = get!(() -> BenchCase(; deserialize(path)...), CASES, path)

run_job(c::BenchCase, job, maxit; λ = job.λ, ρ = job.ρ) = mrireco_run(c, job.method; λ, maxit, ρ)

# Window width 2m = 8 and σ = 2, as the toolkit process plans its held-out NFFTs (`_scoring.jl`).
_heldout_plan(traj, n) = plan_nfft(Float64.(reshape(traj, 2, :)), n; m = 4, σ = 2.0)

const HELDOUT = Dict{String, Any}()

"""
    case_error(c, job, x) -> Float64

The error of MRIReco's image `x` of `job`'s row on `c`, as the toolkit process's `case_error`
computes it: `mag_nrmse` against `c.reference`, or, when the job names a held-out file (a case in
`HELDOUT_CASES`), the held-out k-space error (`heldout_error` in `_shared.jl`) on that file's
`(k, trajectory, density weights)`.
"""
function case_error(c::BenchCase, job, x)
    x = _score_image(c, job.method, x)
    job.heldout === nothing && return mag_nrmse(x, c.reference)
    acquired, held = get!(HELDOUT, job.heldout) do
        kH, tH, wH = deserialize(job.heldout)
        n = c.image_size
        ((c.kspace, vec(Float64.(c.dcf)), _heldout_plan(c.traj, n)), (kH, vec(Float64.(wH)), _heldout_plan(tH, n)))
    end
    return heldout_error(x, c.smaps, acquired, held)
end

function row(job, c::BenchCase)
    t_ms, x = run_job(c, job, job.maxit)
    xm = deserialize(job.image)
    return BenchResult(job.section, job.label, FW, NUM_THREADS, t_ms, case_error(c, job, x), mag_nrmse(xm, _score_image(c, job.method, x)), c.id, c.source)
end

# The calibration sweep of `calibrate_lambda.jl`: one untimed solve per `(λ, ρ)` of `job.points`,
# each error written to `job.out` as `[(λ, ρ, error), ...]` once every point has run. A failed
# solve scores `NaN`.
function sweep(job, c::BenchCase)
    WARMUP[] = 0
    RUNS[] = 1
    out = Tuple{Float64, Float64, Float64}[]
    for (λ, ρ) in job.points
        e = try
            case_error(c, job, last(run_job(c, job, job.maxit; λ, ρ)))
        catch err
            @warn "$FW $(c.id) $(job.method) λ=$λ ρ=$ρ failed" exception = (err, catch_backtrace())
            NaN
        end
        @info @sprintf("%-40s %-8s %-7s λ=%.4g  ρ=%-9.4g error=%.4f", c.id, job.method, "MRIReco", λ, ρ, e)
        push!(out, (λ, ρ, e))
        release_device_memory()
    end
    serialize("$(job.out).tmp", out)
    mv("$(job.out).tmp", job.out; force = true)
    return nothing
end

# The ladder walk of `run_accuracy_race.jl`'s `race` (`first_reaching`): the smallest iteration count
# whose NRMSE reaches the target, or no row when none does.
function race_row(job, c::BenchCase)
    function probe(it)
        t_ms, x = try
            run_job(c, job, it)
        catch e
            @warn "$FW $(c.id) $(job.method) failed" it exception = (e, catch_backtrace())
            return nothing
        end
        err = case_error(c, job, x)
        @info @sprintf("%-40s it=%4d  %9.1f ms  NRMSE=%.5f%s", "$FW $(c.id) $(job.method)", it, t_ms, err, err <= job.target ? "  <= target" : "")
        return (err <= job.target, (t_ms, x, err))
    end
    r = first_reaching(probe, job.ladder)
    if r === nothing
        @warn "$FW $(c.id) $(job.method) never reached target" job.target
        return nothing
    end
    it, (t_ms, x, err) = r
    save_image(c, job.method, FW, x)
    label = @sprintf("%s (NRMSE≤%.4g, %d it)", job.label, job.target, it)
    return BenchResult(job.section, label, FW, NUM_THREADS, t_ms, err, 0.0, c.id, c.source)
end

for job in JOBS.jobs
    c = load_case(job.case)
    RUNS[] = job.runs
    println("--> $(c.id): $(job.label) ($FW)")
    if job.kind === :sweep
        sweep(job, c)
        continue
    end
    r = try
        job.kind === :row ? row(job, c) : race_row(job, c)
    catch err
        @warn "$FW $(job.label) on $(c.id) failed" exception = (err, catch_backtrace())
        nothing
    end
    release_device_memory()
    r === nothing || record(job.flush, [r])
end
