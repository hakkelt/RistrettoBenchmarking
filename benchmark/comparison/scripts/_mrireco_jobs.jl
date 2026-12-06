# MRIReco's rows, queued for a process of its own.
#
# MRIReco cannot be loaded next to Ristretto on a GPU: RegularizedLeastSquares caps GPUArrays at 11
# and `LinearOperators ~2.11` (`use_prod5!`, which LinearOperatorCollection needs) caps CUDA at 5,
# while Ristretto's FFTs need KernelAbstractions 0.10, hence CUDA 6 and GPUArrays 12. MRIReco therefore
# has its own environment (`benchmark/mrireco/`, outside `benchmark/comparison/`: a GPUEnv overlay
# merges the `Project.toml` of every parent directory into its own) and runs in its own process
# (`mrireco/run_section.jl`), on the CPU as well, so both devices take the same path.
#
# This process writes what an MRIReco row needs instead of running it: the case, Ristretto's image of
# the row (for the agreement column `nrmse_ristretto`), and one job holding everything else, λ, ρ,
# iterations, label, already resolved here. The MRIReco process then needs neither Ristretto nor the
# case catalog. `run_all.jl` starts it after each section, on the same CPUs, never at the same time.

using Serialization: serialize, deserialize

"""
    CASE_FILE_FORMAT

Version of the case-file layout: the fields of `BenchCase` as a `NamedTuple`, which keeps the file
independent of the module the struct is defined in.
"""
const CASE_FILE_FORMAT = 1

"""
    MRIRECO_CASE_DIR

Case files for the MRIReco process, `results/case_files/`, shared by every process and every run.
"""
const MRIRECO_CASE_DIR = normpath(joinpath(@__DIR__, "..", "results", "case_files"))

"""
    mrireco_job_dir() -> path

Where this process writes its MRIReco jobs (`jobs.jls`) and Ristretto's images, created on first use:
`RISTRETTO_BENCH_MRIRECO_JOBS`, which `run_all.jl` sets to a fresh directory per section process,
else a fresh directory under `results/mrireco_jobs/`. Concurrent processes (`matrix.sh` runs every
thread count at once) never share one.
"""
function mrireco_job_dir()
    isempty(_MRIRECO_JOB_DIR[]) || return _MRIRECO_JOB_DIR[]
    d = get(ENV, "RISTRETTO_BENCH_MRIRECO_JOBS", "")
    _MRIRECO_JOB_DIR[] = isempty(d) ?
        mktempdir(mkpath(normpath(joinpath(@__DIR__, "..", "results", "mrireco_jobs"))); cleanup = false) : mkpath(d)
    return _MRIRECO_JOB_DIR[]
end
const _MRIRECO_JOB_DIR = Ref("")

const MRIRECO_JOBS = NamedTuple[]

"""
    case_file(c::BenchCase) -> path

The case file of `c`, written once. Its name hashes everything the case's data depend on: the id,
the catalog knobs (`RISTRETTO_BENCH_SMALL`, image size, cine frames, SNR), `CASE_FILE_FORMAT` and the
Ristretto checkout, which simulates the radial cases and estimates the real cases' maps. It is
written aside and moved into place, so concurrent writers of one case never leave a partial file.
"""
function case_file(c::BenchCase)
    key = string(
        c.id, "#", small_mode(), "#", image_n(), "#", cine_frames(), "#", BenchUtils.snr_db(), "#",
        CASE_FILE_FORMAT, "#", TOOLKIT_VERSIONS["Ristretto"],
    )
    path = joinpath(MRIRECO_CASE_DIR, "$(c.id)_$(bytes2hex(BenchUtils.sha1(key))[1:16]).jls")
    isfile(path) && return path
    mkpath(MRIRECO_CASE_DIR)
    tmp = "$path.$(getpid()).tmp"
    names = fieldnames(BenchCase)
    serialize(tmp, NamedTuple{names}(map(n -> getfield(c, n), names)))
    mv(tmp, path; force = true)
    return path
end

"""
    mrireco_meta() -> NamedTuple

What the MRIReco process takes from this one: the device, threads and BLAS backend to run under,
the knobs the toolkit code reads, and the metadata its run files record, so a query groups its rows
with this process's.
"""
mrireco_meta() = (;
    device = DEVICE, threads = NUM_THREADS, backend = BACKEND,
    framework = framework_label(:mrireco), ctype = CMP_CTYPE, cg_iters = CMP_CG_ITERS, rho = CMP_RHO,
    results_root = normpath(joinpath(@__DIR__, "..", "results")),
    record = (;
        cases_filter = CASE_FILTER, frameworks_filter = FRAMEWORK_FILTER, data = DATA,
        small = small_mode(), image_n = image_n(), cine_frames = cine_frames(), device = String(DEVICE),
        placement = get(ENV, "RISTRETTO_BENCH_PLACEMENT", "isolated"),
        heldout_cases = collect(HELDOUT_CASES),
    ),
)

"""
    mrireco_heldout(c) -> Union{String, Nothing}

The held-out data file of case `c` (`heldout_path` in `_scoring.jl`, written here if missing) when
`c` is scored by held-out k-space prediction, so the MRIReco process scores it alike; `nothing`
otherwise.
"""
function mrireco_heldout(c::BenchCase)
    c.id in HELDOUT_CASES || return nothing
    heldout(c)
    return heldout_path(c)
end

function queue_mrireco!(job::NamedTuple)
    push!(MRIRECO_JOBS, job)
    path = joinpath(mrireco_job_dir(), "jobs.jls")
    serialize("$path.tmp", (; meta = mrireco_meta(), jobs = MRIRECO_JOBS))
    mv("$path.tmp", path; force = true)
    return nothing
end

"""
    queue_mrireco_row!(section, c, method, label, xm; λ, ρ, maxit, runs)

Queue MRIReco's row of `method` on `c` (see `run_method_rows!`), with Ristretto's scored image `xm`
of the same row. `ρ = nothing` means `CMP_RHO`, as in `toolkit_run`.
"""
function queue_mrireco_row!(section, c::BenchCase, method::Symbol, label, xm; λ, ρ, maxit, runs)
    image = joinpath(mrireco_job_dir(), "image_$(length(MRIRECO_JOBS) + 1).jls")
    serialize(image, xm)
    return queue_mrireco!(
        (;
            kind = :row, section, flush = lowercase(replace(section, r"[^A-Za-z0-9]+" => "_")),
            case = case_file(c), method, label, λ = Float64(λ), ρ = something(ρ, CMP_RHO), maxit, runs, image,
            heldout = mrireco_heldout(c),
        )
    )
end

"""
    queue_mrireco_race!(c, method, target; λ, ρ, ladder)

Queue MRIReco's accuracy-race row of `method` on `c` (`run_accuracy_race.jl`): the first entry of
`ladder` whose NRMSE reaches `target`.
"""
queue_mrireco_race!(c::BenchCase, method::Symbol, target; λ, ρ, ladder) = queue_mrireco!(
    (;
        kind = :race, section = "Accuracy race", flush = "accuracy_race", case = case_file(c), method,
        label = METHOD_LABEL[method], λ = Float64(λ), ρ = something(ρ, CMP_RHO), ladder = collect(ladder),
        target = Float64(target), runs = timed_runs(c), heldout = mrireco_heldout(c),
    )
)

const MRIRECO_PROJECT = normpath(joinpath(@__DIR__, "..", "..", "mrireco"))
const MRIRECO_SCRIPT = joinpath(@__DIR__, "mrireco", "run_section.jl")

"""
    mrireco_sweep(c, method, points; maxit) -> Vector{Float64}

MRIReco's error on `c` by `method` at each `(λ, ρ)` of `points` (`ρ = nothing` meaning `CMP_RHO`),
one untimed solve of `maxit` iterations each, for `calibrate_lambda.jl`. All points run in one
MRIReco process on this process's CPUs and threads; a failed solve scores `NaN`.
"""
function mrireco_sweep(c::BenchCase, method::Symbol, points; maxit::Int)
    dir = mktempdir(mkpath(normpath(joinpath(@__DIR__, "..", "results", "mrireco_jobs"))); cleanup = false)
    out = joinpath(dir, "sweep.jls")
    job = (;
        kind = :sweep, section = "λ calibration", case = case_file(c), method, label = METHOD_LABEL[method],
        maxit, runs = 1, heldout = mrireco_heldout(c), λ = NaN, ρ = CMP_RHO,
        points = [(Float64(λ), Float64(something(ρ, CMP_RHO))) for (λ, ρ) in points], out,
    )
    jobs = joinpath(dir, "jobs.jls")
    serialize(jobs, (; meta = mrireco_meta(), jobs = [job]))
    run(`$(Base.julia_cmd()) --project=$MRIRECO_PROJECT -t $(Threads.nthreads()) $MRIRECO_SCRIPT $jobs`)
    errors = [e for (_, _, e) in deserialize(out)]
    rm(dir; recursive = true, force = true)
    return errors
end

# A section run on its own, not through `run_all.jl`, leaves its MRIReco rows to be run by hand.
atexit() do
    (isempty(MRIRECO_JOBS) || haskey(ENV, "RISTRETTO_BENCH_MRIRECO_JOBS")) && return
    jobs = joinpath(mrireco_job_dir(), "jobs.jls")
    println(
        "MRIReco rows queued in $jobs; run them with\n  julia --project=benchmark/mrireco -t $NUM_THREADS ",
        "benchmark/comparison/scripts/mrireco/run_section.jl $jobs",
    )
end
