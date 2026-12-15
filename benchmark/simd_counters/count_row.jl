# One toolbox's row of the comparison suite, timed as the suite times it, in a process of its own,
# for hardware-event counting (perfcount.c). Writes no result file of the suite.
#
#   perfcount -o OUT.cnt -- julia --project=benchmark/comparison -t N \
#       benchmark/simd_counters/count_row.jl --threads=N --toolkit=<tk> --case=<id> --method=<m> --meta=OUT.json
#
# <tk> is ristretto, bart, sigpy, mirt or mrpro. For mrireco, which runs in an environment of its own,
# this script only writes the job file `--mrireco-jobs=<file>` (with its results directed to
# `--mrireco-results=<dir>`) and the metadata; the job then runs under perfcount through
# benchmark/comparison/scripts/mrireco/run_section.jl.
#
# λ, ρ, the iteration count (the fixed-effort rows: `default_maxit`) and the number of timed runs
# are those of `run_method_rows!`. Every warm-up and timed call is a region of the counter output
# (`OUT.cnt.regions`), see Counters.jl. The BART row also has a `bart_version` region: one `bart
# version` process, the cost of starting a BART process without reconstructing.

const ARGD = Dict(split(a[3:end], "="; limit = 2)[1] => split(a, "="; limit = 2)[2] for a in ARGS if startswith(a, "--") && occursin("=", a))
const TOOLKIT = Symbol(ARGD["toolkit"])
const CASE = ARGD["case"]
const METHOD = Symbol(ARGD["method"])
const META_OUT = ARGD["meta"]

include(joinpath(@__DIR__, "..", "comparison", "scripts", "_setup.jl"))
include(joinpath(@__DIR__, "..", "comparison", "scripts", "_toolkits.jl"))
include(joinpath(@__DIR__, "..", "comparison", "scripts", "_methods.jl"))
using Serialization: serialize, deserialize

c = get_case(CASE)
METHOD in applicable_methods(c) || error("$METHOD does not apply to $CASE")
maxit = default_maxit(METHOD)
runs = timed_runs(c)
λ_default = default_lambda(c, METHOD)
key = TOOLKIT === :ristretto ? "Ristretto" : toolkit_key(TOOLKIT)
λ = load_lambda(c, METHOD, key, λ_default)
ρ = TOOLKIT === :ristretto ? something(load_rho(c, METHOD, "Ristretto"), admm_rho(c)) : load_rho(c, METHOD, key)
TOOLKIT === :ristretto || supports(TOOLKIT, c, METHOD) || error("$key has no $METHOD row on $CASE")

meta = Dict{String, Any}(
    "toolkit" => key, "framework" => TOOLKIT === :ristretto ? FW : framework_label(TOOLKIT),
    "case" => CASE, "method" => String(METHOD), "label" => method_label(METHOD, maxit), "maxit" => maxit,
    "lambda" => λ, "rho" => ρ, "runs" => runs, "threads" => NUM_THREADS, "julia_threads" => Threads.nthreads(),
    "host" => gethostname(), "cpu" => Sys.cpu_info()[1].model, "slurm_job" => get(ENV, "SLURM_JOB_ID", ""),
    "julia" => string(VERSION), "cpu_target" => unsafe_string(Base.JLOptions().cpu_target),
    "bart_binary" => TOOLKIT === :bart ? BART_BINARY : "",
    "ristretto" => BenchUtils.git_ref(normpath(joinpath(@__DIR__, "..", "..", "Ristretto"))),
    "benchmarking" => BenchUtils.git_ref(normpath(joinpath(@__DIR__, "..", ".."))),
    "counters" => get(ENV, "PERFCOUNT_OUT", ""),
)
# The vector width FFTL compiled its kernels for (16 bytes without AVX2 in the code generation target).
let fftl = Base.PkgId(Base.UUID("b53ef638-a7f0-46a4-97a9-16ee08a896af"), "FFTL")
    haskey(Base.loaded_modules, fftl) && (meta["fftl_reg_bytes"] = Base.loaded_modules[fftl].REG_BYTES)
end

if TOOLKIT === :mrireco
    # MRIReco's job carries Ristretto's image of the row, for the NRMSE between the two.
    xm = parent(ristretto_reconstructor(c, METHOD; λ = load_lambda(c, METHOD, "Ristretto", λ_default), rho = something(load_rho(c, METHOD, "Ristretto"), admm_rho(c)), maxit)())
    xm = _score_image(c, METHOD, xm)
    queue_mrireco_row!("Counters", c, METHOD, method_label(METHOD, maxit), xm; λ, ρ, maxit, runs)
    src = joinpath(mrireco_job_dir(), "jobs.jls")
    job = deserialize(src)
    results = mkpath(ARGD["mrireco-results"])
    serialize(ARGD["mrireco-jobs"], (; meta = merge(job.meta, (; results_root = results)), jobs = job.jobs))
    meta["mrireco_jobs"] = ARGD["mrireco-jobs"]
else
    if TOOLKIT === :ristretto
        t, tmed, x = time_reconstruction(ristretto_reconstructor(c, METHOD; λ, rho = ρ, maxit, device = RISTRETTO_DEVICE); num_runs = runs)
        t_ms = 1000t
    else
        t_ms, x = toolkit_run(TOOLKIT, c, METHOD; λ, ρ, maxit, runs)
    end
    x = parent(x)
    meta["time_min_ms"] = t_ms
    meta["nrmse_gt"] = case_error(c, METHOD, x)
    meta["image_eltype"] = string(eltype(x))
    if TOOLKIT === :bart && counting()
        a = mark!()
        run(pipeline(`$BART_BINARY version`; stdout = devnull))
        region!("bart_version", a, mark!())
    end
end
open(io -> JSON.print(io, meta, 2), META_OUT, "w")
