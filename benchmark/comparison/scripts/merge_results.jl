# Merge every recorded run of the comparison suite into one table per machine:
# results/comparison/<machine>.csv, the newest valid row per (backend, threads, case, method,
# framework), with the provenance of the run it comes from. results/comparison/todo_<machine>.csv
# lists the rows a complete result set needs that no valid run has measured, with the reason the
# newest recorded row (if any) was rejected; it is the job list of a rerun.
#
# A row is valid when
#   - its run is on a machine of benchmark/pins.toml, on a backend that machine lists;
#   - every toolbox version its run recorded for it (and PyTorch for MRpro, CuPy for SigPy on the
#     GPU) is the pinned one; Ristretto's commit is the pin or one of its equivalents;
#   - on a real case, its run is not older than [harness].real_valid_from, and on one of
#     [harness].multichannel_cases not older than [harness].multichannel_valid_from;
#   - on a case of a [[harness.rebuilt]] entry, its run is not older than that entry's `from`;
#   - in a section that reads the λ files, its run is not older than any [[harness.recalibration]]
#     entry that covers its case, method and toolkit;
#   - on a BART L1-wavelet row, its run is not older than [harness].bart_wavelet_valid_from;
#   - on a BART GPU row, its run timed the whole pics call (it records bart_gpu_init_s);
#   - an accuracy-race row raced to the target the calibration files give today;
#   - the case and race are still run (EXCLUDED_CASES, EXCLUDED_RACE_CASES), its toolkit and method
#     are not left out by a [[harness.excluded]] entry, the row is a
#     measurement of its framework (not the Ristretto reference of a competitor-only run), and
#     held-out cases are scored by held-out error.
#
#   julia --project=benchmark/comparison benchmark/comparison/scripts/merge_results.jl
#   julia --project=benchmark/comparison benchmark/comparison/scripts/merge_results.jl --runs=<store root>
using JSON, TOML, Printf

const ROOT = normpath(joinpath(@__DIR__, "..", "..", ".."))
include(joinpath(ROOT, "Ristretto", "benchmark", "utils", "results_store.jl"))
using .ResultsStore: load_rows, load_run_files, Row

const ARG = Dict(m.captures[1] => m.captures[2] for m in (match(r"^--([\w-]+)=(.*)$", a) for a in ARGS) if m !== nothing)
const RESULTS_DIR = normpath(joinpath(@__DIR__, "..", "results"))
const STORE = get(ARG, "runs", RESULTS_DIR)        # a store root: its runs/ subdirectory holds the run files
const OUT_DIR = get(ARG, "out", joinpath(ROOT, "results", "comparison"))
const LAMBDA_DIR = joinpath(RESULTS_DIR, "lambda")
const PINS = TOML.parsefile(joinpath(ROOT, "benchmark", "pins.toml"))

# The same lists as _setup.jl's.
const EXCLUDED_CASES = ("real_cine_multichannel_radial",)
const EXCLUDED_RACE_CASES = ("real_2d_1ch_cartesian",)
const HELDOUT_CASES = ("real_2d_multichannel_radial",)
# Runs from this date on use the current case catalog and method set; their rows define the
# complete result set of the cluster.
const CATALOG_FROM = "20261116"

const RUN_FILES = load_run_files(STORE)
const RUNS = Dict(get(d, "run_id", "") => d for d in RUN_FILES)
const ROWS = load_rows(RUN_FILES)
run_of(r) = get(RUNS, r.run_id, Dict{String, Any}())

# ------------------------------------------------------------------ machine

function machine_of(r)
    host = get(run_of(r), "hostname", "")
    for (name, m) in PINS["machines"]
        hosts = m["hosts"] isa AbstractDict ? get(m["hosts"], r.backend, nothing) : m["hosts"]
        hosts !== nothing && occursin(Regex(hosts), host) && return name
    end
    return nothing
end
family(backend) = backend == "cuda" ? "cuda" : "cpu"

# ------------------------------------------------------------------ versions

toolkit(r) = String(first(split(r.framework)))
recorded_versions(r) = get(run_of(r), "toolkit_versions", nothing)
# The runtime a toolkit's rows also depend on.
runtimes(tk, backend) = tk == "MRpro" ? ("PyTorch",) : (tk == "SigPy" && backend == "cuda") ? ("CuPy",) : ()

ristretto_commit(v) = (m = match(r"\(([0-9a-f]+)\)", v); m === nothing ? "" : m.captures[1])
same_commit(a, b) = !isempty(a) && !isempty(b) && (startswith(a, b) || startswith(b, a))

"Nothing when the versions of row `r` are the pinned ones, else the reason they are not."
function version_problem(r)
    tv = recorded_versions(r)
    tv === nothing && return "run recorded no toolbox versions"
    tk = toolkit(r)
    if tk == "Ristretto"
        c = ristretto_commit(string(get(tv, "Ristretto", "")))
        rp = PINS["ristretto"]
        any(p -> same_commit(c, p), [rp["pin"]; rp["same_source"]]) && return nothing
        any(p -> same_commit(c, p), get(rp, "same_source_except_admm", String[])) && !uses_rho(r) && return nothing
        any(p -> same_commit(c, p), rp["synthetic_only"]) && r.data_source == "synthetic" && return nothing
        return "Ristretto $(isempty(c) ? "?" : c) is not the pin $(rp["pin"])"
    end
    pins = PINS["toolkits"][family(r.backend)]
    for k in (tk, runtimes(tk, r.backend)...)
        haskey(pins, k) || return "no pinned version for $k"
        string(get(tv, k, "")) == pins[k] || return "$k $(get(tv, k, "?")) is not the pinned $(pins[k])"
    end
    return nothing
end

# ------------------------------------------------------------------ race targets

const LABEL_METHOD = Dict(
    "Total Variation" => "tv", "Anisotropic TV" => "atv", "L1-Wavelet" => "wavelet", "TGV" => "tgv",
    "Global Low-Rank" => "lowrank", "Locally Low-Rank" => "llr", "Temporal TV" => "ttv",
    "Total Variation (PDHG)" => "tv_pd", "Anisotropic TV (PDHG)" => "atv_pd", "Temporal TV (PDHG)" => "ttv_pd",
    "CG-SENSE" => "cgsense",
)
penalty_of(m) = replace(m, r"_pd$" => "")
const RACE_RE = r"^(.*) \(NRMSE≤([^,]*), (\d+) it\)$"
const FIXED_RE = r"^(.*) \((\d+) it\)$"

const CALIBRATIONS = Dict{String, Any}()
calibration(case_id) = get!(CALIBRATIONS, case_id) do
    p = joinpath(LAMBDA_DIR, "$case_id.json")
    isfile(p) ? JSON.parsefile(p) : Dict()
end
race_targets(case_id) = get(calibration(case_id), "race_target", Dict())
"The method key of row `r` in the λ files (tv, atv_pd, ...), nothing for a method they do not hold."
row_method(r) = get(LABEL_METHOD, first(split(method_key(r.method), r" \((\d+) it\)$")), nothing)
"Whether the calibration gives `r`'s toolkit a ρ for its method: the row runs a fixed-penalty ADMM."
function uses_rho(r)
    m = row_method(r)
    return m !== nothing && get(get(get(calibration(r.case_id), "rho", Dict()), m, Dict()), toolkit(r), nothing) isa Real
end
"The target `load_race_target` (_methods.jl) gives today; nothing when the case has no calibration."
function current_target(case_id, method)
    tbl = race_targets(case_id)
    siblings = case_id in HELDOUT_CASES ? [method] : [m for m in values(LABEL_METHOD) if penalty_of(m) == penalty_of(method)]
    ts = [Float64(t) for t in (get(tbl, m, nothing) for m in siblings) if t isa Real && isfinite(t)]
    return isempty(ts) ? nothing : maximum(ts)
end

# ------------------------------------------------------------------ validity

measured(r) = (p = get(run_of(r), "frameworks_filter", nothing); p === nothing || any(x -> occursin(x, lowercase(r.framework)), p))
same_metric(r) = !(r.case_id in HELDOUT_CASES) || r.case_id in get(run_of(r), "heldout_cases", String[])
excluded(r) = r.case_id in EXCLUDED_CASES || (r.category == "Accuracy race" && r.case_id in EXCLUDED_RACE_CASES) ||
    any(e -> toolkit(r) == e["toolkit"] && row_method(r) in e["methods"], get(PINS["harness"], "excluded", []))
function in_scope(r)
    m = machine_of(r)
    return m !== nothing && haskey(PINS["machines"][m]["backends"], r.backend) && !excluded(r) && measured(r)
end

# The sections whose rows depend on the calibrated λ, ρ and race targets.
const LAMBDA_SECTIONS = ("Sparsity", "Dynamic", "Accuracy race")

"Whether row `r` was measured before recalibration `e` (a [[harness.recalibration]] entry) and is covered by it."
function predates(r, e)
    r.ts < e["from"] && r.case_id in e["cases"] || return false
    haskey(e, "methods") && !(row_method(r) in e["methods"]) && return false
    get(e, "admm_only", false) && !uses_rho(r) && return false
    return true
end

"Nothing when an in-scope row `r` is valid, else the reason it is not."
function problem(r)
    v = version_problem(r)
    v === nothing || return v
    r.data_source != "synthetic" && r.category in LAMBDA_SECTIONS && r.ts < PINS["harness"]["real_valid_from"] &&
        return "real case regularized before its own λ calibration"
    r.case_id in PINS["harness"]["multichannel_cases"] && r.ts < PINS["harness"]["multichannel_valid_from"] &&
        return "measured before its case's maps and reference were rebuilt for the pinned Ristretto"
    any(e -> r.case_id in e["cases"] && r.ts < e["from"], get(PINS["harness"], "rebuilt", [])) &&
        return "measured before its case's data were rebuilt"
    r.category in LAMBDA_SECTIONS && any(e -> predates(r, e), get(PINS["harness"], "recalibration", [])) &&
        return "regularized before its case's current λ calibration"
    toolkit(r) == "BART" && occursin("Wavelet", r.method) && r.ts < PINS["harness"]["bart_wavelet_valid_from"] &&
        return "BART L1-wavelet with random wavelet shifts"
    same_metric(r) || return "scored by image NRMSE, not held-out error"
    r.backend == "cuda" && toolkit(r) == "BART" && !haskey(run_of(r), "bart_gpu_init_s") &&
        return "BART GPU time with an estimated CUDA start-up subtracted"
    m = match(RACE_RE, r.method)
    if m !== nothing
        t = current_target(r.case_id, get(LABEL_METHOD, m.captures[1], ""))
        t === nothing || abs(parse(Float64, m.captures[2]) / t - 1) < 5.0e-4 ||
            return @sprintf("raced to %s, today's target is %.4g", m.captures[2], t)
    end
    return nothing
end

method_key(method) = (m = match(RACE_RE, method); m === nothing ? method : m.captures[1])
rowkey(r) = (r.backend, r.threads, r.case_id, r.category, method_key(r.method), r.framework)

# ------------------------------------------------------------------ output

csvfield(x::Nothing) = ""
# A negative time or error is the harness's mark for "not measured" (BART reports no time for its
# adjoint), written as an empty field.
csvfield(x::AbstractFloat) = isfinite(x) && x >= 0 ? @sprintf("%.6g", x) : ""
csvfield(x) = (s = string(x); occursin(r"[\",\n]", s) ? "\"" * replace(s, "\"" => "\"\"") * "\"" : s)
function write_csv(path, header, rows)
    mkpath(dirname(path))
    open(path, "w") do io
        println(io, join(header, ","))
        for row in rows
            println(io, join(csvfield.(row), ","))
        end
    end
    return path
end

const COLUMNS = [
    "backend", "threads", "case_id", "data_source", "section", "method", "iterations", "race_target",
    "toolkit", "framework", "time_ms", "error", "nrmse_vs_ristretto",
    "toolkit_version", "date", "host", "cpu_model", "gpu", "julia_version", "run_id",
]
function record(r)
    run = run_of(r)
    race = match(RACE_RE, r.method)
    fixed = match(FIXED_RE, r.method)
    method, iters, target = race !== nothing ? (race.captures[1], race.captures[3], race.captures[2]) :
        fixed !== nothing ? (fixed.captures[1], fixed.captures[2], nothing) : (r.method, nothing, nothing)
    tv = recorded_versions(r)
    vs_ristretto = toolkit(r) == "Ristretto" ? nothing : r.nrmse_ristretto
    return Any[
        r.backend, r.threads, r.case_id, r.data_source, r.category, method, iters, target,
        toolkit(r), r.framework, r.time_ms, r.nrmse_gt, vs_ristretto,
        tv === nothing ? nothing : get(tv, toolkit(r), nothing), "$(r.ts[1:4])-$(r.ts[5:6])-$(r.ts[7:8])",
        get(run, "hostname", ""), get(run, "cpu_model", ""), get(run, "gpu", ""), get(run, "julia_version", ""), r.run_id,
    ]
end

function merge_machine(name, spec)
    rows = filter(r -> machine_of(r) == name && in_scope(r), ROWS)
    best = Dict{Any, Row}()        # newest valid row per key
    newest = Dict{Any, Row}()      # newest row per key, valid or not
    for r in rows
        k = rowkey(r)
        (!haskey(newest, k) || r.ts > newest[k].ts) && (newest[k] = r)
        problem(r) === nothing && (!haskey(best, k) || r.ts > best[k].ts) && (best[k] = r)
    end
    # A machine marked `complete` in pins.toml needs every (case, method, framework) a
    # current-catalog run recorded on a backend, at every thread count listed for that backend.
    # A toolkit of [harness].single_threaded_cpu is wanted on the CPU at 1 thread only. Another
    # machine runs a subset; its set is what it recorded.
    wanted = Set{Any}()
    if get(spec, "complete", false)
        for r in rows
            r.ts >= CATALOG_FROM || continue
            # The pinned Ristretto's encoding operator takes an NFFT tolerance, not a window width
            # and oversampling, so the harness does not measure its row at MRIReco's operating point.
            endswith(r.framework, "(m=3, σ=1.25)") && continue
            for t in spec["backends"][r.backend]
                r.backend != "cuda" && toolkit(r) in PINS["harness"]["single_threaded_cpu"] && t != 1 && continue
                push!(wanted, (r.backend, t, r.case_id, r.category, method_key(r.method), r.framework))
            end
        end
    else
        union!(wanted, keys(newest))
    end
    ordered(ks) = sort(collect(ks))
    valid = [best[k] for k in ordered(keys(best)) if k in wanted]
    todo = [Any[k..., haskey(newest, k) ? problem(newest[k]) : "never measured"] for k in ordered(wanted) if !haskey(best, k)]
    isempty(valid) && isempty(todo) && return
    write_csv(joinpath(OUT_DIR, "$name.csv"), COLUMNS, record.(valid))
    write_csv(joinpath(OUT_DIR, "todo_$name.csv"), ["backend", "threads", "case_id", "section", "method", "framework", "reason"], todo)
    @info "merged" machine = name valid = length(valid) missing = length(todo)
end

for name in sort(collect(keys(PINS["machines"])))
    merge_machine(name, PINS["machines"][name])
end
