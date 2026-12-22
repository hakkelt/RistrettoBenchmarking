# Writes the results of the studies next to the comparison as tidy CSV files under results/, one row
# per measurement, from the JSON files the study jobs write. The docs figures read only these CSVs.
#
#   julia --project=docs benchmark/export_studies.jl

using CSV, DataFrames, JSON

const ROOT = normpath(joinpath(@__DIR__, ".."))
const BENCH = joinpath(ROOT, "benchmark")
const OUT = joinpath(ROOT, "results")

# The job directories each study is read from. Sizes: the other toolboxes from the full run, Ristretto
# from the run of Ristretto alone.
const SIZES_ALL = joinpath(BENCH, "sizes", "results", "15613084")
const SIZES_RISTRETTO = joinpath(BENCH, "sizes", "results", "15709464")
const ABLATION = joinpath(BENCH, "ablation", "results", "15954864")
const THREAD_SCALING = [joinpath(BENCH, "thread_scaling", "results", j) for j in ("15972111", "15972112")]
const LARGE = joinpath(BENCH, "large_datasets", "results")
const STARTUP = joinpath(BENCH, "startup", "results.json")
const COUNTERS = [joinpath(BENCH, "simd_counters", "results", j, "summary.csv") for j in ("15917782", "15924661")]

toolkit_of(framework) = first(split(framework, " ("))
jsons(dir) = sort(filter(f -> endswith(f, ".json"), readdir(dir; join = true)))
nothing_to_missing(x) = x === nothing ? missing : x

function write_csv(name, df)
    mkpath(OUT)
    path = joinpath(OUT, "$name.csv")
    CSV.write(path, df)
    println(rpad(name, 16), nrow(df), " rows -> ", relpath(path, ROOT))
    return path
end

function sizes()
    df = DataFrame(n = Int[], toolkit = String[], measure = String[], method = String[], threads = Int[],
        time_ms = Float64[], error = Float64[], job = String[])
    for (dir, keep) in ((SIZES_ALL, !=("Ristretto")), (SIZES_RISTRETTO, ==("Ristretto")))
        job = basename(dir)
        for f in jsons(joinpath(dir, "runs"))
            d = JSON.parsefile(f)
            for r in d["benchmarks"]
                t = toolkit_of(r["framework"])
                keep(t) || continue
                occursin("MEASURE", r["framework"]) && (t *= " (MEASURE)")
                push!(df, (d["image_n"], t, "time", r["method"], r["threads"], r["time_ms"], r["nrmse_gt"], job))
            end
        end
    end
    return sort!(df, [:method, :toolkit, :threads, :n])
end

"""
Peak RSS rows from the sizes jobs. A file may remeasure rows of another file in the same directory
(for example `memory_n255_mrpro_rerun.json`); of the rows with the same size, toolkit, method and
thread count, the one from the newest file (its `date`) is kept.
"""
function memory()
    df = DataFrame(n = Int[], toolkit = String[], method = String[], threads = Int[], max_rss_mb = Union{Missing, Float64}[],
        status = String[], job = String[], date = String[])
    for (dir, keep) in ((SIZES_ALL, !=("Ristretto")), (SIZES_RISTRETTO, ==("Ristretto")))
        for f in filter(f -> startswith(basename(f), "memory_n"), jsons(dir))
            d = JSON.parsefile(f)
            for r in d["rows"]
                keep(r["toolkit"]) || continue
                push!(df, (d["nx"], r["toolkit"], r["method"], d["threads"], nothing_to_missing(get(r, "max_rss_mb", nothing)),
                    r["status"], string(d["slurm_job"]), d["date"]))
            end
        end
    end
    sort!(df, :date; rev = true)
    unique!(df, [:n, :toolkit, :method, :threads])
    return sort!(select!(df, Not(:date)), [:method, :toolkit, :n])
end

function startup()
    d = JSON.parsefile(STARTUP)
    df = DataFrame(toolkit = String[], method = String[], date = String[], import_s = Float64[], setup_s = Float64[],
        first_solve_s = Float64[], warm_solve_s = Float64[], end_to_end_s = Float64[], error = Float64[], threads = Int[])
    for r in d["summary"]
        push!(df, (r["toolkit"], r["method"], r["date"], r["import_s"], r["setup_s"], r["first_solve_s"], r["warm_solve_s"],
            r["end_to_end_s"], r["nrmse"], d["threads"]))
    end
    return df
end

function ablation()
    df = DataFrame(case_id = String[], method = String[], threads = Int[], tasks = Int[], reltol = Float64[], maxit = Int[],
        variant = String[], status = String[], time_ms = Union{Missing, Float64}[], error = Union{Missing, Float64}[],
        error_vs_default = Union{Missing, Float64}[], job = String[])
    first_solve = DataFrame(case_id = String[], method = String[], threads = Int[], precompile_workload = Bool[],
        load_s = Float64[], first_solve_s = Float64[], second_solve_s = Float64[], job = String[])
    for f in jsons(ABLATION)
        d = JSON.parsefile(f)
        if startswith(basename(f), "first_")
            push!(first_solve, (d["case"], d["method"], d["threads"], d["precompile_workload"], d["load_s"], d["first_solve_s"],
                d["second_solve_s"], string(d["slurm_job"])))
            continue
        end
        m = d["meta"]
        for r in d["rows"]
            ok = r["status"] == "ok"
            push!(df, (m["case"], m["method"], m["threads"], m["tasks"], m["reltol"], m["maxit"], r["variant"], r["status"],
                ok ? 1000 * r["time_min_s"] : missing, ok ? r["nrmse_gt"] : missing, ok ? r["nrmse_vs_default"] : missing,
                string(m["slurm_job"])))
        end
    end
    return sort!(df, [:case_id, :reltol, :threads]), sort!(first_solve, [:case_id, :threads, :precompile_workload])
end

function thread_scaling()
    df = DataFrame(method = String[], threads = Int[], placement = String[], variant = String[], time_s = Float64[],
        error = Float64[], ristretto = String[], job = String[])
    kernels = DataFrame(threads = Int[], placement = String[], kernel = String[], value = Float64[], unit = String[], job = String[])
    for dir in THREAD_SCALING, f in jsons(dir)
        job = basename(dir)
        d = JSON.parsefile(f)
        placement = occursin("spread", basename(f)) ? "spread over 4 domains" : "one domain"
        if startswith(basename(f), "kernels")
            for (k, v) in d
                v isa Real && k != "threads" || continue
                push!(kernels, (d["threads"], placement, k, v, endswith(k, "GBps") ? "GB/s" : "ms", job))
            end
            continue
        end
        commit = get(get(get(d, "provenance", Dict()), "ristretto", Dict()), "commit", "")
        push!(df, (d["method"], d["threads"], placement, d["variant"], d["time_min_s"], d["nrmse"], first(commit, 8), job))
    end
    return sort!(df, [:method, :variant, :placement, :threads]), sort!(kernels, [:kernel, :placement, :threads])
end

# The build a counted row ran: Ristretto's Julia CPU target (`native` or `x86-64`); for BART the
# published binary (`published`), its rebuild with the same flags (`rebuilt`), and the rebuilds for
# Zen 3 (`znver3-O2`, `znver3-O3`); `default` for the other toolboxes.
function counter_build(toolkit, cpu_target, bart_binary)
    toolkit == "Ristretto" && return cpu_target
    toolkit == "BART" || return "default"
    b = basename(dirname(bart_binary))
    return b == "openblas" ? "published" : b == "openblas-base" ? "rebuilt" : replace(b, "openblas-" => "")
end

function counters()
    df = DataFrame(case_id = String[], method = String[], toolkit = String[], build = String[], threads = Int[],
        iterations = Int[], gflop_per_iter = Float64[], mcycles_per_iter = Float64[], sse_avx_instr_per_iter_m = Float64[],
        instructions_per_iter_m = Float64[], flops_per_cycle = Float64[], nrmse = Union{Missing, Float64}[], job = String[])
    for f in COUNTERS, r in CSV.File(f; stringtype = String)
        it = r.maxit
        push!(df, (r.case, r.method, r.toolkit, counter_build(r.toolkit, r.cpu_target, coalesce(r.bart_binary, "")), r.threads,
            it, r.flops / it / 1e9, r.cycles / it / 1e6, r.sse_instr / it / 1e6, r.instructions / it / 1e6, r.flops_per_cycle,
            r.nrmse_gt, string(r.job)))
    end
    return sort!(df, [:case_id, :method, :threads, :toolkit, :build])
end

function large()
    df = DataFrame(case_id = String[], method = String[], backend = String[], threads = Int[], time_s = Float64[],
        error = Float64[], maxit = Int[], date = String[])
    for f in jsons(LARGE)
        d = JSON.parsefile(f)
        for r in d["rows"]
            push!(df, (r["case_id"], r["method"], d["backend"] == "cuda" ? "cuda" : "openblas", d["threads"], r["time_s"],
                r["nrmse"], r["maxit"], first(r["date"], 10)))
        end
    end
    return sort!(df, [:case_id, :method, :backend, :threads])
end

write_csv("sizes", sizes())
write_csv("memory", memory())
write_csv("startup", startup())
abl, fs = ablation()
write_csv("ablation", abl)
write_csv("first_solve", fs)
ts, ks = thread_scaling()
write_csv("thread_scaling", ts)
write_csv("kernels", ks)
write_csv("large", large())
write_csv("counters", counters())
