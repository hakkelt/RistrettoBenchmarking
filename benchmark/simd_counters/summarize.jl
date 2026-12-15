# Per-row summary of a counters.sh job: the mean counts of one timed run, their ratios, and the
# published time of the same row (results/comparison/komondor.csv) to turn FLOPs into FLOP/s.
#
#   julia --project=benchmark/comparison benchmark/simd_counters/summarize.jl <job dir> [<job dir> ...] > out.csv
#
# A BART row's regions include starting the `bart` process; its `bart_version` region (a process
# that starts and exits) is subtracted from every timed run. A row whose published counterpart is
# missing, or whose published iteration count differs from the counted one, is flagged in `note`.

include(joinpath(@__DIR__, "Counters.jl"))
using .Counters: read_marks
using JSON, Printf

const FLOPS = "RETIRED_SSE_AVX_FLOPS:ANY"
const SSE = "RETIRED_MMX_FP_INSTRUCTIONS:SSE_INSTR"
const INS = "perf::INSTRUCTIONS"
const CYC = "perf::CYCLES"
const EVENTS = (FLOPS, SSE, INS, CYC)

# Fields split at commas outside double quotes (the data source of a real case holds commas).
function csv_fields(line)
    fields = String[]; buf = IOBuffer(); quoted = false
    for ch in line
        if ch == '"'
            quoted = !quoted
        elseif ch == ',' && !quoted
            push!(fields, String(take!(buf)))
        else
            write(buf, ch)
        end
    end
    push!(fields, String(take!(buf)))
    return fields
end

const PUBLISHED = let path = normpath(joinpath(@__DIR__, "..", "..", "results", "comparison", "komondor.csv"))
    lines = readlines(path)
    header = csv_fields(lines[1])
    rows = [Dict(zip(header, csv_fields(l))) for l in lines[2:end]]
    all(r -> length(r) == length(header), rows) || error("cannot parse $path")
    rows
end

function published(meta)
    # The suite's label is "<method> (<n> it)"; the CSV keeps the method and the count apart.
    name = replace(meta["label"], r" \(\d+ it\)$" => "")
    filter(PUBLISHED) do r
        r["backend"] == "openblas" && r["threads"] == string(meta["threads"]) && r["case_id"] == meta["case"] &&
            r["framework"] == meta["framework"] && r["method"] == name && r["section"] != "Accuracy race"
    end
end

function region_counts(marks, regions, kind)
    sel = filter(r -> r[1] == kind, regions)
    map(sel) do (_, a, b, s)
        Dict(e => marks[b + 1][e][1] - marks[a + 1][e][1] for e in EVENTS), s
    end
end

function multiplexed(marks)
    any(marks) do m
        any(v -> v[3] < v[2], values(m))
    end
end

println("job,toolkit,cpu_target,fftl_reg_bytes,bart_binary,framework,case,method,threads,maxit,runs,image_eltype,flops,sse_instr,instructions,cycles,",
    "flops_per_sse,sse_share,flops_per_cycle,ipc,wall_min_s,published_ms,published_iterations,gflops_published,gflops_own,nrmse_gt,published_nrmse,multiplexed,note")
for dir in ARGS, metafile in sort(filter(endswith(".json"), readdir(dir; join = true)))
    meta = JSON.parsefile(metafile)
    label = replace(basename(metafile), r"\.json$" => "")
    cnt = joinpath(dir, label * ".cnt")
    notes = String[]
    isfile(cnt * ".regions") || (println(stderr, "no regions for $label"); continue)
    marks = read_marks(cnt)
    regions = [(String(k), parse(Int, a), parse(Int, b), parse(Float64, s)) for (k, a, b, s) in split.(readlines(cnt * ".regions"))]
    timed = region_counts(marks, regions, "timed")
    isempty(timed) && (println(stderr, "no timed region for $label"); continue)
    # A row that is a loop of solves (BART on a multislice case: one `pics` process per slice) has
    # one timed region per solve; a run is `per` consecutive regions.
    nruns = meta["runs"]
    length(timed) % nruns == 0 || (println(stderr, "$label: $(length(timed)) timed regions for $nruns runs"); continue)
    per = length(timed) ÷ nruns
    per > 1 && push!(notes, "$per solves per run")
    runs = [(Dict(e => sum(c[e] for (c, _) in chunk) for e in EVENTS), sum(s for (_, s) in chunk)) for chunk in Iterators.partition(timed, per)]
    mean(e) = sum(c[e] for (c, _) in runs) / length(runs)
    vals = Dict(e => mean(e) for e in EVENTS)
    base = region_counts(marks, regions, "bart_version")
    if !isempty(base)
        for e in EVENTS
            vals[e] -= per * first(base)[1][e]
        end
    end
    wall = minimum(s for (_, s) in runs)
    pub = published(meta)
    pub_ms = NaN; pub_it = ""; pub_err = ""
    if isempty(pub)
        push!(notes, "no published row")
    else
        length(pub) > 1 && push!(notes, "$(length(pub)) published rows")
        p = first(pub)
        pub_ms = parse(Float64, p["time_ms"]); pub_it = p["iterations"]; pub_err = p["error"]
        pub_it == string(meta["maxit"]) || push!(notes, "iterations differ: counted $(meta["maxit"]), published $pub_it")
    end
    mux = multiplexed(marks)
    mux && push!(notes, "counters multiplexed")
    f, s, i, cy = vals[FLOPS], vals[SSE], vals[INS], vals[CYC]
    println(join((
        basename(dir), meta["toolkit"], get(meta, "cpu_target", ""), get(meta, "fftl_reg_bytes", ""), get(meta, "bart_binary", ""), meta["framework"], meta["case"], meta["method"], meta["threads"], meta["maxit"], meta["runs"],
        get(meta, "image_eltype", ""), @sprintf("%.6g", f), @sprintf("%.6g", s), @sprintf("%.6g", i), @sprintf("%.6g", cy),
        @sprintf("%.3f", f / s), @sprintf("%.3f", s / i), @sprintf("%.3f", f / cy), @sprintf("%.3f", i / cy),
        @sprintf("%.4g", wall), @sprintf("%.4g", pub_ms), pub_it, @sprintf("%.4g", f / (pub_ms / 1000) / 1e9),
        @sprintf("%.4g", f / wall / 1e9), get(meta, "nrmse_gt", ""), pub_err, mux, "\"" * join(notes, "; ") * "\"",
    ), ','))
end
