# Figures of the site, drawn from the CSV files under results/ when the site is built. Each figure
# is written to docs/src/assets/figures/<name>.svg; the pages embed it next to a link to its data.
module Figures

using CairoMakie, CSV, DataFrames, Printf, Statistics, TOML

const ROOT = normpath(joinpath(@__DIR__, ".."))
const RESULTS = joinpath(ROOT, "results")
const OUT = joinpath(@__DIR__, "src", "assets", "figures")
const PINS = TOML.parsefile(joinpath(ROOT, "benchmark", "pins.toml"))

# ------------------------------------------------------------------ identities

# Fixed colour and marker per toolbox, in this order everywhere (the colours are the first six slots
# of a colour-blind-checked categorical palette; the markers carry the identity as well).
const TOOLKITS = ["Ristretto", "BART", "SigPy", "MRIReco", "MIRT", "MRpro"]
const COLORS = Dict(
    "Ristretto" => colorant"#257de0", "BART" => colorant"#f47230", "SigPy" => colorant"#00b894",
    "MRIReco" => colorant"#f2a600", "MIRT" => colorant"#ee7fac", "MRpro" => colorant"#008a17",
)
const MARKERS = Dict(
    "Ristretto" => :circle, "BART" => :rect, "SigPy" => :diamond,
    "MRIReco" => :utriangle, "MIRT" => :dtriangle, "MRpro" => :cross,
)
const INK = colorant"#191919"
const INK2 = colorant"#666666"
const GRID = colorant"#e7e7e7"

const CASES = [
    "shepp_logan_2d_1ch_cartesian" => "Shepp–Logan 2D, 1 coil",
    "shepp_logan_2d_8ch_cartesian" => "Shepp–Logan 2D, 8 coils",
    "shepp_logan_2d_8ch_cartesian__regular" => "Shepp–Logan 2D, 8 coils, regular",
    "shepp_logan_2d_8ch_radial" => "Shepp–Logan 2D radial, 8 coils",
    "shepp_logan_multislice_8ch_cartesian" => "Shepp–Logan multi-slice, 8 coils",
    "shepp_logan_multislice_8ch_cartesian__regular" => "Shepp–Logan multi-slice, regular",
    "shepp_logan_3d_8ch_cartesian" => "Shepp–Logan 3D, 8 coils",
    "torso_cine_8ch_cartesian" => "torso cine, 8 coils",
    "torso_cine_8ch_radial" => "torso cine radial, 8 coils",
    "real_2d_1ch_cartesian" => "knee 2D, 1 coil (fastMRI)",
    "real_2d_multichannel_cartesian" => "brain 2D (M4Raw)",
    "real_2d_multichannel_radial" => "breast 2D radial (fastMRI)",
    "real_multislice_multichannel_cartesian" => "brain multi-slice (M4Raw)",
    "real_3d_multichannel_cartesian" => "knee 3D (mridata.org)",
    "real_cine_multichannel_cartesian" => "cardiac cine (OCMR)",
]
case_label(id) = (i = findfirst(p -> p.first == id, CASES); i === nothing ? id : CASES[i].second)
case_rank(id) = something(findfirst(p -> p.first == id, CASES), 99)

const METHODS = [
    "Adjoint", "DCF Adjoint (Gridding)", "CG-SENSE", "Total Variation", "Total Variation (PDHG)",
    "Anisotropic TV", "Anisotropic TV (PDHG)", "TGV", "L1-Wavelet", "Global Low-Rank", "Locally Low-Rank",
    "Temporal TV", "Temporal TV (PDHG)",
]
const METHOD_NAMES = Dict(
    "DCF Adjoint (Gridding)" => "gridding", "Total Variation" => "TV (ADMM)", "Total Variation (PDHG)" => "TV (PDHG)",
    "Anisotropic TV" => "aniso. TV (ADMM)", "Anisotropic TV (PDHG)" => "aniso. TV (PDHG)", "L1-Wavelet" => "ℓ₁-wavelet",
    "Global Low-Rank" => "low rank", "Locally Low-Rank" => "locally low rank", "Temporal TV" => "temporal TV (ADMM)",
    "Temporal TV (PDHG)" => "temporal TV (PDHG)",
)
method_name(m) = get(METHOD_NAMES, m, m)
method_rank(m) = something(findfirst(==(m), METHODS), 99)

const SUPERSCRIPTS = Dict(zip("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
function tick_label(v)
    1e-2 <= v < 1e4 && return @sprintf("%g", v)
    e = floor(Int, log10(v) + 1e-9)
    m = round(Int, v / 10.0^e)
    return (m == 1 ? "" : "$m·") * "10" * map(c -> SUPERSCRIPTS[c], string(e))
end

"Tick positions for a log axis: 1, 2 and 5 times the powers of ten in range, or the powers of ten alone when those are too many."
function logticks(vmin, vmax)
    es = floor(Int, log10(vmin)):ceil(Int, log10(vmax))
    vs = [m * 10.0^e for e in es for m in (1, 2, 5) if vmin <= m * 10.0^e <= vmax]
    length(vs) > 8 && (vs = [10.0^e for e in es if vmin <= 10.0^e <= vmax])
    return (vs, tick_label.(vs))
end

# ------------------------------------------------------------------ data

"The merged comparison rows of a machine (results/comparison/<machine>.csv)."
function comparison(machine = "komondor")
    df = CSV.read(joinpath(RESULTS, "comparison", "$machine.csv"), DataFrame; stringtype = String)
    # A variant row (Ristretto at MRIReco's NFFT settings) is a series of its own.
    df.series = [occursin("m=3", f) ? "Ristretto (m=3, σ=1.25)" : t for (f, t) in zip(df.framework, df.toolkit)]
    return df
end
data_link(machine = "komondor") = "results/comparison/$machine.csv"

function save(name, fig)
    mkpath(OUT)
    path = joinpath(OUT, "$name.svg")
    CairoMakie.save(path, fig)
    return path
end

function theme()
    return Theme(
        fontsize = 13, textcolor = INK,
        Axis = (
            xgridcolor = GRID, ygridcolor = GRID, leftspinecolor = colorant"#c2c2c2", bottomspinecolor = colorant"#c2c2c2",
            topspinevisible = false, rightspinevisible = false, xtickcolor = INK2, ytickcolor = INK2,
            xticklabelcolor = INK2, yticklabelcolor = INK2, xlabelcolor = INK2, ylabelcolor = INK2,
            titlealign = :left, titlesize = 13, titlefont = :bold,
        ),
    )
end

fmt_time(ms) = ms < 1 ? @sprintf("%.2g ms", ms) : ms < 1000 ? @sprintf("%.3g ms", ms) : @sprintf("%.3g s", ms / 1000)

function toolkit_legend!(fig, pos, present; orientation = :horizontal)
    tks = [t for t in TOOLKITS if t in present]
    els = [MarkerElement(color = COLORS[t], marker = MARKERS[t], markersize = 11) for t in tks]
    return Legend(fig[pos...], els, tks; orientation, framevisible = false, labelcolor = INK2, tellwidth = false, tellheight = true)
end

# ------------------------------------------------------------------ dot plots per case

"""
    dotplot(rows; value, xlabel, logx = true)

One panel per case, one line per method, one marker per toolbox at its `value`. Toolboxes on a line
are offset slightly in height so equal values stay visible.
"""
function dotplot(rows::DataFrame; value::Symbol, xlabel, logx = true, width = 820)
    rows = filter(r -> !ismissing(r[value]) && r.series in TOOLKITS, rows)
    cases = sort(unique(rows.case_id); by = case_rank)
    nmeth = [length(unique(rows.method[rows.case_id .== c])) for c in cases]
    fig = with_theme(theme()) do
        Figure(size = (width, 70 + sum(28 .* nmeth .+ 34)))
    end
    vals = rows[!, value]
    lo, hi = extrema(vals)
    lims = logx ? (lo / 1.6, hi * 1.6) : (0, hi * 1.08)
    off = Dict(t => (i - (length(TOOLKITS) + 1) / 2) * 0.11 for (i, t) in enumerate(TOOLKITS))
    with_theme(theme()) do
        for (i, c) in enumerate(cases)
            sub = rows[rows.case_id .== c, :]
            ms = sort(unique(sub.method); by = method_rank, rev = true)
            ax = Axis(
                fig[i, 1]; title = case_label(c), xscale = logx ? log10 : identity, xticks = logx ? logticks : Makie.automatic,
                yticks = (1:length(ms), method_name.(ms)), limits = (lims, (0.4, length(ms) + 0.6)),
                xlabel = i == length(cases) ? xlabel : "", xticklabelsvisible = i == length(cases),
                ygridvisible = false,
            )
            hlines!(ax, 1:length(ms); color = GRID, linewidth = 1)
            for t in TOOLKITS
                s = sub[sub.series .== t, :]
                isempty(s) && continue
                y = [findfirst(==(m), ms) + off[t] for m in s.method]
                scatter!(ax, s[!, value], y; color = COLORS[t], marker = MARKERS[t], markersize = 10,
                    strokecolor = :white, strokewidth = 1)
            end
            rowsize!(fig.layout, i, Fixed(28 * length(ms)))
        end
        toolkit_legend!(fig, (length(cases) + 1, 1), unique(rows.series))
    end
    return fig
end

# ------------------------------------------------------------------ figures

# Toolboxes whose CPU path runs on one thread whatever thread count is asked for (`[harness]
# single_threaded_cpu` in benchmark/pins.toml): their CPU rows are measured at 1 thread only, and
# that row stands for every thread count.
const SINGLE_THREADED_CPU = ("SigPy",)
"Whether row `r` gives its toolbox's time on `backend` at `threads` threads."
at_threads(r, backend, threads) = r.backend == backend &&
    (r.threads == threads || (backend != "cuda" && r.series in SINGLE_THREADED_CPU && r.threads == 1))

race(df; backend, threads) = filter(r -> r.section == "Accuracy race" && at_threads(r, backend, threads), df)
budget(df; section, backend, threads) = filter(r -> r.section == section && at_threads(r, backend, threads), df)

"Time of each toolbox relative to the fastest on the same row, over every row of a set."
function relative_figure(rows::DataFrame; title)
    rows = filter(r -> !ismissing(r.time_ms) && r.series in TOOLKITS, rows)
    g = groupby(rows, [:case_id, :method])
    rel = DataFrame(series = String[], ratio = Float64[])
    for sub in g
        nrow(sub) < 2 && continue
        best = minimum(sub.time_ms)
        append!(rel, DataFrame(series = sub.series, ratio = sub.time_ms ./ best))
    end
    tks = [t for t in TOOLKITS if t in rel.series]
    fig = with_theme(theme()) do
        Figure(size = (820, 60 + 46 * length(tks)))
    end
    with_theme(theme()) do
        ax = Axis(fig[1, 1]; title, xscale = log10, xticks = logticks, yticks = (1:length(tks), reverse(tks)),
            xlabel = "time ÷ fastest toolbox's time on the same row (1 = fastest)", ygridvisible = false,
            limits = ((0.8, maximum(rel.ratio) * 1.5), (0.4, length(tks) + 0.6)))
        for (i, t) in enumerate(reverse(tks))
            r = rel.ratio[rel.series .== t]
            jitter = 0.28 .* (rand(length(r)) .- 0.5)
            scatter!(ax, r, i .+ jitter; color = (COLORS[t], 0.55), marker = MARKERS[t], markersize = 8)
            m = exp(mean(log.(r)))
            scatter!(ax, [m], [i]; color = :white, marker = :vline, markersize = 26, strokecolor = INK, strokewidth = 2)
            text!(ax, m, i + 0.32; text = @sprintf("%.2g×", m), align = (:center, :bottom), fontsize = 11, color = INK)
        end
    end
    return fig
end

"Time against thread count, one line per toolbox, for the given (case, method) rows."
function scaling_figure(df::DataFrame, panels)
    rows = filter(r -> r.backend == "openblas" && r.section != "Accuracy race" && !ismissing(r.time_ms) && r.series in TOOLKITS, df)
    n = length(panels)
    ncol = 3
    fig = with_theme(theme()) do
        Figure(size = (900, 40 + 230 * cld(n, ncol)))
    end
    with_theme(theme()) do
        for (k, (case_id, method)) in enumerate(panels)
            sub = rows[(rows.case_id .== case_id) .& (rows.method .== method), :]
            ax = Axis(fig[cld(k, ncol), mod1(k, ncol)]; title = "$(method_name(method)), $(case_label(case_id))",
                xscale = log2, yscale = log10, xticks = [1, 2, 4, 8, 16], yticks = logticks, xlabel = "threads", ylabel = "time (ms)",
                titlesize = 11)
            for t in TOOLKITS
                s = sort(sub[sub.series .== t, :], :threads)
                isempty(s) && continue
                scatterlines!(ax, s.threads, s.time_ms; color = COLORS[t], marker = MARKERS[t], markersize = 8, linewidth = 2)
            end
        end
        toolkit_legend!(fig, (cld(n, ncol) + 1, 1:ncol), unique(rows.series))
    end
    return fig
end

"GPU time against the best CPU time (16 threads) of the same row, as a speed-up per toolbox."
function gpu_figure(df::DataFrame)
    cpu = filter(r -> at_threads(r, "openblas", 16) && !ismissing(r.time_ms), df)
    gpu = filter(r -> r.backend == "cuda" && !ismissing(r.time_ms), df)
    j = innerjoin(select(cpu, :case_id, :section, :method, :series, :time_ms => :cpu),
        select(gpu, :case_id, :section, :method, :series, :time_ms => :gpu); on = [:case_id, :section, :method, :series])
    j.series = String.(j.series)
    filter!(r -> r.series in TOOLKITS, j)
    j.speedup = j.cpu ./ j.gpu
    tks = [t for t in TOOLKITS if t in j.series]
    fig = with_theme(theme()) do
        Figure(size = (820, 60 + 46 * length(tks)))
    end
    with_theme(theme()) do
        ax = Axis(fig[1, 1]; xscale = log10, xticks = logticks, yticks = (1:length(tks), reverse(tks)), ygridvisible = false,
            xlabel = "CPU time (16 threads) ÷ GPU time, same row (> 1: the GPU is faster)",
            limits = ((minimum(j.speedup) / 1.5, maximum(j.speedup) * 1.5), (0.4, length(tks) + 0.6)))
        vlines!(ax, [1.0]; color = colorant"#c2c2c2", linewidth = 1)
        for (i, t) in enumerate(reverse(tks))
            r = j.speedup[j.series .== t]
            scatter!(ax, r, i .+ 0.28 .* (rand(length(r)) .- 0.5); color = (COLORS[t], 0.55), marker = MARKERS[t], markersize = 8)
            m = exp(mean(log.(r)))
            scatter!(ax, [m], [i]; color = :white, marker = :vline, markersize = 26, strokecolor = INK, strokewidth = 2)
            text!(ax, m, i + 0.32; text = @sprintf("%.2g×", m), align = (:center, :bottom), fontsize = 11, color = INK)
        end
    end
    return fig, j
end

# ------------------------------------------------------------------ build

const SCALING_PANELS = [
    ("shepp_logan_2d_8ch_cartesian", "CG-SENSE"), ("shepp_logan_3d_8ch_cartesian", "CG-SENSE"),
    ("shepp_logan_2d_8ch_radial", "CG-SENSE"), ("shepp_logan_2d_8ch_cartesian", "Total Variation"),
    ("shepp_logan_3d_8ch_cartesian", "Total Variation"), ("torso_cine_8ch_cartesian", "Locally Low-Rank"),
    ("shepp_logan_2d_8ch_cartesian", "L1-Wavelet"), ("real_2d_multichannel_cartesian", "Total Variation"),
    ("real_3d_multichannel_cartesian", "L1-Wavelet"),
]

"Draw every figure of the site; returns the paths written."
function build()
    paths = String[]
    df = comparison()
    push!(paths, save("race_relative_cpu8", relative_figure(race(df; backend = "openblas", threads = 8);
        title = "Time to accuracy, CPU, 8 threads")))
    push!(paths, save("race_relative_gpu", relative_figure(race(df; backend = "cuda", threads = 1);
        title = "Time to accuracy, GPU (A100)")))
    push!(paths, save("race_cpu8", dotplot(race(df; backend = "openblas", threads = 8); value = :time_ms, xlabel = "time to reach the target error (ms)")))
    push!(paths, save("race_gpu", dotplot(race(df; backend = "cuda", threads = 1); value = :time_ms, xlabel = "time to reach the target error (ms)")))
    for (sec, name) in (("Base", "adjoint"), ("Non-Cartesian", "gridding"), ("CG-SENSE", "cgsense"), ("Sparsity", "static"), ("Dynamic", "dynamic"))
        for (backend, threads, tag) in (("openblas", 8, "cpu8"), ("cuda", 1, "gpu"))
            rows = budget(df; section = sec, backend, threads)
            isempty(rows) && continue
            push!(paths, save("budget_$(name)_$(tag)_time", dotplot(rows; value = :time_ms, xlabel = "time (ms)")))
            push!(paths, save("budget_$(name)_$(tag)_error", dotplot(rows; value = :error, xlabel = "error (NRMSE; held-out k-space error for the radial breast case)", logx = false)))
        end
    end
    push!(paths, save("scaling_threads", scaling_figure(df, SCALING_PANELS)))
    push!(paths, save("gpu_speedup", first(gpu_figure(df))))
    return paths
end

end
