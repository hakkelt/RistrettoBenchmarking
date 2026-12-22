# Figures of the site, drawn from the CSV files under results/ when the site is built. Each figure
# is written to docs/src/assets/figures/<name>.svg; the pages embed it next to a link to its data.
module Figures

using CairoMakie, CSV, DataFrames, JSON, Printf, Random, Statistics, TOML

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
    # A variant row (Ristretto at MRIReco's NFFT settings, BART with FFTW_MEASURE planning) is a series
    # of its own.
    df.series = [occursin("m=3", f) ? RISTRETTO_VARIANT : occursin("MEASURE", f) ? BART_MEASURE : t
                 for (f, t) in zip(df.framework, df.toolkit)]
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

# ------------------------------------------------------------------ bar charts per case

# Ristretto at MRIReco.jl's NFFT setting, a column of its own in the gridding rows.
const RISTRETTO_VARIANT = "Ristretto (m=3, σ=1.25)"
const BART_MEASURE = "BART (MEASURE)"
format_time(ms) = ms < 1 ? @sprintf("%.2f ms", ms) : ms < 1000 ? @sprintf("%.3g ms", ms) : @sprintf("%.3g s", ms / 1000)
format_error(e) = @sprintf("%.3f", e)

"""
    barchart_figure(rows; value, label, logx = true)

Horizontal bars of `value`, one group per case and method (under a heading per case), one bar per
toolbox in its colour, each labelled with its value; the smallest value of a group is in bold.
"""
function barchart_figure(rows::DataFrame; value::Symbol, label, logx = true)
    order = [TOOLKITS[1]; RISTRETTO_VARIANT; TOOLKITS[2:end]]
    rows = filter(r -> !ismissing(r[value]) && r.series in order, rows)
    fmt = value == :time_ms ? format_time : format_error
    color(t) = t == RISTRETTO_VARIANT ? colorant"#8fbcef" : COLORS[t]
    bars = NamedTuple{(:y, :v, :t, :best), Tuple{Float64, Float64, String, Bool}}[]
    groups = Tuple{Float64, String}[]
    headers = Tuple{Float64, String}[]
    y = 0.0
    for c in sort(unique(rows.case_id); by = case_rank)
        y += 1.2
        push!(headers, (y, case_label(c)))
        y += 0.4
        sub = rows[rows.case_id .== c, :]
        for m in sort(unique(sub.method); by = method_rank)
            s = sub[sub.method .== m, :]
            s = s[sortperm([findfirst(==(t), order) for t in s.series]), :]
            best = minimum(s[!, value])
            y0 = y + 1
            for r in eachrow(s)
                y += 1
                push!(bars, (y = y, v = r[value], t = r.series, best = r[value] == best))
            end
            push!(groups, ((y0 + y) / 2, method_name(m)))
            y += 0.5
        end
    end
    vals = [b.v for b in bars]
    lo, hi = logx ? (minimum(vals) / 2, maximum(vals) * 3) : (0.0, maximum(vals) * 1.25)
    present = [t for t in order if any(b -> b.t == t, bars)]
    fig = with_theme(theme()) do
        Figure(size = (900, 130 + 13 * y))
    end
    with_theme(theme()) do
        els = [PolyElement(color = color(t)) for t in present]
        Legend(fig[1, 1], els, present; orientation = :horizontal, framevisible = false, labelcolor = INK2, tellheight = true,
            tellwidth = false)
        ax = Axis(fig[2, 1]; yreversed = true, xscale = logx ? log10 : identity, xticks = logx ? logticks : Makie.automatic,
            yticks = ([g[1] for g in groups], [g[2] for g in groups]), xlabel = label, limits = ((lo, hi), (0, y + 0.5)),
            ygridvisible = false, yticksvisible = false, leftspinevisible = false)
        barplot!(ax, [b.y for b in bars], vals; direction = :x, fillto = lo, gap = 0.15, color = [color(b.t) for b in bars])
        for bold in (true, false)
            sel = filter(b -> b.best == bold, bars)
            isempty(sel) && continue
            text!(ax, [b.v for b in sel], [b.y for b in sel]; text = [fmt(b.v) for b in sel], align = (:left, :center),
                offset = (4, 0), fontsize = 10, color = INK, font = bold ? :bold : :regular)
        end
        for (yh, h) in headers
            text!(ax, lo, yh; text = h, align = (:left, :center), font = :bold, fontsize = 12, color = INK, offset = (4, 0))
        end
        rowgap!(fig.layout, 1, 4)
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
            jitter = 0.28 .* (rand(Xoshiro(i), length(r)) .- 0.5)
            scatter!(ax, r, i .+ jitter; color = (COLORS[t], 0.55), marker = MARKERS[t], markersize = 8)
            m = exp(mean(log.(r)))
            scatter!(ax, [m], [i]; color = :white, marker = :vline, markersize = 26, strokecolor = INK, strokewidth = 2)
            text!(ax, m, i + 0.32; text = @sprintf("%.2g×", m), align = (:center, :bottom), fontsize = 11, color = INK)
        end
    end
    return fig
end

"""
    errorpoint_figure(rows; label)

Error of each toolbox as markers: across the cases when the rows hold one method, or across the
methods in one panel per case otherwise. Each toolbox sits at its own small horizontal offset, so
equal errors do not hide each other.
"""
function errorpoint_figure(rows::DataFrame; label)
    rows = filter(r -> !ismissing(r.error) && r.series in TOOLKITS, rows)
    cases = sort(unique(rows.case_id); by = case_rank)
    methods = sort(unique(rows.method); by = method_rank)
    single = length(methods) == 1
    panels = single ? [(methods[1] => cases)] : [c => methods for c in cases]
    ncol = single ? 1 : min(3, length(panels))
    nrow_ = cld(length(panels), ncol)
    fig = with_theme(theme()) do
        Figure(size = single ? (900, 420) : (900, 60 + 260 * nrow_))
    end
    with_theme(theme()) do
        for (k, (key, xs)) in enumerate(panels)
            ax = Axis(fig[cld(k, ncol), mod1(k, ncol)];
                title = single ? "" : case_label(key), titlesize = 11,
                xticks = (1:length(xs), single ? case_label.(xs) : method_name.(xs)), xticklabelrotation = π / 5,
                xticklabelsize = 10, ylabel = (single || mod1(k, ncol) == 1) ? label : "", limits = ((0.5, length(xs) + 0.5), (0, nothing)))
            present = filter(in(rows.series), TOOLKITS)
            ytop = 0.0
            for (j, t) in enumerate(present)
                ys = map(xs) do x
                    s = single ? rows[(rows.case_id .== x) .& (rows.series .== t), :] : rows[(rows.case_id .== key) .& (rows.method .== x) .& (rows.series .== t), :]
                    isempty(s) ? NaN : s.error[1]
                end
                all(isnan, ys) && continue
                ytop = max(ytop, maximum(filter(!isnan, ys)))
                scatter!(ax, (1:length(xs)) .+ 0.12 * (j - (length(present) + 1) / 2), ys; color = COLORS[t], marker = MARKERS[t], markersize = 11)
            end
            ylims!(ax, 0, 1.08 * ytop)
        end
        toolkit_legend!(fig, (0, 1:ncol), unique(rows.series))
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

# ------------------------------------------------------------------ studies of Ristretto and of problem size

study(name) = CSV.read(joinpath(RESULTS, "$name.csv"), DataFrame; stringtype = String)

# Series that are not toolboxes (ablation variants, placements, methods) take these colours in order.
const SERIES_COLORS = [colorant"#257de0", colorant"#f47230", colorant"#00b894", colorant"#9b59b6", colorant"#f2a600", colorant"#666666"]
const SERIES_MARKERS = [:circle, :rect, :diamond, :utriangle, :dtriangle, :cross]

style(t) = t == "BART (MEASURE)" ? (COLORS["BART"], :rect, :dash) : (COLORS[t], MARKERS[t], :solid)

# n = 255, the one odd size, is drawn as an open marker off the lines through the even sizes.
const ODD_SIZE_MARKER = MarkerElement(color = :white, strokecolor = colorant"#666666", strokewidth = 1.5, marker = :circle, markersize = 9)
const ODD_SIZE_LABEL = "open marker: n = 255 (odd size)"

"Time against image size, CG-SENSE and ℓ₁-wavelet at 1 and 8 threads."
function sizes_figure()
    df = study("sizes")
    even = sort(unique(filter(iseven, df.n)))
    fig = with_theme(theme()) do
        Figure(size = (900, 640))
    end
    present = String[]
    with_theme(theme()) do
        for (i, (m, mname)) in enumerate((("CG-SENSE (10 it)", "CG-SENSE, 10 iterations"), ("L1-Wavelet (20 it)", "ℓ₁-wavelet, 20 iterations"))),
                (j, th) in enumerate((1, 8))
            sub = df[(df.method .== m) .& (df.threads .== th), :]
            ax = Axis(fig[i, j]; title = "$mname, $th thread$(th == 1 ? "" : "s")", xscale = log2, yscale = log10,
                xticks = (even, string.(even)), yticks = logticks, xlabel = i == 2 ? "image size n (n × n pixels)" : "",
                ylabel = j == 1 ? "time (ms)" : "")
            for t in [TOOLKITS[1:2]; "BART (MEASURE)"; TOOLKITS[3:end]]
                s = sort(sub[sub.toolkit .== t, :], :n)
                isempty(s) && continue
                c, mk, ls = style(t)
                e = s[iseven.(s.n), :]
                scatterlines!(ax, e.n, e.time_ms; color = c, marker = mk, linestyle = ls, markersize = 7, linewidth = 1.6)
                o = s[isodd.(s.n), :]
                scatter!(ax, o.n, o.time_ms; color = :white, strokecolor = c, strokewidth = 1.5, marker = mk, markersize = 7)
                t in present || push!(present, t)
            end
        end
        tks = [t for t in [TOOLKITS[1:2]; "BART (MEASURE)"; TOOLKITS[3:end]] if t in present]
        els = [LineElement(color = style(t)[1], linestyle = style(t)[3]) for t in tks]
        mks = [MarkerElement(color = style(t)[1], marker = style(t)[2], markersize = 9) for t in tks]
        Legend(fig[3, 1:2], [[[l, m] for (l, m) in zip(els, mks)]; [ODD_SIZE_MARKER]], [tks; ODD_SIZE_LABEL];
            orientation = :horizontal, nbanks = 2, framevisible = false, labelcolor = INK2, tellheight = true)
    end
    return fig
end

"ℓ₁-wavelet error and peak memory against image size."
function sizes_error_memory_figure()
    df = study("sizes")
    mem = study("memory")
    even = sort(unique(filter(iseven, df.n)))
    fig = with_theme(theme()) do
        Figure(size = (900, 360))
    end
    present = String[]
    function series!(ax, s, col, t)
        isempty(s) && return
        e = s[iseven.(s.n), :]
        scatterlines!(ax, e.n, e[!, col]; color = COLORS[t], marker = MARKERS[t], markersize = 7, linewidth = 1.6)
        o = s[isodd.(s.n), :]
        scatter!(ax, o.n, o[!, col]; color = :white, strokecolor = COLORS[t], strokewidth = 1.5, marker = MARKERS[t], markersize = 7)
        t in present || push!(present, t)
    end
    with_theme(theme()) do
        ax1 = Axis(fig[1, 1]; title = "ℓ₁-wavelet error, 8 threads", xscale = log2, xticks = (even, string.(even)),
            xlabel = "image size n (n × n pixels)", ylabel = "NRMSE")
        ax2 = Axis(fig[1, 2]; title = "peak memory of the process, CG-SENSE, 8 threads", xscale = log2, yscale = log10, xticks = (even, string.(even)),
            yticks = logticks, xlabel = "image size n (n × n pixels)", ylabel = "peak resident memory (MB)")
        for t in TOOLKITS
            series!(ax1, sort(df[(df.toolkit .== t) .& (df.method .== "L1-Wavelet (20 it)") .& (df.threads .== 8), :], :n), :error, t)
            series!(ax2, sort(mem[(mem.toolkit .== t) .& (mem.method .== "cgsense") .& (mem.status .== "ok"), :], :n), :max_rss_mb, t)
        end
        tks = [t for t in TOOLKITS if t in present]
        els = [MarkerElement(color = COLORS[t], marker = MARKERS[t], markersize = 11) for t in tks]
        Legend(fig[2, 1:2], [els; ODD_SIZE_MARKER], [tks; ODD_SIZE_LABEL]; orientation = :horizontal, framevisible = false,
            labelcolor = INK2, tellheight = true)
    end
    return fig
end

"Start-up of a fresh process: import, set-up and first solve stacked, per toolbox and method."
function startup_figure()
    df = study("startup")
    df.label = [string(t, ", ", m == "cgsense" ? "CG-SENSE" : "ℓ₁-wavelet") for (t, m) in zip(df.toolkit, df.method)]
    sort!(df, [order(:toolkit; by = t -> something(findfirst(==(t), TOOLKITS), 99), rev = true), :method])
    n = nrow(df)
    parts = [(:import_s, "start + import"), (:setup_s, "set-up"), (:first_solve_s, "first solve")]
    fig = with_theme(theme()) do
        Figure(size = (820, 80 + 30 * n))
    end
    with_theme(theme()) do
        ax = Axis(fig[1, 1]; yticks = (1:n, df.label), xlabel = "seconds from process start (8 threads)", ygridvisible = false,
            limits = ((0, maximum(df.end_to_end_s) * 1.08), (0.4, n + 0.6)))
        left = zeros(n)
        for (k, (col, _)) in enumerate(parts)
            barplot!(ax, 1:n, df[!, col]; offset = left, direction = :x, color = SERIES_COLORS[k], gap = 0.35)
            left .+= df[!, col]
        end
        scatter!(ax, df.end_to_end_s, 1:n; marker = :vline, markersize = 18, color = INK)
        els = [[PolyElement(color = SERIES_COLORS[k]) for k in 1:3]; MarkerElement(marker = :vline, color = INK, markersize = 14)]
        Legend(fig[2, 1], els, [last.(parts); "one process doing it all"]; orientation = :horizontal, framevisible = false, labelcolor = INK2,
            tellheight = true)
    end
    return fig
end

const ABL_LABELS = Dict("no_task_splitting" => "no task splitting", "no_fusion" => "no fusion",
    "no_inner_threading" => "no inner threading", "fftw" => "FFTW instead of FFTL")
const ABL_ORDER = ["shepp_logan_2d_8ch_cartesian", "shepp_logan_2d_8ch_radial", "shepp_logan_multislice_8ch_cartesian",
    "shepp_logan_3d_8ch_cartesian", "torso_cine_8ch_cartesian", "torso_cine_8ch_radial", "real_2d_multichannel_radial",
    "real_multislice_multichannel_cartesian", "real_3d_multichannel_cartesian", "real_cine_multichannel_cartesian"]
const ABL_CASE_LABELS = Dict("shepp_logan_multislice_8ch_cartesian" => "multi-slice TV",
    "shepp_logan_2d_8ch_radial" => "2D radial TV", "shepp_logan_3d_8ch_cartesian" => "3D TV",
    "torso_cine_8ch_cartesian" => "Cartesian cine, low rank", "torso_cine_8ch_radial" => "radial cine, low rank",
    "shepp_logan_2d_8ch_cartesian" => "2D ℓ₁-wavelet", "real_multislice_multichannel_cartesian" => "brain multi-slice TV",
    "real_2d_multichannel_radial" => "breast 2D radial TV", "real_3d_multichannel_cartesian" => "knee 3D TV",
    "real_cine_multichannel_cartesian" => "cardiac cine, low rank")

# Each optimization as the variant that switches it off, with the cases it can change: task splitting
# only where the default splits the case into tasks, threading inside a task only above 1 thread. The
# centering applies only to Cartesian cases and the Toeplitz operator and NFFT tolerance only to
# non-Cartesian ones; ablation.jl records the others as "not_applicable".
const ABL_OPTS = [
    ("no_inner_threading", "threading inside a task", r -> r.threads > 1),
    ("no_task_splitting", "task splitting", r -> r.tasks > 1),
    ("no_fusion", "operator fusion", r -> true),
    ("fftw", "FFTL instead of FFTW", r -> true),
    ("fftshift", "centering next to the DFT", r -> true),
    ("no_toeplitz", "Toeplitz normal operator", r -> true),
    ("nfft_library_reltol", "Ristretto's NFFT tolerance", r -> true),
]
const GAIN = cgrad([colorant"#d9622b", colorant"#f4f4f4", colorant"#1f8a5b"])

"The ablation rows as the speed-up each optimization gives: time with it switched off ÷ default time."
function ablation_gains()
    df = filter(r -> r.status in ("ok", "not_applicable"), study("ablation"))
    base = Dict((r.case_id, r.reltol, r.threads) => r.time_ms for r in eachrow(df) if r.variant == "default")
    out = DataFrame(case_id = String[], reltol = Float64[], threads = Int[], opt = String[], gain = Float64[], applies = Bool[])
    for r in eachrow(df), (v, name, applies) in ABL_OPTS
        r.variant == v || continue
        ok = r.status == "ok"
        gain = ok ? r.time_ms / base[(r.case_id, r.reltol, r.threads)] : NaN
        push!(out, (r.case_id, r.reltol, r.threads, name, gain, ok && applies(r)))
    end
    return out
end

abl_row_label(c, tol) = ABL_CASE_LABELS[c] * (tol > 0 ? ", tolerance 10⁻³" : "")

"Speed-up each optimization gives, one dot per case it applies to, with the geometric mean, at 1 and 8 threads."
function ablation_summary_figure()
    g = filter(r -> r.applies, ablation_gains())
    opts = [name for (_, name, _) in ABL_OPTS]
    n = length(opts)
    fig = with_theme(theme()) do
        Figure(size = (900, 90 + 72 * n))
    end
    with_theme(theme()) do
        ax = Axis(fig[1, 1]; xscale = log2, xticks = ([0.75, 1, 1.5, 2, 3, 4], ["0.75", "1", "1.5", "2", "3", "4"]),
            yticks = (1:n, reverse(opts)), ygridvisible = false, limits = ((0.7, 5), (0.4, n + 0.6)),
            xlabel = "speed-up the optimization gives (time with it switched off ÷ time with it on)")
        vlines!(ax, [1.0]; color = colorant"#c2c2c2", linewidth = 1)
        for (k, th) in enumerate((1, 8))
            for (i, o) in enumerate(reverse(opts))
                s = g[(g.opt .== o) .& (g.threads .== th), :gain]
                isempty(s) && continue
                y = i + (k - 1.5) * 0.36
                scatter!(ax, s, y .+ 0.12 .* (rand(Xoshiro(i + 10k), length(s)) .- 0.5); color = (SERIES_COLORS[k], 0.6),
                    marker = SERIES_MARKERS[k], markersize = 9)
                m = exp(mean(log.(s)))
                scatter!(ax, [m], [y]; color = :white, marker = :vline, markersize = 20, strokecolor = INK, strokewidth = 2)
                text!(ax, m, y; text = @sprintf("%.2f×", m), align = (:center, :bottom), offset = (0, 9), fontsize = 11, color = INK)
            end
        end
        els = [MarkerElement(color = SERIES_COLORS[k], marker = SERIES_MARKERS[k], markersize = 10) for k in 1:2]
        Legend(fig[2, 1], [els; MarkerElement(marker = :vline, color = INK, markersize = 14)], ["1 thread", "8 threads", "geometric mean"];
            orientation = :horizontal, framevisible = false, labelcolor = INK2, tellheight = true)
    end
    return fig
end

"The speed-up of every optimization on every case, as a shaded table; a dash where it cannot change the case."
function ablation_figure()
    g = ablation_gains()
    rows = sort(unique(select(g, :case_id, :reltol)), [order(:case_id; by = c -> findfirst(==(c), ABL_ORDER)), :reltol])
    cols = [(name, th) for (_, name, _) in ABL_OPTS for th in (1, 8) if any(g.applies[(g.opt .== name) .& (g.threads .== th)])]
    n, nc = nrow(rows), length(cols)
    lmax = log10(4)
    fig = with_theme(theme()) do
        Figure(size = (240 + 86 * nc, 150 + 24 * n))
    end
    with_theme(theme()) do
        ax = Axis(fig[1, 1]; yreversed = true, xaxisposition = :top,
            xticks = (1:nc, [replace(o, " " => "\n"; count = 1) * "\n$(th) thr." for (o, th) in cols]),
            yticks = (1:n, [abl_row_label(c, t) for (c, t) in zip(rows.case_id, rows.reltol)]),
            limits = ((0.5, nc + 0.5), (0.5, n + 0.5)), xgridvisible = false, ygridvisible = false,
            xticksvisible = false, yticksvisible = false, leftspinevisible = false, rightspinevisible = false,
            topspinevisible = false, bottomspinevisible = false, xticklabelsize = 11)
        M = fill(NaN, nc, n)
        labels = Tuple{Int, Int, String, Bool}[]
        for r in eachrow(g)
            i = findfirst(k -> rows.case_id[k] == r.case_id && rows.reltol[k] == r.reltol, 1:n)
            j = findfirst(==((r.opt, r.threads)), cols)
            j === nothing && continue
            if r.applies
                M[j, i] = clamp(log10(r.gain), -lmax, lmax)
                push!(labels, (j, i, @sprintf("%.2f×", r.gain), abs(log10(r.gain)) > 0.6 * lmax))
            else
                push!(labels, (j, i, "–", false))
            end
        end
        heatmap!(ax, 1:nc, 1:n, M; colormap = GAIN, colorrange = (-lmax, lmax), nan_color = colorant"#fafafa")
        vlines!(ax, 1.5:1:(nc - 0.5); color = :white, linewidth = 2)
        groups = [j for j in 2:nc if cols[j][1] != cols[j - 1][1]]
        vlines!(ax, groups .- 0.5; color = :white, linewidth = 6)
        hlines!(ax, 1.5:1:(n - 0.5); color = :white, linewidth = 2)
        text!(ax, [l[1] for l in labels], [l[2] for l in labels]; text = [l[3] for l in labels], align = (:center, :center),
            fontsize = 11, color = [l[4] ? colorant"#ffffff" : (l[3] == "–" ? INK2 : INK) for l in labels])
        tv = [0.25, 0.5, 0.75, 1, 1.5, 2, 4]
        Colorbar(fig[2, 1]; colormap = GAIN, limits = (-lmax, lmax), vertical = false, flipaxis = false,
            ticks = (log10.(tv), [@sprintf("%g×", v) for v in tv]), width = Relative(0.6), labelcolor = INK2,
            label = "speed-up the optimization gives (< 1: Ristretto is faster without it)")
    end
    return fig
end

"First solve in a fresh process, with and without Ristretto's precompile workload."
function first_solve_figure()
    df = study("first_solve")
    cases = unique(df.case_id)
    n = length(cases)
    fig = with_theme(theme()) do
        Figure(size = (900, 110 + 26 * n))
    end
    with_theme(theme()) do
        for (j, th) in enumerate((1, 8))
            ax = Axis(fig[1, j]; title = "$th thread$(th == 1 ? "" : "s")", yticks = (1:n, j == 1 ? [ABL_CASE_LABELS[c] for c in reverse(cases)] : fill("", n)),
                ygridvisible = false, xlabel = "first solve, compilation included (s)", limits = ((0, maximum(df.first_solve_s) * 1.08), (0.4, n + 0.6)))
            for (k, w) in enumerate((true, false))
                s = df[(df.threads .== th) .& (df.precompile_workload .== w), :]
                y = [n + 1 - findfirst(==(c), cases) for c in s.case_id]
                scatter!(ax, s.first_solve_s, y; color = SERIES_COLORS[k], marker = SERIES_MARKERS[k], markersize = 10,
                    strokecolor = :white, strokewidth = 1)
            end
        end
        els = [MarkerElement(color = SERIES_COLORS[k], marker = SERIES_MARKERS[k], markersize = 10) for k in 1:2]
        Legend(fig[2, 1:2], els, ["with the precompile workload", "without"]; orientation = :horizontal, framevisible = false,
            labelcolor = INK2, tellheight = true)
    end
    return fig
end

const PROBE_LABELS = Dict("default" => "default", "gc_off" => "GC off", "cg_blas_grant" => "CG on threaded BLAS",
    "fftw" => "FFTW instead of FFTL", "variation_serial" => "serial TV gradient", "no_inner_threads" => "nothing threaded")

"One large reconstruction (3D, 128³, 8 coils): time against threads in one NUMA domain and spread over four, and the one-change variants at 16 threads."
function probe_figure()
    df = study("thread_scaling")
    # The job that measured every thread count; the other jobs add variants at 16 threads.
    df = df[df.job .== only(unique(df.job[df.threads .== 1])), :]
    fig = with_theme(theme()) do
        Figure(size = (900, 330))
    end
    with_theme(theme()) do
        for (j, (m, mname)) in enumerate((("tv", "TV (ADMM)"), ("cgsense", "CG-SENSE")))
            ax = Axis(fig[1, j]; title = "$mname, 3D Shepp–Logan", xscale = log2, xticks = [1, 4, 16], xlabel = "threads",
                ylabel = j == 1 ? "time (s)" : "", limits = ((0.8, 20), (0, nothing)))
            for (k, p) in enumerate(("one domain", "spread over 4 domains"))
                s = sort(df[(df.method .== m) .& (df.variant .== "default") .& (df.placement .== p), :], :threads)
                isempty(s) && continue
                scatterlines!(ax, s.threads, s.time_s; color = SERIES_COLORS[k], marker = SERIES_MARKERS[k], markersize = 9, linewidth = 2)
            end
        end
        els = [[LineElement(color = SERIES_COLORS[k]), MarkerElement(color = SERIES_COLORS[k], marker = SERIES_MARKERS[k], markersize = 9)] for k in 1:2]
        Legend(fig[2, 1:2], els, ["one NUMA domain (16 cores)", "spread over 4 domains"]; orientation = :horizontal,
            framevisible = false, labelcolor = INK2, tellheight = true)
    end
    return fig
end

"The one-change variants at 16 threads in one domain, relative to the default of the same job."
function probe_variants_figure()
    df = study("thread_scaling")
    df = df[(df.threads .== 16) .& (df.placement .== "one domain"), :]
    base = Dict((r.method, r.job) => r.time_s for r in eachrow(df) if r.variant == "default")
    v = df[df.variant .!= "default", :]
    v.ratio = [r.time_s / base[(r.method, r.job)] for r in eachrow(v)]
    v.label = [string(r.method == "tv" ? "TV" : "CG-SENSE", ": ", PROBE_LABELS[r.variant]) for r in eachrow(v)]
    sort!(v, [:method, :variant]; rev = true)
    n = nrow(v)
    fig = with_theme(theme()) do
        Figure(size = (820, 70 + 28 * n))
    end
    with_theme(theme()) do
        ax = Axis(fig[1, 1]; yticks = (1:n, v.label), xscale = log2, xticks = ([0.5, 1, 2, 4], ["0.5", "1", "2", "4"]),
            xlabel = "time ÷ default time, 16 threads, one NUMA domain", ygridvisible = false, limits = ((0.5, 4), (0.4, n + 0.6)))
        vlines!(ax, [1.0]; color = colorant"#c2c2c2", linewidth = 1)
        scatter!(ax, v.ratio, 1:n; color = COLORS["Ristretto"], markersize = 10)
    end
    return fig
end

const LARGE_METHODS = [("cgsense", "CG-SENSE"), ("wavelet", "ℓ₁-wavelet"), ("tv", "TV (ADMM)"), ("atv_pd", "aniso. TV (PDHG)")]

"Ristretto on the two large datasets: time against threads, with the A100 time as a dashed level."
function large_figure()
    df = study("large")
    cases = [("large_3d_knee_cartesian", "knee 3D, 320 × 320 × 256, 8 coils"), ("large_multislice_breast_radial", "breast, 83 radial slices, 16 coils")]
    fig = with_theme(theme()) do
        Figure(size = (900, 380))
    end
    with_theme(theme()) do
        for (j, (c, cname)) in enumerate(cases)
            ax = Axis(fig[1, j]; title = cname, xscale = log2, yscale = log10, xticks = [1, 4, 8, 16], yticks = logticks,
                xlabel = "threads", ylabel = j == 1 ? "time (s)" : "")
            for (k, (m, _)) in enumerate(LARGE_METHODS)
                s = sort(df[(df.case_id .== c) .& (df.method .== m) .& (df.backend .== "openblas"), :], :threads)
                scatterlines!(ax, s.threads, s.time_s; color = SERIES_COLORS[k], marker = SERIES_MARKERS[k], markersize = 8, linewidth = 2)
                g = df[(df.case_id .== c) .& (df.method .== m) .& (df.backend .== "cuda"), :]
                isempty(g) || hlines!(ax, g.time_s; color = SERIES_COLORS[k], linestyle = :dash, linewidth = 1.4)
            end
        end
        els = [[LineElement(color = SERIES_COLORS[k]), MarkerElement(color = SERIES_COLORS[k], marker = SERIES_MARKERS[k], markersize = 9)] for k in eachindex(LARGE_METHODS)]
        Legend(fig[2, 1:2], [els; [LineElement(color = INK2, linestyle = :dash)]], [last.(LARGE_METHODS); "A100"];
            orientation = :horizontal, framevisible = false, labelcolor = INK2, tellheight = true)
    end
    return fig
end

"The installation sizes (benchmark/sizes/footprint.json) as a Markdown table."
function footprint_markdown()
    d = JSON.parsefile(joinpath(ROOT, "benchmark", "sizes", "footprint.json"))
    lines = ["| artifact | size on disk |", "|---|---:|"]
    append!(lines, ["| $(r["artifact"]) | $(r["size"]) |" for r in d["rows"]])
    return join(lines, "\n")
end

"The toolbox versions of the comparison (benchmark/pins.toml) and the dates its rows were measured, as a Markdown table."
function versions_markdown(machine = "komondor")
    df = comparison(machine)
    cpu, gpu = PINS["toolkits"]["cpu"], PINS["toolkits"]["cuda"]
    version(t) = t == "Ristretto" ? PINS["ristretto"]["version"] :
        t == "MRpro" ? "$(cpu[t]) (PyTorch $(cpu["PyTorch"]); $(gpu["PyTorch"]) on the GPU)" :
        t == "SigPy" ? "$(cpu[t]) (CuPy $(gpu["CuPy"]) on the GPU)" : cpu[t]
    lines = ["| toolbox | version | measured |", "|---|---|---|"]
    for t in TOOLKITS
        d = sort(string.(df.date[df.toolkit .== t]))
        isempty(d) && continue
        push!(lines, "| $t | $(version(t)) | $(first(d) == last(d) ? first(d) : "$(first(d)) to $(last(d))") |")
    end
    return join(lines, "\n")
end

"""
    bart_measure_markdown(machine = "komondor")

BART with `FFTW_MEASURE` planning against BART's default `FFTW_ESTIMATE`, per section and thread
count, as a Markdown table: the geometric mean and the range of the time ratio ESTIMATE ÷ MEASURE
over the CPU rows both series measured (above 1: MEASURE is faster).
"""
function bart_measure_markdown(machine = "komondor")
    df = filter(r -> r.backend == "openblas" && r.toolkit == "BART" && !ismissing(r.time_ms), comparison(machine))
    key(r) = (r.section, r.case_id, r.method, r.threads)
    est = Dict(key(r) => r.time_ms for r in eachrow(df) if r.series == "BART")
    ratios = Dict{Tuple{String, Int}, Vector{Float64}}()
    for r in eachrow(df)
        r.series == BART_MEASURE && haskey(est, key(r)) || continue
        push!(get!(ratios, (r.section, r.threads), Float64[]), est[key(r)] / r.time_ms)
    end
    sections = sort(unique(first.(keys(ratios))))
    threads = sort(unique(last.(keys(ratios))))
    cell(v) = @sprintf("%.2f× (%.2f-%.2f)", exp(mean(log.(v))), minimum(v), maximum(v))
    lines = ["| section | rows | " * join(("$t thr." for t in threads), " | ") * " |",
        "|---|---:|" * repeat("---|", length(threads))]
    for s in sections
        n = maximum(length(get(ratios, (s, t), Float64[])) for t in threads)
        push!(lines, "| $s | $n | " * join((haskey(ratios, (s, t)) ? cell(ratios[(s, t)]) : "–" for t in threads), " | ") * " |")
    end
    return join(lines, "\n")
end

"The cases of the comparison and the error measure of each, as a Markdown table."
function cases_markdown(machine = "komondor")
    df = unique(select(comparison(machine), :case_id, :data_source))
    sort!(df, order(:case_id; by = case_rank))
    lines = ["| case | id | error measure |", "|---|---|---|"]
    for r in eachrow(df)
        measure = r.data_source == "synthetic" ? "NRMSE against the phantom" :
            r.case_id == "real_2d_multichannel_radial" ? "held-out k-space error" : "NRMSE against the fully sampled reconstruction"
        push!(lines, "| $(case_label(r.case_id)) | `$(r.case_id)` | $measure |")
    end
    return join(lines, "\n")
end

const COUNTER_METHODS = Dict("tv" => "TV (ADMM)", "atv" => "aniso. TV (ADMM)", "wavelet" => "ℓ₁-wavelet",
    "cgsense" => "CG-SENSE", "lowrank" => "low rank")
const COUNTER_BUILDS = Dict("native" => "", "x86-64" => ", x86-64 target", "published" => "", "rebuilt" => ", rebuilt",
    "znver3-O2" => ", Zen 3 -O2", "znver3-O3" => ", Zen 3 -O3", "default" => "")

"""
The hardware-event counts of results/counters.csv at `threads` threads as a Markdown table: per row
and build, GFLOP and million cycles per iteration, and cycles per iteration relative to Ristretto's.
"""
function counters_markdown(threads = 1)
    df = CSV.read(joinpath(RESULTS, "counters.csv"), DataFrame)
    df = df[df.threads .== threads, :]
    lines = ["| case | method | toolbox | GFLOP / it | Mcycles / it | FLOP / cycle | cycles vs Ristretto |", "|---|---|---|---:|---:|---:|---:|"]
    keys = unique(select(df, :case_id, :method))
    sort!(keys, [order(:case_id; by = case_rank), :method])
    for k in eachrow(keys)
        rows = df[(df.case_id .== k.case_id) .& (df.method .== k.method), :]
        ref = rows.mcycles_per_iter[(rows.toolkit .== "Ristretto") .& (rows.build .== "native")]
        sort!(rows, [order(:toolkit; by = t -> t == "Ristretto" ? "" : t), :build])
        for r in eachrow(rows)
            rel = isempty(ref) ? "" : @sprintf("%.2f×", r.mcycles_per_iter / only(ref))
            push!(lines, @sprintf("| %s | %s | %s%s | %.3g | %.4g | %.2f | %s |", case_label(r.case_id),
                get(COUNTER_METHODS, r.method, r.method), r.toolkit, get(COUNTER_BUILDS, r.build, ", " * r.build),
                r.gflop_per_iter, r.mcycles_per_iter, r.flops_per_cycle, rel))
        end
    end
    return join(lines, "\n")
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
    push!(paths, save("race_cpu8", barchart_figure(race(df; backend = "openblas", threads = 8); value = :time_ms, label = "time to reach the target error (ms)")))
    push!(paths, save("race_gpu", barchart_figure(race(df; backend = "cuda", threads = 1); value = :time_ms, label = "time to reach the target error (ms)")))
    for (sec, name) in (("Base", "adjoint"), ("Non-Cartesian", "gridding"), ("CG-SENSE", "cgsense"), ("Sparsity", "static"), ("Dynamic", "dynamic"))
        for (backend, threads, tag) in (("openblas", 8, "cpu8"), ("cuda", 1, "gpu"))
            rows = budget(df; section = sec, backend, threads)
            isempty(rows) && continue
            push!(paths, save("budget_$(name)_$(tag)_time", barchart_figure(rows; value = :time_ms, label = "time (ms)")))
            push!(paths, save("budget_$(name)_$(tag)_error", errorpoint_figure(rows; label = "error (NRMSE)")))
        end
    end
    push!(paths, save("scaling_threads", scaling_figure(df, SCALING_PANELS)))
    push!(paths, save("budget_relative_gpu", relative_figure(filter(r -> r.backend == "cuda" && r.section != "Accuracy race", df);
        title = "Fixed iteration budget, GPU (A100)")))
    push!(paths, save("sizes_time", sizes_figure()))
    push!(paths, save("sizes_error_memory", sizes_error_memory_figure()))
    push!(paths, save("startup", startup_figure()))
    push!(paths, save("ablation_summary", ablation_summary_figure()))
    push!(paths, save("ablation", ablation_figure()))
    push!(paths, save("first_solve", first_solve_figure()))
    push!(paths, save("probe_threads", probe_figure()))
    push!(paths, save("probe_variants", probe_variants_figure()))
    push!(paths, save("large", large_figure()))
    return paths
end

end
