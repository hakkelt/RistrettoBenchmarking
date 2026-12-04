# λ sweeps on controlled 2D variants of the synthetic cases, for comparing data-scaling rules.
#
#   julia --project=benchmark/comparison -t N benchmark/scaling_study/sweep.jl [--out=<file.jsonl>] [--only=<substring>]
#   julia --project=benchmark/comparison benchmark/scaling_study/sweep.jl --rescale [--out=<file.jsonl>]
#
# Each configuration varies one factor of a base problem (n = 128, 8 coils, R = 4 Cartesian or
# n/2 radial spokes, 30 dB SNR) for three ground truths: the Shepp-Logan phantom, one frame of the
# torso cine phantom and the fully sampled reference image of real_2d_multichannel_cartesian. The
# noise is added to noiseless synthetic k-space, so the error is measured against the true image.
#
# A configuration is reconstructed under QuantileScaling (the default) on a log grid of λ refined
# around the minimum, and its data are passed once through `ProbeScaling`, which records the factor
# every candidate rule gives on the same `x₀` and `𝒜` that `reconstruct` uses. For a penalty of
# degree 1 every iterate of the solver is equivariant under the data scale, so the curve of another
# rule is this one shifted by log(s_q99 / s_rule) along log λ (scaling_analysis.jl).

const ARGD = Dict(split(a[3:end], "="; limit = 2)[1] => (occursin("=", a) ? split(a, "="; limit = 2)[2] : "1") for a in ARGS if startswith(a, "--"))
include(joinpath(@__DIR__, "..", "..", "Ristretto", "benchmark", "utils", "config.jl"))
load_site_env!()
using LinearAlgebra, Statistics, Random, FFTW, JSON, Dates
using Ristretto
# Guarded, so the script can be included again in one session.
isdefined(@__MODULE__, :BenchUtils) || include(joinpath(@__DIR__, "..", "..", "Ristretto", "benchmark", "utils", "bench_utils.jl"))
using .BenchUtils
isdefined(@__MODULE__, :ProbeScaling) || include(joinpath(@__DIR__, "probe_scaling.jl"))
BLAS.set_num_threads(Threads.nthreads()); FFTW.set_num_threads(Threads.nthreads())

const BU = BenchUtils
const OUT = get(ARGD, "out", joinpath(@__DIR__, "results", "sweeps.jsonl"))
const ONLY = get(ARGD, "only", "")
# The calibration's effort (calibrate_lambda.jl): 30 outer iterations, and 30 × CG_ITERATIONS for
# the PDHG methods, which take no inner solves.
const MAXIT = parse(Int, get(ARGD, "maxit", "30"))
maxit_of(method) = haskey(PDHG_METHODS, method) ? MAXIT * BenchUtils.CG_ITERATIONS : MAXIT
const METHODS = Symbol.(split(get(ARGD, "methods", "tv_pd,wavelet"), ","))

# Resample a 2D image to n × n by cropping or zero-padding its centred spectrum.
function resample(img, n)
    k = BU.centred_fft(ComplexF32.(img), (1, 2))
    m = size(k, 1)
    out = zeros(ComplexF32, n, n)
    a, b = m ÷ 2 + 1, n ÷ 2 + 1
    h = min(m, n) ÷ 2
    out[(b - h):(b + h - 1), (b - h):(b + h - 1)] .= k[(a - h):(a + h - 1), (a - h):(a + h - 1)]
    return BU.centred_ifft(out, (1, 2)) .* Float32(n^2 / m^2)
end

const REAL_REF = Ref{Any}(nothing)
function truth(kind, n)
    kind === :shepp_logan && return ComplexF32.(BU.shepp_logan_2d(n))
    kind === :torso && return ComplexF32.(BU.torso_cine(n, 1)[:, :, 1])
    if kind === :real
        REAL_REF[] === nothing && (REAL_REF[] = get_case("real_2d_multichannel_cartesian").reference)
        return resample(REAL_REF[], n)
    end
    throw(ArgumentError("unknown truth $kind"))
end

# A Cartesian or radial 2D case with the given factors; Cartesian R is grid lines per sampled line,
# radial `spokes` the spoke count.
function make_case(; kind, traj, n = 128, coils = 8, R = 4.0, spokes = n ÷ 2, snr = 30.0, seed = 1)
    img = truth(kind, n)
    rng = MersenneTwister(seed)
    id = "$(kind)_$(traj)_n$(n)_c$(coils)_" * (traj === :cartesian ? "R$(R)" : "s$(spokes)") * "_snr$(snr)"
    withenv("RISTRETTO_BENCH_SNR_DB" => string(snr)) do
        maps = coils == 1 ? nothing : ComplexF32.(BU.coil_maps_2d(n, n, coils))
        x = maps === nothing ? reshape(img, n, n, 1) : img .* maps
        if traj === :cartesian
            kfull = BU.centred_fft(x, (1, 2))
            lines = BU.vd_lines(rng, n, round(Int, n / R); acs = n ÷ 8)
            return BU._finish_cartesian(id, :single_slice, img, maps, kfull, BU.line_mask(n, lines, n); seed)
        else
            t = BU.golden_angle_radial(2n, spokes)
            k = BU._nfft_forward(reshape(x, n, n, :), t)
            return BU._finish_radial(id, :single_slice, img, maps === nothing ? ones(ComplexF32, n, n, 1) : maps, k, t; seed)
        end
    end
end

function configs()
    out = NamedTuple[]
    for kind in (:shepp_logan, :torso, :real), traj in (:cartesian, :radial)
        push!(out, (; kind, traj))
        for n in (64, 256)
            push!(out, (; kind, traj, n))
        end
        for snr in (20.0, 40.0)
            push!(out, (; kind, traj, snr))
        end
        push!(out, (; kind, traj, coils = 1))
        if traj === :cartesian
            for R in (2.0, 3.0, 6.0, 8.0)
                push!(out, (; kind, traj, R))
            end
        else
            for spokes in (128, 32, 16)   # base n ÷ 2 = 64
                push!(out, (; kind, traj, spokes))
            end
        end
    end
    return out
end

function solve_error(c, acq, method, λ)
    reg = ristretto_regularizer(c, method, λ)
    m = IterativeReconstruction(; regularization = reg, algorithm = ristretto_algorithm(method, maxit_of(method); rho = admm_rho(c)))
    x = reconstruct(acq, m; verbosity = Silent())
    return Float64(mag_nrmse(Array(x), c.reference))
end

# Coarse grid of half decades, widened past an edge minimum, then golden-section refinement in log λ.
function sweep(c, acq, method)
    pts = Dict{Float64, Float64}()
    f(L) = get!(() -> solve_error(c, acq, method, 10.0^L), pts, round(L; digits = 4))
    grid = collect(-5.0:0.5:0.0)
    foreach(f, grid)
    for _ in 1:4
        Ls = sort(collect(keys(pts)))
        Lb = Ls[argmin([pts[L] for L in Ls])]
        Lb == first(Ls) ? f(Lb - 0.5) : Lb == last(Ls) ? f(Lb + 0.5) : break
    end
    Ls = sort(collect(keys(pts)))
    Lb = Ls[argmin([pts[L] for L in Ls])]
    a, b = Lb - 0.5, Lb + 0.5
    g = (sqrt(5) - 1) / 2
    x1, x2 = b - g * (b - a), a + g * (b - a)
    while b - a > 0.04
        if f(x1) < f(x2)
            b, x2 = x2, x1; x1 = b - g * (b - a)
        else
            a, x1 = x1, x2; x2 = a + g * (b - a)
        end
    end
    Ls = sort(collect(keys(pts)))
    return [[10.0^L, pts[L]] for L in Ls]
end

# Recompute the scale factors of the rows of `file` in place, without new solves.
function rescale(file)
    rows = [JSON.parse(l) for l in eachline(file) if !isempty(strip(l))]
    for cfg in configs()
        c = make_case(; cfg...)
        scales = probe_scales(ristretto_acquisition(c))
        scales["noise_k"] = kspace_noise(c)
        foreach(r -> r["id"] == c.id && (r["scales"] = scales), rows)
    end
    all(r -> haskey(r["scales"], "adj_gain"), rows) || error("rows of $file without a configuration of `configs()`")
    open(io -> foreach(r -> println(io, JSON.json(r)), rows), file * ".tmp", "w")
    mv(file * ".tmp", file; force = true)
    return length(rows)
end

haskey(ARGD, "rescale") && (rescale(OUT); exit())
mkpath(dirname(OUT))
done = Set{String}()
isfile(OUT) && for l in eachline(OUT)
    d = JSON.parse(l); push!(done, d["id"] * "/" * d["method"])
end
for cfg in configs()
    c = make_case(; cfg...)
    occursin(ONLY, c.id) || continue
    acq = ristretto_acquisition(c)
    scales = probe_scales(acq)
    scales["noise_k"] = kspace_noise(c)
    for method in METHODS
        key = c.id * "/" * String(method)
        key in done && continue
        t = @elapsed curve = sweep(c, acq, method)
        row = Dict("id" => c.id, "config" => Dict(string(k) => (v isa Symbol ? String(v) : v) for (k, v) in pairs(cfg)),
            "method" => String(method), "maxit" => maxit_of(method), "curve" => curve, "scales" => scales,
            "acceleration" => c.mask === nothing ? nothing : acceleration(c), "seconds" => t, "date" => string(now()))
        open(io -> println(io, JSON.json(row)), OUT, "a")
        @info "$key: $(length(curve)) solves in $(round(t; digits = 1)) s"
    end
end
