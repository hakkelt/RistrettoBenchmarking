# λ sweeps of temporal and decomposition penalties on dynamic 2D series, for comparing data-scaling
# rules (scaling_analysis.jl).
#
#   julia --project=benchmark/comparison -t N benchmark/scaling_study/dyn_sweep.jl --prepare [--only=<name>]
#   julia --project=benchmark/comparison -t N benchmark/scaling_study/dyn_sweep.jl --only=<name> --methods=<m,...> [--out=<file.jsonl>]
#
# Datasets (`DATASETS`), each a series of 2D frames:
# - `torso_cine_cartesian`, `torso_cine_radial`: the synthetic torso cine (n = 128, 8 coils; 16
#   frames Cartesian, 8 radial, whose NUFFTs cost far more), Cartesian with per-frame random lines or radial with golden-angle spokes that continue from
#   frame to frame, noise added at `snr` dB; the error is measured against the true frames.
# - OCMR cine (fully sampled, multicoil Cartesian), undersampled with per-frame random lines; the
#   reference is the fully sampled series (`self`).
# - Mediso radial series (single receiver; mediso_dump.jl extracts them): frame t is repetition t + 1
#   (the first is a steady-state transient) and keeps `spokes` consecutive spokes of its golden-angle
#   acquisition, starting at spoke (t - 1) · `spokes`. The `self` reference reconstructs every
#   repetition from all its spokes; for the static phantom the `indep` reference is the mean of
#   the repetitions after the series.
#
# Methods: `lowrank` (nuclear norm of the Casorati matrix), `llr` (8 × 8 blocks), `ttv` and
# `tfft` (ℓ1 of the temporal finite difference and of the temporal DFT) by ADMM, `ttv_pd` by PDHG,
# `lps` (low rank + temporal-DFT-sparse components with one λ, by ADMM) and `wavelet` (per-frame
# L1-wavelet, by FISTA). All are of degree 1, so their curves shift under a change of scale.
# ADMM runs `MAXIT` outer iterations of CG_ITERATIONS inner steps at the comparison rows' ρ, PDHG
# MAXIT · CG_ITERATIONS iterations, FISTA MAXIT.
#
# Every series passes through `ProbeScaling` twice: with a temporal penalty, which reconstructs the
# whole series as one task as the temporal methods do, and with a spatial one, which splits it into
# frames as `wavelet` does. A row keeps the factors of the reconstruction its method runs.

const ARGD = Dict(split(a[3:end], "="; limit = 2)[1] => (occursin("=", a) ? split(a, "="; limit = 2)[2] : "1") for a in ARGS if startswith(a, "--"))
include(joinpath(@__DIR__, "..", "..", "Ristretto", "benchmark", "utils", "config.jl"))
load_site_env!()
using LinearAlgebra, Statistics, Random, FFTW, JSON, Dates, Serialization, NamedDims
using Ristretto
isdefined(@__MODULE__, :BenchUtils) || include(joinpath(@__DIR__, "..", "..", "Ristretto", "benchmark", "utils", "bench_utils.jl"))
using .BenchUtils
isdefined(@__MODULE__, :ProbeScaling) || include(joinpath(@__DIR__, "probe_scaling.jl"))
BLAS.set_num_threads(Threads.nthreads()); FFTW.set_num_threads(Threads.nthreads())

const BU = BenchUtils
const ONLY = get(ARGD, "only", "")
const OUT = get(ARGD, "out", joinpath(@__DIR__, "results", "dyn", (isempty(ONLY) ? "all" : ONLY) * ".jsonl"))
const MAXIT = parse(Int, get(ARGD, "maxit", "20"))
const METHODS = Symbol.(split(get(ARGD, "methods", "lowrank,llr,ttv,ttv_pd,tfft,lps,wavelet"), ","))
const STUDY_DIR = joinpath(BU.work_dir(), "scaling_study")
const NT = 16

const DATASETS = [
    (name = "torso_cine_cartesian", layout = :synthetic, traj = :cartesian),
    (name = "torso_cine_radial", layout = :synthetic, traj = :radial),
    (name = "ocmr_cine_1.5T", layout = :ocmr, id = "fs_0001_1_5T"),
    (name = "ocmr_cine_0.55T", layout = :ocmr, id = "fs_0152_0_55T"),
    (name = "mediso_7897_3T_phantom", layout = :mediso, id = "7897", slice = 1, nt = 16, indep = 18:32),
    (name = "mediso_8065_7T_abdomen", layout = :mediso, id = "8065", slice = 1, nt = 20, indep = nothing),
    (name = "mediso_4515_7T_mouse", layout = :mediso, id = "4515", slice = 3, nt = 8, indep = nothing),
]

function configs(ds)
    if ds.layout === :synthetic
        ds.traj === :cartesian && return vcat(NamedTuple[(; R) for R in (8.0, 4.0, 16.0)], NamedTuple[(; R = 8.0, snr) for snr in (20.0, 40.0)])
        return NamedTuple[(; spokes = 16), (; spokes = 8), (; spokes = 16, snr = 20.0)]
    end
    ds.layout === :ocmr && return vcat(NamedTuple[(; R) for R in (8.0, 4.0, 12.0)], NamedTuple[(; R = 8.0, snr = 15.0)])
    return vcat(NamedTuple[(; spokes) for spokes in (16, 32, 64)], NamedTuple[(; spokes = 32, snr = 15.0)])
end

# Per-frame random lines: half of them the central ones, the rest drawn anew in every frame.
function cine_mask(rng, nx, ny, nt, R; allowed = 1:ny)
    nl = round(Int, ny / R)
    lines = BU.per_frame_lines(rng, ny, nt; centre = nl ÷ 2, random = nl - nl ÷ 2)
    mask = falses(nx, ny, nt)
    for t in 1:nt
        mask[:, intersect(lines[t], allowed), t] .= true
    end
    return mask
end

# Golden-angle spokes continuing over the frames: (coordinate, sample, spoke, time).
radial_frames(nsamp, spokes, nt) = reshape(BU.golden_angle_radial(nsamp, spokes * nt), 2, nsamp, spokes, nt)

function foreground(ref)
    a = dropdims(mean(abs, ref; dims = 3); dims = 3)
    s = sum(circshift(a, (i, j)) for i in -2:2, j in -2:2) ./ 25
    return s .> 0.1 * quantile(vec(s), 0.99)
end

# What `prepare` keeps of a real series: the fully sampled data and its references.
function prepare(ds)
    ds.layout === :synthetic && return nothing
    path = joinpath(STUDY_DIR, "dyn_" * ds.name * ".jls")
    isfile(path) && return deserialize(path)
    if ds.layout === :ocmr
        M = BU._mritestdata()
        h = Base.invokelatest(M.dataset, BU._source("OCMR"), ds.id; offline = false)
        raw = Base.invokelatest(M.load_raw, h)
        k = ComplexF32.(BU._assemble_cartesian_dynamic(raw))
        size(k, 1) > 144 && (k = BU._center_readout(k, 144))
        k = k[:, :, :, 1:min(NT, size(k, 4))]
        k .*= Float32(sqrt(length(k)) / norm(k))
        maps = ComplexF32.(BU._espirit_2d(k[:, :, :, 1]))
        ref = stack(BU._sense_combine(BU.centred_ifft(k[:, :, :, t], (1, 2)), maps) for t in axes(k, 4))
        sampled = vec(any(!iszero, k; dims = (1, 3, 4)))
        p = (; ds.name, label = "OCMR:" * ds.id, B0 = get(raw.params, "systemFieldStrength_T", NaN), k, maps,
            refs = Dict("self" => ref), sampled, fg = foreground(ref))
    else
        raw = deserialize(joinpath(STUDY_DIR, "mediso_raw", ds.id * ".jls"))
        k = raw.k[:, :, ds.slice, 2:end, 1]
        nr, nsp, nrep = size(k)
        c = (nr ÷ 2 - 8):(nr ÷ 2 + 8)
        for r in 1:nrep
            k[:, :, r] .*= cis(-Float32(angle(sum(k[c, :, r] .* conj.(k[c, :, 1])))))
        end
        δ = echo_shifts(k, raw.dirs)
        s = (-(nr ÷ 2)):(nr - nr ÷ 2 - 1)
        traj = Float32[clamp((s[i] - δ[j]) * raw.dirs[d, j] / nr, -0.5, prevfloat(0.5)) for d in 1:2, i in 1:nr, j in 1:nsp]
        n = Int(raw.params["USER_MATRIX_DIMENSION_1D"])
        frames = k[:, :, 1:ds.nt]
        fac = Float32(sqrt(length(frames)) / norm(frames))
        k .*= fac
        maps = ones(ComplexF32, n, n, 1)
        cg(kk) = BU._cgsense_reference(reshape(kk, nr, nsp, 1), traj, maps, (n, n))[:, :]
        refs = Dict{String, Array{ComplexF32, 3}}("self" => stack(cg(k[:, :, t]) for t in 1:ds.nt))
        if ds.indep !== nothing
            m = cg(dropdims(mean(k[:, :, ds.indep .- 1]; dims = 3); dims = 3))
            refs["indep"] = repeat(m, 1, 1, ds.nt)
        end
        p = (; ds.name, label = "Mediso $(raw.folder)/$(ds.id)", B0 = Float64(raw.params["MAGNETIC_FIELD_STRENGTH"]),
            k = k[:, :, 1:ds.nt], traj, maps, n, refs, fg = foreground(get(refs, "indep", refs["self"])),
            nothers = ds.indep === nothing ? 0 : length(ds.indep))
    end
    mkpath(STUDY_DIR)
    serialize(path, p)
    return p
end

# Readout shift (in samples) of every spoke of `k` (sample, spoke, repetition): the parabolic peak of
# the repetition-averaged magnitude, fitted by a cos²θ + b sin²θ + c sinθ cosθ over the spoke angles θ.
function echo_shifts(k, dirs)
    nr = size(k, 1)
    m = dropdims(sum(abs, k; dims = 3); dims = 3)
    pk = map(axes(m, 2)) do j
        i = clamp(argmax(view(m, :, j)), 2, nr - 1)
        a, b, c = m[i - 1, j], m[i, j], m[i + 1, j]
        i + (a - c) / (2 * (a - 2b + c)) - (nr ÷ 2 + 1)
    end
    θ = atan.(dirs[2, :], dirs[1, :])
    X = hcat(cos.(θ) .^ 2, sin.(θ) .^ 2, sin.(θ) .* cos.(θ))
    return X * (X \ pk)
end

# (acquisition, references, foreground, k-space noise level, label) of one configuration.
function make_problem(ds, p, cfg; seed = 1)
    snr = get(cfg, :snr, nothing)
    noisy(k) = snr === nothing ? k : BU.add_noise(k; snr_db = snr, seed)
    rng = MersenneTwister(seed)
    if ds.layout === :synthetic
        n, coils = 128, 8
        nt = ds.traj === :cartesian ? NT : NT ÷ 2
        truth = ComplexF32.(BU.torso_cine(n, nt))
        maps = ComplexF32.(BU.coil_maps_2d(n, n, coils))
        x = reshape(truth, n, n, 1, nt) .* maps
        refs = Dict("self" => truth)
        fg = foreground(truth)
        snr = something(snr, 30.0)
        if ds.traj === :cartesian
            mask = cine_mask(rng, n, n, nt, cfg.R)
            k = BU.add_noise(BU.norm_ksp(BU.centred_fft(x, (1, 2))); snr_db = snr, seed) .* reshape(mask, n, n, 1, nt)
            c = BenchCase(; id = "x", family = :cine, trajectory = :cartesian, reference = truth, smaps = maps, kspace = k,
                mask, image_size = (n, n))
            return (; acq = ristretto_acquisition(c), refs, fg, σk = kspace_noise(:cartesian, k; mask), rho = BU.ADMM_RHO)
        end
        t = radial_frames(2n, cfg.spokes, nt)
        k = stack(BU._nfft_forward(x[:, :, :, f], t[:, :, :, f]) for f in 1:nt)
        k = BU.add_noise(BU.norm_ksp(k); snr_db = snr, seed)
        return (; acq = radial_acq(k, t, maps, (n, n)), refs, fg, σk = kspace_noise(:noncartesian, k; traj = t), rho = BU.RADIAL_ADMM_RHO)
    elseif ds.layout === :ocmr
        nx, ny, nc, nt = size(p.k)
        mask = cine_mask(rng, nx, ny, nt, cfg.R; allowed = findall(p.sampled))
        k = noisy(p.k) .* reshape(mask, nx, ny, 1, nt)
        c = BenchCase(; id = "x", family = :cine, trajectory = :cartesian, reference = p.refs["self"], smaps = p.maps,
            kspace = k, mask, image_size = (nx, ny))
        return (; acq = ristretto_acquisition(c), p.refs, p.fg, σk = kspace_noise(:cartesian, k; mask), rho = BU.ADMM_RHO)
    end
    nr, nsp, nt = size(p.k)
    sel = [mod((t - 1) * cfg.spokes + j - 1, nsp) + 1 for j in 1:cfg.spokes, t in 1:nt]
    k = reshape(stack(p.k[:, sel[:, t], t] for t in 1:nt), nr, cfg.spokes, 1, nt)
    k = noisy(k)
    t = stack(p.traj[:, :, sel[:, f]] for f in 1:nt)
    return (; acq = radial_acq(k, t, p.maps, (p.n, p.n)), p.refs, p.fg, σk = kspace_noise(:noncartesian, k; traj = t), rho = BU.RADIAL_ADMM_RHO)
end

radial_acq(k, t, maps, image_size) = Ristretto.NonCartesianAcquisitionInfo(NamedDimsArray{(:sample, :spoke, :coil, :time)}(ComplexF32.(k));
    trajectory = NamedDimsArray{(:coord, :sample, :spoke, :time)}(Float32.(t)), image_size,
    sensitivity_maps = NamedDimsArray{(:x, :y, :coil)}(ComplexF32.(maps)))

function regularization(method, λ)
    method === :lowrank && return LowRank(λ; column_dim = :time)
    method === :llr && return LocallyLowRank(λ; block_size = (8, 8), column_dim = :time)
    method in (:ttv, :ttv_pd) && return TemporalTotalVariation(λ; time_dim = :time)
    method === :tfft && return L1TemporalFourier(λ; time_dim = :time)
    method === :lps && return (Component(:lowrank, LowRank(λ; column_dim = :time)), Component(:sparse, L1TemporalFourier(λ; time_dim = :time)))
    method === :wavelet && return L1Wavelet(λ; wavelet = Ristretto.WT.db2, levels = BU.WAVELET_LEVELS)
    throw(ArgumentError("unknown method $method"))
end

function algorithm(method, rho)
    method === :ttv_pd && return Ristretto.ChambollePock(; maxit = MAXIT * BU.CG_ITERATIONS, tol = 0.0)
    method === :wavelet && return Ristretto.FISTA(; maxit = MAXIT, tol = 0.0)
    return Ristretto.ADMM(; rho, maxit = MAXIT, tol = 0.0, cg_tol = 0.0, cg_maxit = BU.CG_ITERATIONS)
end

function fg_nrmse(x, ref, m)
    mm = repeat(m, 1, 1, size(ref, 3))
    a, r = abs.(x[mm]), abs.(ref[mm])
    return BU.nrmse(a .* (norm(r) / norm(a)), r)
end

metric_names(refs) = vcat([r * "_fg" for r in ("indep", "self") if haskey(refs, r)], [r * "_all" for r in ("indep", "self") if haskey(refs, r)])

function solve(pr, method, λ)
    m = IterativeReconstruction(; regularization = regularization(method, λ), algorithm = algorithm(method, pr.rho))
    x = Array(reconstruct(pr.acq, m; verbosity = Silent()))
    return Dict{String, Float64}(k => v for (r, ref) in pr.refs for (k, v) in ((r * "_fg", fg_nrmse(x, ref, pr.fg)), (r * "_all", BU.mag_nrmse(x, ref))))
end

# Half-decade grid widened past an edge minimum, then a 0.2-decade grid within 0.4 of the primary
# metric's minimum.
function sweep(pr, method)
    pts = Dict{Float64, Dict{String, Float64}}()
    primary = first(metric_names(pr.refs))
    f(L) = get!(() -> solve(pr, method, 10.0^L), pts, round(L; digits = 4))
    foreach(f, -5.0:0.5:0.0)
    best() = (Ls = sort(collect(keys(pts))); Ls[argmin([pts[L][primary] for L in Ls])])
    for _ in 1:4
        Ls = sort(collect(keys(pts)))
        Lb = best()
        Lb == first(Ls) ? f(Lb - 0.5) : Lb == last(Ls) ? f(Lb + 0.5) : break
    end
    Lb = best()
    foreach(f, (Lb - 0.4):0.2:(Lb + 0.4))
    Ls = sort(collect(keys(pts)))
    return Dict(metric => [[10.0^L, pts[L][metric]] for L in Ls] for metric in metric_names(pr.refs))
end

function probe(acq, reg)
    empty!(PROBE)
    m = IterativeReconstruction(; regularization = reg, algorithm = Ristretto.ChambollePock(; maxit = 1, tol = 0.0))
    reconstruct(acq, m; verbosity = Silent(), scaling = ProbeScaling())
    return Dict(k => median(p[k] for p in PROBE) for k in keys(first(PROBE)))
end

selected = filter(ds -> occursin(ONLY, ds.name), DATASETS)
if haskey(ARGD, "prepare")
    foreach(ds -> (prepare(ds); @info "prepared $(ds.name)"), selected)
else
    mkpath(dirname(OUT))
    done = Set{String}()
    isfile(OUT) && for l in eachline(OUT)
        d = JSON.parse(l); push!(done, d["id"] * "/" * d["method"])
    end
    for ds in selected
        p = prepare(ds)
        for cfg in configs(ds)
            id = ds.name * "_" * join(("$k$v" for (k, v) in pairs(cfg)), "_")
            all(m -> "$id/$m" in done, METHODS) && continue
            pr = make_problem(ds, p, cfg)
            temporal = probe(pr.acq, TemporalTotalVariation(1.0e-3; time_dim = :time))
            spatial = probe(pr.acq, TotalVariation(1.0e-3))
            for method in METHODS
                key = "$id/$method"
                key in done && continue
                scales = method === :wavelet ? copy(spatial) : copy(temporal)
                scales["noise_k"] = pr.σk
                scales["coils"] = size(pr.acq.kspace_data, 3)
                t = @elapsed curves = sweep(pr, method)
                primary = first(metric_names(pr.refs))
                row = Dict{String, Any}("id" => id, "config" => Dict{String, Any}(string(k) => v for (k, v) in pairs(cfg)), "method" => String(method),
                    "maxit" => MAXIT, "primary" => primary, "curve" => curves[primary], "curves" => curves, "scales" => scales,
                    "seconds" => t, "date" => string(now()))
                if ds.layout === :synthetic
                    row["config"]["kind"] = ds.name
                else
                    row["dataset"] = ds.name
                    row["source"] = p.label
                    row["B0"] = p.B0
                    row["nothers"] = get(p, :nothers, 0)
                    haskey(pr.refs, "indep") && (row["floor"] = Dict(s => (s == "fg" ? fg_nrmse(pr.refs["self"], pr.refs["indep"], pr.fg) : BU.mag_nrmse(pr.refs["self"], pr.refs["indep"]))^2 for s in ("fg", "all")))
                end
                open(io -> println(io, JSON.json(row)), OUT, "a")
                @info "$key: $(length(curves[primary])) solves in $(round(t; digits = 1)) s"
            end
        end
    end
end
