# λ sweeps on fully sampled real scanner data, undersampled retrospectively, for comparing
# data-scaling rules (scaling_analysis.jl).
#
#   julia --project=benchmark/comparison -t N benchmark/scaling_study/real_sweep.jl --prepare [--only=<name>]
#   julia --project=benchmark/comparison -t N benchmark/scaling_study/real_sweep.jl --only=<name> [--out=<file.jsonl>]
#   julia --project=benchmark/comparison benchmark/scaling_study/real_sweep.jl --rescale --out=<file.jsonl>
#
# `--prepare` loads (and downloads) each dataset of `DATASETS`, estimates its ESPIRiT maps and stores
# the slice under `work_dir()/scaling_study`, so the sweeps need neither the network nor the raw files.
#
# A dataset is one 2D slice. Its configurations vary the Cartesian acceleration (`R`), add complex
# Gaussian noise to the measured k-space before undersampling (`snr` in dB against the k-space RMS),
# and for square images resample the coil images onto golden-angle radial spokes (`spokes`, with
# `ro` readout samples per image width). The fastMRI breast series is measured radial; its
# configurations keep the first `spokes` of its 288 spokes. The Mediso preclinical series (single
# receiver, golden-angle radial, one slice repeated many times; mediso_dump.jl extracts them) keep the
# first `spokes` of their last repetition; the other repetitions after the first, a steady-state
# transient, form the independent reference.
#
# Each solve is scored against every reference of the dataset, as magnitude NRMSE over the
# foreground (`fg`) and over the whole image (`all`):
# - `self`: the fully sampled reconstruction of the same acquisition. Its noise is the noise of the
#   retained samples, so it rewards fitting that noise.
# - `indep`: for M4RAW and Mediso, the mean of the other repetitions of the same acquisition, whose
#   noise is independent of the undersampled data. `floor` records the squared NRMSE between the
#   two references, an estimate of the error no reconstruction can remove.
# The coarse grid and the refinement follow the first metric of `metric_names`; every metric's
# minimum is refined on a 0.1-decade grid.

const ARGD = Dict(split(a[3:end], "="; limit = 2)[1] => (occursin("=", a) ? split(a, "="; limit = 2)[2] : "1") for a in ARGS if startswith(a, "--"))
include(joinpath(@__DIR__, "..", "..", "Ristretto", "benchmark", "utils", "config.jl"))
load_site_env!()
using LinearAlgebra, Statistics, Random, FFTW, JSON, Dates, Serialization
using Ristretto
# Guarded, so the script can be included again in one session.
isdefined(@__MODULE__, :BenchUtils) || include(joinpath(@__DIR__, "..", "..", "Ristretto", "benchmark", "utils", "bench_utils.jl"))
using .BenchUtils
isdefined(@__MODULE__, :ProbeScaling) || include(joinpath(@__DIR__, "probe_scaling.jl"))
BLAS.set_num_threads(Threads.nthreads()); FFTW.set_num_threads(Threads.nthreads())

const BU = BenchUtils
const ONLY = get(ARGD, "only", "")
const OUT = get(ARGD, "out", joinpath(@__DIR__, "results", "real", (isempty(ONLY) ? "all" : ONLY) * ".jsonl"))
const MAXIT = parse(Int, get(ARGD, "maxit", "30"))
maxit_of(method) = haskey(PDHG_METHODS, method) ? MAXIT * BenchUtils.CG_ITERATIONS : MAXIT
const METHODS = Symbol.(split(get(ARGD, "methods", "tv_pd,wavelet"), ","))
const STUDY_DIR = joinpath(BU.work_dir(), "scaling_study")

m4(subject, contrast, reps) = [(name = "m4raw_$(subject)_$(contrast)$(r)", source = "M4RAW", layout = :slices,
    id = "multicoil_train/$(subject)_$(contrast)0$(r)",
    others = ["multicoil_train/$(subject)_$(contrast)0$(o)" for o in reps if o != r]) for r in reps[end:end]]

# One middle slice of each. M4RAW (0.3 T, 4 coils) has repeated acquisitions of each contrast; the
# last repetition is undersampled and the others form the independent reference.
const DATASETS = [
    m4("2022062402", "T2", 1:3); m4("2022062402", "T1", 1:3); m4("2022062402", "FLAIR", 1:2);
    m4("2022061001", "T2", 1:3); m4("2022061001", "T1", 1:3); m4("2022061001", "FLAIR", 1:2);
    (name = "fastmri_knee_1ch", source = "FASTMRI", layout = :slices, id = "singlecoil_val/file1000107", others = String[]);
    (name = "fastmri_knee_15ch", source = "FASTMRI", layout = :slices, id = "multicoil_train/file1001465", others = String[]);
    (name = "fastmri_brain_t1post", source = "FASTMRI", layout = :slices, id = "multicoil_train/file_brain_AXT1POST_201_6002738", others = String[]);
    (name = "ocmr_cine_1.5T", source = "OCMR", layout = :cine, id = "fs_0001_1_5T", others = String[]);
    (name = "ocmr_cine_0.55T", source = "OCMR", layout = :cine, id = "fs_0152_0_55T", others = String[]);
    (name = "fastmri_breast_radial", source = "FASTMRI", layout = :breast, id = "fastMRI_breast_IDS_001_010/fastMRI_breast_006_2", others = String[]);
    (name = "mediso_8087_7T_phantom", source = "MEDISO", layout = :mediso, id = "8087", others = String[]);
    (name = "mediso_7897_3T_phantom", source = "MEDISO", layout = :mediso, id = "7897", others = String[]);
    (name = "mediso_4515_7T_mouse", source = "MEDISO", layout = :mediso, id = "4515", others = String[]);
    (name = "mediso_8065_7T_abdomen", source = "MEDISO", layout = :mediso, id = "8065", others = String[]);
]

# Slice of a multi-slice Mediso series used by `prepare`.
const MEDISO_SLICE = Dict("4515" => 3)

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

# Mediso series: (sample, spoke, 1) k-space of the last repetition, the trajectory corrected by the
# echo shifts, and the phase-aligned mean of the repetitions between the first and the last.
function mediso_slice(id)
    raw = deserialize(joinpath(STUDY_DIR, "mediso_raw", id * ".jls"))
    k = raw.k[:, :, get(MEDISO_SLICE, id, 1), 2:end, 1]
    nr, nsp, nrep = size(k)
    c = (nr ÷ 2 - 8):(nr ÷ 2 + 8)
    for r in 1:nrep
        k[:, :, r] .*= cis(-Float32(angle(sum(k[c, :, r] .* conj.(k[c, :, nrep])))))
    end
    δ = echo_shifts(k, raw.dirs)
    s = (-(nr ÷ 2)):(nr - nr ÷ 2 - 1)
    traj = Float32[clamp((s[i] - δ[j]) * raw.dirs[d, j] / nr, -0.5, prevfloat(0.5)) for d in 1:2, i in 1:nr, j in 1:nsp]
    n = Int(raw.params["USER_MATRIX_DIMENSION_1D"])
    return (; target = k[:, :, nrep], others = dropdims(sum(k[:, :, 1:(nrep - 1)]; dims = 3); dims = 3) ./ (nrep - 1),
        nothers = nrep - 1, traj, n, B0 = Float64(raw.params["MAGNETIC_FIELD_STRENGTH"]), label = "Mediso $(raw.folder)/$id")
end

function load_raw(source, id)
    M = BU._mritestdata()
    h = Base.invokelatest(M.dataset, BU._source(source), id; offline = false)
    return Base.invokelatest(M.load_raw, h)
end

# (kx, ky, coil) of the middle slice, readout oversampling removed.
function slice_kspace(raw, layout)
    if layout === :slices
        return BU._remove_readout_oversampling(BU._assemble_cartesian_slices(raw; nslices = 1)[:, :, :, 1], raw)
    elseif layout === :cine
        k = BU._assemble_cartesian_dynamic(raw)
        size(k, 1) > 144 && (k = BU._center_readout(k, 144))
        return k[:, :, :, 1]
    end
    throw(ArgumentError("unknown layout $layout"))
end

# Pixels of the object (from the self reference, or for Mediso the far less noisy independent one):
# the reference magnitude, box-smoothed over 5 × 5, above a tenth of its 99th
# percentile.
function foreground(ref)
    a = abs.(ref)
    s = sum(circshift(a, (i, j)) for i in -2:2, j in -2:2) ./ 25
    return s .> 0.1 * quantile(vec(s), 0.99)
end

function prepare(ds)
    path = joinpath(STUDY_DIR, ds.name * ".jls")
    isfile(path) && return deserialize(path)
    if ds.layout === :mediso
        m = mediso_slice(ds.id)
        fac = Float32(sqrt(length(m.target)) / norm(m.target))
        k = reshape(m.target .* fac, size(m.target)..., 1)
        maps = ones(ComplexF32, m.n, m.n, 1)
        refs = Dict{String, Matrix{ComplexF32}}("self" => BU._cgsense_reference(k, m.traj, maps, (m.n, m.n))[:, :],
            "indep" => BU._cgsense_reference(reshape(m.others .* fac, size(k)), m.traj, maps, (m.n, m.n))[:, :])
        p = (; ds.name, label = m.label, B0 = m.B0, layout = ds.layout, k, traj = m.traj, maps, refs,
            fg = foreground(refs["indep"]), nothers = m.nothers)
        mkpath(STUDY_DIR)
        serialize(path, p)
        return p
    end
    raw = load_raw(ds.source, ds.id)
    label = ds.source * ":" * ds.id
    B0 = get(raw.params, "systemFieldStrength_T", NaN)
    if ds.layout === :breast
        c = BU._prepare_breast_radial(ds.name, ds.name, raw, label, 1; nspokes = 288)
        refs = Dict("self" => c.reference)
        p = (; ds.name, label, B0, layout = ds.layout, k = c.kspace, traj = c.traj, maps = c.smaps, refs, fg = foreground(c.reference))
    else
        k = ComplexF32.(slice_kspace(raw, ds.layout))
        fac = Float32(sqrt(length(k)) / norm(k))                       # norm_ksp, shared with the other repetitions
        k .*= fac
        maps = size(k, 3) == 1 ? nothing : ComplexF32.(BU._espirit_2d(k))
        combine(kk) = maps === nothing ? BU.centred_ifft(kk[:, :, 1], (1, 2)) : BU._sense_combine(BU.centred_ifft(kk, (1, 2)), maps)
        refs = Dict{String, Matrix{ComplexF32}}("self" => combine(k))
        if !isempty(ds.others)
            ko = [ComplexF32.(slice_kspace(load_raw(ds.source, o), ds.layout)) .* fac for o in ds.others]
            refs["indep"] = combine(sum(ko) ./ length(ko))
        end
        sampled = vec(any(!iszero, k; dims = (1, 3)))
        p = (; ds.name, label, B0, layout = ds.layout, k, maps, refs, sampled, fg = foreground(refs["self"]), nothers = length(ds.others))
    end
    mkpath(STUDY_DIR)
    serialize(path, p)
    return p
end

function configs(p)
    p.layout === :mediso && return vcat(NamedTuple[(; spokes) for spokes in (32, 48, 64, 96, 128, 201)],
        NamedTuple[(; spokes = 64, snr) for snr in (25.0, 15.0)])
    p.layout === :breast && return [(; spokes) for spokes in (48, 64, 96, 128, 192)]
    out = NamedTuple[(; R = 4.0)]
    append!(out, [(; R) for R in (2.0, 3.0, 6.0, 8.0)])
    append!(out, [(; R = 4.0, snr) for snr in (25.0, 15.0)])
    if size(p.k, 1) == size(p.k, 2)
        append!(out, [(; spokes, ro = 2) for spokes in (128, 64, 32) .* size(p.k, 1) .÷ 256])
        push!(out, (; spokes = 64 * size(p.k, 1) ÷ 256, ro = 1))
    end
    return out
end

function make_case(p, cfg; seed = 1)
    id = p.name * "_" * join(("$k$v" for (k, v) in pairs(cfg)), "_")
    if p.layout === :mediso
        sel = 1:cfg.spokes
        t = p.traj[:, :, sel]
        k = haskey(cfg, :snr) ? BU.add_noise(p.k; snr_db = cfg.snr, seed) : p.k
        return BenchCase(; id, family = :single_slice, trajectory = :noncartesian, reference = p.refs["self"],
            smaps = p.maps, kspace = k[:, sel, :], traj = t, dcf = BU.ramp_dcf(t), image_size = size(p.refs["self"]),
            real = true, source = p.label)
    end
    if p.layout === :breast
        sel = 1:cfg.spokes
        t = p.traj[:, :, sel]
        return BenchCase(; id, family = :single_slice, trajectory = :noncartesian, reference = p.refs["self"],
            smaps = p.maps, kspace = p.k[:, sel, :], traj = t, dcf = BU.ramp_dcf(t), image_size = size(p.refs["self"]),
            real = true, source = p.label)
    end
    nx, ny = size(p.k, 1), size(p.k, 2)
    k = haskey(cfg, :snr) ? BU.add_noise(p.k; snr_db = cfg.snr, seed) : copy(p.k)
    if haskey(cfg, :spokes)
        n = nx
        t = BU.golden_angle_radial(cfg.ro * n, cfg.spokes)
        kr = BU.norm_ksp(BU._nfft_forward(BU.centred_ifft(k, (1, 2)), t))
        maps = p.maps === nothing ? ones(ComplexF32, n, n, 1) : p.maps
        return BenchCase(; id, family = :single_slice, trajectory = :noncartesian, reference = p.refs["self"],
            smaps = maps, kspace = kr, traj = t, dcf = BU.ramp_dcf(t), image_size = (n, n), real = true, source = p.label)
    end
    rng = MersenneTwister(seed)
    lines = BU.vd_lines(rng, ny, round(Int, ny / cfg.R); acs = BU._scaled_acs(ny))
    mask = BU.line_mask(nx, intersect(lines, findall(p.sampled)), ny)
    return BenchCase(; id, family = :single_slice, trajectory = :cartesian, reference = p.refs["self"],
        smaps = p.maps, kspace = k .* reshape(mask, nx, ny, 1), mask, image_size = (nx, ny), real = true, source = p.label)
end

function fg_nrmse(x, ref, m)
    a, r = abs.(x[m]), abs.(ref[m])
    return BU.nrmse(a .* (norm(r) / norm(a)), r)
end

metric_names(p) = vcat([r * "_fg" for r in ("indep", "self") if haskey(p.refs, r)], [r * "_all" for r in ("indep", "self") if haskey(p.refs, r)])

function errors(x, p)
    out = Dict{String, Float64}()
    for (r, ref) in p.refs
        out[r * "_fg"] = fg_nrmse(x, ref, p.fg)
        out[r * "_all"] = BU.mag_nrmse(x, ref)
    end
    return out
end

function solve(c, acq, method, λ, p)
    reg = ristretto_regularizer(c, method, λ)
    m = IterativeReconstruction(; regularization = reg, algorithm = ristretto_algorithm(method, maxit_of(method); rho = admm_rho(c)))
    return errors(Array(reconstruct(acq, m; verbosity = Silent())), p)
end

function sweep(c, acq, method, p)
    pts = Dict{Float64, Dict{String, Float64}}()
    f(L) = get!(() -> solve(c, acq, method, 10.0^L, p), pts, round(L; digits = 4))
    foreach(f, -5.0:0.5:0.0)
    best(metric) = (Ls = sort(collect(keys(pts))); Ls[argmin([pts[L][metric] for L in Ls])])
    for metric in metric_names(p), _ in 1:4
        Ls = sort(collect(keys(pts)))
        Lb = best(metric)
        Lb == first(Ls) ? f(Lb - 0.5) : Lb == last(Ls) ? f(Lb + 0.5) : break
    end
    for metric in metric_names(p)
        Lb = best(metric)
        foreach(f, (Lb - 0.4):0.1:(Lb + 0.4))
    end
    Ls = sort(collect(keys(pts)))
    return Dict(metric => [[10.0^L, pts[L][metric]] for L in Ls] for metric in metric_names(p))
end

# Recompute the scale factors of the rows of `file` in place, without new solves.
function rescale(file)
    rows = [JSON.parse(l) for l in eachline(file) if !isempty(strip(l))]
    for ds in filter(ds -> any(r -> r["dataset"] == ds.name, rows), DATASETS)
        p = prepare(ds)
        for cfg in configs(p)
            c = make_case(p, cfg)
            scales = probe_scales(ristretto_acquisition(c))
            scales["coils"] = BU.ncoils(c)
            scales["noise_k"] = kspace_noise(c)
            foreach(r -> r["id"] == c.id && (r["scales"] = scales), rows)
        end
    end
    all(r -> haskey(r["scales"], "adj_gain"), rows) || error("rows of $file without a configuration of `DATASETS`")
    open(io -> foreach(r -> println(io, JSON.json(r)), rows), file * ".tmp", "w")
    mv(file * ".tmp", file; force = true)
    return length(rows)
end

const PREPARE = haskey(ARGD, "prepare")
selected = filter(ds -> occursin(ONLY, ds.name), DATASETS)
if PREPARE
    for ds in selected
        t = @elapsed p = prepare(ds)
        @info "prepared $(ds.name): k $(size(p.k)), refs $(collect(keys(p.refs))), $(round(t; digits = 1)) s"
    end
elseif haskey(ARGD, "rescale")
    rescale(OUT)
else
    mkpath(dirname(OUT))
    done = Set{String}()
    isfile(OUT) && for l in eachline(OUT)
        d = JSON.parse(l); push!(done, d["id"] * "/" * d["method"])
    end
    for ds in selected
        p = prepare(ds)
        floor = haskey(p.refs, "indep") ? Dict(s => (s == "fg" ? fg_nrmse(p.refs["self"], p.refs["indep"], p.fg) : BU.mag_nrmse(p.refs["self"], p.refs["indep"]))^2 for s in ("fg", "all")) : nothing
        for cfg in configs(p)
            c = make_case(p, cfg)
            acq = ristretto_acquisition(c)
            scales = probe_scales(acq)
            scales["coils"] = BU.ncoils(c)
            scales["noise_k"] = kspace_noise(c)
            for method in METHODS
                key = c.id * "/" * String(method)
                key in done && continue
                t = @elapsed curves = sweep(c, acq, method, p)
                primary = first(metric_names(p))
                row = Dict("id" => c.id, "dataset" => p.name, "source" => p.label, "B0" => p.B0,
                    "config" => Dict(string(k) => v for (k, v) in pairs(cfg)), "method" => String(method),
                    "maxit" => maxit_of(method), "primary" => primary, "curve" => curves[primary], "curves" => curves,
                    "floor" => floor, "nothers" => get(p, :nothers, 0), "scales" => scales,
                    "acceleration" => c.mask === nothing ? nothing : acceleration(c), "seconds" => t, "date" => string(now()))
                open(io -> println(io, JSON.json(row)), OUT, "a")
                @info "$key: $(length(curves[primary])) solves in $(round(t; digits = 1)) s"
            end
        end
    end
end
