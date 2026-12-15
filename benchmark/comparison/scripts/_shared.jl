# Case helpers shared by the toolkit process and the MRIReco process (`mrireco/run_section.jl`).
# They use only the fields of a `BenchCase` and load no toolkit, so each process can include them
# next to its own `BenchCase`.

using Serialization: serialize

# Sensitivity maps of a single-slice case, ones for a single-channel one.
cart_maps(c::BenchCase) = c.smaps === nothing ? ones(ComplexF32, c.image_size..., 1) : c.smaps

# A multislice case as a loop of independent 2D problems: `f(ksp3, smaps3) -> (ms, image)`.
function per_slice(f, c::BenchCase)
    nz = size(c.kspace, 4)
    out = Array{ComplexF64}(undef, c.image_size..., nz)
    total = 0.0
    for z in 1:nz
        ms, x = f(c.kspace[:, :, :, z], c.smaps[:, :, :, z])
        total += ms
        out[:, :, z] = x
    end
    return total, out
end

# `(nx, ny, time, coil)` zero-filled cine stack, the layout the dynamic helpers above take.
cine_stack(c::BenchCase) = permutedims(c.kspace, (1, 2, 4, 3))

# The k-space of image x (x, y[, frame]) through maps S (x, y, coil) at the `nsamp` samples of
# `plan`, as (sample, coil[, frame]).
function _predict(plan, nsamp, x, S)
    nt = size(x, 3)
    out = zeros(ComplexF64, nsamp, size(S, 3), nt)
    for t in 1:nt, j in axes(S, 3)
        out[:, j, t] = plan * ComplexF64.(view(x, :, :, t) .* view(S, :, :, j))
    end
    return out
end

"""
    heldout_error(x, S, (kA, wA, planA), (kH, wH, planH)) -> Float64

How well image `x` predicts the k-space an undersampled acquisition leaves out, through the coil
maps `S` and an NFFT: with `W` the density weights, `y` the held-out samples `kH` and `A` the
forward model,

    ‖W^½ (α A x − y)‖ / ‖W^½ y‖,

where the complex scale `α` is fitted on the acquired samples `kA` (so it never sees the held-out
data) and puts every toolkit's image on the data's scale and global phase. The density weights make
this behave like an image-domain error over the disk the trajectory covers rather than one
dominated by the k-space centre; the corners of the image's k-space, which no sample constrains, do
not count. Measurement noise in `y` sets a floor no image can go below.

`k` is (sample, spoke, coil), `w` holds one weight per sample and spoke, and `plan` is an NFFT plan
over the same samples, accurate enough that the error is the image's, not the NFFT's. Each process
plans with the NFFT it has, so both score an image alike.
"""
function heldout_error(x, S, (kA, wA, planA), (kH, wH, planH))
    x = Array(x)
    pA = _predict(planA, length(wA), x, S)
    yA = reshape(kA, size(pA, 1), size(pA, 2), :)
    WA = vec(wA)
    num = zero(ComplexF64); den = 0.0
    for I in CartesianIndices(pA)
        w = WA[I[1]]
        num += w * conj(pA[I]) * yA[I]
        den += w * abs2(pA[I])
    end
    α = num / den
    pH = _predict(planH, length(wH), x, S)
    yH = reshape(kH, size(pH, 1), size(pH, 2), :)
    WH = vec(wH)
    e = 0.0; r = 0.0
    for I in CartesianIndices(pH)
        w = WH[I[1]]
        e += w * abs2(α * pH[I] - yH[I])
        r += w * abs2(yH[I])
    end
    return sqrt(e / r)
end

# A direct reconstruction returns Σ conj(Sᶜ) xᶜ; it is scored after dividing by Σ|Sᶜ|², the
# unfolding of a fully sampled acquisition, for every toolkit alike.
function _score_image(c::BenchCase, method::Symbol, x)
    x = Array(x)
    if method in (:adjoint, :gridding) && c.smaps !== nothing
        cdim = c.family === :volume ? 4 : 3
        x = x ./ (dropdims(sum(abs2, c.smaps; dims = cdim); dims = cdim) .+ eps(Float32))   # broadcasts over frames
    end
    return x
end

"""
    save_image(c, method, framework, x)

With `RISTRETTO_BENCH_IMAGE_DIR` set, write the magnitude of the scored image `x` of a row
(`_score_image`) as an `Array{Float32}` to `<dir>/<case id>/<method>/<framework>.jls`, and the
magnitude of the case's reference to `<dir>/<case id>/reference.jls` once. Without it, do nothing.
The site's image gallery is drawn from these files.
"""
function save_image(c::BenchCase, method::Symbol, framework::AbstractString, x)
    dir = get(ENV, "RISTRETTO_BENCH_IMAGE_DIR", "")
    isempty(dir) && return nothing
    d = mkpath(joinpath(dir, c.id, String(method)))
    serialize(joinpath(d, replace(framework, r"[^A-Za-z0-9.-]+" => "_") * ".jls"), Float32.(abs.(_score_image(c, method, x))))
    ref = joinpath(dir, c.id, "reference.jls")
    isfile(ref) || c.reference === nothing || serialize(ref, Float32.(abs.(Array(c.reference))))
    return nothing
end


"""
    first_reaching(probe, ladder) -> (iterations, result) or nothing

The smallest iteration count whose solve reaches the accuracy race's target, to one iteration.
`probe(it)` solves with `it` iterations and returns `(reached::Bool, result)`, or `nothing` when the
solve failed. `ladder` is walked up to the first rung that reaches the target; the counts between
that rung and the one below it (0 below the first rung) are then bisected. The error after `it`
iterations is taken to fall with `it`, as it does for every solver of the race once past its first
iterations, so the bisection costs about log₂ of the gap in extra solves, where walking every count
would cost the gap. `nothing` when no rung reaches the target.
"""
function first_reaching(probe, ladder)
    lo, hi, best = 0, 0, nothing
    for it in ladder
        r = probe(it)
        r === nothing && (lo = it; continue)
        if r[1]
            hi, best = it, r[2]
            break
        end
        lo = it
    end
    best === nothing && return nothing
    while hi - lo > 1
        mid = (lo + hi) ÷ 2
        r = probe(mid)
        if r !== nothing && r[1]
            hi, best = mid, r[2]
        else
            lo = mid
        end
    end
    return (hi, best)
end
