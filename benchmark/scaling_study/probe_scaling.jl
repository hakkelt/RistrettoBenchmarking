# A `Scaling` that records the factor of every candidate rule on the `x₀` and `𝒜` that
# `reconstruct` hands it, and scales by `QuantileScaling()`'s.

struct ProbeScaling <: Ristretto.Scaling end
const PROBE = Vector{Dict{String, Float64}}()
const PROBE_LOCK = ReentrantLock()

const RULES = (
    "q90" => QuantileScaling(0.9), "q95" => QuantileScaling(0.95), "q99" => QuantileScaling(0.99),
    "q999" => QuantileScaling(0.999), "max" => MaxScaling(), "bart" => BartScaling(), "std" => StdScaling(),
    "noise" => NoiseLevelScaling(), "meas" => MeasurementBasedScaling(), "ksnorm" => KSpaceNormScaling(),
    "sysmat" => SystemMatrixBasedScaling(),
)

# Donoho's MAD estimate over the finest Haar details along the first two axes, counting only the nonzero
# details: a zero-filled region of the image (outside a masked field of view) leaves NoiseLevelScaling
# at zero otherwise.
function noise_nonzero(x)
    x = Array(Ristretto.unname(x))
    parts = Float64[]
    for d in 1:min(ndims(x), 2)
        h = size(x, d) ÷ 2
        h >= 1 || continue
        a = selectdim(x, d, 2:2:(2h)) .- selectdim(x, d, 1:2:(2h - 1))
        for z in a
            z == 0 && continue
            push!(parts, abs(real(z)), abs(imag(z)))
        end
    end
    isempty(parts) && return 0.0
    return median(parts) / 0.6745
end

# Noise level that `A'` gives to white k-space noise of unit standard deviation per real component:
# Donoho's MAD estimate over the nonzero voxels of `A' w`. Times `kspace_noise`, the noise level of
# the adjoint image in the units of `x₀`, for any trajectory and operator normalization.
function adjoint_gain(A, acq)
    k = acq.kspace_data
    rng = MersenneTwister(1)
    w = complex.(randn(rng, Float32, size(k)), randn(rng, Float32, size(k)))
    z = Array(Ristretto.unname(A' * w))
    parts = Float64[]
    for v in z
        v == 0 && continue
        push!(parts, abs(real(v)), abs(imag(v)))
    end
    return median(parts) / 0.6745
end

function Ristretto.get_scale(::ProbeScaling, acq, x0, A)
    d = Dict{String, Float64}(k => Float64(Ristretto.get_scale(s, acq, x0, A)) for (k, s) in RULES)
    d["noise_nz"] = noise_nonzero(x0)
    d["adj_gain"] = adjoint_gain(A, acq)
    d["nvox"] = length(x0)
    d["nksp"] = count(!iszero, acq.kspace_data)
    lock(() -> push!(PROBE, d), PROBE_LOCK)
    return d["q99"]
end

# Noise level of the measured k-space: Donoho's MAD estimate over the real and imaginary parts of
# the samples at |k| ≥ `rmin` (k in cycles per pixel, the edge of the image's band at 0.5), pooled
# over the coils and frames. There the signal of a typical image has decayed below the noise.
# Cartesian: `k` is the full (kx, ky, coil[, time]) grid with zeros at the unsampled lines and
# `mask` its (kx, ky[, time]) sampling. Non-Cartesian: `traj` holds the (coordinate, sample, spoke[,
# time]) positions of `k`'s (sample, spoke, coil[, time]) samples.
function kspace_noise(trajectory::Symbol, k; traj = nothing, mask = nothing, rmin = 0.4)
    if trajectory === :noncartesian
        r = dropdims(sqrt.(sum(abs2, traj; dims = 1)); dims = 1)
        far = ndims(r) == 3 ? reshape(r, size(r, 1), size(r, 2), 1, size(r, 3)) .>= rmin : r .>= rmin
    else
        nx, ny = size(k, 1), size(k, 2)
        kx = ((1:nx) .- (nx ÷ 2 + 1)) ./ nx
        ky = ((1:ny) .- (ny ÷ 2 + 1)) ./ ny
        m = ndims(mask) == 3 ? reshape(mask, nx, ny, 1, size(mask, 3)) : mask
        far = (hypot.(kx, ky') .>= rmin) .& m
    end
    parts = Float64[]
    for v in k[far .& trues(size(k))]
        push!(parts, abs(real(v)), abs(imag(v)))
    end
    # Exact zeros are unsampled or zero-filled samples (or parts of them), not noise.
    filter!(!iszero, parts)
    isempty(parts) && return 0.0
    return median(parts) / 0.6745
end
kspace_noise(c; rmin = 0.4) = kspace_noise(c.trajectory, c.kspace; c.traj, c.mask, rmin)

# The candidate factors for `acq`, through one iteration of a TV reconstruction (the scale does not
# depend on the penalty). For a split reconstruction, each candidate's median over the slices, as
# `robust_global_scale` takes for the shared factor.
function probe_scales(acq)
    empty!(PROBE)
    reg = TotalVariation(1.0e-3)
    m = IterativeReconstruction(; regularization = reg, algorithm = Ristretto.ChambollePock(; maxit = 1, tol = 0.0))
    reconstruct(acq, m; verbosity = Silent(), scaling = ProbeScaling())
    return Dict(k => median(p[k] for p in PROBE) for k in keys(first(PROBE)))
end
