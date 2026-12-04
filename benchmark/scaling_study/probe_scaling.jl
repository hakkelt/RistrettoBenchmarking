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

function Ristretto.get_scale(::ProbeScaling, acq, x0, A)
    d = Dict{String, Float64}(k => Float64(Ristretto.get_scale(s, acq, x0, A)) for (k, s) in RULES)
    d["noise_nz"] = noise_nonzero(x0)
    d["nvox"] = length(x0)
    d["nksp"] = count(!iszero, acq.kspace_data)
    lock(() -> push!(PROBE, d), PROBE_LOCK)
    return d["q99"]
end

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
