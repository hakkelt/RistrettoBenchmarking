# The error a row reports, `case_error`. Assumes `_setup.jl` has been included.
#
# A case whose reference is a fully sampled Cartesian reconstruction is scored against it in the
# image domain (`mag_nrmse`). The real radial case has no reference of that kind: its fully sampled
# acquisition is itself non-Cartesian, its unregularized reconstruction keeps changing with the
# iteration count (noise fills the k-space the trajectory never visits), and so an image reference
# rewards a solver for stopping early. It is scored by how well an image predicts the k-space the
# undersampled acquisition leaves out ([`heldout_error`](@ref)).

using Serialization: serialize, deserialize

"""
    error_metric(c) -> String

The name of the error `case_error` reports for case `c`, as recorded in a calibration file.
"""
error_metric(c::BenchCase) = c.id in HELDOUT_CASES ? "held-out k-space" : "image NRMSE"

"""
    case_error(c, method, x) -> Float64

The error of `method`'s reconstruction `x` of case `c`, after `_score_image`: `mag_nrmse` against
`c.reference`, or for a case in [`HELDOUT_CASES`](@ref) the held-out k-space error.
"""
function case_error(c::BenchCase, method::Symbol, x)
    x = _score_image(c, method, x)
    c.id in HELDOUT_CASES && return heldout_error(c, x)
    return mag_nrmse(x, c.reference)
end

"""
    HeldOut

The acquired and the held-out k-space of a case in [`HELDOUT_CASES`](@ref), each with its NFFT plan
and density weights, normalized as the case's own k-space is (`norm_ksp` over all spokes or arms,
before the acquired ones are selected). `k` is (sample, spoke, coil).
"""
struct HeldOut
    kA::Array{ComplexF32}
    wA::Vector{Float64}
    planA::Any
    kH::Array{ComplexF32}
    wH::Vector{Float64}
    planH::Any
end

const _HELDOUT = Dict{String, HeldOut}()
const HELDOUT_CACHE_VERSION = 1

# Accurate enough that the prediction error is the image's, not the NUFFT's.
# Window width W = 8 (m = 4 in half-width notation) and σ = 2: an NFFT error near 1e-7, far below
# the scores it computes.
_heldout_plan(traj, n) = Ristretto.NFFT.plan_nfft(Ristretto.NFFT.backend(), Float64.(reshape(traj, 2, :)), n; W = 8, σ = 2.0)

"""
    heldout(c) -> HeldOut

The held-out data of case `c`, read from the raw dataset the case was prepared from (cached under
`work_dir()` next to the case). The acquired part is checked against `c.kspace` and `c.traj`, so a
change to the case preparation that this assembly does not follow fails here instead of scoring
against the wrong data.
"""
function heldout(c::BenchCase)
    return get!(_HELDOUT, c.id) do
        path = heldout_path(c)
        kH, tH, wH = if isfile(path)
            deserialize(path)
        else
            d = _assemble_heldout(c)
            mkpath(dirname(path))
            tmp = path * ".tmp$(getpid())"
            serialize(tmp, d)
            mv(tmp, path; force = true)
            d
        end
        n = c.image_size
        HeldOut(c.kspace, vec(Float64.(c.dcf)), _heldout_plan(c.traj, n), kH, vec(Float64.(wH)), _heldout_plan(tH, n))
    end
end

"""
    heldout_path(c) -> String

The file caching the held-out `(k, trajectory, density weights)` of case `c`, keyed by the acquired
trajectory too, so a case prepared with other spokes or arms gets its own. [`heldout`](@ref)
writes it.
"""
heldout_path(c::BenchCase) =
    joinpath(BenchUtils.work_dir(), "$(c.id)__heldout_$(string(hash(c.traj); base = 16))__v$(HELDOUT_CACHE_VERSION).jls")

function _heldout_source(c::BenchCase)
    for s in BenchUtils.real_candidates(c.id)
        startswith(c.source, "$(s.source):$(s.id) ") && return s
    end
    error("$(c.id): no dataset candidate matches the case's source \"$(c.source)\"")
end

function _check_acquired(c::BenchCase, k, traj)
    (size(k) == size(c.kspace) && isapprox(k, c.kspace; rtol = 1.0e-6) && traj == c.traj) ||
        error("$(c.id): the held-out assembly does not reproduce the case's acquired k-space; it must follow the case preparation in real_data.jl")
    return nothing
end

# Assembles the k-space exactly as BenchUtils' _prepare_breast_radial does, then keeps what that
# leaves out.
function _assemble_heldout(c::BenchCase)
    s = _heldout_source(c)
    raw = Base.invokelatest(BenchUtils._mritestdata().load_raw, BenchUtils._handle(s))
    _idx = BenchUtils._idx
    if c.id == "real_2d_multichannel_radial"
        prof = raw.profiles
        nsamp, ncoil = size(prof[1].data)
        spokes = sort(unique(Int(_idx(p).kspace_encode_step_1) for p in prof))
        k = zeros(ComplexF32, nsamp, length(spokes), ncoil)
        traj = zeros(Float32, 2, nsamp, length(spokes))
        for p in prof
            j = Int(_idx(p).kspace_encode_step_1) + 1
            k[:, j, :] .+= p.data
            Int(_idx(p).slice) == 0 && (traj[:, :, j] .= p.traj[1:2, :])
        end
        nkeep = c.image_size[1]
        ctr = Int(prof[1].head.center_sample) + 1
        keep = (ctr - nkeep ÷ 2):(ctr + nkeep ÷ 2 - 1)
        k = norm_ksp(k[keep, :, :])
        traj = clamp.(traj[:, keep, :] .* Float32(nsamp / nkeep), -0.5f0, prevfloat(0.5f0))
        sel = 1:size(c.kspace, 2)
        _check_acquired(c, k[:, sel, :], traj[:, :, sel])
        ho = (last(sel) + 1):size(k, 2)
        return k[:, ho, :], traj[:, :, ho], BenchUtils.ramp_dcf(traj[:, :, ho])
    end
    throw(ArgumentError("$(c.id) has no held-out data"))
end

"""
    heldout_error(c, x) -> Float64

How well image `x` of case `c` (one of [`HELDOUT_CASES`](@ref)) predicts the k-space the
undersampled acquisition leaves out (`heldout_error` in `_shared.jl`), through the case's coil maps.
"""
function heldout_error(c::BenchCase, x)
    h = heldout(c)
    return heldout_error(x, c.smaps, (h.kA, h.wA, h.planA), (h.kH, h.wH, h.planH))
end
