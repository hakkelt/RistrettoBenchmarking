# MRIReco's reconstructions for the comparison suite: each returns `(time_ms, image::Array{ComplexF64})`
# or throws. Included by `run_section.jl`, which defines what this file assumes: `BenchCase` and the
# case helpers (`../_shared.jl`), `time_reconstruction`, `with_mrireco_blas`, `ON_GPU`, `CMP_CTYPE`,
# `CMP_CG_ITERS`, `CMP_TOL_INNER` and `CMP_RHO`.

# MRIReco re-exports RegularizedLeastSquares' regularizers and solvers.
using MRIReco: AcquisitionData, L1Regularization, L2Regularization, TVRegularization,
    NuclearRegularization, LLRRegularization
# `ADMM` / `CGNR` / `FISTA` are exported by both MRIReco and Ristretto — always qualify.
const MR_ADMM = MRIReco.ADMM
const MR_CGNR = MRIReco.CGNR
const MR_FISTA = MRIReco.FISTA
const RLS = MRIReco.RegularizedLeastSquares

const CMP_TOL_INNER = 0.0    # inner CG runs its full CMP_CG_ITERS budget, no early stop (see `_toolkits.jl`)

"""
    CMP_FISTA_RHO_MRIRECO

Gradient step size for MRIReco's **FISTA** path (`rho` in `RegularizedLeastSquares.FISTA`, which is
the proximal-gradient step, *not* an ADMM penalty — the two share a keyword name).

`RegularizedLeastSquares.FISTA`'s own constructor default is `0.95 / power_iterations(AHA)`, and
that is *correct*: measured on the 128²×8 phantom, `λ_max(𝒜ᴴ𝒜) = 2.356`, so its intended step is
**0.403**.

It never gets used through the `reconstruction` wrapper. `defaultRecoParams()`
(`MRIReco/src/Reconstruction/RecoParameters.jl:9`) sets `params[:rho] = 5e-2` — an ADMM penalty —
and `reconstruction` merges those defaults into the params of *every* solver
(`Reconstruction.jl:35`), so `createLinearSolver` hands FISTA `rho = 0.05` and the constructor
default is shadowed. That is 8× below the intended step, and every user of the `reconstruction` API
with `solver = FISTA` hits it unless they override `:rho` themselves.

Measured at MRIReco's own optimal λ, 20 iterations, same objective throughout (`prox!` thresholds at
`rho·λ`, so holding λ fixed holds the problem fixed):

| `rho` | NRMSE @ 20 it |
|---|---|
| 0.05 (what the wrapper injects) | 0.0764 |
| 0.1 | 0.0391 |
| 0.2 | 0.0107 |
| **0.4** (≈ FISTA's own default) | **0.0067** |
| 0.6 | 0.0793 (unstable) |
| 0.8 | 0.5222 (diverged) |

The stability limit `2/L = 0.85` and the observed blow-up between 0.4 and 0.6 agree with
`λ_max = 2.356` once FISTA's momentum is accounted for. At 0.4 MRIReco tracks Ristretto's NRMSE trajectory
iteration for iteration (8 it: 0.0478 vs 0.0486; 16 it: 0.0070 vs 0.0073; 20 it: 0.0067 vs 0.0065)
and reaches the same floor (0.00655 vs 0.00612) — its apparent "slow convergence" is entirely this
one injected parameter, and must not be reported as a property of the algorithm.

So this knob exists only to undo the wrapper's default; the value to set is whatever
`0.95 / power_iterations(AHA)` gives for the data at hand, which is data-scale dependent. The
estimator itself is not the problem and needs no tuning: `power_iterations`' hardcoded `rtol = 1e-3`
returns 2.320 against a converged 2.356 (1.5% low), and even `rtol = 0.1` returns 2.00. Its `rtol` /
`maxiter` are not reachable from `FISTA`'s kwargs anyway — the constructor forwards only `verbose`.

Ristretto needs no equivalent knob: it normalizes the encoding operator to unit spectral norm and takes
`γ = 1/Lf` exactly.

**Which is why this is not what `mrireco` passes.** A hand-supplied `rho` is a free step size: it
takes the result of a power iteration without paying for one, while Ristretto's timing includes
`estimate_opnorm` on every regularized solve (`solve_core.jl:347`) — on the 128²×8 phantom that is
153 ms against a 300 ms wavelet solve, i.e. half the row. Measured on the same operator,
`power_iterations(AHA)` costs MRIReco **221 ms**. Passing 0.4 would hide, and credit to
MRIReco, more time than its entire reported wavelet row. `mrireco` therefore estimates the step itself,
inside the timed region (`ρ = nothing`); this constant is only an `ENV` escape hatch for pinning the
step by hand, and the default of no row.
"""
const CMP_FISTA_RHO_MRIRECO = parse(Float64, get(ENV, "CMP_FISTA_RHO_MRIRECO", "0.4"))

# --- MRIReco (Julia) ------------------------------------------------------------------------
# `MRIBase` accepts a 6D `(x, y, z, channel, echo, rep)` k-space array directly (`enc2D` for a
# 2D encode, a 3D encode otherwise); unsampled entries must be zero, and each echo's sampling
# pattern is read from its own nonzero samples. `ksp` is the Julia `(nx, ny, coil)` or
# `(nx, ny, nz, coil)` layout.
function _mrireco_acq(ksp)
    ndims(ksp) == 3 || return AcquisitionData(reshape(CMP_CTYPE.(ksp), size(ksp)..., 1, 1))
    return AcquisitionData(reshape(CMP_CTYPE.(ksp), size(ksp, 1), size(ksp, 2), 1, size(ksp, 3), 1, 1); enc2D = true)
end

# A zero-filled `(nx, ny, time, coil)` cine stack, the frames as echoes (see `mrireco_dynamic`).
function _mrireco_cine_acq(ksp4)
    nx, ny, nt, ncoil = size(ksp4)
    ksp6 = zeros(CMP_CTYPE, nx, ny, 1, ncoil, nt, 1)
    for t in 1:nt
        ksp6[:, :, 1, :, t, 1] .= CMP_CTYPE.(@view ksp4[:, :, t, :])
    end
    return AcquisitionData(ksp6; enc2D = true)
end

"""
    _mrireco_nc_acq(c) -> AcquisitionData

A non-Cartesian case on its own trajectory (`MRIBase.Trajectory` from the `(2, sample, spoke)`
nodes), a cine's frames as echoes on the shared trajectory. `circular = false` although the
trajectory is radial: a circular trajectory makes `reconstruction` zero the image outside the
inscribed circle after the solve (`circularShutter!`, `IterativeReconstruction.jl:72,244`), a
post-processing step no other toolkit here applies. `encodingSize` is given explicitly because the
constructor otherwise infers the encoding dimension from the trajectory vector (1).
"""
function _mrireco_nc_acq(c::BenchCase)
    ns, nsp = size(c.traj, 2), size(c.traj, 3)
    nc = ncoils(c)
    nt = c.family === :cine ? size(c.kspace, 4) : 1
    tr = MRIReco.Trajectory(Float32.(reshape(c.traj, 2, :)), nsp, ns; circular = false)
    frame(t) = c.family === :cine ? c.kspace[:, :, :, t] : c.kspace
    kdata = [reshape(CMP_CTYPE.(frame(t)), ns * nsp, nc) for t in 1:nt, _ in 1:1, _ in 1:1]
    return AcquisitionData(fill(tr, nt), kdata; encodingSize = c.image_size)
end

# Sensitivity maps as MRIReco takes them: `(x, y, 1, coil)` in 2D, `(x, y, z, coil)` in 3D.
_mrireco_maps(smaps, reconSize) =
    reshape(CMP_CTYPE.(smaps), reconSize..., ntuple(_ -> 1, 3 - length(reconSize))..., size(smaps, ndims(smaps)))

# A single-contrast `reconstruction` result `(x, y, z or slice, echo, coil, rep)` as a
# `reconSize` image; any further trailing axis (frames, coils) follows it.
_mrireco_image(img, reconSize, rest...) = reshape(Array{ComplexF64}(img), reconSize..., rest...)

"""
    MRIRECO_UNWEIGHTED

Parameters every MRIReco iterative row passes: `densityWeighting = false`.

MRIReco's iterative reconstructions weight the data term by `W = WeightingOp(samplingDensity)`
(`IterativeReconstruction.jl:233,309`). On a Cartesian acquisition that density is the uniform
`1/√N`, but on a non-Cartesian one it is the square root of an iterative density compensation
(`MRIBase` `samplingDensity`, `sdc(plan, iters = 10)`), so the solve minimises the density-weighted
`½‖W(Ax - y)‖²` rather than the `½‖Ax - y‖²` Ristretto, BART and SigPy minimise: a different problem,
whose CG is also preconditioned by `W`. Measured on the small radial phantom at 10 iterations,
weighted CG-SENSE reaches NRMSE 0.348 and unweighted 0.412, against Ristretto's 0.420. With
`densityWeighting = false` MRIReco uses the uniform `1/√N` for every trajectory
(`RecoParameters.jl:94-102`), the same weights as its Cartesian path, so every MRIReco row solves the
unweighted problem up to a constant factor, which λ and ρ absorb.
"""
const MRIRECO_UNWEIGHTED = (; densityWeighting = false)

"""
    MRIRECO_DEVICE

Parameters that put an MRIReco row on the GPU: `arrayType = CuArray` on a `--device=cuda` run,
nothing otherwise. MRIReco moves the k-space and the maps to the device itself and returns a host
array, so the transfers are inside its timed region, as they are for every other toolkit.
"""
const MRIRECO_DEVICE = ON_GPU ? (; arrayType = CuArray) : (;)

# The vector type of an operator MRIReco is handed rather than builds itself (the TV row's
# `regTrafo`): its storage has to match the device the solve runs on.
const MRIRECO_STORAGE = ON_GPU ? typeof(CuArray{CMP_CTYPE}(undef, 0)) : Vector{CMP_CTYPE}

# The per-contrast data weights `reconstruction` uses under `MRIRECO_UNWEIGHTED`: `1/√N` for every
# sample (`RecoParameters.jl:96-101`). A normal operator built for a step-size estimate must carry
# these, not `samplingDensity`: on a radial trajectory the two differ in scale, and a step from the
# density-weighted operator made the FISTA row diverge.
_mrireco_unweighted(acq, reconSize) =
    [fill(CMP_CTYPE(1 / sqrt(prod(reconSize))), size(acq.kdata[c], 1)) for c in 1:MRIReco.numContrasts(acq)]

"""
    _mrireco_normal_operator(acq, senseMaps, reconSize) -> AHA

The normal operator `(W∘E)ᴴ(W∘E)` that `reconstruction_multiCoil` builds internally
(`IterativeReconstruction.jl:238-240`) and hands to `createLinearSolver` as `AHA`, with the weights
`W` of `MRIRECO_UNWEIGHTED` (`_mrireco_unweighted`).

Rebuilt here for one purpose: so a FISTA row can run the same `power_iterations(AHA)` step-size
estimate `FISTA`'s constructor would run by itself, and be timed for it. Only the power iteration
goes inside the timed region — the operator is built here, outside it, because `reconstruction`
builds its own copy anyway and timing this one would charge MRIReco for the construction twice.
On a GPU run it is built on the device, as `reconstruction` builds its own there.
"""
function _mrireco_normal_operator(acq, senseMaps, reconSize)
    if ON_GPU
        params = MRIReco.getEncodingOperatorParams(; arrayType = CuArray, S = MRIRECO_STORAGE)
        E = MRIReco.encodingOps_parallel(acq, reconSize, CuArray(senseMaps); slice = 1, params...)
        weights = CuArray(_mrireco_unweighted(acq, reconSize)[1])
        W = MRIReco.WeightingOp(CMP_CTYPE; weights, rep = size(senseMaps, ndims(senseMaps)))
        return MRIReco.normalOperator(∘(W, E[1]); MRIReco.normalOpParams(CuArray)...)
    end
    E = MRIReco.encodingOps_parallel(acq, reconSize, senseMaps; slice = 1)
    W = MRIReco.WeightingOp(CMP_CTYPE; weights = _mrireco_unweighted(acq, reconSize)[1], rep = size(senseMaps, ndims(senseMaps)))
    return MRIReco.normalOperator(∘(W, E[1]))
end

"""
    _mrireco_frame_wavelet(reconSize) -> operator

The transform of MRIReco's `"Wavelet"` `SparseOp` (`LinearOperatorCollection.WaveletOp`: `db2`, every
level) for one frame, without its scratch arrays. `reconstruction_multiCoilMultiEcho` repeats the one
operator it is given for every contrast in a `DiagOp`, whose blocks run as parallel tasks on views,
and `WaveletOp` routes a view through `tmp`/`tmpRes` arrays it owns: the frames then overwrite each
other's coefficients. Measured on the Cartesian cine at 16 threads, NRMSE 1.2-1.3 against 0.16 at one
thread. This one allocates per application instead, which also keeps it correct on a GPU run, where
the coefficients are computed on the host as `WaveletOp` computes them.
"""
function _mrireco_frame_wavelet(reconSize)
    WL = MRIReco.MRIOperators.Wavelets
    wt = WL.wavelet(WL.WT.db2)
    n = prod(reconSize)
    fwd! = (res, x) -> copyto!(res, vec(WL.dwt(reshape(Array(x), reconSize), wt)))
    adj! = (res, x) -> copyto!(res, vec(WL.idwt(reshape(Array(x), reconSize), wt)))
    return MRIReco.MRIOperators.LinearOperators.LinearOperator(
        CMP_CTYPE, n, n, false, false, fwd!, nothing, adj!; S = MRIRECO_STORAGE,
    )
end

"""
    _mrireco_multiecho_normal_operator(acq, senseMaps, reconSize) -> AHA

The normal operator of the joint system of all contrasts that `reconstruction_multiCoilMultiEcho`
builds internally (`IterativeReconstruction.jl:297-326`), for the step-size estimate of a cine
FISTA row; built outside the timed region for the reason `_mrireco_normal_operator` gives.
"""
function _mrireco_multiecho_normal_operator(acq, senseMaps, reconSize)
    nc = size(senseMaps, ndims(senseMaps))
    array_type = ON_GPU ? CuArray : Array
    params = ON_GPU ? MRIReco.getEncodingOperatorParams(; arrayType = CuArray, S = MRIRECO_STORAGE) :
        MRIReco.getEncodingOperatorParams()
    E = MRIReco.encodingOp_multiEcho_parallel(acq, reconSize, array_type(senseMaps); slice = 1, params...)
    weights = array_type(vcat(_mrireco_unweighted(acq, reconSize)...))
    W = MRIReco.WeightingOp(CMP_CTYPE; weights, rep = nc)
    return MRIReco.normalOperator(∘(W, E); MRIReco.normalOpParams(array_type)...)
end

"""
    mrireco(method, mkacq, smaps, reconSize; λ, iterations, ρ) -> (time_ms, image)

A static (2D or 3D) reconstruction of the acquisition `mkacq()` builds, with maps `smaps`
(`(x, y, [z,] coil)`). `method ∈ (:cgsense, :atv, :wavelet, :nuclear, :llr)`. TGV / temporal-TV are
unsupported (throw). The acquisition is built inside the timed region, as `reconstruction`'s input.
Runs with `vary_rho = :none`, `iterationsCG = CMP_CG_ITERS` and zero tolerances so the full
iteration budget is spent (`RegularizedLeastSquares.filterKwargs` drops the keys a given solver
does not accept, so the same kwargs are safe for CGNR / ADMM / FISTA).

`ρ = nothing` for `:wavelet`, the one FISTA path, means *estimate the step size*:
`0.95 / power_iterations(AHA)`, FISTA's own constructor default, computed inside the timed region
because that is where Ristretto's equivalent `estimate_opnorm` is charged. See `CMP_FISTA_RHO_MRIRECO`
for why it is not passed as a constant. For the ADMM rows `ρ` is a fixed penalty, not a step
size: the case's calibrated one (`load_rho`) or `CMP_RHO`, so nothing is estimated there.
"""
function mrireco(
        method::Symbol, mkacq, smaps, reconSize; λ = 0.0, iterations = 10,
        ρ::Union{Real, Nothing} = method === :wavelet ? nothing : CMP_RHO
    )
    # `regTrafo` stays `opEye` for everything except TV — see the TV branch.
    reg, solver, sparse, regTrafo = if method === :cgsense
        (L2Regularization(0.0), MR_CGNR, nothing, nothing)
    elseif method === :atv
        # RegularizedLeastSquares' TV is anisotropic in every form: `L1Regularization` of
        # `GradientOp`, and `TVRegularization`, whose dual projection clips each difference on its
        # own (`tv_restrictMagnitude!`). `L21Regularization` groups `x[i:n:end]` of the stacked
        # differences, which are not the differences of one pixel, so isotropic TV has no row.
        #
        # RegularizedLeastSquares' own `ADMM` docstring (`src/ADMM.jl:74`) is explicit: "for a TV
        # penalty, you should NOT set `reg=TVRegularization`, but instead use
        # `reg=L1Regularization(λ), regTrafo=GradientOp(...)`". Passing `TVRegularization` as `reg`
        # leaves `regTrafo = opEye`, so the gradient never enters the ADMM splitting and the prox is
        # instead a nested 10-iteration fast-gradient-projection dual solve (`ProxTV.jl:39`; its
        # docstring wrongly says 20). That prox is inexact, which both slows convergence and caps
        # the reachable accuracy: it plateaus at NRMSE 0.0043 where the documented splitting reaches
        # 0.0027. The documented form is also the same splitting Ristretto, BART and SigPy use, so this is
        # what makes the comparison apples-to-apples.
        (
            L1Regularization(λ), MR_ADMM, nothing,
            RLS.GradientOp(CMP_CTYPE; shape = reconSize, dims = 1:length(reconSize), S = MRIRECO_STORAGE),
        )
    elseif method === :wavelet
        # `rho` is FISTA's step size here, not a penalty — see `CMP_FISTA_RHO_MRIRECO`.
        (L1Regularization(λ), MR_FISTA, "Wavelet", nothing)
    elseif method === :nuclear
        (NuclearRegularization(λ), MR_ADMM, nothing, nothing)
    elseif method === :llr
        (LLRRegularization(λ; shape = reconSize, blockSize = (8, 8), randshift = false), MR_ADMM, nothing, nothing)
    else
        error("MRIReco has no $method")
    end
    senseMaps = _mrireco_maps(smaps, reconSize)
    # A separate `AcquisitionData` on purpose: the timed closure builds its own (as every other
    # row does), so this one costs the row nothing.
    AHA = ρ === nothing ? _mrireco_normal_operator(mkacq(), senseMaps, reconSize) : nothing
    t, _, img = time_reconstruction() do
        rp = Dict{Symbol, Any}(
            :reco => "multiCoil", :reconSize => reconSize, :senseMaps => senseMaps,
            :solver => solver, :reg => reg, :iterations => iterations,
            :rho => AHA === nothing ? ρ : 0.95 / RLS.power_iterations(AHA),
            :vary_rho => :none, :iterationsCG => CMP_CG_ITERS,
            :absTol => 0.0, :relTol => 0.0, :tolInner => CMP_TOL_INNER, pairs(MRIRECO_UNWEIGHTED)...,
            pairs(MRIRECO_DEVICE)...,
        )
        sparse !== nothing && (rp[:sparseTrafo] = sparse)
        regTrafo !== nothing && (rp[:regTrafo] = regTrafo)
        with_mrireco_blas() do
            MRIReco.reconstruction(mkacq(), rp)
        end
    end
    return t * 1000, _mrireco_image(img, reconSize)
end

"""
    mrireco_dynamic(method, acq, smaps3, reconSize, nt; λ, iterations, ρ) -> (time_ms, image)

Dynamic (2D+t) reconstruction with MRIReco of `acq`, a cine with its `nt` frames as echoes
(`_mrireco_cine_acq` or `_mrireco_nc_acq`). `method ∈ (:adjoint, :gridding, :cgsense, :lowrank,
:llr, :wavelet)`: the first two are the `direct` reconstruction of every frame with the conjugate-sensitivity
combination (see `mrireco_direct`), CG-SENSE is CGNR on the joint system of all frames, as Ristretto and
BART solve it. Returns `(nx, ny, nt)`.

The frames are handed to MRIReco as **contrasts (echoes)**, not repetitions, and the solve goes
through `reco = "multiCoilMultiEcho"` — `reconstruction_multiCoil` loops over repetitions and slices
and solves each independently (`IterativeReconstruction.jl:54`), which would decouple the frames and
make a temporal prior meaningless, while `reconstruction_multiCoilMultiEcho` builds one system over
all contrasts (`:273`) and applies the regularizer to the stacked volume. That is what Ristretto's
`LowRank` / `LocallyLowRank` do, so the two are comparable.

`RegularizedLeastSquares` needs the volume shape spelled out, since the prox reshapes a flat vector:
`NuclearRegularization` takes `svtShape = (prod(reconSize), n_frames)` — the Casorati matrix, i.e.
Ristretto's global `LowRank` — and `LLRRegularization` takes the *spatial* `shape = reconSize` with
`blockSize = (8, 8)`. Its prox reshapes the vector to `(shape..., K)` and thresholds the singular
values of each block's `(64, K)` Casorati matrix, so the frames must be the trailing `K`: given
`shape = (nx, ny, n_frames)` and `blockSize = (8, 8, n_frames)`, `K = 1` and
each block is a single `64·n_frames` vector whose "SVT" merely shrinks its norm — a group-sparsity
penalty, which measured 2.6× Ristretto's NRMSE on the Cartesian cine. `randshift = false` tiles the blocks
at fixed positions, as Ristretto's `LocallyLowRank` and BART's `-n` do; the default shifts them randomly
every iteration, a different objective.

L1-wavelet is FISTA with a wavelet `sparseTrafo`, which `reconstruction_multiCoilMultiEcho` applies
to each contrast on its own, i.e. the spatial wavelet of each frame, the transform of the other
toolkits' cine wavelet rows. The transform is `_mrireco_frame_wavelet`, not the `"Wavelet"` named
`SparseOp`: see there for why. Its step is estimated as `mrireco`'s is, from the normal operator of
the joint system (`_mrireco_multiecho_normal_operator`).

**Temporal TV is not reachable through this API and therefore has no MRIReco row.** Not for lack of
a prox — `L1Regularization` + a `GradientOp` along the time axis is the right formulation, and it is
what MRIReco's own TV path uses spatially — but `reconstruction_multiCoilMultiEcho` wraps whatever
`regTrafo` it is given in `DiagOp(repeat([trafo], numContr)...)` (`IterativeReconstruction.jl:304`),
i.e. it applies the transform *per contrast*. A per-frame block-diagonal transform cannot couple
frames, so a time-difference operator over the `(nx, ny, n_frames)` volume simply does not fit and
throws `LinearOperatorException("shape mismatch")`.
"""
function mrireco_dynamic(
        method::Symbol, acq, smaps3, reconSize, nt; λ = 0.0, iterations = 10, ρ = CMP_RHO
    )
    method in (:adjoint, :gridding) && return mrireco_direct(acq, smaps3, reconSize; frames = nt)
    solver, reg = if method === :cgsense
        MR_CGNR, L2Regularization(0.0)
    elseif method === :lowrank
        MR_ADMM, RLS.NuclearRegularization(λ; svtShape = (prod(reconSize), nt))
    elseif method === :llr
        MR_ADMM, RLS.LLRRegularization(λ; shape = reconSize, blockSize = (8, 8), randshift = false)
    elseif method === :wavelet
        MR_FISTA, L1Regularization(λ)
    else
        error("MRIReco has no dynamic $method here (see the docstring on temporal TV)")
    end
    senseMaps = _mrireco_maps(smaps3, reconSize)
    # FISTA's step is estimated inside the timed region, as in `mrireco`.
    AHA = method === :wavelet ? _mrireco_multiecho_normal_operator(acq, senseMaps, reconSize) : nothing
    t, _, img = time_reconstruction() do
        rp = Dict{Symbol, Any}(
            :reco => "multiCoilMultiEcho", :reconSize => reconSize, :senseMaps => senseMaps,
            :solver => solver, :reg => reg, :iterations => iterations,
            :rho => AHA === nothing ? ρ : 0.95 / RLS.power_iterations(AHA),
            :vary_rho => :none, :iterationsCG => CMP_CG_ITERS,
            :absTol => 0.0, :relTol => 0.0, :tolInner => CMP_TOL_INNER, pairs(MRIRECO_UNWEIGHTED)...,
            pairs(MRIRECO_DEVICE)...,
        )
        method === :wavelet && (rp[:sparseTrafo] = _mrireco_frame_wavelet(reconSize))
        with_mrireco_blas() do
            MRIReco.reconstruction(acq, rp)
        end
    end
    return t * 1000, _mrireco_image(img, reconSize, nt)
end

# ---------------------------------------------------------------- MRIReco

# The whole row under MRIReco's threading, so the plans the FISTA step estimate builds outside the
# timed region get `MRIRECO_FFTW_THREADS` too (see there).
mrireco_run(c::BenchCase, m::Symbol; λ, maxit, ρ = CMP_RHO) = with_mrireco_blas(() -> _mrireco_run(c, m; λ, maxit, ρ))

function _mrireco_run(c::BenchCase, m::Symbol; λ, maxit, ρ)
    if c.family === :cine
        acq = c.trajectory === :cartesian ? _mrireco_cine_acq(cine_stack(c)) : _mrireco_nc_acq(c)
        return mrireco_dynamic(m, acq, c.smaps, c.image_size, size(c.reference, 3); λ, iterations = maxit, ρ)
    end
    # The FISTA row's `ρ` is its step size, estimated when `nothing` (see `mrireco`).
    ρm = m === :wavelet ? nothing : ρ
    if c.trajectory === :noncartesian
        m === :gridding && return mrireco_direct(_mrireco_nc_acq(c), c.smaps, c.image_size)
        return mrireco(m, () -> _mrireco_nc_acq(c), c.smaps, c.image_size; λ, iterations = maxit, ρ = ρm)
    end
    f = function (k, s)
        m === :adjoint && return mrireco_direct(_mrireco_acq(k), s, c.image_size)
        return mrireco(m, () -> _mrireco_acq(k), s, c.image_size; λ, iterations = maxit, ρ = ρm)
    end
    c.family === :multislice && return per_slice(f, c)
    return f(c.kspace, c.family === :volume ? c.smaps : cart_maps(c))
end

"""
    mrireco_direct(acq, smaps, reconSize; frames = 1) -> (time_ms, image)

MRIReco's `direct` reconstruction (per-coil images) followed by the conjugate-sensitivity coil
combination, inside the timed region: Ristretto's direct row includes the sensitivity adjoint. On a
non-Cartesian `acq` this is the gridding row, and `direct` applies MRIReco's own density
compensation rather than the case's ramp DCF. `frames > 1` is a cine with its frames as echoes,
returned as `(reconSize..., frames)`.
"""
function mrireco_direct(acq, smaps, reconSize; frames::Int = 1)
    nc = size(smaps, ndims(smaps))
    s = CMP_CTYPE.(smaps)
    rp = Dict{Symbol, Any}(:reco => "direct", :reconSize => reconSize, :senseMaps => _mrireco_maps(s, reconSize), pairs(MRIRECO_DEVICE)...)
    # `direct` returns `(x, y, z or slice, echo, coil, rep)`; the maps broadcast over the frames.
    sb = reshape(s, reconSize..., 1, nc)
    t, _, x = time_reconstruction() do
        imgs = with_mrireco_blas(() -> MRIReco.reconstruction(acq, rp))
        dropdims(sum(reshape(Array(imgs), reconSize..., frames, nc) .* conj.(sb); dims = length(reconSize) + 2); dims = length(reconSize) + 2)
    end
    x = frames == 1 ? reshape(x, reconSize) : x
    return t * 1000, Array{ComplexF64}(x)
end
