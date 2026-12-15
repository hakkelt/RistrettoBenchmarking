# Ristretto's ADMM rows (TV, anisotropic TV, TGV, low-rank, locally low-rank, temporal TV) on
# every calibrated case: image NRMSE after k iterations at the calibrated λ and ρ, for three
# initial splits of the vendored ADMM:
#
#   Bx0   zᵢ = Bᵢ x₀                    (the vendored default at Ristretto 1df061ef)
#   zero  zᵢ = 0
#   prox  zᵢ = prox_{gᵢ/ρᵢ}(Bᵢ x₀)       (the vendored default from Ristretto PR #31 on)
#
# with the default warm start x₀ (the scaled adjoint) and uᵢ = 0. The split is chosen by
# redefining the vendored `ADMMState` in this process.
#
#   julia --project=benchmark/comparison -t 1 benchmark/ttv_convergence/z0_all.jl
#
# Environment: Z0_DEVICE (default --device=cuda), Z0_OUT (default z0_all.tsv),
# Z0_CASES (comma-separated case ids; default all calibrated cases).
append!(empty!(ARGS), [get(ENV, "Z0_DEVICE", "--device=cuda"), "--threads=1", "--data=all"])
const OUT = get(ENV, "Z0_OUT", "z0_all.tsv")
const S = joinpath(@__DIR__, "..", "comparison", "scripts")
include(joinpath(S, "_setup.jl")); include(joinpath(S, "_toolkits.jl")); include(joinpath(S, "_methods.jl"))
WARMUP[] = 0

const PA = Ristretto.ProximalAlgorithms
const Z0MODE = Ref(:Bx0)
@eval PA function ADMMState(iter::ADMMIteration{R,Tx}) where {R,Tx}
    n_reg = length(iter.g)
    cg_state = get_cg_state(iter)
    cg_operator = get_cg_operator(iter)
    x = cg_state.x
    u = copy.(iter.y0)
    z = copy.(iter.z0)
    mode = $(Z0MODE)[]
    for i in 1:n_reg
        if mode === :zero
            fill!(z[i], 0)
        elseif mode === :prox
            prox!(z[i], iter.g[i], copy(z[i]), 1 / iter.penalty_sequence.rho[i])
        end
    end
    z_old = similar.(z)
    sᵏ = ntuple(_ -> similar(x), n_reg)
    tempˣ = ntuple(_ -> similar(x), n_reg)
    rᵏ = similar.(u)
    Bx = similar.(u)
    Δx_norm = zero(R)
    rᵏ_norm = Vector{R}(undef, n_reg)
    sᵏ_norm = Vector{R}(undef, n_reg)
    ϵᵖʳⁱ = Vector{R}(undef, n_reg)
    ϵᵈᵘᵃ = Vector{R}(undef, n_reg)
    return ADMMState(x, u, z, z_old, rᵏ, sᵏ, tempˣ, Bx, Δx_norm, rᵏ_norm, sᵏ_norm, ϵᵖʳⁱ, ϵᵈᵘᵃ, cg_state, cg_operator, 0)
end

const KS = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20)
const ADMM_ROWS = (:tv, :atv, :tgv, :lowrank, :llr, :ttv)

function rows()
    ids = haskey(ENV, "Z0_CASES") ? split(ENV["Z0_CASES"], ',') :
        [splitext(f)[1] for f in readdir(LAMBDA_DIR) if endswith(f, ".json")]
    out = Tuple{Any, Symbol}[]
    for id in ids, m in ADMM_ROWS
        c = get_case(String(id))
        load_rho(c, m, "Ristretto") === nothing && continue
        push!(out, (c, m))
    end
    return out
end

function sweep(io)
    for (c, m) in rows()
        target = load_race_target(c, m, NaN)
        λ = load_lambda(c, m, "Ristretto", default_lambda(c, m))
        ρ = load_rho(c, m, "Ristretto")
        for mode in (:Bx0, :zero, :prox), k in KS
            Z0MODE[] = mode
            e = try
                x = parent(ristretto_reconstructor(c, m; λ, rho = ρ, maxit = k, device = RISTRETTO_DEVICE)())
                case_error(c, m, x)
            catch err
                @warn "$(c.id) $m $mode k=$k failed" exception = err
                NaN
            end
            println(io, join((c.id, m, mode, ρ, k, e, target), '\t')); flush(io)
            release_device_memory()
        end
    end
end

open(OUT, "w") do io
    println(io, "case\tmethod\tz0\trho\titerations\tnrmse\ttarget")
    Base.invokelatest(sweep, io)
end
