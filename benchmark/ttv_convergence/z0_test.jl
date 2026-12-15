# Temporal TV (ADMM) on the real Cartesian cine with Ristretto: image NRMSE after k iterations
# with ADMM's default initial split z₀ = B x₀ and with z₀ = 0, at several multiples of the
# calibrated ρ. The z₀ = 0 variant redefines the vendored `prepare_initial_duals` in this process.
#
#   julia --project=benchmark/comparison -t 1 benchmark/ttv_convergence/z0_test.jl
append!(empty!(ARGS), [get(ENV, "TTV_DEVICE", "--device=cuda"), "--threads=1", "--data=real", "--cases=real_cine_multichannel_cartesian"])
const OUT = get(ENV, "TTV_OUT", "ttv_z0.tsv")
const S = joinpath(@__DIR__, "..", "comparison", "scripts")
include(joinpath(S, "_setup.jl")); include(joinpath(S, "_toolkits.jl")); include(joinpath(S, "_methods.jl"))
WARMUP[] = 0
c = get_case("real_cine_multichannel_cartesian")
m = :ttv
target = load_race_target(c, m, NaN)
λr = load_lambda(c, m, "Ristretto", default_lambda(c, m)); ρr = something(load_rho(c, m, "Ristretto"), admm_rho(c))
run_ristretto(ρ, k) = parent(ristretto_reconstructor(c, m; λ = λr, rho = ρ, maxit = k, device = RISTRETTO_DEVICE)())
const PA = Ristretto.ProximalAlgorithms
const default_duals = PA.prepare_initial_duals
function sweep(io, variant)
    for f in (0.1, 0.316, 1.0), k in 1:20
        e = case_error(c, m, run_ristretto(f * ρr, k))
        println(io, join((variant, f, k, e, target), '\t')); flush(io)
    end
end
open(OUT, "w") do io
    println(io, "z0\trho_factor\titerations\tnrmse\ttarget")
    sweep(io, "Bx0")
    @eval PA function prepare_initial_duals(::Val{N}, B, x0, y0::Nothing, z0::Nothing) where {N}
        y = ntuple(i -> fill!(allocate_output(B[i], x0), 0), N)
        z = ntuple(i -> fill!(allocate_output(B[i], x0), 0), N)
        return y, z
    end
    Base.invokelatest(sweep, io, "zero")
end
