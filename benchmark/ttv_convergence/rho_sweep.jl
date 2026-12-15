# Temporal TV (ADMM) on the real Cartesian cine: image NRMSE after k = 1:KMAX iterations for
# Ristretto and SigPy over a grid of ADMM penalties ρ, through the comparison harness, plus the
# time of a fixed number of iterations after a warm-up. The ρ grid is the calibrated ρ of each
# toolkit times 10^(-2:0.5:2); Ristretto's ρ is relative to ‖𝒜‖², SigPy's absolute.
#
#   julia --project=benchmark/comparison -t 1 benchmark/ttv_convergence/rho_sweep.jl <out.tsv>
append!(empty!(ARGS), ["--device=cuda", "--threads=1", "--data=real", "--cases=real_cine_multichannel_cartesian"])
const OUT = get(ENV, "TTV_OUT", "ttv_rho_sweep.tsv")
const S = joinpath(@__DIR__, "..", "comparison", "scripts")
include(joinpath(S, "_setup.jl")); include(joinpath(S, "_toolkits.jl")); include(joinpath(S, "_methods.jl"))

const KMAX = parse(Int, get(ENV, "TTV_KMAX", "20"))
const FACTORS = 10.0 .^ (-2:0.5:2)
c = get_case("real_cine_multichannel_cartesian")
m = :ttv
target = load_race_target(c, m, NaN)
λr = load_lambda(c, m, "Ristretto", default_lambda(c, m)); ρr = something(load_rho(c, m, "Ristretto"), admm_rho(c))
λs = load_lambda(c, m, "SigPy", default_lambda(c, m)); ρs = something(load_rho(c, m, "SigPy"), CMP_RHO)
@info "Temporal TV" target λr ρr λs ρs

run_ristretto(ρ, k) = parent(ristretto_reconstructor(c, m; λ = λr, rho = ρ, maxit = k, device = RISTRETTO_DEVICE)())
run_sigpy(ρ, k) = last(toolkit_run(:sigpy, c, m; λ = λs, ρ, maxit = k, runs = 1))

open(OUT, "w") do io
    println(io, "toolkit\trho_factor\trho\titerations\tnrmse\ttarget")
    for (name, ρ0, run) in (("Ristretto", ρr, run_ristretto), ("SigPy", ρs, run_sigpy)), f in FACTORS, k in 1:KMAX
        WARMUP[] = 0
        e = try
            case_error(c, m, run(f * ρ0, k))
        catch err
            @warn "$name ρ=$(f * ρ0) k=$k failed" exception = err
            NaN
        end
        println(io, join((name, f, f * ρ0, k, e, target), '\t')); flush(io)
        release_device_memory()
    end
end

# Time of 20 iterations at the calibrated ρ, best of 3 after a warm-up, as the race times it.
WARMUP[] = 1
tr, _, _ = time_run(ristretto_reconstructor(c, m; λ = λr, rho = ρr, maxit = 20, device = RISTRETTO_DEVICE); runs = 3)
release_device_memory()
ts, _ = toolkit_run(:sigpy, c, m; λ = λs, ρ = ρs, maxit = 20, runs = 3)
open(OUT * ".timing", "w") do io
    println(io, "Ristretto\t20\t$(1000tr)")
    println(io, "SigPy\t20\t$(ts)")
end
