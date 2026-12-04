# Regret of data-scaling rules at one global λ, from the curves sweep.jl and real_sweep.jl record.
#
#   julia --project=benchmark/comparison benchmark/scaling_study/scaling_analysis.jl [<file.jsonl> ...]
#       [--beta=1] [--metric=indep_fg] [--excess] [--search] [--sigma=noise_nz] [--pairs=1:0,2:0]
#
# Every row holds one NRMSE(λ) curve measured under QuantileScaling(0.99) and the factor each rule
# of `ProbeScaling` gives on the same data. For a penalty of degree 1 the curve under rule `r` is the
# measured one shifted by log10(s_q99 / s_r) along log10 λ. For each method and rule this script
# finds the one λ (in the rule's units) that minimises the mean regret over all rows, the regret of a
# row being NRMSE(λ) / min NRMSE - 1, and prints that mean and the worst row's regret.
#
# Each rule is also reported with a sampling-density correction: the scale divided by
# (M / (N · coils))^β, where M is the number of nonzero k-space samples, N the voxel count and β
# `--beta`. For Cartesian data M / (N · coils) is 1 / R.
#
# `--metric` picks one of the curves a real_sweep.jl row records (rows without it use their
# primary curve). `--excess` scores the error a reconstruction can remove: for a row with an
# independent reference it subtracts the reference's own noise, `floor / (nothers + 1)` in squared
# NRMSE, where `floor` is the squared NRMSE between the two references and `nothers` the number of
# repetitions averaged into the independent one (exact when the repetitions differ by noise alone).
# `--search` fits the family s = T^(1 - a) · σ^a · (M / (N · coils))^(-b), with T the maximum
# magnitude of the adjoint image and σ the noise level `--sigma` names (`noise_nz`, from the adjoint
# image, or `noise_kimg`, the noise of the outer k-space samples carried into the adjoint image), over a grid of (a, b), and reports the best
# pair per method with its regret when each dataset is left out of the fit.

using JSON, Printf, Statistics

const ARGD = Dict(split(a[3:end], "="; limit = 2)[1] => (occursin("=", a) ? split(a, "="; limit = 2)[2] : "1") for a in ARGS if startswith(a, "--"))
const FILES = let f = filter(a -> !startswith(a, "--"), ARGS)
    isempty(f) ? [joinpath(@__DIR__, "results", "sweeps.jsonl")] : f
end
const BETA = parse(Float64, get(ARGD, "beta", "1"))
const METRIC = get(ARGD, "metric", "")
const EXCESS = haskey(ARGD, "excess")
const SIGMA = get(ARGD, "sigma", "noise_nz")
# Members of the family to report besides the best one, as `--pairs=a:b,a:b`.
const PAIRS = [Tuple(parse.(Float64, split(p, ":"))) for p in split(get(ARGD, "pairs", "1:0,2:0"), ",")]
const RULE_NAMES = ["q90", "q95", "q99", "q999", "max", "bart", "std", "noise_nz", "noise_kimg"]

coils_of(row) = Float64(get(row["scales"], "coils", get(row["config"], "coils", 8)))
density(row) = row["scales"]["nksp"] / (row["scales"]["nvox"] * coils_of(row))
group(row) = haskey(row, "dataset") ? row["dataset"] : "synthetic_" * row["config"]["kind"]

function raw_curve(row)
    METRIC != "" && haskey(row, "curves") && haskey(row["curves"], METRIC) && return row["curves"][METRIC]
    return row["curve"]
end

# Curve points as (log10 λ, error), sorted.
function points(row)
    pts = sort!([(log10(p[1]), Float64(p[2])) for p in raw_curve(row)])
    EXCESS || return pts
    fl = get(row, "floor", nothing)
    fl === nothing && return pts
    scope = endswith(METRIC, "_all") ? "all" : "fg"
    f = fl[scope] / (row["nothers"] + 1)
    return [(L, sqrt(max(e^2 - f, 0.0))) for (L, e) in pts]
end

# Linear interpolation inside the measured range, `nothing` outside it.
function interp(pts, L)
    (L < pts[1][1] || L > pts[end][1]) && return nothing
    i = findfirst(p -> p[1] >= L, pts)
    i == 1 && return pts[1][2]
    (x0, y0), (x1, y1) = pts[i - 1], pts[i]
    return y0 + (L - x0) / (x1 - x0) * (y1 - y0)
end

"""
    regret(rows, scale; at = nothing) -> (; L, mean, worst)

Shift every row's curve into the units of `scale(row)` and scan one global log10 λ, keeping the one
with the lowest mean regret among those inside every curve's measured range (all `NaN` when the
shifted curves share no range). With `at`, the regret at that log10 λ instead.
"""
function regret(rows, scale; at = nothing)
    curves = [(sh = log10(r["scales"]["q99"] / scale(r)); [(L + sh, e) for (L, e) in points(r)]) for r in rows]
    emin = [minimum(last, c) for c in curves]
    lo, hi = maximum(c[1][1] for c in curves), minimum(c[end][1] for c in curves)
    best = (L = NaN, mean = NaN, worst = NaN)
    for L in (at === nothing ? (lo:0.01:hi) : (at:at))
        lo <= L <= hi || continue
        reg = [interp(c, L) / m - 1 for (c, m) in zip(curves, emin)]
        (isnan(best.mean) || mean(reg) < best.mean) && (best = (; L, mean = mean(reg), worst = maximum(reg)))
    end
    return best
end

# `noise_kimg`: the k-space noise level carried into the adjoint image.
rule_scale(r, rule) = rule == "noise_kimg" ? r["scales"]["noise_k"] * r["scales"]["adj_gain"] : r["scales"][rule]
sigma(r) = rule_scale(r, SIGMA)
family(a, b) = r -> r["scales"]["max"]^(1 - a) * sigma(r)^a / density(r)^b

rows = [JSON.parse(l) for f in FILES for l in eachline(f) if !isempty(strip(l))]
for method in unique(r["method"] for r in rows)
    sel = filter(r -> r["method"] == method, rows)
    @printf("%s: %d curves\n", method, length(sel))
    @printf("  %-10s %16s %22s\n", "rule", "mean / worst", "density-corrected")
    for rule in RULE_NAMES
        all(r -> rule_scale(r, rule) > 0, sel) || continue
        a = regret(sel, r -> rule_scale(r, rule))
        b = regret(sel, r -> rule_scale(r, rule) / density(r)^BETA)
        @printf("  %-10s %6.1f%% / %6.1f%%   %6.1f%% / %6.1f%%\n", rule, 100a.mean, 100a.worst, 100b.mean, 100b.worst)
    end
    haskey(ARGD, "search") || continue
    all(r -> sigma(r) > 0, sel) || continue
    grid = vec([(a, b) for a in -0.5:0.25:3.0, b in -1.0:0.25:2.0])
    fits = [(ab, regret(sel, family(ab...))) for ab in grid]
    filter!(f -> !isnan(f[2].mean), fits)
    (a, b), best = fits[argmin([f[2].mean for f in fits])]
    @printf("  family T^(1-a) σ^a dens^-b: best a = %.2f, b = %.2f: %.1f%% / %.1f%%\n", a, b, 100best.mean, 100best.worst)
    for (fa, fb) in PAIRS
        f = regret(sel, family(fa, fb))
        @printf("    a = %.2f, b = %.2f: %.1f%% / %.1f%% at log10 λ = %.2f\n", fa, fb, 100f.mean, 100f.worst, f.L)
    end
    # The same global λ, scored on the synthetic and the real rows apart.
    for (cls, keep) in (("synthetic", r -> !haskey(r, "dataset")), ("real", r -> haskey(r, "dataset")))
        part = filter(keep, sel)
        (isempty(part) || length(part) == length(sel)) && continue
        f = regret(part, family(a, b); at = best.L)
        q = regret(part, r -> r["scales"]["q99"]; at = regret(sel, r -> r["scales"]["q99"]).L)
        @printf("    %-10s at the joint λ: %6.1f%% / %6.1f%%   (q99 at its joint λ: %6.1f%% / %6.1f%%)\n", cls, 100f.mean, 100f.worst, 100q.mean, 100q.worst)
    end
    # Leave one group out: fit (a, b) and λ on the rest, score the left-out rows at that λ.
    for g in unique(group.(sel))
        train, test = filter(r -> group(r) != g, sel), filter(r -> group(r) == g, sel)
        tf = [(ab, regret(train, family(ab...))) for ab in grid]
        filter!(f -> !isnan(f[2].mean), tf)
        (ta, tb), tbest = tf[argmin([f[2].mean for f in tf])]
        held = regret(test, family(ta, tb); at = tbest.L)
        q = regret(test, r -> r["scales"]["q99"]; at = regret(train, r -> r["scales"]["q99"]).L)
        @printf("    without %-28s a = %5.2f, b = %5.2f: held-out %6.1f%% / %6.1f%%   (q99: %6.1f%% / %6.1f%%)\n", g, ta, tb, 100held.mean, 100held.worst, 100q.mean, 100q.worst)
    end
end
