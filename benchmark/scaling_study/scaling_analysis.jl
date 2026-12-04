# Regret of data-scaling rules at one global λ, from the curves sweep.jl and real_sweep.jl record.
#
#   julia --project=benchmark/comparison benchmark/scaling_study/scaling_analysis.jl [<file.jsonl> ...] [--beta=1]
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

using JSON, Printf, Statistics

const ARGD = Dict(split(a[3:end], "="; limit = 2)[1] => (occursin("=", a) ? split(a, "="; limit = 2)[2] : "1") for a in ARGS if startswith(a, "--"))
const FILES = let f = filter(a -> !startswith(a, "--"), ARGS)
    isempty(f) ? [joinpath(@__DIR__, "results", "sweeps.jsonl")] : f
end
const BETA = parse(Float64, get(ARGD, "beta", "1"))
const RULES = ["q90", "q95", "q99", "q999", "max", "bart", "std", "noise_nz", "ksnorm"]

coils_of(row) = Float64(get(row["scales"], "coils", get(row["config"], "coils", 8)))
density(row) = row["scales"]["nksp"] / (row["scales"]["nvox"] * coils_of(row))

# Curve points as (log10 λ, NRMSE), sorted.
points(row) = sort!([(log10(p[1]), p[2]) for p in row["curve"]])

# Linear interpolation inside the measured range, `nothing` outside it.
function interp(pts, L)
    (L < pts[1][1] || L > pts[end][1]) && return nothing
    i = findfirst(p -> p[1] >= L, pts)
    i == 1 && return pts[1][2]
    (x0, y0), (x1, y1) = pts[i - 1], pts[i]
    return y0 + (L - x0) / (x1 - x0) * (y1 - y0)
end

"""
    regret(rows, scale) -> (; L, mean, worst)

Shift every row's curve into the units of `scale(row)` and scan one global log10 λ, keeping the one
with the lowest mean regret among those inside every curve's measured range (all `NaN` when the
shifted curves share no range).
"""
function regret(rows, scale)
    curves = [(sh = log10(r["scales"]["q99"] / scale(r)); [(L + sh, e) for (L, e) in points(r)]) for r in rows]
    emin = [minimum(last, c) for c in curves]
    lo, hi = maximum(c[1][1] for c in curves), minimum(c[end][1] for c in curves)
    best = (L = NaN, mean = NaN, worst = NaN)
    for L in lo:0.01:hi
        reg = [interp(c, L) / m - 1 for (c, m) in zip(curves, emin)]
        (isnan(best.mean) || mean(reg) < best.mean) && (best = (; L, mean = mean(reg), worst = maximum(reg)))
    end
    return best
end

rows = [JSON.parse(l) for f in FILES for l in eachline(f) if !isempty(strip(l))]
for method in unique(r["method"] for r in rows)
    sel = filter(r -> r["method"] == method, rows)
    @printf("%s: %d curves\n", method, length(sel))
    @printf("  %-10s %16s %22s\n", "rule", "mean / worst", "density-corrected")
    for rule in RULES
        all(r -> haskey(r["scales"], rule) && r["scales"][rule] > 0, sel) || continue
        a = regret(sel, r -> r["scales"][rule])
        b = regret(sel, r -> r["scales"][rule] / density(r)^BETA)
        @printf("  %-10s %6.1f%% / %6.1f%%   %6.1f%% / %6.1f%%\n", rule, 100a.mean, 100a.worst, 100b.mean, 100b.worst)
    end
end
