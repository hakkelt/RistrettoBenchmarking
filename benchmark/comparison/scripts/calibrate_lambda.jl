# Per-case, per-toolkit λ and ADMM-penalty calibration for the matched-accuracy comparison.
#
#   julia --project=benchmark/comparison -t N benchmark/comparison/scripts/calibrate_lambda.jl --threads=N \
#       [--cases=...] [--data=...] [--frameworks=ristretto,bart,...] [--methods=tv,lowrank,...]
#
# For every catalog case (synthetic by default; `--cases=` narrows by case id or method label), every
# regularized method the case admits (`--methods=` narrows by method symbol), and every toolkit that
# `supports` it, sweep λ over a wide log grid, run the solver to (near) convergence (`IT_CAL` outer
# iterations), and record the case's error (`case_error`: NRMSE against the case's reference, or for a
# real non-Cartesian case the held-out k-space error). BART's regularisation weight is on a
# different internal scale than the others (it rescales the data internally), and the four TV
# functionals differ, so a common λ is meaningless; instead the target NRMSE is what Ristretto reaches at
# its own best λ, and every other toolkit's λ is the grid point whose converged NRMSE is closest to
# that.
#
# A row that runs a fixed-penalty ADMM (`uses_admm`) sweeps ρ as well, on a grid of decades
# (`RHO_DECADES`) around the toolkit's uncalibrated default: `admm_rho(c)` for Ristretto, whose ρ is
# relative to `‖𝒜‖²`, and `CMP_RHO` for the others, whose ρ is absolute in their own operator
# scaling. One number cannot mean the same thing to all of them, so each toolkit's λ is picked on
# the curve of the ρ at which it reaches its best NRMSE. The ρ its rows run with is then picked by
# speed (`race_rho`): the ρ that reaches the accuracy race's target at that λ in the fewest
# iterations, raced exactly as `run_accuracy_race.jl` runs the row (`--no-rho-race` skips this). Both grids grow past an edge
# that holds a toolkit's best point (`sweep_toolkit`), since one toolkit's optimum can lie far from
# another's. The grids step λ by 3-5× and ρ by 10×, wider than the dip of a sharp curve, so the best
# point is then refined by geometric midpoints over λ and ρ (`REFINE_STEP`) for every toolkit alike.
#
# `--frameworks=` selects the toolkits to (re)calibrate, by case-insensitive substring of their
# label, `ristretto` included; without it every toolkit runs. MRIReco runs in a process of its own
# (`_mrireco_jobs.jl`), one per grid pass of a curve (`mrireco_sweep`), and on the CPU only: a
# `--device=cuda` run leaves it out. The curves of the toolkits left out are read back from the
# case's existing file, so the target, the picks and `race_target` are always computed over every
# toolkit calibrated so far. A toolkit calibrated before Ristretto gets its best λ
# until Ristretto's curve arrives, since there is no target to match yet.
#
# Results go to `results/lambda/<case id>.json`, one file per case, which the sections read back
# through `load_lambda` and `load_rho`. A real case falls back to its synthetic analogue's file only
# until it has its own: λ does not transfer from the analogue (unit-RMS k-space normalisation does
# not make it), so `--data=real` calibrates the real cases themselves. Each file also records `race_target`:
# the worst toolkit's best NRMSE × `race_margin` (1.10, or 1.01 for a held-out case), the target `run_accuracy_race.jl` races to, reachable by
# every toolkit. The file is merged under a lock, so several processes may calibrate different
# toolkits or methods of one case at once.
#
# Noise is what makes λ > 0 optimal at all. On a noiseless phantom every regularizer is pure bias
# (NRMSE decreases monotonically as λ → 0 and CG-SENSE beats all of them), so there is no operating
# point to calibrate; every catalog case carries `RISTRETTO_BENCH_SNR_DB` noise for that reason.
#
# One case per process parallelises trivially: `benchmark/slurm/calibrate.sh` submits an array job.
# With `--device=cuda` (`benchmark/slurm/calibrate_gpu.sh`) every toolkit that runs on the GPU is
# swept there and the others are left out, as in the GPU sections; their curves stay as stored.
include(joinpath(@__DIR__, "_setup.jl"))
include(joinpath(@__DIR__, "_toolkits.jl"))
include(joinpath(@__DIR__, "_methods.jl"))
using FileWatching.Pidfile: mkpidlock, PidlockedError

const IT_CAL = parse(Int, get(ENV, "IT_CAL", "30"))   # above production's 20 — converged NRMSE(λ)
const NGRID = parse(Int, get(ENV, "NGRID", "8"))
const NGRID_HEAVY = parse(Int, get(ENV, "NGRID_HEAVY", "6"))
# Decades of the ρ grid around each toolkit's default, e.g. "-2,-1,0,1,2" = ρ₀ · 10^(-2:2).
const RHO_DECADES = parse.(Float64, split(get(ENV, "RHO_DECADES", "-2,-1,0,1,2"), ","))
# How many grid steps `sweep_toolkit` may add past either edge of each axis to reach an interior optimum.
const MAX_GRID_EXTENSIONS = parse(Int, get(ENV, "MAX_GRID_EXTENSIONS", "4"))
# `sweep_toolkit` adds the geometric midpoint between the best λ and each neighbour on its ρ while
# their ratio exceeds this, so every curve ends with its best λ resolved to within this factor.
const REFINE_STEP = parse(Float64, get(ENV, "REFINE_STEP", "1.6"))

"""
    LAMBDA_SHARD

`LAMBDA_SHARD=i/n` (`0 ≤ i < n`): measure only the λ points of the grid whose index is `i` modulo
`n`, with no grid extension, and add them to the stored curve as `--resume` does. `n` processes, one
per shard, then measure a toolkit's whole grid at once; one `--resume` run without a shard follows
and measures only the extensions an edge optimum still needs. `nothing` when unset.
"""
const LAMBDA_SHARD = let s = get(ENV, "LAMBDA_SHARD", "")
    isempty(s) ? nothing : Tuple(parse.(Int, split(s, "/")))
end

"""
    RESUME

`--resume`: reuse the points already stored in the case's file for the toolkits and methods being
calibrated, measuring only grid points it lacks (the extensions of a widened grid, say). Only a
file written at the same `IT_CAL` is reused. Off by default, since a stored point is stale once
the code or the case behind it changes.
"""
const RESUME = "--resume" in ARGS

"""
    calibrates(key) -> Bool

Whether toolkit `key` (`"Ristretto"`, `"BART"`, ...) is recalibrated in this run: every toolkit without
`--frameworks=`, otherwise those whose label a pattern is a substring of. Unlike the timing sections,
Ristretto can be left out here, and is then read back from the case's file like any other toolkit.
"""
function calibrates(tk::Symbol)
    tk === :ristretto && return FRAMEWORK_FILTER === nothing || any(p -> occursin(p, "ristretto"), FRAMEWORK_FILTER)
    tk === :mrireco && ON_GPU && return false
    return should_run_framework(framework_label(tk))
end

# Every sweep point is one untimed solve.
WARMUP[] = 0
RUNS[] = 1

"""
    grid_centre(method, toolkit, λc) -> Float64

The centre of a toolkit's λ grid. Every toolkit shares `λc` except where its *operating point*
differs enough that the shared decade is the wrong one — and one does.

MIRT's global low-rank row runs POGM at `proxgrad_budget(IT_CAL)` iterations (see that function),
where the other toolkits run ADMM. Early stopping is itself a regularizer, so a solver that runs
to convergence wants a larger λ than one stopped at 20 iterations: measured on the old 64² dynamic
phantom at the matched budget with a valid step size, the optimum was at λ ≈ 3–10, while the shared
grid stops at 0.316. On the shared grid its calibrated λ comes back pinned to that ceiling with a
flat curve: the sweep cannot see the optimum. This shifts MIRT's grid up to cover it.
"""
function grid_centre(method, toolkit, λc)
    (method === :lowrank && toolkit == "MIRT") && return 3.0
    return λc
end

"""
    rho_grid(c, method, tk) -> Vector

The ADMM penalties swept for toolkit `tk` on `method`: `RHO_DECADES` around its default for a row
that [`uses_admm`](@ref), `[nothing]` (the row has no ρ) otherwise.
"""
function rho_grid(c::BenchCase, method::Symbol, tk::Symbol)
    uses_admm(tk, c, method) || return Any[nothing]
    ρ₀ = tk === :ristretto ? admm_rho(c) : CMP_RHO
    return Any[ρ₀ * 10^d for d in RHO_DECADES]
end

function nrmse_at(c::BenchCase, method::Symbol, tk::Symbol, λ::Real, ρ)
    # A PDHG row runs as many iterations as its ADMM row applies the operator (`PDHG_ITERATIONS`).
    maxit = haskey(PDHG_METHODS, method) ? IT_CAL * CG_ITERATIONS : IT_CAL
    x = if tk === :ristretto
        parent(ristretto_reconstructor(c, method; λ, rho = something(ρ, admm_rho(c)), maxit, device = RISTRETTO_DEVICE)())
    elseif tk === :bart
        last(bart_run(c, method; λ, maxit, ρ = something(ρ, CMP_RHO)))
    else
        last(toolkit_run(tk, c, method; λ, ρ, maxit, runs = 1))
    end
    return case_error(c, method, x)
end

"""
    sweep(c, method) -> Dict(toolkit => [(λ, ρ, nrmse), ...])

The curves of the toolkits this run [`calibrates`](@ref); `ρ` is `nothing` for a row without one.
"""
function sweep(c::BenchCase, method::Symbol)
    λc = default_lambda(c, method)
    ngrid = c.heavy ? NGRID_HEAVY : NGRID
    curves = Dict{String, Vector{Tuple{Float64, Any, Float64}}}()
    tks = [tk for tk in (:ristretto, COMPETITORS...) if (tk === :ristretto || supports(tk, c, method)) && calibrates(tk)]
    for tk in tks
        key = tk === :ristretto ? "Ristretto" : toolkit_key(tk)
        centre = grid_centre(method, key, λc)
        λs = collect(10 .^ range(log10(centre) - 2, log10(centre) + 1.5; length = ngrid))
        LAMBDA_SHARD === nothing || (λs = λs[(LAMBDA_SHARD[1] + 1):LAMBDA_SHARD[2]:end])
        isempty(λs) && continue
        known = RESUME || LAMBDA_SHARD !== nothing ? stored_points(c, method, key) : Dict{Tuple{Float64, Any}, Float64}()
        checkpoint = pts -> write_calibration!(c, Dict{String, Any}(String(method) => Dict(key => pts)))
        curves[key] = sweep_toolkit(c, method, tk, key, λs, rho_grid(c, method, tk); known, checkpoint)
    end
    return curves
end

# The points of `key`'s stored curve for `method`, keyed by `(λ, ρ)`, when the case's file was
# written at this `IT_CAL`; empty otherwise.
function stored_points(c::BenchCase, method::Symbol, key)
    path = joinpath(LAMBDA_DIR, "$(c.id).json")
    out = Dict{Tuple{Float64, Any}, Float64}()
    isfile(path) || return out
    file = JSON.parsefile(path)
    get(get(file, "meta", Dict()), "iterations", nothing) == IT_CAL || return out
    pts = get(get(get(file, "sweeps", Dict()), String(method), Dict()), key, nothing)
    pts === nothing && return out
    for (λ, ρ, e) in _curve_from_json(pts)
        out[(λ, ρ === nothing ? nothing : Float64(ρ))] = e
    end
    return out
end

"""
    sweep_toolkit(c, method, tk, key, λs, ρs; known) -> [(λ, ρ, nrmse), ...]

One toolkit's curve over the grid `λs × ρs`, extended past whichever edge holds its best point.

The λ grid is shared across toolkits and centred on Ristretto's λ, but a toolkit that scales its
regularizer or its operator differently can have its optimum a decade or more away: BART's and
SigPy's radial TV optimum lay above the whole shared grid. So while the best point sits on the
largest or smallest λ (or ρ) swept, one more grid step is added in that direction for every ρ (or
every λ), up to `MAX_GRID_EXTENSIONS` times per axis; an optimum still on the edge after that is
logged. Then the best point is refined over λ and ρ: on each axis the nearest value measured is
measured at the best point's other coordinate, or the geometric midpoint towards it while the two
lie more than `REFINE_STEP` apart, until no new point is left. The curve returned holds every point
measured or known. `known` holds points measured earlier (see [`RESUME`](@ref)), which are not measured again.

`checkpoint(points)` is called with every point measured so far, known ones included, after each new
measurement, so a run cut short (a job's time limit) leaves its points in the case's file for
`--resume` to pick up.
"""
function sweep_toolkit(
        c::BenchCase, method::Symbol, tk::Symbol, key, λs, ρs;
        known = Dict{Tuple{Float64, Any}, Float64}(), checkpoint = _ -> nothing,
    )
    λs, ρs = copy(λs), copy(ρs)
    nrmse = Dict{Tuple{Float64, Any}, Float64}(known)
    function measure(λ, ρ)
        haskey(nrmse, (λ, ρ)) && return nrmse[(λ, ρ)]
        e = try
            nrmse_at(c, method, tk, λ, ρ)
        catch ex
            @warn "$key $(c.id) $method λ=$λ ρ=$ρ failed" exception = (ex, catch_backtrace())
            NaN
        end
        @info @sprintf("%-40s %-8s %-7s λ=%.4g  ρ=%-9s NRMSE=%.4f", c.id, method, key, λ, something(ρ, "-"), e)
        flush(stderr)
        nrmse[(λ, ρ)] = e
        checkpoint(sort!([(λ, ρ, e) for ((λ, ρ), e) in nrmse]; by = p -> (something(p[2], 0.0), p[1])))
        return e
    end
    function measure_all(pts)
        tk === :mrireco && mrireco_measure!(nrmse, c, method, pts, checkpoint)
        return [(λ, ρ, measure(λ, ρ)) for (λ, ρ) in pts]
    end
    curve() = measure_all([(λ, ρ) for ρ in ρs for λ in λs])
    # Pattern search around the best point: on each axis (λ, and ρ where the row has one), the
    # nearest value measured anywhere on the curve is measured at the best point's other coordinate,
    # or, while the two lie more than `REFINE_STEP` apart, the geometric midpoint between them.
    function refine()
        while true
            fin = [(λ, ρ, e) for ((λ, ρ), e) in nrmse if isfinite(e)]
            isempty(fin) && break
            bλ, bρ, _ = fin[argmin([p[3] for p in fin])]
            λaxis = sort!(unique(first.(keys(nrmse))))
            ρaxis = bρ === nothing ? Float64[] : sort!(unique(ρ for (_, ρ) in keys(nrmse) if ρ !== nothing))
            new = Tuple{Float64, Any}[]
            for (axis, b, at) in ((λaxis, bλ, x -> (x, bρ)), (ρaxis, bρ, x -> (bλ, x)))
                i = searchsortedfirst(axis, b)
                for j in (i - 1, i + 1)
                    checkbounds(Bool, axis, j) || continue
                    n = axis[j]
                    p = max(b, n) / min(b, n) > REFINE_STEP ? at(sqrt(b * n)) : at(n)
                    haskey(nrmse, p) || push!(new, p)
                end
            end
            isempty(new) && break
            measure_all(unique!(new))
        end
        return sort!([(λ, ρ, e) for ((λ, ρ), e) in nrmse]; by = p -> (something(p[2], 0.0), p[1]))
    end
    LAMBDA_SHARD === nothing || return curve()
    λstep = λs[2] / λs[1]
    ρstep = 10.0
    extended = Dict(:λ => 0, :ρ => 0)
    while true
        pts = curve()
        fin = [p for p in pts if isfinite(p[3])]
        isempty(fin) && return pts
        bλ, bρ, _ = fin[argmin([p[3] for p in fin])]
        grew = false
        if extended[:λ] < MAX_GRID_EXTENSIONS && (bλ == last(λs) || bλ == first(λs))
            bλ == last(λs) ? push!(λs, last(λs) * λstep) : pushfirst!(λs, first(λs) / λstep)
            extended[:λ] += 1
            grew = true
        end
        if bρ !== nothing && length(ρs) > 1 && extended[:ρ] < MAX_GRID_EXTENSIONS &&
                (bρ == last(ρs) || bρ == first(ρs))
            bρ == last(ρs) ? push!(ρs, last(ρs) * ρstep) : pushfirst!(ρs, first(ρs) / ρstep)
            extended[:ρ] += 1
            grew = true
        end
        if !grew
            (bλ == last(λs) || bλ == first(λs)) &&
                @warn "$key $(c.id) $method: best λ = $bλ is still at the edge of the grid" λs
            bρ !== nothing && length(ρs) > 1 && (bρ == last(ρs) || bρ == first(ρs)) &&
                @warn "$key $(c.id) $method: best ρ = $bρ is still at the edge of the grid" ρs
            return refine()
        end
    end
    return
end

# MRIReco's points of a grid pass that `nrmse` lacks, measured in one MRIReco process
# (`mrireco_sweep`) and added to `nrmse`.
function mrireco_measure!(nrmse, c::BenchCase, method::Symbol, pts, checkpoint)
    todo = unique(filter(p -> !haskey(nrmse, p), pts))
    isempty(todo) && return nothing
    maxit = haskey(PDHG_METHODS, method) ? IT_CAL * CG_ITERATIONS : IT_CAL
    errors = mrireco_sweep(c, method, todo; maxit)
    for ((λ, ρ), e) in zip(todo, errors)
        @info @sprintf("%-40s %-8s %-7s λ=%.4g  ρ=%-9s NRMSE=%.4f", c.id, method, "MRIReco", λ, something(ρ, "-"), e)
        nrmse[(λ, ρ)] = e
    end
    checkpoint(sort!([(λ, ρ, e) for ((λ, ρ), e) in nrmse]; by = p -> (something(p[2], 0.0), p[1])))
    return nothing
end

"""Best (lowest) finite NRMSE on a curve."""
best(curve) = minimum(e for (_, _, e) in curve if isfinite(e); init = Inf)

"""
The ρ of a curve's best point (`nothing` if the row has none): the slice of the curve the toolkit's λ
is picked on. The ρ its rows then run with is [`race_rho`](@ref)'s, where one was found.
"""
function best_rho(curve)
    fin = [(ρ, e) for (_, ρ, e) in curve if isfinite(e)]
    isempty(fin) && return nothing
    return fin[argmin(last.(fin))][1]
end

"""
λ on the best ρ's slice of `curve` whose NRMSE is closest to `target`, or that slice's best λ when
there is no target yet.
"""
function pick_lambda(curve, target)
    ρ = best_rho(curve)
    fin = [(λ, e) for (λ, r, e) in curve if isfinite(e) && isequal(r, ρ)]
    isempty(fin) && return NaN
    score = target === nothing ? last.(fin) : [abs(e - target) for (_, e) in fin]
    return fin[argmin(score)][1]
end

# Sweeps as stored: `[λ, ρ, nrmse]` with `ρ = null` for a row without one; a file from before ρ
# calibration holds `[λ, nrmse]`.
# A point whose solve failed or diverged has NRMSE `NaN`, stored as `null` (JSON has no NaN).
_nrmse_from_json(e) = e === nothing ? NaN : Float64(e)
_curve_from_json(pts) = [length(p) == 2 ? (Float64(p[1]), nothing, _nrmse_from_json(p[2])) : (Float64(p[1]), p[2], _nrmse_from_json(p[3])) for p in pts]
_curve_to_json(curve) = [[λ, ρ, e] for (λ, ρ, e) in curve]

# Non-finite numbers as `null`: a toolkit whose solve returns NaN at some λ must not stop the file
# from being written.
_json_finite(x::AbstractFloat) = isfinite(x) ? x : nothing
_json_finite(d::AbstractDict) = Dict(k => _json_finite(v) for (k, v) in d)
_json_finite(v::Union{AbstractVector, Tuple}) = map(_json_finite, v)
_json_finite(x) = x

"""
    with_lock(f, path)

Run `f()` holding the pidfile lock `path`. Processes on different nodes share the lock on a network
file system, where a file watcher does not see another node remove the lock file, so the lock is
polled once a second instead of waited on. A lock left by a killed process on another node counts
as stale after five times `stale_age` (FileWatching's rule for a pid it cannot check while the
holder refreshes the lock), five minutes here; a live holder refreshes it every `stale_age / 2`.

Clearing a stale lock is not atomic: two waiters that both find it stale can both take the lock.
A warning names a lock that has gone without a refresh for `stale_age`, so a merge that may have
overlapped another one shows in the log.
"""
function with_lock(f, path)
    lock = nothing
    warned = false
    while lock === nothing
        if !warned && isfile(path) && time() - mtime(path) > 60
            @warn "lock not refreshed for over 60 s; its holder may be dead and the lock may be cleared as stale" path
            warned = true
        end
        lock = try
            mkpidlock(path; stale_age = 60, wait = false)
        catch ex
            ex isa PidlockedError || rethrow()
            sleep(1)
            nothing
        end
    end
    try
        return f()
    finally
        close(lock)
    end
end

"""
    write_calibration!(c, fresh)

Merge `fresh` (`method => curves` from this run) into the case's file under a lock, then recompute
every derived field of each method touched from the merged curves of all toolkits.
"""
function write_calibration!(c::BenchCase, fresh::Dict{String, Any})
    path = joinpath(LAMBDA_DIR, "$(c.id).json")
    return with_lock(path * ".lock") do
        file = isfile(path) ? JSON.parsefile(path) : Dict{String, Any}()
        # The curves of one file all measure the same error, since the picks compare them.
        stored_metric = get(get(file, "meta", Dict()), "error_metric", haskey(file, "meta") ? "image NRMSE" : error_metric(c))
        stored_metric == error_metric(c) ||
            error("$path holds $stored_metric curves and this run measures $(error_metric(c)); move the file aside to calibrate afresh")
        for k in ("lambda", "rho", "target_nrmse", "race_target", "sweeps")
            haskey(file, k) || (file[k] = Dict{String, Any}())
        end
        # Under `--resume` a toolkit's fresh points are added to its stored ones rather than
        # replacing them, so processes that sweep disjoint parts of one toolkit's grid (one ρ decade
        # each, say) all keep their points.
        union = (RESUME || LAMBDA_SHARD !== nothing) && get(get(file, "meta", Dict()), "iterations", nothing) == IT_CAL
        for (method, curves) in fresh
            stored = Dict{String, Any}(tk => _curve_from_json(pts) for (tk, pts) in get(file["sweeps"], method, Dict()))
            merged = merge(stored, curves)
            if union
                for (tk, curve) in curves
                    haskey(stored, tk) || continue
                    pts = Dict((λ, ρ) => e for (λ, ρ, e) in stored[tk])
                    for (λ, ρ, e) in curve
                        pts[(λ, ρ)] = e
                    end
                    merged[tk] = sort!([(λ, ρ, e) for ((λ, ρ), e) in pts]; by = p -> (something(p[2], 0.0), p[1]))
                end
            end
            # Target = the NRMSE Ristretto reaches at its own best λ and ρ (Ristretto is the reference
            # implementation); every other toolkit's λ is then chosen to match Ristretto's accuracy. If a
            # toolkit cannot reach that NRMSE anywhere on the grid, `pick_lambda` returns its closest
            # (best) point.
            target = haskey(merged, "Ristretto") ? best(merged["Ristretto"]) : nothing
            picks = Dict(tk => pick_lambda(curve, target) for (tk, curve) in merged)
            # A toolkit with no finite point (every solve failed) has no accuracy to race to.
            worst = maximum((best(curve) for curve in values(merged) if isfinite(best(curve))); init = -Inf)
            race_target = isfinite(worst) ? race_margin(c) * worst : nothing
            # A speed-picked ρ holds only for the λ and target it was raced at.
            raced = get!(file, "rho_race", Dict{String, Any}())
            entries = get!(raced, method, Dict{String, Any}())
            for (tk, e) in collect(entries)
                (isequal(e["lambda"], get(picks, tk, nothing)) && isequal(e["own_target"], race_target)) || delete!(entries, tk)
            end
            rhos = Dict(tk => (haskey(entries, tk) ? entries[tk]["rho"] : best_rho(curve)) for (tk, curve) in merged if best_rho(curve) !== nothing)
            @info "calibrated" c.id method target picks rhos worst
            file["lambda"][method] = picks
            file["rho"][method] = rhos
            file["target_nrmse"][method] = target
            file["race_target"][method] = race_target
            file["sweeps"][method] = Dict(tk => _curve_to_json(curve) for (tk, curve) in merged)
        end
        file["meta"] = Dict(
            "case_id" => c.id, "data_source" => c.source, "iterations" => IT_CAL, "error_metric" => error_metric(c),
            "rho_decades" => RHO_DECADES,
            "small" => small_mode(), "image_n" => image_n(), "cine_frames" => cine_frames(),
            "backend" => "openblas", "threads" => NUM_THREADS, "device" => String(DEVICE),
            "git" => Dict(pairs(git_ref(normpath(joinpath(@__DIR__, "..", "..", ".."))))),
        )
        # Written aside and moved into place, so a failed write cannot truncate the case's file. The
        # name is per process, so two writers never move each other's file.
        tmp = string(path, ".", getpid(), ".tmp")
        open(io -> JSON.print(io, _json_finite(file), 4), tmp, "w")
        mv(tmp, path; force = true)
        @info "wrote" path
    end
end

# ---------------------------------------------------------------- ρ by speed

"""
    RHO_RACE

Whether the run picks each ADMM row's ρ by speed ([`race_rho`](@ref)) after its curves are written;
`--no-rho-race` leaves the rows at the ρ of their best accuracy ([`best_rho`](@ref)).
"""
const RHO_RACE = !("--no-rho-race" in ARGS)

# The ladder the accuracy race climbs for toolkit `tk` on `method` (`run_accuracy_race.jl`).
race_ladder(c::BenchCase, method::Symbol, tk::Symbol) = tk === :bart && bart_admm(method) ? long_ladder(c) : ladder(c, method)

# The error of one untimed solve of `it` iterations at each ρ of `ρs`, run as the accuracy race runs
# it (BART's ADMM in `-i` budget units); `NaN` for a solve that failed.
function race_errors(c::BenchCase, method::Symbol, tk::Symbol, λ, ρs, it::Int)
    tk === :mrireco && return mrireco_sweep(c, method, [(λ, ρ) for ρ in ρs]; maxit = it)
    return map(ρs) do ρ
        x = try
            if tk === :ristretto
                parent(ristretto_reconstructor(c, method; λ, rho = ρ, maxit = it, device = RISTRETTO_DEVICE)())
            elseif tk === :bart && bart_admm(method)
                last(bart_run(c, method; λ, maxit = it, budget = it, ρ))
            else
                last(toolkit_run(tk, c, method; λ, ρ, maxit = it, runs = 1))
            end
        catch ex
            @warn "$tk $(c.id) $method ρ=$ρ it=$it failed" exception = (ex, catch_backtrace())
            nothing
        end
        e = x === nothing ? NaN : case_error(c, method, x)
        @info @sprintf("%-40s %-8s %-9s λ=%.4g  ρ=%-10.4g it=%4d  NRMSE=%.5f", c.id, method, tk, λ, ρ, it, e)
        flush(stderr)
        return e
    end
end

"""
    fastest_rho!(probes, errors, ρs, ladder, target) -> (ρ, iterations) or nothing

The ρ of `ρs` that reaches `target` in the fewest iterations, and that count. `errors(ρs, it)`
gives the error of each ρ after `it` iterations; `probes[(ρ, it)]` caches it. All of `ρs` climb
`ladder` together up to the first rung that one of them reaches; only those that reached it then
bisect the counts below it, as [`first_reaching`](@ref) does for one solve. Of the ρ that reach the
target at the smallest count, the one with the lowest error there wins. `nothing` when none
reaches it on the ladder.
"""
function fastest_rho!(probes, errors, ρs, ladder, target)
    function reaching(cands, it)
        todo = [ρ for ρ in cands if !haskey(probes, (ρ, it))]
        isempty(todo) || foreach((ρ, e) -> probes[(ρ, it)] = e, todo, errors(todo, it))
        return [ρ for ρ in cands if probes[(ρ, it)] <= target]
    end
    lo, hi, win = 0, 0, Float64[]
    for it in ladder
        win = reaching(ρs, it)
        isempty(win) || (hi = it; break)
        lo = it
    end
    isempty(win) && return nothing
    while hi - lo > 1
        mid = (lo + hi) ÷ 2
        w = reaching(win, mid)
        isempty(w) ? (lo = mid) : (hi = mid; win = w)
    end
    return (win[argmin([probes[(ρ, hi)] for ρ in win])], hi)
end

"""
    race_rho(errors, ρs, ladder, target) -> (ρ, iterations, probes) or nothing

The ADMM penalty a toolkit's rows run with: the ρ that reaches the accuracy race's `target` at the
toolkit's calibrated λ in the fewest iterations ([`fastest_rho!`](@ref)), searched over `ρs`, then
refined as `sweep_toolkit` refines a curve: the geometric midpoints between the winner and its
neighbours while they lie more than `REFINE_STEP` apart, and a decade past an edge that holds the
winner (at most `MAX_GRID_EXTENSIONS` times), each new ρ racing the winner below its count.

λ stays the accuracy pick: ADMM converges to the same image for every ρ, so ρ only sets how fast it
gets there, and the race measures exactly that. The error after a fixed count is flat over a decade
or more of ρ, which is why ρ is not picked on it.
"""
function race_rho(errors, ρs, ladder, target)
    probes = Dict{Tuple{Float64, Int}, Float64}()
    axis = sort!(unique(Float64.(ρs)))
    r = fastest_rho!(probes, errors, axis, ladder, target)
    r === nothing && return nothing
    ρ, it = r
    extended = 0
    while true
        i = searchsortedfirst(axis, ρ)
        new = Float64[]
        for j in (i - 1, i + 1)
            checkbounds(Bool, axis, j) || continue
            n = axis[j]
            max(ρ, n) / min(ρ, n) > REFINE_STEP && push!(new, sqrt(ρ * n))
        end
        if extended < MAX_GRID_EXTENSIONS && (ρ == first(axis) || ρ == last(axis))
            push!(new, ρ == first(axis) ? ρ / 10 : ρ * 10)
            extended += 1
        end
        filter!(n -> !(n in axis), new)
        isempty(new) && break
        append!(axis, new)
        sort!(axis)
        ρ, it = something(fastest_rho!(probes, errors, [ρ; new], [it], target))
    end
    return (ρ, it, probes)
end

"""
    write_rho_race!(c, method, key, entry)

Store `entry` (from [`race_rho`](@ref)) as toolkit `key`'s speed-picked ρ for `method` in the case's
file, and make it the ρ the sections load, under the file's lock.
"""
function write_rho_race!(c::BenchCase, method::Symbol, key, entry)
    path = joinpath(LAMBDA_DIR, "$(c.id).json")
    return with_lock(path * ".lock") do
        file = JSON.parsefile(path)
        m = String(method)
        get!(get!(file, "rho_race", Dict{String, Any}()), m, Dict{String, Any}())[key] = entry
        get!(file["rho"], m, Dict{String, Any}())[key] = entry["rho"]
        tmp = string(path, ".", getpid(), ".tmp")
        open(io -> JSON.print(io, _json_finite(file), 4), tmp, "w")
        mv(tmp, path; force = true)
        @info "raced ρ" c.id method key entry["rho"] entry["iterations"]
    end
end

"""
    rho_race!(c, method)

Pick the ρ of every ADMM row of `method` on `c` that this run [`calibrates`](@ref) by
[`race_rho`](@ref), at the λ and race target stored in the case's file. A row whose stored entry was
raced at the same λ and target is left as it is. The candidates are the toolkit's ρ grid
([`rho_grid`](@ref)) and the ρ of its best accuracy.
"""
function rho_race!(c::BenchCase, method::Symbol)
    path = joinpath(LAMBDA_DIR, "$(c.id).json")
    isfile(path) || return nothing
    file = JSON.parsefile(path)
    target = load_race_target(c, method, NaN)
    own = get(get(file, "race_target", Dict()), String(method), nothing)
    isfinite(target) || return nothing
    for tk in (:ristretto, COMPETITORS...)
        (tk === :ristretto || supports(tk, c, method)) && calibrates(tk) && uses_admm(tk, c, method) || continue
        key = tk === :ristretto ? "Ristretto" : toolkit_key(tk)
        λ = get(get(file["lambda"], String(method), Dict()), key, nothing)
        λ isa Real && isfinite(λ) || continue
        sweep = get(get(file["sweeps"], String(method), Dict()), key, nothing)
        sweep === nothing && continue
        old = get(get(get(file, "rho_race", Dict()), String(method), Dict()), key, nothing)
        lad = race_ladder(c, method, tk)
        if old !== nothing && isequal(old["lambda"], λ) && isequal(old["target"], target) && old["ladder"] == lad
            continue
        end
        ρ_acc = best_rho(_curve_from_json(sweep))
        cands = [Float64(ρ) for ρ in rho_grid(c, method, tk) if ρ !== nothing]
        ρ_acc === nothing || push!(cands, Float64(ρ_acc))
        r = race_rho((ρs, it) -> race_errors(c, method, tk, λ, ρs, it), cands, lad, target)
        if r === nothing
            @warn "$key $(c.id) $method: no ρ reaches the race target $target on the ladder; the row keeps its accuracy ρ" lad
            continue
        end
        ρ, it, probes = r
        entry = Dict{String, Any}(
            "rho" => ρ, "iterations" => it, "lambda" => λ, "target" => target, "own_target" => own,
            "ladder" => lad, "accuracy_rho" => ρ_acc,
            "probes" => sort!([[p, i, e] for ((p, i), e) in probes]),
        )
        write_rho_race!(c, method, key, entry)
        release_device_memory()
    end
    return nothing
end

mkpath(LAMBDA_DIR)
for c in section_cases(c -> !isempty(regularized_methods(c)))
    fresh = Dict{String, Any}()
    for method in regularized_methods(c)
        should_run(c.id, METHOD_LABEL[method]) || continue
        METHOD_FILTER === nothing || method in METHOD_FILTER || continue
        curves = sweep(c, method)
        isempty(curves) && continue
        fresh[String(method)] = curves
    end
    isempty(fresh) || write_calibration!(c, fresh)
    LAMBDA_SHARD === nothing && RHO_RACE || continue
    for method in keys(fresh)
        rho_race!(c, Symbol(method))
    end
end
