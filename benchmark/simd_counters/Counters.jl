# Region marks for a process running under `perfcount` (perfcount.c).
#
# `mark!()` asks the launcher to append a line with the current event totals to its output file and
# waits until the line is there, so the totals are read while this process is still at the mark.
# Without a launcher (PERFCOUNT_PID unset) it does nothing and returns `nothing`.
module Counters

export counting, mark!, read_marks, region!, counted_time_run

const SIGUSR1 = 10

counting() = haskey(ENV, "PERFCOUNT_PID")

_lines(path) = isfile(path) ? countlines(path) : 0

"""
    mark!() -> Int or nothing

Append a line of event totals to the launcher's output and return its index among the lines of
that file (0-based, the launcher's sequence number), or `nothing` when not running under perfcount.
"""
function mark!()
    counting() || return nothing
    pid = parse(Cint, ENV["PERFCOUNT_PID"])
    out = ENV["PERFCOUNT_OUT"]
    n = _lines(out)
    ccall(:kill, Cint, (Cint, Cint), pid, SIGUSR1) == 0 || error("cannot signal perfcount (pid $pid)")
    t0 = time()
    while _lines(out) <= n
        time() - t0 > 30 && error("perfcount wrote no line within 30 s of the mark")
        Libc.systemsleep(0.0005)
    end
    return n
end

"""
    region!(kind, first, last; seconds = NaN)

Append `kind first last seconds` to the launcher's region log (`PERFCOUNT_OUT` with `.regions`
appended): the counts of the region are line `last` minus line `first` of the launcher's output.
"""
function region!(kind, first, last; seconds = NaN)
    counting() || return nothing
    open(ENV["PERFCOUNT_OUT"] * ".regions", "a") do io
        println(io, kind, ' ', first, ' ', last, ' ', seconds)
    end
    return nothing
end

"""
    counted_time_run(f; warmup = 1, runs = 3, before_each = () -> nothing) -> (min_s, median_s, result)

The timing protocol of the harness' `time_run` (`warmup` untimed calls, then `runs` timed ones,
`before_each()` before every call, outside the timed interval), with a mark before and after every
call, also outside the timed interval, and each call logged as a region (`warmup` or `timed`) with
its wall time.
"""
function counted_time_run(f; warmup::Integer = 1, runs::Integer = 3, before_each = () -> nothing)
    runs >= 1 || throw(ArgumentError("runs must be at least 1"))
    res = nothing
    times = Float64[]
    for k in 1:(warmup + runs)
        before_each()
        a = mark!()
        t0 = time_ns()
        res = f()
        t = (time_ns() - t0) / 1.0e9
        b = mark!()
        k > warmup && push!(times, t)
        region!(k > warmup ? "timed" : "warmup", a, b; seconds = t)
    end
    sort!(times)
    n = length(times)
    return times[1], (times[(n + 1) ÷ 2] + times[n ÷ 2 + 1]) / 2, res
end

"""
    read_marks(path) -> Vector{Dict{String, NTuple{3, Int}}}

The lines of a perfcount output file, each a map from event name to (value, time enabled, time
running).
"""
function read_marks(path)
    map(eachline(path)) do line
        fields = split(line)
        Dict(begin
            name, rest = split(f, "="; limit = 2)
            String(name) => Tuple(parse.(Int, split(rest, ":")))
        end for f in fields[2:end])
    end
end

end
