# Checks the hardware counters against kernels whose floating-point work is known exactly.
#
#   perfcount -o OUT -- julia [-C target] benchmark/simd_counters/calibrate.jl RESULT.json
#
# Each kernel runs once untimed (compilation), then between two marks. The expected FLOPs count an
# FMA as two. The script also records, per kernel, whether its machine code holds ymm registers,
# which shows what the code generation target (`-C`) allowed.

include(joinpath(@__DIR__, "Counters.jl"))
using .Counters
using LinearAlgebra, InteractiveUtils

const OUT = ARGS[1]
BLAS.set_num_threads(1)

function scalar_fma(a::T, b::T, n) where {T}
    s = zero(T)
    for _ in 1:n
        s = muladd(s, a, b)   # one dependent FMA per iteration: no vectorization possible
    end
    return s
end

function vector_fma!(y::AbstractVector{T}, a::T, x::AbstractVector{T}) where {T}
    @inbounds @simd for i in eachindex(y, x)
        y[i] = muladd(a, x[i], y[i])
    end
    return y
end

function vector_mul!(y::AbstractVector{T}, x::AbstractVector{T}) where {T}
    @inbounds @simd for i in eachindex(y, x)
        y[i] = y[i] * x[i]
    end
    return y
end

ymm(f, types) = (io = IOBuffer(); code_native(io, f, types; debuginfo = :none); occursin("ymm", String(take!(io))))

const N = 2^24
const REPS = 20
kernels = Any[]
for T in (Float32, Float64)
    x = rand(T, 4096); y = rand(T, 4096)   # stays in L1, so the loop runs at full width
    push!(kernels, ("scalar_fma_$T", () -> scalar_fma(T(0.999), T(1.0e-3), N), 2N, ymm(scalar_fma, (T, T, Int))))
    push!(kernels, ("vector_fma_$T", () -> (for _ in 1:(N ÷ 4096); vector_fma!(y, T(0.5), x); end), 2N, ymm(vector_fma!, (Vector{T}, T, Vector{T}))))
    push!(kernels, ("vector_mul_$T", () -> (for _ in 1:(N ÷ 4096); vector_mul!(y, x); end), N, ymm(vector_mul!, (Vector{T}, Vector{T}))))
    n = 1024
    A = rand(T, n, n); B = rand(T, n, n); C = similar(A)
    push!(kernels, ("gemm_$T", () -> mul!(C, A, B), 2n^3, missing))
    Ac = rand(Complex{T}, 512, 512); Bc = rand(Complex{T}, 512, 512); Cc = similar(Ac)
    push!(kernels, ("gemm_Complex$T", () -> mul!(Cc, Ac, Bc), 8 * 512^3, missing))
end

rows = []
for (name, f, flops, has_ymm) in kernels
    f()
    t0 = time_ns()
    a = mark!()
    for _ in 1:REPS
        f()
    end
    b = mark!()
    push!(rows, (; name, expected_flops = REPS * flops, has_ymm, first = a, last = b, seconds = (time_ns() - t0) / 1e9))
end

open(OUT, "w") do io
    println(io, "name\texpected_flops\thas_ymm\tfirst\tlast\tseconds")
    for r in rows
        println(io, join((r.name, r.expected_flops, r.has_ymm, r.first, r.last, r.seconds), '\t'))
    end
    println(io, "# cpu_target=", unsafe_string(Base.JLOptions().cpu_target), " CPU_NAME=", Sys.CPU_NAME,
        " blas=", BLAS.get_config())
end
