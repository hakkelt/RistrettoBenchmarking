# Time of a bare 2D FFT of a multi-coil image stack (N × N × 8 coils, ComplexF32, transformed
# along the first two axes) under FFTW's ESTIMATE and MEASURE plans, single-threaded, for the
# image sizes of the problem-size study. Planning time is reported separately and is not part of
# the transform time, which is the minimum over many in-place executions.
#
#   julia --project=benchmark/comparison benchmark/fftw_planning/bare_fft.jl OUT.tsv
using FFTW
using LinearAlgebra: mul!

FFTW.set_num_threads(1)
out = ARGS[1]
sizes = (128, 192, 255, 256, 320, 384, 512)
open(out, "w") do io
    println(io, "n\tcoils\tflags\tplan_s\tmin_ms\tmedian_ms\tsamples\tfftw_version")
    for n in sizes, (name, flags) in (("ESTIMATE", FFTW.ESTIMATE), ("MEASURE", FFTW.MEASURE))
        FFTW.forget_wisdom()
        x = randn(ComplexF32, n, n, 8)
        y = similar(x)
        plan_s = @elapsed p = plan_fft(x, 1:2; flags)
        mul!(y, p, x) # warm-up
        samples = Float64[]
        t_end = time() + 2.0
        while time() < t_end || length(samples) < 20
            push!(samples, @elapsed mul!(y, p, x))
        end
        sort!(samples)
        println(io, n, "\t8\t", name, "\t", plan_s, "\t", 1e3 * first(samples), "\t",
            1e3 * samples[cld(length(samples), 2)], "\t", length(samples), "\t", FFTW.version)
        flush(io)
    end
end
