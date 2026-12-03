# FFTW in place of FFTL for Ristretto's Cartesian FFTs, in one process: `use_fftw!()` adds methods to
# FFTL's planning functions, more specific than FFTL's own, that build FFTW plans with the planner
# flag in `FFTW_FLAGS` (MEASURE; FFTL is compared against FFTW at its best, with the wisdom of
# earlier runs kept, so a timed solve replans from wisdom instead of measuring again). Every plan built afterwards is FFTW's: the DFT operators, the real
# transforms and the in-place plans of the Toeplitz normal operator. NFFT's gridding passes and the
# DCT keep FFTL (the vendored NFFT carries no FFTW backend). Code compiled before the call reaches
# the new methods only from a newer world (`Base.invokelatest`, or the next top-level statement).
# Expects Ristretto and FFTW to be loaded.

const FFTW_FLAGS = Ref(FFTW.MEASURE)
function use_fftw!()
    FFTL = Ristretto.FFTWOperators.FFTL
    nt(threads, num_threads) = something(num_threads, threads, 1)
    C = StridedArray{<:Union{ComplexF32, ComplexF64}}
    R = StridedArray{<:Union{Float32, Float64}}
    @eval begin
        $FFTL.plan_fft(x::$C, region; threads = nothing, num_threads = nothing, kw...) = FFTW.plan_fft(x, region; flags = FFTW_FLAGS[], num_threads = $nt(threads, num_threads))
        $FFTL.plan_bfft(x::$C, region; threads = nothing, num_threads = nothing, kw...) = FFTW.plan_bfft(x, region; flags = FFTW_FLAGS[], num_threads = $nt(threads, num_threads))
        $FFTL.plan_fft!(x::$C, region; threads = nothing, num_threads = nothing, kw...) = FFTW.plan_fft!(x, region; flags = FFTW_FLAGS[], num_threads = $nt(threads, num_threads))
        $FFTL.plan_bfft!(x::$C, region; threads = nothing, num_threads = nothing, kw...) = FFTW.plan_bfft!(x, region; flags = FFTW_FLAGS[], num_threads = $nt(threads, num_threads))
        $FFTL.plan_rfft(x::$R, region; threads = nothing, num_threads = nothing, kw...) = FFTW.plan_rfft(x, region; flags = FFTW_FLAGS[], num_threads = $nt(threads, num_threads))
        $FFTL.plan_brfft(X::$C, d::Integer, region; threads = nothing, num_threads = nothing, kw...) = FFTW.plan_brfft(X, d, region; flags = FFTW_FLAGS[], num_threads = $nt(threads, num_threads))
        $FFTL.plan_irfft(X::$C, d::Integer, region; threads = nothing, num_threads = nothing, kw...) = FFTW.plan_irfft(X, d, region; flags = FFTW_FLAGS[], num_threads = $nt(threads, num_threads))
    end
    return nothing
end
