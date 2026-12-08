# Ablation switches Ristretto has no option for, as methods this process adds to it. Each method reads
# a flag below, so Ristretto behaves as shipped until a variant sets one. `install_switches!()` runs
# once; code compiled before it reaches the new methods only from a newer world
# (`Base.invokelatest`, or the next top-level statement). Expects Ristretto to be loaded.
#
#   TOEPLITZ[] = false            the NFFT's normal operator is NFFT' * NFFT, not the Toeplitz embedding
#   FFTSHIFT_CENTERING[] = true   Cartesian centering by FFTShift/IFFTShift operators, not by a sign
#                                 alternation (or phase ramp) next to the DFT
#   NFFT_RELTOL[] = x             every NFFT planned for relative error x instead of Ristretto's default

const TOEPLITZ = Ref(true)
const FFTSHIFT_CENTERING = Ref(false)
const NFFT_RELTOL = Ref{Union{Nothing, Float64}}(nothing)

function install_switches!()
    R = Ristretto
    AO = R.AbstractOperators
    FO = R.FFTWOperators
    NO = R.NFFTOperators
    # A method added to a function of the same name in another module would never be called.
    FO.can_be_combined === AO.can_be_combined || error("FFTWOperators.can_be_combined is not AbstractOperators'")
    @eval $AO.has_optimized_normalop(::$NO.NFFTOp) = TOEPLITZ[]
    # Composing a shift with a DFT turns it into a sign alternation or a phase ramp; with the switch
    # on, the shift stays an operator of its own.
    for TF in (FO.DFT, AO.AdjointOperator{<:FO.DFT}), TS in (FO.ShiftOp, AO.AdjointOperator{<:FO.ShiftOp})
        @eval begin
            $AO.can_be_combined(T1::$TF, T2::$TS) = !FFTSHIFT_CENTERING[] && $FO._can_absorb_input_shift(T1, T2)
            $AO.can_be_combined(T1::$TS, T2::$TF) = !FFTSHIFT_CENTERING[] && $FO._can_absorb_output_shift(T1, T2)
        end
    end
    # More specific than Ristretto's `get_fourier_operator(ksp::AbstractArray; is3D, threaded)`, which
    # it calls unless the switch is on.
    @eval function $R.get_fourier_operator(ksp::Array; is3D::Bool, threaded::Bool = true)
        FFTSHIFT_CENTERING[] || return invoke($R.get_fourier_operator, Tuple{AbstractArray}, ksp; is3D, threaded)
        dims = is3D ? (1, 2, 3) : (1, 2)
        F = $FO.DFT(ksp, dims; normalization = $FO.BACKWARD, threaded)
        return $FO.FFTShift($AO.codomain_type(F), size(F, 1), dims) * F * $FO.IFFTShift($AO.domain_type(F), size(F, 2), dims)
    end
    # Ristretto's `_nfft_operator` at the pinned commit, with `reltol` taken from NFFT_RELTOL when set.
    @eval function $R._nfft_operator(ksp, image_size, trajectory, nframe::Int; dcf, threaded, reltol)
        reltol = something(NFFT_RELTOL[], reltol)
        fourier_dims = ndims(trajectory) - 1 - nframe
        dcf = dcf isa AbstractArray ? $R._adapt_any(Array, dcf) : dcf
        dim_in = (image_size..., size(ksp)[(fourier_dims + 1):end]...)
        return $NO.NFFTOp(
            dim_in, $R._adapt_any(Array, trajectory), dcf;
            dims = 1:length(image_size), nframe, threaded, array_type = $R._array_type_of(ksp), reltol,
        )
    end
    return nothing
end
