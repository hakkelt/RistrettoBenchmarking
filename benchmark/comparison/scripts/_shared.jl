# Case helpers shared by the toolkit process and the MRIReco process (`mrireco/run_section.jl`).
# They use only the fields of a `BenchCase` and load no toolkit, so each process can include them
# next to its own `BenchCase`.

# Sensitivity maps of a single-slice case, ones for a single-channel one.
cart_maps(c::BenchCase) = c.smaps === nothing ? ones(ComplexF32, c.image_size..., 1) : c.smaps

# A multislice case as a loop of independent 2D problems: `f(ksp3, smaps3) -> (ms, image)`.
function per_slice(f, c::BenchCase)
    nz = size(c.kspace, 4)
    out = Array{ComplexF64}(undef, c.image_size..., nz)
    total = 0.0
    for z in 1:nz
        ms, x = f(c.kspace[:, :, :, z], c.smaps[:, :, :, z])
        total += ms
        out[:, :, z] = x
    end
    return total, out
end

# `(nx, ny, time, coil)` zero-filled cine stack, the layout the dynamic helpers above take.
cine_stack(c::BenchCase) = permutedims(c.kspace, (1, 2, 4, 3))

# A direct reconstruction returns Σ conj(Sᶜ) xᶜ; it is scored after dividing by Σ|Sᶜ|², the
# unfolding of a fully sampled acquisition, for every toolkit alike.
function _score_image(c::BenchCase, method::Symbol, x)
    x = Array(x)
    if method in (:adjoint, :gridding) && c.smaps !== nothing
        cdim = c.family === :volume ? 4 : 3
        x = x ./ (dropdims(sum(abs2, c.smaps; dims = cdim); dims = cdim) .+ eps(Float32))   # broadcasts over frames
    end
    return x
end
