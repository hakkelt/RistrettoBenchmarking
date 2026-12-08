# The image gallery of the site: for each case, Ristretto's image at the race target next to the reference
# and their difference, drawn from the images that benchmark/slurm/gallery.sh saves. The images are not
# part of the repository, so this script is run by hand and the figures it writes to
# docs/src/assets/gallery/ are committed.
#
#   julia --project=docs docs/gallery.jl benchmark/gallery/images/<job id>
module Gallery

using CairoMakie, LinearAlgebra, Serialization, Statistics

include(joinpath(@__DIR__, "figures.jl"))
using .Figures: CASES, method_name

const OUT = joinpath(@__DIR__, "src", "assets", "gallery")

# Directory names of the methods (the harness's symbols) in the order of the accuracy page.
const METHOD_DIRS = [
    "cgsense" => "CG-SENSE", "tv" => "Total Variation", "tv_pd" => "Total Variation (PDHG)",
    "atv" => "Anisotropic TV", "atv_pd" => "Anisotropic TV (PDHG)", "tgv" => "TGV", "wavelet" => "L1-Wavelet",
    "lowrank" => "Global Low-Rank", "llr" => "Locally Low-Rank", "ttv" => "Temporal TV", "ttv_pd" => "Temporal TV (PDHG)",
]

# Amplifications the difference images may take; each case uses the largest that keeps its differences
# within the reference's grey scale.
const DIFF_GAINS = (1, 2, 5, 10)

"""
    GEOMETRY[id] = (rows, (dx, dy))

Rows of dimension 1 to keep and the pixel size (mm) along dimensions 1 and 2, for a case whose pixels are
not square. OCMR cine: the readout keeps its 2× oversampled field of view (720 mm over 144 samples,
5 mm), of which the central half is the prescribed one; the phase direction is 292.5 mm over 208 lines.
"""
const GEOMETRY = Dict(
    "real_cine_multichannel_cartesian" => (37:108, (5.0, 292.5 / 208)),
)

is_cine(id) = occursin("cine", id)

# A 2D view of a saved magnitude: the middle slice of a stack or volume; cines keep their frames and
# are written as a looping video.
function view2d(a, id)
    ndims(a) == 2 || is_cine(id) || (a = a[:, :, cld(size(a, 3), 2)])
    g = get(GEOMETRY, id, nothing)
    g === nothing || (a = a[g[1], ntuple(_ -> Colon(), ndims(a) - 1)...])
    return a
end

# Width over height of the displayed image (dimension 2 runs across, dimension 1 down).
function display_aspect(a, id)
    dx, dy = haskey(GEOMETRY, id) ? GEOMETRY[id][2] : (1.0, 1.0)
    return size(a, 2) * dy / (size(a, 1) * dx)
end

frame(a, t) = ndims(a) == 3 ? a[:, :, t] : a

"Ristretto's image scaled to the reference's norm, as the error metric does, its NRMSE and the difference."
function compare(x, ref)
    x = x .* (norm(ref) / norm(x))
    d = abs.(x .- ref)
    return x, d, norm(d) / norm(ref)
end

"""
    rows(dir, id) -> [(method label, reference, Ristretto image, |difference|, NRMSE)]

Ristretto's GPU images of case `id`, one per method that reached its target.
"""
function rows(dir, id)
    reffile = joinpath(dir, "gpu", id, "reference.jls")
    isfile(reffile) || return []
    ref = deserialize(reffile)
    out = []
    for (m, label) in METHOD_DIRS
        f = joinpath(dir, "gpu", id, m, "Ristretto_CUDA_.jls")
        isfile(f) || continue
        x, d, e = compare(deserialize(f), ref)
        push!(out, (method_name(label), view2d(ref, id), view2d(x, id), view2d(d, id), e))
    end
    return out
end

function case_figure(rs, id; height = 300)
    r1 = rs[1][2]
    w = round(Int, height * display_aspect(r1, id))
    hi = Float32(quantile(vec(r1), 0.995))
    dmax = maximum(r -> quantile(vec(r[4]), 0.995), rs)
    gain = something(findlast(g -> g * dmax <= hi, DIFF_GAINS), 1)
    gain = DIFF_GAINS[gain]
    fig = Figure(; size = (3 * w + 150, length(rs) * (height + 26) + 40), figure_padding = (4, 8, 4, 4), backgroundcolor = :white)
    t = Observable(1)
    titles = ["reference", "Ristretto", "|difference| × $gain"]
    for (i, (label, ref, x, d, e)) in enumerate(rs)
        Label(fig[i, 0], label; halign = :right, fontsize = 15, tellheight = false)
        for (j, a) in enumerate((ref, x, gain .* d))
            ax = Axis(fig[i, j]; aspect = AxisAspect(display_aspect(r1, id)), width = w, height,
                title = i == 1 ? titles[j] : "", titlesize = 15)
            hidedecorations!(ax); hidespines!(ax)
            image!(ax, lift(k -> rotr90(frame(a, k)), t); colormap = :grays, colorrange = (0, hi), interpolate = false)
            j == 3 && text!(ax, 0.03, 0.97; text = "NRMSE $(round(e; digits = 3))", space = :relative,
                align = (:left, :top), fontsize = 13, color = :white)
        end
    end
    colgap!(fig.layout, 6); rowgap!(fig.layout, 6)
    resize_to_layout!(fig)
    nt = ndims(r1) == 3 ? size(r1, 3) : 1
    return fig, t, nt
end

function build(dir; out = OUT)
    mkpath(out)
    foreach(f -> rm(joinpath(out, f)), readdir(out))
    written = String[]
    for (id, _) in CASES
        rs = rows(dir, id)
        isempty(rs) && continue
        fig, t, nt = case_figure(rs, id)
        if nt > 1
            path = joinpath(out, id * ".mp4")
            record(i -> (t[] = i), fig, path, 1:nt; framerate = 8, compression = 23)
        else
            path = joinpath(out, id * ".png")
            save(path, fig; px_per_unit = 1)
        end
        push!(written, path)
    end
    return written
end

end

abspath(PROGRAM_FILE) == (@__FILE__) && Gallery.build(ARGS[1])
