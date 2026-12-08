# The image gallery of the site: one figure per case, drawn from the images that
# benchmark/slurm/gallery.sh saves. The images are not part of the repository, so this script is run by
# hand and the figures it writes to docs/src/assets/gallery/ are committed.
#
#   julia --project=docs docs/gallery.jl benchmark/gallery/images/<job id>
module Gallery

using CairoMakie, Serialization, Statistics

include(joinpath(@__DIR__, "figures.jl"))
using .Figures: TOOLKITS, CASES, case_label, method_name

const OUT = joinpath(@__DIR__, "src", "assets", "gallery")

# Directory names of the methods (the harness's symbols) in the order of the accuracy page.
const METHOD_DIRS = [
    "cgsense" => "CG-SENSE", "tv" => "Total Variation", "tv_pd" => "Total Variation (PDHG)",
    "atv" => "Anisotropic TV", "atv_pd" => "Anisotropic TV (PDHG)", "tgv" => "TGV", "wavelet" => "L1-Wavelet",
    "lowrank" => "Global Low-Rank", "llr" => "Locally Low-Rank", "ttv" => "Temporal TV", "ttv_pd" => "Temporal TV (PDHG)",
]

# The toolbox of an image file name such as "SigPy_CUDA_.jls".
toolkit_of(file) = something(findfirst(t -> startswith(file, t * "_") || file == t * ".jls", TOOLKITS), 0)

is_cine(id) = occursin("cine", id)

# A 2D view of a saved magnitude: the middle slice of a stack or volume; cines keep their frames
# and are written as a looping video.
function view2d(a, id)
    ndims(a) == 2 && return a
    is_cine(id) && return a
    return a[:, :, cld(size(a, 3), 2)]
end

frame(a, t) = ndims(a) == 3 ? a[:, :, t] : a

# Grey scale per image: 0 to its 99.5th percentile, so a uniform scale error does not darken an image.
scaled(a) = clamp.(a ./ max(quantile(vec(a), 0.995), eps(Float32)), 0, 1)

"""
    panels(dir, id) -> (reference, [(method label, [(toolbox, image)])])

The images of case `id`: the GPU run's images for every toolbox with a GPU path, and the CPU run's
for MIRT, which has none.
"""
function panels(dir, id)
    ref = nothing
    rows = Pair{String, Vector{Pair{String, Array{Float32}}}}[]
    for (m, label) in METHOD_DIRS
        imgs = Pair{String, Array{Float32}}[]
        for (k, tk) in enumerate(TOOLKITS)
            src = joinpath(dir, tk == "MIRT" ? "cpu" : "gpu", id, m)
            isdir(src) || continue
            for f in readdir(src)
                toolkit_of(f) == k || continue
                push!(imgs, tk => view2d(deserialize(joinpath(src, f)), id))
            end
        end
        isempty(imgs) || push!(rows, method_name(label) => imgs)
    end
    for d in ("gpu", "cpu")
        p = joinpath(dir, d, id, "reference.jls")
        isfile(p) && (ref = view2d(deserialize(p), id); break)
    end
    return ref, rows
end

function case_figure(ref, rows; px = 150)
    cols = [tk for tk in TOOLKITS if any(r -> any(p -> p.first == tk, r.second), rows)]
    nr, nc = length(rows), length(cols) + 1
    fig = Figure(; size = (px * nc + 110, px * nr + 40), figure_padding = (4, 4, 4, 4), backgroundcolor = :white)
    t = Observable(1)
    show!(ax, a) = image!(ax, lift(i -> rotr90(scaled(frame(a, i))), t); colormap = :grays, colorrange = (0, 1), interpolate = false)
    for (i, (label, imgs)) in enumerate(rows)
        Label(fig[i, 0], label; rotation = 0, halign = :right, fontsize = 12, tellheight = false)
        ax = Axis(fig[i, 1]; aspect = DataAspect(), title = i == 1 ? "reference" : "", titlesize = 12)
        hidedecorations!(ax); hidespines!(ax)
        ref === nothing || show!(ax, ref)
        for (j, tk) in enumerate(cols)
            ax = Axis(fig[i, j + 1]; aspect = DataAspect(), title = i == 1 ? tk : "", titlesize = 12)
            hidedecorations!(ax); hidespines!(ax)
            k = findfirst(p -> p.first == tk, imgs)
            if k === nothing
                text!(ax, 0.5, 0.5; text = "no image", space = :relative, align = (:center, :center), fontsize = 10, color = :gray40)
            else
                show!(ax, imgs[k].second)
            end
        end
    end
    colgap!(fig.layout, 4); rowgap!(fig.layout, 4)
    nt = ref !== nothing && ndims(ref) == 3 ? size(ref, 3) : 1
    return fig, t, nt
end

function build(dir; out = OUT)
    mkpath(out)
    written = String[]
    for (id, _) in CASES
        any(d -> isdir(joinpath(dir, d, id)), ("gpu", "cpu")) || continue
        ref, rows = panels(dir, id)
        isempty(rows) && continue
        fig, t, nt = case_figure(ref, rows)
        if nt > 1
            path = joinpath(out, id * ".mp4")
            record(i -> (t[] = i), fig, path, 1:nt; framerate = 8, compression = 28)
        else
            path = joinpath(out, id * ".png")
            save(path, fig; px_per_unit = 1)
        end
        push!(written, path)
        @info "wrote" path
    end
    return written
end

end

abspath(PROGRAM_FILE) == (@__FILE__) && Gallery.build(ARGS[1])
