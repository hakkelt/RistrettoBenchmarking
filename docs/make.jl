# Builds the site from the CSV files under results/. It runs no benchmark and does not load Ristretto:
# docs/figures.jl draws every figure into docs/src/assets/figures/ before the pages are rendered.
#
#   julia --project=docs -e 'using Pkg; Pkg.instantiate()'
#   julia --project=docs docs/make.jl
using Documenter

include(joinpath(@__DIR__, "figures.jl"))  # module Figures, also called from the pages' @eval blocks
Figures.build()

makedocs(;
    sitename = "RistrettoBenchmarking",
    repo = Remotes.GitHub("hakkelt", "RistrettoBenchmarking"),
    format = Documenter.HTML(;
        prettyurls = get(ENV, "CI", nothing) == "true", edit_link = "master", inventory_version = "",
        assets = ["assets/tables.css"],
    ),
    pages = [
        "Overview" => "index.md",
        "Method" => "methods.md",
        "Comparison" => ["accuracy.md", "fixed.md", "scaling.md", "gpu.md", "sizes.md", "startup.md", "counters.md"],
        "Ristretto alone" => ["large.md", "ablation.md"],
        "Images" => "images.md",
        "Features" => "features.md",
        "Reproduce" => "reproduce.md",
    ],
)
