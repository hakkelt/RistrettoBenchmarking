# The shared libraries and packages of a fresh `using Ristretto`: the binary libraries `Libdl.dllist()`
# shows after it (package images left out), those of them it added, and the packages it added to
# `Base.loaded_modules`, written as JSON to the file given as the first argument (standard output
# without one).
#
#   julia --startup-file=no --project=benchmark/comparison benchmark/startup/loaded_libraries.jl \
#       benchmark/startup/loaded_libraries.json
using Libdl

# Package images live under the depot's compiled/ directory; the rest are binary libraries.
binaries() = filter(l -> !occursin("/compiled/", l), Libdl.dllist())
before = Set(binaries())
modules_before = Set(keys(Base.loaded_modules))
using Ristretto
after = binaries()
libraries = sort!(unique(basename.(after)))
new_libraries = sort!(unique(basename.(setdiff(after, before))))
packages = sort!([k.name for k in setdiff(keys(Base.loaded_modules), modules_before)])
jlls = filter(endswith("_jll"), packages)
loaded = Set(k.name for k in keys(Base.loaded_modules))
absent = filter(!in(loaded), ["SparseArrays", "SuiteSparse", "SuiteSparse_jll", "FFTW", "FFTW_jll", "MKL", "MKL_jll"])

json(v::AbstractVector) = "[" * join(("\"$(escape_string(s))\"" for s in v), ", ") * "]"
out = """
{
  "julia_version": "$(VERSION)",
  "ristretto_version": "$(pkgversion(Ristretto))",
  "ristretto_commit": "$(readchomp(`git -C $(pkgdir(Ristretto)) rev-parse --short=8 HEAD`))",
  "jll_packages": $(json(jlls)),
  "not_loaded": $(json(absent)),
  "shared_libraries": $(json(libraries)),
  "added_shared_libraries": $(json(new_libraries)),
  "packages": $(json(packages))
}
"""
isempty(ARGS) ? print(out) : write(ARGS[1], out)
