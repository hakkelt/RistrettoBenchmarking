# Extracts the Mediso series of real_sweep.jl's `DATASETS` to work_dir()/scaling_study/mediso_raw, as
# plain arrays the comparison environment can read without DataFileIO.
#
#   julia --project=<an environment with DataFileIO and XML 0.3> benchmark/scaling_study/mediso_dump.jl <out dir>
#
# DataFileIO is at /project/c_mrrecon/mri_julia_utils/DataFileIO.

using DataFileIO, Serialization

const SERIES = [("radial-pontfantom", "8087"), ("radial_phantom", "7897"),
    ("radial_in-vivo/Mediso_7T_mouse", "4515"), ("radial_abdomen+phantom", "8065")]
const PARAMS = ("MAGNETIC_FIELD_STRENGTH", "USER_MATRIX_DIMENSION_1D", "ACQUISITION_MATRIX_DIMENSION_1D",
    "SEQ_DESCRIPTION", "FIELD_OF_VIEW", "ORIENTATION")

out = ARGS[1]
mkpath(out)
for (folder, id) in SERIES
    d = joinpath("/project/c_mrrecon/data", folder, id)
    sp = read_spinlab_ndarray(d)
    params = Dict(n => sp.header[n].value for n in PARAMS)
    dirs = Float64.(read_nda_file(joinpath(d, "RadialCoordinates.nda")))
    # (sample, spoke, slice, repetition, receiver)
    serialize(joinpath(out, id * ".jls"), (; id, folder, k = ComplexF32.(sp.array), dirs, params))
    println(id, " ", size(sp.array))
end
