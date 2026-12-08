# Feature comparison

What each toolbox provides itself, checked against its source and documentation in October 2026
(and not since: newer releases may have added what a cell says is missing)
(BART 731bfd3, SigPy 0.1.27, Gadgetron 1d14c4c, MRpro 6830010, current MRIReco.jl and MIRT.jl).
"via X" means the feature comes from another package; RLS is RegularizedLeastSquares.jl.

| Feature | Ristretto | BART | SigPy | Gadgetron | MRIReco.jl | MIRT.jl | MRpro |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Iterative SENSE | ✅ | ✅ | ✅ | ✅ GPU | ✅ | ✅ | ✅ |
| g-factor / noise propagation | ✅ pseudo-replica | ❌ | ❌ | ✅ g-map, pseudo-replica | ❌ | ❌ | ❌ |
| GRAPPA | ✅ | ❌ | ❌ | ✅ | ❌ | ❌ | ❌ |
| SPIRiT | ✅ | ❌ | ❌ | ✅ incl. ℓ₁-SPIRiT | ❌ | ❌ | ❌ |
| ESPIRiT | ✅ | ✅ | ✅ | via BART | ✅ Cartesian | ❌ | ❌ Walsh, Inati |
| JSENSE / NLINV | ❌ | ✅ NLINV | ✅ JSENSE | via BART | ❌ | ❌ | ❌ |
| Calibrationless structured low-rank | ✅ SAKE, LORAKS | ✅ SAKE | ❌ | ❌ | ❌ | ❌ | ❌ |
| Noise prewhitening | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ | ✅ |
| Coil compression | ✅ SVD, GCC | ✅ SVD, GCC, ROVir | ❌ | ✅ PCA | ✅ SVD, GCC | ✅ PCA | ✅ PCA |
| Non-Cartesian (NUFFT) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Density compensation | ✅ Pipe–Menon, Voronoi | ❌ given weights | ✅ Pipe–Menon | ✅ | ✅ | radial only | ✅ Voronoi |
| B₀ off-resonance correction | ❌ | ✅ | ✅ time-segmented | ✅ spiral | ✅ time-segmented | building blocks | ✅ |
| Partial Fourier | ✅ homodyne, POCS, phase-constrained | homodyne | ❌ | ✅ homodyne, POCS | ❌ | ❌ | ❌ |
| Gradient delay estimation | ✅ RING, opposing spokes | ✅ RING | ❌ | ❌ | ❌ | ❌ | ❌ |
| Total variation | ✅ | ✅ | ✅ | ✅ | ✅ | edge-preserving | ✅ |
| Wavelets | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Low-rank, locally low-rank | ✅ + multi-scale | ✅ + multi-scale | ❌ | ❌ | via RLS | ❌ | ❌ |
| Low-rank + sparse decomposition | ✅ any regularizers | matrix completion | ❌ | ❌ | ❌ | example script | ❌ |
| TGV | ✅ | ✅ TGV, ICTGV | ❌ | ❌ | ❌ | ❌ | ❌ |
| Subspace / temporal basis | ✅ | ✅ | ❌ | ❌ | ✅ | ❌ | ✅ |
| Plug-and-play priors | ✅ | ✅ | ❌ | ❌ | via RLS | ❌ | ❌ |
| Unrolled networks | ❌ | ✅ MoDL, VarNet | ❌ | ❌ | ❌ | ❌ | ❌ |
| Simultaneous multi-slice | ❌ | model-based | ❌ | ❌ | ❌ | ❌ | ❌ |
| Quantitative parameter mapping | ❌ | ✅ model-based | ❌ | ✅ cardiac T₁, T₂ | ❌ | ❌ | ✅ |
| GPU | ✅ GPUArrays (CUDA tested) | ✅ CUDA | ✅ CuPy | ✅ CUDA | ✅ GPUArrays | ❌ | ✅ PyTorch |
| Scanner streaming (MRD) | MRD read and write | streaming import | ❌ | ✅ server | file I/O | ❌ | file I/O |
| Image export | NIfTI, DICOM, MRD | PNG, DICOM | ❌ | DICOM, MRD | NIfTI via ImageUtils | AVS `.fld` | NIfTI, DICOM |

PROPELLER/BLADE reconstruction is in none of them. What Ristretto lacks is on its
[roadmap](https://github.com/hakkelt/Ristretto.jl/blob/master/ROADMAP.md).
