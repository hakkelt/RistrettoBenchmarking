# RistrettoBenchmarking

Measurements of [Ristretto.jl](https://github.com/hakkelt/Ristretto.jl), an MRI reconstruction package in
Julia, against [BART](https://codeberg.org/mrirecon/bart), [SigPy](https://github.com/mikgroup/sigpy),
[MRIReco.jl](https://github.com/MagneticResonanceImaging/MRIReco.jl), [MIRT.jl](https://github.com/JeffFessler/MIRT.jl)
and [MRpro](https://github.com/PTB-MR/mrpro), and of Ristretto on its own. Every figure is drawn from a CSV
file in the [repository](https://github.com/hakkelt/RistrettoBenchmarking) when the site is built, and
links to it.

![Time to accuracy relative to the fastest toolbox, 8 threads](assets/figures/race_relative_cpu8.svg)

Data: [`results/comparison/komondor.csv`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/results/comparison/komondor.csv).

Each bar is the geometric mean, over the cases and methods, of the time a toolbox needs to reach a
common error divided by the time of the fastest toolbox on the same row; its label counts the rows it
was fastest on.

!!! warning "Snapshots"
    The numbers hold for the releases and dates below. The toolboxes keep changing, and the
    measurements are not repeated for every release.

## Machine and versions

Komondor HPC: CPU runs use one NUMA domain (16 cores of an AMD EPYC 7763) of an otherwise idle node;
GPU runs use one NVIDIA A100 40 GB.

```@eval
using Markdown; Markdown.parse(Main.Figures.versions_markdown())
```

## Pages

- [Method](methods.md): cases, error measures, λ, timing protocol.
- [Time to accuracy](accuracy.md) and [Fixed iteration budget](fixed.md): the cross-toolbox comparison.
- [Thread scaling](scaling.md), [GPU](gpu.md), [Problem size and memory](sizes.md), [Start-up](startup.md).
- [Large datasets](large.md) and [Ablation](ablation.md): Ristretto alone.
- [Features](features.md) and [Reproduce](reproduce.md).

## Acknowledgement

We acknowledge the Digital Government Development and Project Management Ltd. for awarding us access to the Komondor HPC facility based in Hungary.
