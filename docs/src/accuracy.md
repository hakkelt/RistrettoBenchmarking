# Time to accuracy

The time each toolbox needs to bring its error below a common target, at its calibrated λ, on 8 threads
(how the target and the iteration ladder are chosen: [Method](methods.md)). Other thread counts are in
the CSV and on [Thread scaling](scaling.md).

![Time to accuracy relative to the fastest toolbox](assets/figures/race_relative_cpu8.svg)

Data: [`results/comparison/komondor.csv`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/results/comparison/komondor.csv).

![Time to accuracy per case and method](assets/figures/race_cpu8.svg)

Data: [`results/comparison/komondor.csv`](https://github.com/hakkelt/RistrettoBenchmarking/blob/master/results/comparison/komondor.csv).

In the bar chart the fastest time of each case and method is in bold. A toolbox without a bar does not
provide the method, or no count on its ladder reached the target.
