# N-Baddies — PHYS 332

How much of a galaxy encounter's structure survives replacing direct gravity with a Barnes–Hut tree? The project tests the force approximation and evolution of isolated disks, then applies the comparison to a model of the Mice galaxies (NGC 4676).

| To inspect | Start here |
|---|---|
| Direct, parallel direct and Barnes–Hut force implementations | [Ethan/nbody/gravity](Ethan/nbody/gravity) |
| Leapfrog evolution and save intervals | [Ethan/nbody/integrate.py](Ethan/nbody/integrate.py) |
| Galaxy construction | [Ethan/nbody/galaxies](Ethan/nbody/galaxies) |
| Reproducible numerical checks and example reports | [Ethan/validation_suite](Ethan/validation_suite) |
| Solver comparisons and opening-angle measurements | [Solver notebook](Henry/solver_comparison.ipynb) and [opening-angle notebook](Henry/theta_study.ipynb) |
| Encounter sweeps and timing after passage | [Snigdha](Snigdha) |

Run the Python project commands from `Ethan/`. The [validation guide](Ethan/validation_suite/README.md) gives the dependencies and commands for the numerical self-test. Full encounter snapshots, checkpoints and restart files belong in the run archive. Selected figure PDFs, measured CSVs and configuration files can be distributed in `Ethan/submission/evidence/`; an accompanying `inventory.tsv` identifies the original paths and SHA-256 checksums for the included files. Comparisons between solvers require matching initial particles, timestep, force law and sampled epochs.
