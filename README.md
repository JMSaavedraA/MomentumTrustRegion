# A Momentum Trust-Region Algorithm for Unconstrained Optimization

This repository contains the Julia implementation and experiment scripts for the article “A Momentum Trust-Region Algorithm for Unconstrained Optimization” by Jose Miguel Saavedra and Oscar Dalmau.

## Repository contents

- `trustRegionMomentum.jl` — trust-region solvers with exact Hessians, BFGS, damped BFGS, and momentum variants.
- `functions.jl` — S2MPJ problem names used in the experiments.
- `processingFunctions.jl` — problem loading, solver comparisons, convergence checks, and performance profiles.
- `testAll.jl` — runs the solver comparisons over the configured problem list and writes CSV and PDF results.
- `testOne.jl` — compares the solvers on one problem and writes a summary CSV.
- `postProcessingFunctions.jl` — regenerates performance-profile figures from a cleaned results CSV.
- `checkproblems.jl` — checks S2MPJ problems for the unconstrained-problem test set.

## Requirements

- Julia 1.12.5 was used for the reported experiments.
- Julia package dependencies are declared in `Project.toml`, including `CSV`, `DataFrames`, `Plots`, `StatsBase`, and `SpecialFunctions`.
- S2MPJ's `s2mpjlib.jl` and `julia_problems/` directory. They are not included in this repository. Obtain them from the [S2MPJ repository](https://github.com/GrattonToint/S2MPJ) and place them in this repository root, preserving the `julia_problems/` directory name.

S2MPJ is a separate upstream project distributed under the BSD 3-Clause License; see its [license](https://github.com/GrattonToint/S2MPJ/blob/main/LICENCE.txt). That license does not determine the license for this repository's code.

The reported experiments used eight Julia threads (`JULIA_NUM_THREADS=8`), however, the code can run with any number of threads and the results should be similar, as multithreading is only used for parallelizing the problem set, so each problem is solved on a single thread.

## Setup

From the repository root, install the packages declared in `Project.toml`:

```powershell
julia --project=. -e "using Pkg; Pkg.instantiate()"
```

In a POSIX shell, use:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

This one-time step resolves and installs the declared Julia dependencies; the S2MPJ files must still be downloaded separately.

Set the number of Julia threads before starting Julia if desired. For example, in PowerShell:

```powershell
$env:JULIA_NUM_THREADS = 8
```

Or in a POSIX shell:

```bash
export JULIA_NUM_THREADS=8
```

## Run the experiments

Run all configured problems:

```text
julia --project=. testAll.jl
```

This writes `test_results_momentumHessianDampedBFGS.csv`, a cleaned `_clean.csv` results file, and performance-profile PDFs in `Figures_momentumHessianDampedBFGS/`.

Run the six solver variants on one problem (the default is `VESUVIOULS`):

```text
julia --project=. testOne.jl [S2MPJ_PROBLEM_NAME]
```

For example:

```text
julia --project=. testOne.jl ROSENBR
```

This writes a `<problem>_summary.csv` file. To regenerate performance profiles from a cleaned results file, pass its stem (without `test_results_` or `_clean.csv`) to:

```text
julia --project=. postProcessingFunctions.jl momentumHessianDampedBFGS
```

Outputs are written relative to the current working directory. Run these commands from the repository root.

## Citation

If you use this implementation, please cite the article “A Momentum Trust-Region Method for Unconstrained Optimization” by Jose Miguel Saavedra and Oscar Dalmau.

## License

The code in this repository is licensed under the BSD 3-Clause License; see [LICENSE](./LICENSE). S2MPJ is a separate upstream dependency and retains its own license.
