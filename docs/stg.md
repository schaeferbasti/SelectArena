# Stochastic gates in SelectArena

`STGFeatureSelector` implements the [STG objective](https://proceedings.mlr.press/v119/yamada20a.html)
in PyTorch. The selection policy below is specific to this benchmark implementation.

## Selection

Each feature has one noisy clipped gate. The network has three hidden layers of 256 units.
The search compares Adam and SGD, tanh and leaky ReLU, and different network and gate learning
rates. It starts with penalties of 0.1, 10 and 100 and refines the interval near the feature
budget. Each training fold fits its own transformations. Numerical inputs use either z-scores
or pytabkit median centering, robust scaling and smooth clipping. Categorical inputs use
ordinal codes. The latter differ from RealMLP's categorical embeddings.

Three inner folds score the trained head with only the top k gates enabled. Classification
uses cross-entropy and regression uses squared error on training-fold standardized targets.
The head is never retrained for this score. The initial search favors candidates close to k
within one standard error of the lowest eligible mean loss. A final trial uses an internal
80/20 split. Further calibration is limited by the remaining time. The correction stage
requires non-worse mean validation loss and at least two non-worse paired folds. It checks
a proposed replacement again with a second seed. See [the policy](../src/selectarena/methods/stg_policy.py)
for the candidate profiles and exact tie criteria.

The selector ranks by raw mu. A deterministic gate is open when mu exceeds -0.5.
The near-target band is k through k + ceil(0.1 k). Returning k columns does not demonstrate
convergence. Inspect `get_selection_diagnostics()` for `native_count`, `budget_converged`
and `selection_mode`. A usable ranking outside the convergence criterion is flagged.
Insufficient support raises an error. There is no random padding.

## Running

Install the repository as described in the README and configure the cluster and dataset
caches. Use a shared writable cache directory per experiment to reuse a selection across
predictors. Leave the cache variable unset for independent runs. The first worker for a
training fingerprint computes the selection under a file lock. To ensure GPU selection,
run a GPU producer first and set `SELECTARENA_STG_CACHE_ROLE=consumer` only for workers
that should wait for its result. Cache keys include the ordered training data, labels,
budget, seeds and source code. Cache hits report the original selection cost.

```bash
python scripts/check_method.py STGFeatureSelector
python -m pytest -q tests/test_stg.py
export SELECTARENA_STG_CACHE_DIR="$PWD/.stg-cache"
python scripts/run_benchmark.py setup --config configs/benchmark_stg.yaml
python scripts/run_extra_benchmark.py setup --config configs/benchmark_stg.yaml
```

Submit the generated commands with the same cache environment. After all jobs finish, run

```bash
python scripts/run_benchmark.py eval --config configs/benchmark_stg.yaml
python scripts/run_extra_benchmark.py collect --config configs/benchmark_stg.yaml
```

The evaluation explicitly sets `no_fallback: true`. SelectArena labels these results
`STG [nofallback]` and excludes ablations by default. Pass `--include-ablations` to
`scripts/run_generate_website_artifacts.py` when previewing this evaluation locally.
STG also disables random padding internally for callers using the standard registry name.

The configuration requests r0f0, r0f1 and r0f2, all five predictors, five budgets,
stability resampling and Gaussian noise validity tests. The full search has a 3,600-second
selection budget with a 120-second cap per trial fit. Deadlines are cooperative.
For callers allowing at most 120 seconds, the selector uses a separate short three-fold
SGD search with three penalties and averages the fold gate scores. These runs are always
flagged as ranking recovery. The quick checker exercises this path.

This branch contains the method and configuration. Benchmark results and caches are excluded.
