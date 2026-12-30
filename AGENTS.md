# Working on shap-lift

`shap-lift` splits each row's predicted lift over doing nothing among the treatments it received, using Shapley values. For how to *use* the package, read `src/shap_lift/llms.txt`.

## Commands

```
uv sync                                  # environment
uv run pytest                            # tests and docstring examples
uv run ruff check . && uv run ruff format .
uv run python notebooks/art.py           # redraw banners and diagrams
uv run python notebooks/build.py         # rerun all notebooks and export html/
uv run python benchmarks/speed.py
```

The model uses all cores. If other work keeps the machine busy, set `OMP_NUM_THREADS=1`: competing threads can make it ten times slower.

## Map

```
src/shap_lift/game.py      the game: coalitions, Shapley weights, sampling (numpy only)
src/shap_lift/core.py      explain, summary, what_if, the Lift object, causal structure
src/shap_lift/check.py     the doubly robust second opinion
src/shap_lift/plots.py     seven charts and the house style
src/shap_lift/datasets.py  a simulation with known truth, two real experiments
src/shap_lift/llms.txt     the API on one page, shipped with the package
tests/test_truth.py        everything rederived by brute force through the public API
notebooks/                 the course, plus art.py (banners, diagrams) and build.py
images/                    every chart, saved by the notebook that draws it
html/                      the notebooks exported as single files
```

## Release

1. Set the version with `uv version 0.2.0` and add a section to `CHANGELOG.md`. Merge to `main`.
2. From `main`: `git tag -a v0.2.0 -m v0.2.0`, then `git push origin v0.2.0`.

The tag starts `.github/workflows/release.yml`, which tests, builds and publishes to PyPI. A version can never be uploaded twice.

## Rules

- Write the simplest code that works. No parameter, class or helper without a clear need.
- Defaults should be right for most people. Tuning constants live at the top of a module.
- These must always hold: a treatment that is off has a lift of exactly 0, and base value plus lifts equals the prediction.
- A change to the math needs a test against brute force or known truth.
- Charts: teal lifts, orange hurts, gray is context. Label directly, sort on purpose, keep zero on the axis of a bar.
- Prose is plain and short.
