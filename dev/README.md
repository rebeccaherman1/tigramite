# dev/: development code for gridded fields in tigramite

Code that is not (yet) part of the tigramite package, for causal effect estimation between
gridded climate fields (e.g. SST and PSL) given as iris cubes.

- `gridded_dataframe.py`: `GriddedDataFrame`, a tigramite `DataFrame` built from iris cubes in
  one step (`from_cubes`). It drops gridpoints that are missing at every time step, keeps each
  field's grid (coordinates, bounds, cell areas, weights), and turns values back into cubes
  (`vector_to_cube`, `vectors_to_cubes`, `to_cubes`); with it, `predict_total_effect(...,
  as_cube=True)` returns cubes. Written as a subclass so that it can be tried without
  changing tigramite; see its module docstring.
- `partial_out_lowrank.py`: `PartialOutLowRank`, a reduced-rank partialling-out estimator for
  `CausalEffects` (`fit_total_effect_lowrank`), and `effect_to_cubes` for effects per unit of
  X as cubes.
- `tests_patch/`: test scripts. Run them all from the repository root:

      python dev/tests_patch/run_all.py

  Each script imports `_setup.py`, which puts the repository root and `dev/` first on
  `sys.path`, and prints lines starting with `OK` or `FAIL`. A script passes if it exits
  without error, prints no `FAIL` line, and, where an `expected_*.txt` file exists for it,
  prints exactly that output (`compare_*_unpatched.py`: numbers produced with tigramite at
  `ada562d`, before these changes). `_example_cubes.py` holds the SST/PSL example shared by
  the cube tests. iris is needed only where cubes are handled.

## Open items

- When `GriddedDataFrame` moves into tigramite: reduce the data inside `DataFrame.__init__`,
  after its checks, which removes the code marked `TEMPORARY (subclass)`; `effect_to_cubes`
  could become a `CausalEffects` method.
- Vertical levels, e.g. (time, level, lat, lon) as one variable (TODO in the module
  docstring of `gridded_dataframe.py`).
- Predictions are expected values, aggregated (by `aggregation_func`) over the samples of the
  adjustment set; without an adjustment set there is one value per intervention. Returning a
  distribution of Y instead (e.g. from the residuals, or the observed Y given S) would be a
  general extension.
- `predict_total_effect` squeezes a single Y column to shape (n,), but keeps (n, k) for k
  columns.
- Vector variables that share input columns (possible with a dict of vector_vars): the
  effect-estimation fit warns unless a data_transform reduces each variable's dimension, and
  interventions must give a shared column the same value through each variable
  (`test_shared_columns.py`). `Models.fit_full_model` and `Prediction.predict` remove
  duplicate columns the same way and have not been checked for this yet.
