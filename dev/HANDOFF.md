# Handoff: `as_cube` and related changes for tigramite (`macro_info`), and the gridded DataFrame

Written by Claude (claude.ai chat, 13–14 December 2026) for a Claude Code session on the web
that continues this work. The user is **Rebecca Herman**, a climate researcher. She estimates
causal effects of ENSO (Niño 3.4 / SST fields) on the NAO (PSL fields and indices) with her
branch of tigramite: **`rebeccaherman1/tigramite`, branch `macro_info`**, last commit
**`ada562d`** ("fixed bug that errors when the vectors have size 1").

This note explains how to set up the repository, what the work in progress changes and why,
which decisions Rebecca has made, and what is still open.

---

## 1. Setting up, and reviewing the commits one by one

### 1.1 The proposal: 10 commits

The work so far is handed over as **a proposed series of 10 commits** on top of `ada562d`,
in `commits/` (one `.patch` file per commit, made with `git format-patch`):

| # | Commit | Files |
|---|---|---|
| 1 | Fix predict_total_effect docs: the tuple comes from return_further_pred_results | `causal_effects.py` |
| 2 | Models: support data transforms that change the number of columns, fix Y averaging | `models.py` |
| 3 | predict_total_effect: dim() notation, shape checks in transformed space, clearer errors | both |
| 4 | CausalEffects: record which fit method was used; check the dataframe first | `causal_effects.py` |
| 5 | Bootstrap without a causal path: zero-width interval | `causal_effects.py` |
| 6 | Total effect without a causal path: predict E[Y], or E[Y \| S=s] | `causal_effects.py` |
| 7 | Wright: check inputs first, keep the dataframe without a causal path, document the effect | `causal_effects.py` |
| 8 | predict_total_effect: as_cube=True returns the prediction as iris cubes | `causal_effects.py` |
| 9 | Add dev/: gridded DataFrame, partialling-out estimators, tests and this handoff note | `dev/` |
| 10 | Add .mailmap: show the current address for Rebecca's older commits | `.mailmap` |

Each commit message explains its change and why; section 3 gives more background. Commits
1-8 together are exactly the earlier single file `causal_effects_as_cube.patch`. Commit 9 adds
a `dev/` folder at the repository root (`gridded_dataframe.py`, `partial_out_lowrank.py`,
`partialling_out.py`, the tests in `dev/tests_patch/`, and this note as `dev/HANDOFF.md`).

**Rebecca has not yet reviewed these commits in detail and wants to**, one at a time, with
the option of changing each before it is committed for real. So the series is pushed as a
**proposal branch** (`as-cube-proposal`), and the reviewed commits are built on a separate
**review branch** (`as-cube`), as described in 1.3.

### 1.2 Setup (Rebecca, once, on her own computer)

Claude Code on the web only sees what is pushed to GitHub. In her clone of the repository
(paths to adjust):

```bash
cd ~/path/to/tigramite
git config --global user.email "rebecca.herman@uni-potsdam.de"   # if not set already
git checkout macro_info
git pull                               # should be at ada562d
git checkout -b as-cube-proposal
git am ~/Downloads/SpatiotemporalCausalEffectEstimation-main/claude_code_handoff/commits/*.patch
git log --oneline -11                  # the 10 commits on top of ada562d
git push -u origin as-cube-proposal
```

Then start Claude Code on the web on branch `as-cube-proposal` and ask it to read
`dev/HANDOFF.md` and start the review (1.3).

Notes:
- `git am` makes real commits, with Rebecca as author (rebecca.herman@uni-potsdam.de; her older
  commits use her former DLR address, which `.mailmap` maps to this one) and a
  `Co-authored-by: Claude` line. It warns about two lines with trailing whitespace; those
  lines were already in tigramite's code. If it stops with a conflict (only if `macro_info`
  has moved past `ada562d`), `git am --abort` undoes it.
- **`rebeccaherman1/tigramite` is a public repository** (it can be cloned without signing in):
  everything pushed, including the proposal branch, is public.
- **Checked** on a clone of `ada562d`: the 10 patches apply with `git am`, the result after
  commit 8 is byte-for-byte the earlier single patch, and `python dev/tests_patch/run_all.py`
  reports **26 of 26 scripts passed** (Python 3 with numpy, scikit-learn, iris,
  cf_units). Every intermediate commit was also tested (1.4).

### 1.3 The review (Claude Code, with Rebecca)

Goal: rebuild the series on a branch `as-cube`, one commit at a time, each reviewed and
possibly changed by Rebecca before it is committed. Go at her pace: **one commit at a time,
and do not move on, commit, or push without her OK.**

**Start** (once): a review branch from `ada562d`, plus the tests as an *uncommitted* copy so
they can be run from the first commit on (they are committed only in step 9):

```bash
git fetch origin
git checkout -b as-cube ada562d
git archive origin/as-cube-proposal dev | tar -x      # dev/ as it is in the proposal
echo "dev/" >> .git/info/exclude                      # keep it out of commits for now
```

**For each of commits 1-8**, in order (`git log --reverse --format='%h %s' ada562d..origin/as-cube-proposal`):

1. Bring in the change without committing it: `git cherry-pick --no-commit <hash>`.
   The change is now staged; show it with `git diff --cached` (or per file).
2. Walk Rebecca through it: what it changes and why (commit message, section 3 of this note),
   and answer her questions with reference to the code. Show the actual lines.
3. Make any changes she wants (as edits on top; `git diff` shows them separately from the
   staged proposal, `git diff HEAD` shows everything).
4. Run the checks (1.4): at least `python dev/tests_patch/check_by_commit.py` and the scripts
   listed for this commit. If her changes alter behaviour on purpose, update the affected
   test or expected output in `dev/` (it is uncommitted until step 9) and tell her.
5. When she approves, commit: `git add -A tigramite && git commit -C <hash>` keeps the
   proposal's message and authorship; use `git commit -c <hash>` to edit the message, e.g. to
   mention her changes. Then move on to the next commit.

If a later cherry-pick conflicts because of an earlier change, stop, show Rebecca the
conflict, resolve it together, and continue (`git add` the resolved files; do not run
`git cherry-pick --continue`, which would commit without review, but just carry on with
steps 2-5).

**Commit 9 (dev/):** review the `dev/` files in the same way (the working copy already has
them, including any test changes made during the review). Then remove the `dev/` line from
`.git/info/exclude`, `git add dev`, and commit with `git commit -C <hash of commit 9>` (or
`-c`). **Commit 10:** `git cherry-pick <hash>` after her OK.

**At the end:** `python dev/tests_patch/run_all.py` should pass in full;
`git diff origin/as-cube-proposal as-cube` shows everything that changed in the review.
Push only when Rebecca says so: `git push -u origin as-cube`. The proposal branch can then be
deleted (`git push origin --delete as-cube-proposal`), again only on her word.

### 1.4 Checks at each step

Run from the repository root. `check_by_commit.py` prints one line per commit's feature; at
commit n, lines 2..n show the new behaviour and later lines the old one:

| Line | Old behaviour (before the commit) | New behaviour |
|---|---|---|
| 2: PCA, transform flag True | IndexError | `[[1.0, 2.0]]` |
| 3: PCA, flag False, 1 column | ValueError "must be len(X)" | `[1.58]` (a prediction in PCA space) |
| 4: fit total, predict Wright | ValueError "y = (1, 0) not yet fitted" | ValueError naming `fit_wright_effect` |
| 5: Wright bootstrap, no path | AttributeError (no `model`) | `[0.0, 0.0]` |
| 6: total effect, no path | AttributeError (no `dataframe`) | `[[4.906]]` (mean of Y) |
| 7: Wright, vector data, no path | `'accepted'` | ValueError about `vector_vars` |
| 8: as_cube keyword | TypeError (unexpected keyword) | ValueError "cannot build cubes" (plain dataframe) |
| (1) | docs only: no line | |

`python dev/tests_patch/run_all.py` runs all scripts. Scripts for features not yet committed
fail at earlier steps, as expected. With the proposal unchanged, the failing scripts are:

| After commit | Failing (expected) |
|---|---|
| 1-2 | `check_nonreducing_aggregation`, `check_nopath_with_S_cube`, `check_pca_samples_cube`, `check_shapes_table`, `test_as_cube`, `test_nopath`, `test_pca_cube`, `test_pca_transform`, `test_samples_cube` |
| 3-5 | the same without `test_pca_transform` |
| 6-7 | the same without `test_pca_transform` and `test_nopath` |
| 8 onwards | none |

Scripts that should pass at **every** step: `compare_regression_unpatched.py` and
`compare_bootstrap_unpatched.py` (with a causal path, numbers identical to unpatched tigramite),
and all tests of `gridded_dataframe.py` and the estimators. This was checked for every
intermediate commit of the proposal; no intermediate commit gives a wrong number where the
previous one raised an error.

---

## 2. Working with Rebecca

Observed over two long sessions; please keep to these.

- **She wants to review every commit herself** (1.3): one at a time, at her pace, showing the
  actual code; her questions have repeatedly improved the code.
- **Explain before changing.** She often asks "please discuss without changing the file yet".
  For anything beyond what she asked, describe it and ask first.
- **Say explicitly when a change goes beyond the request**, even a small one (she was
  confused once when an unrelated docstring fix was folded into the patch without being
  mentioned; she kept the fix but wanted to have been told).
- **She reads the code closely** and asks line-by-line questions ("walk me through this
  line"). Answers should be concrete: shapes, which line, what happens in which case. Check
  facts in the code before answering; several of my earlier claims turned out wrong when
  checked (e.g. that unpatched tigramite returned zeros without a causal path; it crashed).
- **She prefers general, non-hacky solutions** suitable for eventual inclusion in tigramite,
  and dislikes users having to set internal details (e.g. `n_x`) themselves.
- **She sometimes edits files herself** (e.g. she added the comment
  `#For any usual aggregation function.` to the patch). Check for her edits before
  overwriting anything.
- Upstream decisions belong to **Jakob Runge** (maintainer of tigramite); she writes to him
  about those.

---

## 3. What the commits change, and why

Commits 1-8 touch only `predict_total_effect`/`fit_total_effect`, the Wright methods, the
bootstrap methods and a few `Models` internals. Unless stated, behaviour **with a causal path,
no data transform and default arguments is unchanged** (checked: 12 regression cases and the
bootstrap give identical numbers to unpatched tigramite; `compare_*_unpatched.py`).

### 3.1 `as_cube` keyword on `predict_total_effect` (commit 8)

Predictions are not stored by tigramite, so instead of a separate method, `predict_total_effect`
gets `as_cube=False`. With `True` it returns iris cube(s) on each Y variable's grid, via the
dataframe's `to_static_cubes` method (any dataframe with that method; `GriddedDataFrame` from
`dev/gridded_dataframe.py` is the one implementation):

- per Y variable: a **cube** for a 1D `intervention_data` (one intervention), a **CubeList**
  (one cube per row) for 2D input, including a single row of shape (1, dim(X));
- several Y variables: a **dict** name -> cube/CubeList (key (name, lag) if a variable appears
  at several lags);
- if `aggregation_func` returns several values per Y column (all samples, quantiles), each
  cube gets a **leading `sample` dimension** (coordinate `sample` = 0, 1, ...). Rebecca uses an
  identity aggregation (`slf` in her notebook, cell 29) to reconstruct predictive
  distributions; this makes that work with cubes. Samples are merged into one cube per
  intervention (`stack_samples`, iris `merge_cube`) because a CubeList cannot nest and so
  `collapsed('sample', ...)` works directly. Requirement (documented): Y columns along the
  **last** axis of what `aggregation_func` returns; a mismatch is detected unless there is a
  single Y column;
- with `return_further_pred_results=True`: `(cubes, further results)`;
- errors, checked **before** the shape checks so the message names the real cause: dataframe
  cannot build cubes; a `data_transform` was used without
  `transform_interventions_and_prediction=True` (cubes are in original units).

The inner helper `to_cubes` reshapes to (interventions, samples, Y columns). This is safe
because `Models.get_general_prediction` creates its output with an explicit first axis of
length n_interventions and only squeezes each intervention's own result (which can remove
the sample axis and a single Y column's axis, never the intervention axis); see the walk-
through in `check_shapes_table.py` (42 cases).

### 3.2 No causal path from X to Y (`fit_total_effect` / `predict_total_effect`; commit 6)

**Unpatched, this crashed:** `fit_total_effect` returned before storing the dataframe, and
`predict_total_effect` then failed in `get_vectorized_length` with
`AttributeError: 'CausalEffects' object has no attribute 'dataframe'` (the `return np.zeros(...)`
line after it was unreachable; zeros would also have been wrong unless Y is centred).

Now, without a causal path, E[Y | do(X=x)] does not depend on x:

- **No conditions S:** `fit_total_effect` computes the mean of Y with
  `dataframe.construct_array(X=[], Y=listY, Z=[], cut_off='max_lag', mask_type=...)`, so the
  **mask and missing values are handled as in a fit**, and **no time steps are cut** for lags
  that do not exist here. (A first version took `nanmean` of `dataframe.values` directly: it
  ignored the mask, giving 55.0 instead of 5.0 in a test with a masked offset half; Rebecca
  called both limitations "quite serious".) The mean is stored in `self._no_path_y_mean`.
- **With conditions S:** E[Y | do(x), S=s] = E[Y | S=s]. `fit_total_effect` fits a `Models`
  regression of Y on S, **with S in the role of X** and no adjustment set (tigramite's `Models`
  cannot fit with an empty X), using `conditional_estimator` if given, else `estimator`
  (tigramite's own rule for conditioning on S), with the given `data_transform` and
  `mask_type`. `predict_total_effect` evaluates it at `conditions_data`; `aggregation_func`,
  the transform flag, `return_further_pred_results` and `as_cube` work as with a path.
- The dataframe is stored in both cases (needed for shapes and cubes). Docs (Returns) describe
  this.

### 3.3 Which fit was called: `fitted_method` (commit 4)

Both fit methods set `self.fitted_method` (`None` in `__init__`, documented in a new
Attributes section of the class docstring, in Jakob's PCMCI style): reset to `None` at the
start of a fit, set to `'total'`/`'wright'` only when the fit succeeds (also without a causal
path). Both predict methods call `_check_fitted`, which raises e.g.
"predict_wright_effect needs fit_wright_effect; this object was last fitted with
fit_total_effect." Before, mixing the methods gave `KeyError: 'xyz'` or "y not yet fitted";
predicting without fitting gave an `AttributeError`.

**Input checks come first**, so a failed call stores nothing and an earlier fit stays usable:
in `fit_total_effect` the `self.N != dataframe.N` check (moved from further down, one copy);
in `fit_wright_effect` the vector-data check and the `data_transform` check (moved above the
no-path return, so they also apply without a path).

### 3.4 Wright method (commit 7)

- Rejects vector variables (unchanged, but now checked first and also without a path).
- Without a causal path it still returns **zeros**, which is **correct for Wright**: its
  prediction is path coefficients times x with **no intercept**, i.e. the effect relative to
  do(X=0) (Rebecca found this surprising; she would rather have either coefficients or levels,
  see open items). Documented in Returns and in `intervention_data` ("pass the change in X of
  interest (or anomalies, if X is an anomaly)").

### 3.5 Bootstrap without a causal path (commit 5)

`fit_bootstrap_of` crashed (`self.model` did not exist). Rebecca's decision: no resampling;
`predict_bootstrap_of` repeats the full-data prediction, giving a **zero-width interval**
(mean of Y, E[Y|S=s], or 0 for Wright). An intermediate version that bootstrapped the mean of
Y was dropped at her request.

### 3.6 Documentation and error messages (commits 1 and 3)

- `dim(X)`, `dim(S)`, `dim(Y)` = numbers of **columns** (vector variables count their
  components), defined once at the top of `predict_total_effect` and
  `Models.get_general_prediction` (Rebecca chose a new name over `len(...)`, which counts
  variables). Wright docs keep `len(...)`, correct there.
- Error messages print the expected number, e.g. "1D intervention_data (a single
  intervention) must have length dim(X) = 2 (the number of columns of X)."; with a fitted
  transform and `transform_interventions_and_prediction=False`, "... (the number of columns of X
  after the data_transform)".
- Returns: "If estimate_confidence = True" -> "If return_further_pred_results = True"
  (`estimate_confidence` does not exist).
- `transform_interventions_and_prediction` docs: with False and a transform, inputs and
  prediction are in the transformed space.

### 3.7 Data transforms that change the number of columns (PCA), in `models.py` (commits 2 and 3)

Per-vector transforms (`transform_by_vector`, `vector_transform`) exist only in Rebecca's
branch (not upstream; upstream already fails at fit time with PCA). Three bugs fixed:

1. **Inverse transform used the original widths** -> `IndexError` with PCA and
   `transform_interventions_and_prediction=True`. The fit now records each variable's width
   after its transform in `fit_results['transformed_lengths']`; the inverse finds each Y
   variable's columns from `fit_results['vector_nodes']` (positions) and checks them against
   the recorded width (`get_transformed_index_dict`).
2. **Shape check in `predict_total_effect` used the original dim(X)** even when inputs must be
   in transformed space -> no input could pass. It now uses the transformed width in that case.
3. **A `.squeeze()` after the inverse transform averaged Y's columns together** (silently!)
   when there is no adjustment set (one sample), a vector Y, any transform and
   `transform_interventions_and_prediction=True`: true [1, 2] came out as [1.5]. Removed
   (`demo_squeeze_bug.py`). Rebecca may have been affected if she used empty adjustment sets
   with a transform.

`Models.get_transformed_length(xyzid)` is a new method (with docstring) replacing the nested
`_calc_transformed_length` in `get_general_prediction`; written with Rebecca's existing
`_get_indices` (her suggestion), and used by `predict_total_effect` too.

### 3.8 `dev/gridded_dataframe.py` (commit 9)

`GriddedDataFrame`, a subclass of tigramite's `DataFrame`, built from iris cubes in one step
(`from_cubes`), keeping each variable's grid, cell areas and a template cube. Its module
docstring documents the design in detail (general grids: rectilinear, curvilinear,
unstructured, rotated, single points; grid check within 2% of the nearest-neighbour spacing,
plus cell corners when both sides have bounds; 0.005 degrees for one-point grids without
bounds; exact duplicate gridpoints refused; coincident points such as pole rows merged when
their data are identical and restored afterwards). Main methods: `to_vector`, `to_field`,
`to_cube` (one variable; no time axis is rebuilt, at Rebecca's request), `to_static_cubes`
(several variables side by side, e.g. a prediction; renamed from `y_to_cube` on 14 Dec),
`column_weights`, `column_coords`, and the module function `prediction_to_cube`.
Variables can be given by name or index.

`dev/partial_out_lowrank.py` (`PartialOutLowRank`, `fit_total_effect_lowrank`,
`pooled_alpha_rank`) and `dev/partialling_out.py` are partialling-out / reduced-rank
estimators from an earlier session. `PartialOutLowRank` combines ideas from a reduced-rank
estimator by Jakob (`tigramite_lowrank.py`, not included: Rebecca has settled on
`PartialOutLowRank` and dropped Jakob's file).

---

## 4. Open items

1. **Returns shape inconsistency** (Jakob to decide; Rebecca has written to him): with a single
   Y column, tigramite squeezes the prediction to (n_interventions,), but the no-path mean is
   (n_interventions, 1). `to_cubes` handles both.
2. **Y's distribution without a causal path**: with a non-reducing `aggregation_func`, the
   consistent no-path answer would be Y's observed distribution (or Y given S); currently the
   mean is returned. Rebecca: "tempted to leave that for later".
3. **Wright's prediction semantics** (effect without intercept). Options discussed: store the
   summed effect (`# self.effect = effect` is commented out in `fit_wright_effect`) and offer
   a way to return it; return levels E[Y] + beta (x - E[X]) for total effects. Not decided;
   would change upstream behaviour, so possibly for Jakob.
4. **`fit_wright_effect` has no `self.N != dataframe.N` check**; offered, not answered.
5. **`to_static_cubes`'s first parameter is still called `listY`**; renaming to `variables` was
   offered.
6. **Whether `gridded_dataframe.py` goes into tigramite** (and where); the `as_cube`
   docstring names `GriddedDataFrame` as an example of a dataframe with `to_static_cubes`.
7. Older, from the first session: an iris-only versus numpy-path design question for
   `gridded_dataframe.py`, and comparing `PartialOutLowRank` magnitudes with RidgeCV in her
   real analysis.
8. In `ENSO_NAO.ipynb`, cells 47 and 66 unpack `R, _ = ce.predict_total_effect(...)` without
   `return_further_pred_results=True`; this only works with exactly two interventions (cell
   66 may use her own wrapper). Mentioned to her, not acted on.

---

## 5. Tests (`dev/tests_patch/`)

Run from the repository root: `python dev/tests_patch/run_all.py`. Each script imports
`_setup.py`, which puts the repository root (patched tigramite) and `dev/` first on
`sys.path`. A script passes if it exits cleanly, prints no line starting with `FAIL`, and
matches its `expected_*.txt` where one exists.

| Script | What it checks |
|---|---|
| `test_pred_cube.py` | prediction -> cubes; also the shared setup (SST/PSL test fields) that other scripts `exec` |
| `test_as_cube.py` | `as_cube` shapes and values, 1D/2D input, several Y, no causal path (mean of Y ~1013 hPa) |
| `test_samples_cube.py` | non-reducing `aggregation_func`: `sample` dimension, quantiles, several Y, errors |
| `test_pca_cube.py`, `check_pca_samples_cube.py` | `as_cube` with a PCA transform (with/without adjustment set), samples with PCA |
| `test_pca_transform.py` | PCA widths recorded, inverse transform, shape checks for both flag values |
| `test_nopath.py` | no causal path: mask, missing values, no lag cut-off, with S (+ mask, + transform), bootstrap |
| `check_nopath_with_S_cube.py` | no path with an SST field as S, cubes = direct regression |
| `check_by_commit.py` | one line per commit's feature, for the review (section 1.4) |
| `check_shapes_table.py` (+ expected) | 42 combinations of adjustment set, Y type, transform and input shape |
| `check_nonreducing_aggregation.py` | identity aggregation gives sample cubes |
| `compare_regression_unpatched.py`, `compare_bootstrap_unpatched.py` (+ expected) | numbers identical to unpatched tigramite (expected outputs were produced with unpatched `ada562d`) |
| `demo_squeeze_bug.py` | the fixed column-averaging bug ([[1, 2]] now) |
| `test_gdf.py`, `test_merge.py`, `test_grids.py`, `test_tolerance.py`, `test_distinct.py`, `test_scalar.py`, `test_point_bounds.py`, `test_time.py` | `GriddedDataFrame`: grids, tolerance, duplicates, pole merging, scalar/one-point grids, bounds, `to_cube` by name |
| `test_rh.py`, `test_tigramite.py`, `test_lowrank.py`, `test_lowrank_tig.py` | the partialling-out and low-rank estimators with tigramite |

Most scripts print lines starting `OK`/`FAIL`; `test_rh.py` and `test_tigramite.py` print
estimates to compare with the true values they state.
