"""Merging copies: pole-row gridpoints with identical data become one column (with their summed
area), are restored by vector_to_gridded_data / vector_to_cube, and are averaged by
gridded_data_to_vector; rows whose values differ are not merged; gaps; exact repeats of
(lat, lon) still refused; mask and data_type must agree across copies; and a fit with a
global gridded Y whose pole rows are copies. Each check prints OK or FAIL."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
import sys, warnings

import importlib, numpy as np, iris, iris.cube, iris.coords
from cf_units import Unit
import gridded_dataframe; importlib.reload(gridded_dataframe)
from gridded_dataframe import GriddedDataFrame
from tigramite.causal_effects import CausalEffects
from partial_out_lowrank import PartialOutLowRank, fit_total_effect_lowrank
warnings.filterwarnings("ignore", category=FutureWarning)
ok = lambda c: "OK " if c else "FAIL"
rng = np.random.default_rng(3); T = 300
nlat, nlon = 12, 16
lat = np.linspace(-90, 90, nlat); lon = np.arange(nlon) * 360.0 / nlon

def cube(data, name='psl', units='hPa', t0=0):
    """A (time, lat, lon) cube on the global grid with pole rows.

    Inputs:
        data: values (T, nlat, nlon).
        name, units: the cube's var_name and units.
        t0: offset of the time points in days."""
    t = iris.coords.DimCoord(np.arange(T) * 365.0 + t0, standard_name='time',
                             units=Unit('days since 1850-01-01', calendar='noleap'))
    return iris.cube.Cube(data, var_name=name, units=units, dim_coords_and_dims=[
        (t, 0), (iris.coords.DimCoord(lat, standard_name='latitude', units='degrees'), 1),
        (iris.coords.DimCoord(lon, standard_name='longitude', units='degrees'), 2)])

def build(c):
    """The GriddedDataFrame of cube c, and the warnings it gave about merged copies.

    Input:
        c: the cube."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        df = GriddedDataFrame.from_cubes(c)
    return df, [str(x.message) for x in w if "identical data" in str(x.message)]

# 1. pole rows are copies of one value per time step (as CAM-FV's polar averaging would give)
d = rng.normal(size=(T, nlat, nlon))
d[:, 0, :] = d[:, 0, :1]; d[:, -1, :] = d[:, -1, :1]
df, msgs = build(cube(d))
n_cols = int(df.vector_lengths[0])
print(ok(n_cols == (nlat - 2) * nlon + 2 and len(msgs) == 1), f"pole rows that are copies: {n_cols} columns "
      f"(= {nlat-2} rows x {nlon} + 2 poles); warning: {msgs[0][:70] if msgs else None}...")
g = df.grids[0]
row_area = g.cell_area.reshape(nlat, nlon)
w = df.column_weights(0)
print(ok(np.isclose(w[0], row_area[0].sum()) and np.isclose(w[-1], row_area[-1].sum())),
      "the column for each pole carries the summed area of its row (the polar cap)")
print(ok(np.isclose(w.sum(), g.cell_area.sum())), "total weight unchanged by merging")
full = df.vector_to_gridded_data(0, df.values[0])
print(ok(np.allclose(full, d)), "vector_to_gridded_data restores every copy: the full gridded data equal the original data")
cb = df.vector_to_cube(0, df.values[0][7])
print(ok(np.allclose(cb.data, d[7]) and not np.ma.is_masked(cb.data)), "vector_to_cube restores the pole rows too")
print(ok(np.allclose(df.gridded_data_to_vector(0, d[7]), df.values[0][7])), "gridded_data_to_vector of gridded data with the same copies gives the column values")
f2 = d[7].copy(); f2[0, :] = np.linspace(0, 1, nlon)
expected = (f2[0] * row_area[0]).sum() / row_area[0].sum()
print(ok(np.isclose(df.gridded_data_to_vector(0, f2)[0], expected)), "gridded data whose pole values differ gets their area-weighted mean")

# a mask that agrees across the copies is kept with them; one that differs on a copy is refused,
# since only one column (and its mask) is kept per set of copies
m = np.zeros((T, nlat * nlon), int); m[:5, :nlon] = 1                    # whole south-pole row
dmk = GriddedDataFrame.from_cubes(cube(d), mask=m)
print(ok(dmk.mask[0].shape == (T, n_cols) and dmk.mask[0][:5, 0].all()), "a mask equal across copies: kept with the merged column")
m[:5, 1] = 0                                                             # one copy differs
try:
    GriddedDataFrame.from_cubes(cube(d), mask=m); print("FAIL a mask differing across copies was accepted")
except ValueError as e:
    print(ok("different mask" in str(e)), "a mask differing across copies: clear error")
# the same for data_type (0 continuous, 1 discrete)
dt = np.zeros((T, nlat * nlon), int); dt[:, 1] = 1                       # one south-pole copy discrete
try:
    GriddedDataFrame.from_cubes(cube(d), data_type=dt); print("FAIL a data_type differing across copies was accepted")
except ValueError as e:
    print(ok("different data_type" in str(e)), "a data_type differing across copies: clear error")

# weighting='land' with a land fraction that differs between the pole-row copies (separate
# wedges): the pole's column weight is the land area of the whole cap, the sum of area x fraction
cl = cube(d)
lf = rng.uniform(0, 1, (nlat, nlon))
cl.add_ancillary_variable(iris.coords.AncillaryVariable(lf, standard_name='land_area_fraction', units='1'), (1, 2))
dfl = GriddedDataFrame.from_cubes(cl, weighting=['land'])
wl = dfl.column_weights(0)
print(ok(np.isclose(wl[0], (row_area[0] * lf[0]).sum()) and np.isclose(wl[-1], (row_area[-1] * lf[-1]).sum())),
      "weighting='land': each pole's column carries the land area of its whole cap")

# 2. pole rows whose values differ: nothing is merged
d2 = rng.normal(size=(T, nlat, nlon))
df2, msgs2 = build(cube(d2))
print(ok(int(df2.vector_lengths[0]) == nlat * nlon and not msgs2), "pole rows with different values: all kept, no warning")

# 3. a pole row made of two sets of copies
d3 = rng.normal(size=(T, nlat, nlon))
d3[:, 0, :8] = d3[:, 0, :1]; d3[:, 0, 8:] = d3[:, 0, 8:9]
df3, _ = build(cube(d3))
print(ok(int(df3.vector_lengths[0]) == (nlat - 1) * nlon + 2 and np.allclose(df3.vector_to_gridded_data(0, df3.values[0]), d3)),
      "a pole row with two sets of copies keeps one column per set, and is restored exactly")

# 4. copies with the same gaps (missing_flag) are still recognised as copies
d4 = d.copy(); d4[:5, 0, :] = np.nan
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    df4 = GriddedDataFrame.from_cubes(cube(d4), missing_flag=-999.)
print(ok(int(df4.vector_lengths[0]) == n_cols), "copies with identical gaps are merged too")

# 5. exact repeats of (lat, lon) are still an error
lon_rep = np.append(lon, 360.0)
c5 = iris.cube.Cube(rng.normal(size=(T, nlat, nlon + 1)), var_name='psl', dim_coords_and_dims=[
    (iris.coords.DimCoord(np.arange(T) * 365.0, standard_name='time', units=Unit('days since 1850-01-01', calendar='noleap')), 0),
    (iris.coords.DimCoord(lat, standard_name='latitude', units='degrees'), 1),
    (iris.coords.DimCoord(lon_rep, standard_name='longitude', units='degrees'), 2)])
try:
    GriddedDataFrame.from_cubes(c5); print("FAIL 0/360 repeat not caught")
except ValueError:
    print("OK  longitudes 0 and 360 both present: still refused")

# 6. fit with a global gridded Y whose pole rows are copies
X = rng.normal(size=(T, 20)); Z = rng.normal(size=(T, 20)); X = 0.7 * Z + 0.7 * X
B = np.outer(rng.normal(size=20), rng.normal(size=nlat * nlon)) * 0.1
Yf = X @ B + 0.2 * Z @ rng.normal(size=(20, nlat * nlon)) * 0.1 + rng.normal(size=(T, nlat * nlon))
Yf = Yf.reshape(T, nlat, nlon); Yf[:, 0, :] = Yf[:, 0, :1]; Yf[:, -1, :] = Yf[:, -1, :1]
idx = lambda a, n: iris.cube.Cube(a, var_name=n, dim_coords_and_dims=[
    (iris.coords.DimCoord(np.arange(T) * 365.0, standard_name='time', units=Unit('days since 1850-01-01', calendar='noleap')), 0)])
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    dfz = GriddedDataFrame.from_cubes([cube(Yf)], var_names=['PSL'])      # one gridded variable ...
    cubes = [idx(Z[:, i], f'z{i}') for i in range(3)] + [idx(X[:, i], f'x{i}') for i in range(3)]
    dff = GriddedDataFrame.from_cubes([idx(Z[:, 0], 'Z'), idx(X[:, 0], 'X'), cube(Yf)], var_names=['Z', 'X', 'PSL'])
g3 = np.array([[[''], ['-->'], ['-->']], [['<--'], [''], ['-->']], [['<--'], ['<--'], ['']]], dtype='<U3')
ce = CausalEffects(g3, graph_type='stationary_dag', X=[(1, 0)], Y=[(2, 0)])
fit_total_effect_lowrank(ce, dff, estimator=PartialOutLowRank(y_weights=dff.column_weights(2)))
p = np.asarray(ce.predict_total_effect(intervention_data=np.array([[0.], [1.]]))).reshape(2, -1)
resp = dff.vector_to_cube(2, p[1] - p[0])
print(ok(resp.shape == (nlat, nlon) and np.allclose(resp.data[0], resp.data[0, 0]) and np.allclose(resp.data[-1], resp.data[-1, 0])),
      f"fit with a global gridded Y: response cube {resp.shape}, pole rows restored as one value each")
