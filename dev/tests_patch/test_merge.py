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
    t = iris.coords.DimCoord(np.arange(T) * 365.0 + t0, standard_name='time',
                             units=Unit('days since 1850-01-01', calendar='noleap'))
    return iris.cube.Cube(data, var_name=name, units=units, dim_coords_and_dims=[
        (t, 0), (iris.coords.DimCoord(lat, standard_name='latitude', units='degrees'), 1),
        (iris.coords.DimCoord(lon, standard_name='longitude', units='degrees'), 2)])

def build(c):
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
full = df.to_field(0, df.values[0])
print(ok(np.allclose(full, d)), "to_field restores every copy: the full field equals the original data")
cb = df.to_cube(0, df.values[0][7])
print(ok(np.allclose(cb.data, d[7]) and not np.ma.is_masked(cb.data)), "to_cube restores the pole rows too")
print(ok(np.allclose(df.to_vector(0, d[7]), df.values[0][7])), "to_vector of a field with the same copies gives the column values")
f2 = d[7].copy(); f2[0, :] = np.linspace(0, 1, nlon)
expected = (f2[0] * row_area[0]).sum() / row_area[0].sum()
print(ok(np.isclose(df.to_vector(0, f2)[0], expected)), "a field whose pole values differ gets their area-weighted mean")

# 2. pole rows whose values differ: nothing is merged
d2 = rng.normal(size=(T, nlat, nlon))
df2, msgs2 = build(cube(d2))
print(ok(int(df2.vector_lengths[0]) == nlat * nlon and not msgs2), "pole rows with different values: all kept, no warning")

# 3. a pole row made of two sets of copies
d3 = rng.normal(size=(T, nlat, nlon))
d3[:, 0, :8] = d3[:, 0, :1]; d3[:, 0, 8:] = d3[:, 0, 8:9]
df3, _ = build(cube(d3))
print(ok(int(df3.vector_lengths[0]) == (nlat - 1) * nlon + 2 and np.allclose(df3.to_field(0, df3.values[0]), d3)),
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

# 6. fit with a global Y field whose pole rows are copies
X = rng.normal(size=(T, 20)); Z = rng.normal(size=(T, 20)); X = 0.7 * Z + 0.7 * X
B = np.outer(rng.normal(size=20), rng.normal(size=nlat * nlon)) * 0.1
Yf = X @ B + 0.2 * Z @ rng.normal(size=(20, nlat * nlon)) * 0.1 + rng.normal(size=(T, nlat * nlon))
Yf = Yf.reshape(T, nlat, nlon); Yf[:, 0, :] = Yf[:, 0, :1]; Yf[:, -1, :] = Yf[:, -1, :1]
idx = lambda a, n: iris.cube.Cube(a, var_name=n, dim_coords_and_dims=[
    (iris.coords.DimCoord(np.arange(T) * 365.0, standard_name='time', units=Unit('days since 1850-01-01', calendar='noleap')), 0)])
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    dfz = GriddedDataFrame.from_cubes([cube(Yf)], var_names=['PSL'])      # one field ...
    cubes = [idx(Z[:, i], f'z{i}') for i in range(3)] + [idx(X[:, i], f'x{i}') for i in range(3)]
    dff = GriddedDataFrame.from_cubes([idx(Z[:, 0], 'Z'), idx(X[:, 0], 'X'), cube(Yf)], var_names=['Z', 'X', 'PSL'])
g3 = np.array([[[''], ['-->'], ['-->']], [['<--'], [''], ['-->']], [['<--'], ['<--'], ['']]], dtype='<U3')
ce = CausalEffects(g3, graph_type='stationary_dag', X=[(1, 0)], Y=[(2, 0)])
fit_total_effect_lowrank(ce, dff, estimator=PartialOutLowRank(y_weights=dff.column_weights(2)))
p = np.asarray(ce.predict_total_effect(intervention_data=np.array([[0.], [1.]]))).reshape(2, -1)
resp = dff.to_cube(2, p[1] - p[0])
print(ok(resp.shape == (nlat, nlon) and np.allclose(resp.data[0], resp.data[0, 0]) and np.allclose(resp.data[-1], resp.data[-1, 0])),
      f"fit with a global field: response cube {resp.shape}, pole rows restored as one value each")
