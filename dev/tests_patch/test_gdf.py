import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
import sys, warnings; warnings.filterwarnings('ignore')

import importlib, numpy as np, iris, iris.cube, iris.coords
from cf_units import Unit
from tigramite.causal_effects import CausalEffects
import gridded_dataframe; importlib.reload(gridded_dataframe)
from gridded_dataframe import Grid, GriddedDataFrame
from partial_out_lowrank import PartialOutLowRank, fit_total_effect_lowrank
ok = lambda c: "OK " if c else "FAIL"
rng = np.random.default_rng(1); T = 400

def make_cube(data, lat, lon, name, units, mask=None, area=True, t0=0):
    t = iris.coords.DimCoord(np.arange(T) * 365.0 + t0, standard_name='time',
                             units=Unit('days since 1850-01-01', calendar='noleap'))
    la = iris.coords.DimCoord(lat, standard_name='latitude', units='degrees')
    lo = iris.coords.DimCoord(lon, standard_name='longitude', units='degrees')
    d = np.ma.masked_array(data, mask=np.broadcast_to(mask, data.shape) if mask is not None else False)
    c = iris.cube.Cube(d, var_name=name, units=units, dim_coords_and_dims=[(t, 0), (la, 1), (lo, 2)])
    if area:
        A = np.outer(np.cos(np.deg2rad(lat)), np.ones(len(lon))) * 1e10
        c.add_cell_measure(iris.coords.CellMeasure(A, standard_name='cell_area', units='m2', measure='area'), (1, 2))
    return c

lat_s, lon_s = np.linspace(-25, 25, 6), np.linspace(150, 280, 8)
lat_p, lon_p = np.linspace(25, 75, 5), np.linspace(-80, 20, 6)
land = np.zeros((6, 8), bool); land[0, :2] = land[5, 6:] = True; land[2, 7] = True
ocean = ~land.ravel(); n_oc = int(ocean.sum())
fall = rng.normal(size=(T, 48)); winter = 0.8 * fall + 0.6 * rng.normal(size=(T, 48))
u = rng.normal(size=48); u[~ocean] = 0; u /= np.linalg.norm(u)
B = np.outer(u, rng.normal(size=30)) * 0.6
psl = winter @ B + 0.05 * fall @ rng.normal(size=(48, 30)) + rng.normal(size=(T, 30))

c_fall = make_cube(fall.reshape(T, 6, 8), lat_s, lon_s, 'tos_fall', 'K', mask=land, t0=240)
c_win = make_cube(winter.reshape(T, 6, 8), lat_s, lon_s, 'tos_winter', 'K', mask=land, t0=350)
c_psl = make_cube(psl.reshape(T, 5, 6), lat_p, lon_p, 'psl', 'hPa', t0=350)
c_psl_t = c_psl.copy(); c_psl_t.transpose([0, 2, 1])             # (time, lon, lat)
c_psl_noarea = make_cube(psl.reshape(T, 5, 6), lat_p, lon_p, 'psl', 'hPa', area=False, t0=350)
nino = iris.cube.Cube(winter[:, ocean].mean(1), var_name='nino34', units='K',
                      dim_coords_and_dims=[(c_win.coord('time').copy(), 0)])

# --- building from cubes -----------------------------------------------------------------
df = GriddedDataFrame.from_cubes([c_fall, c_psl_t, c_win, nino], var_names=['EN_ASO', 'NAO_OND', 'EN_NDJ', 'NINO'])
print(ok([int(x) for x in df.vector_lengths] == [n_oc, 30, n_oc, 1]), "from_cubes (list): lengths", [int(x) for x in df.vector_lengths])
print(ok(np.allclose(df.values[0][:, :n_oc], fall[:, ocean]) and np.allclose(df.values[0][:, n_oc:n_oc + 30], psl.reshape(T, 5, 6).transpose(0, 2, 1).reshape(T, -1))),
      "values in the right columns; land dropped; (time, lon, lat) cube reordered")
print(ok(set(df.grids) == {0, 1, 2} and all(g.template is not None and not g.template.coords('time') for g in df.grids.values())),
      "one Grid (coords, area, template) per field variable; none for the index")
d2 = GriddedDataFrame.from_cubes({'EN_NDJ': c_win, 'NAO_JFM': c_psl})
print(ok(list(d2.var_names.values() if isinstance(d2.var_names, dict) else d2.var_names) == ['EN_NDJ', 'NAO_JFM']), "from_cubes (dict): names from keys")
d1 = GriddedDataFrame.from_cubes(c_win)
print(ok(int(d1.vector_lengths[0]) == n_oc), "from_cubes (single cube)")
print(ok(np.allclose(df.column_weights(1), np.tile(np.cos(np.deg2rad(lat_p)), 6) * 1e10)), "cell areas from the cell measure (in the cube's lon-lat order)")
dna = GriddedDataFrame.from_cubes([c_psl_noarea])
w0 = dna.column_weights(0); print(ok(np.allclose(w0/w0.sum(), np.repeat(np.cos(np.deg2rad(lat_p)), 6)/np.repeat(np.cos(np.deg2rad(lat_p)), 6).sum(), rtol=0.02)), "no cell measure -> exact areas from bounds (close to cos-latitude here)")
try:
    GriddedDataFrame.from_cubes([c_win, c_psl[:-1]]); print("FAIL different lengths not caught")
except ValueError:
    print("OK  cubes with different numbers of time steps are refused")

# --- conversions ---------------------------------------------------------------------------
pat_cube = c_win[0].copy(data=np.ma.masked_array(u.reshape(6, 8), mask=land))
v_c = df.to_vector(2, pat_cube); v_a = df.to_vector(2, np.where(land, np.nan, u.reshape(6, 8)))
print(ok(np.allclose(v_c, u[ocean]) and np.allclose(v_a, u[ocean])), "to_vector from a cube and from an array agree")
try:
    df.to_vector(2, c_psl[0]); print("FAIL wrong grid not caught")
except ValueError:
    print("OK  a cube on another grid is refused")
cube_back = df.to_cube(2, v_c, units='K')
print(ok(np.allclose(cube_back.data.compressed(), u[ocean]) and cube_back.data.mask[land].all()), "to_cube: values back, land masked")
print(ok(isinstance(df.to_cube(2, np.vstack([v_c, v_c])), iris.cube.CubeList)), "to_cube with several rows -> CubeList")
try:
    df.to_vector(3, nino); print("FAIL index treated as field")
except KeyError:
    print("OK  a time-series variable is not treated as a field")

# --- gaps, masks, plain-array constructor ----------------------------------------------------
w2 = winter.copy(); w2[:3, 10] = np.nan
cg = make_cube(w2.reshape(T, 6, 8), lat_s, lon_s, 'tos_winter', 'K', mask=land)
try:
    GriddedDataFrame.from_cubes([cg]); print("FAIL partial gaps without missing_flag not caught")
except ValueError:
    print("OK  partly missing ocean point without missing_flag -> clear error")
dg = GriddedDataFrame.from_cubes([cg], missing_flag=-999.)
print(ok(dg.grids[0].valid[10] and np.isnan(dg.values[0]).sum() == 3), "with missing_flag: point kept, gaps passed to tigramite")
dm = GriddedDataFrame.from_cubes([c_win, c_psl], mask=np.zeros((T, 48 + 30), int))
print(ok(dm.mask[0].shape == (T, n_oc + 30)), "mask reduced with the data")
dn = GriddedDataFrame(np.column_stack([np.where(np.broadcast_to(land.ravel(), (T, 48)), np.nan, winter), psl]),
                      [48, 30], grids={0: Grid.rectilinear(lat_s, lon_s), 1: Grid.rectilinear(lat_p, lon_p)})
print(ok([int(x) for x in dn.vector_lengths] == [n_oc, 30]), "plain-array constructor works without iris objects")

# --- full workflow through tigramite --------------------------------------------------------
df3 = GriddedDataFrame.from_cubes([c_fall, c_win, c_psl], var_names=['EN_ASO', 'EN_NDJ', 'NAO_JFM'])
g3 = np.array([[[''], ['-->'], ['-->']], [['<--'], [''], ['-->']], [['<--'], ['<--'], ['']]], dtype='<U3')
ce = CausalEffects(g3, graph_type='stationary_dag', X=[(1, 0)], Y=[(2, 0)])
fit_total_effect_lowrank(ce, df3, estimator=PartialOutLowRank(y_weights=df3.column_weights(2)))
I = np.vstack([np.zeros(n_oc), df3.to_vector(1, pat_cube)])
pred = np.asarray(ce.predict_total_effect(intervention_data=I)).reshape(2, 30)
resp = df3.to_cube(2, pred[1] - pred[0], name='psl_response')
truth = (u @ B).reshape(5, 6)
print(ok(str(resp.units) == 'hPa' and resp.shape == (5, 6)),
      f"fit + predict: response cube {resp.shape} in {resp.units}; corr with truth "
      f"{np.corrcoef(resp.data.ravel(), truth.ravel())[0,1]:.2f}, amplitude ratio {np.linalg.norm(resp.data)/np.linalg.norm(truth):.2f}")
ce.fit_bootstrap_of(method='fit_total_effect',
                    method_args={'dataframe': df3, 'estimator': ce.model.model}, boot_samples=5, boot_blocklength=10)
ci = ce.predict_bootstrap_of(method='predict_total_effect', method_args={'intervention_data': I[1:]}, conf_lev=0.9)
print(ok(np.isfinite(ci).all()), "block bootstrap works with the gridded dataframe")
