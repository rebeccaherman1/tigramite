"""GriddedDataFrame basics on rectilinear SST and PSL data with a cell_area measure: building
from cubes (list, dict, single cube), cell areas, gridded_data_to_vector / vector_to_cube,
gaps (missing_flag), masks, the plain-array constructor, a full fit through tigramite with
PartialOutLowRank including a block bootstrap, and the columns being in the Grid's order.
Each check prints OK or FAIL."""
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
    """A (time, lat, lon) cube with T yearly time steps.

    Inputs:
        data: values (T, n_lat, n_lon).
        lat, lon: 1D axes.
        name, units: the cube's var_name and units.
        mask: optional (n_lat, n_lon) mask, e.g. land.
        area: if True, add a cell_area measure proportional to cos(latitude).
        t0: offset of the time points in days (e.g. fall vs winter means)."""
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
      "one Grid (coords, area, template) per gridded variable; none for the index")
d2 = GriddedDataFrame.from_cubes({'EN_NDJ': c_win, 'NAO_JFM': c_psl})
print(ok(list(d2.var_names.values() if isinstance(d2.var_names, dict) else d2.var_names) == ['EN_NDJ', 'NAO_JFM']), "from_cubes (dict): names from keys")
# a dict with var_names: they must be its keys, and give the order of the variables
d3 = GriddedDataFrame.from_cubes({'EN_NDJ': c_win, 'NAO_JFM': c_psl}, var_names=['NAO_JFM', 'EN_NDJ'])
print(ok(d3._names() == ['NAO_JFM', 'EN_NDJ'] and 1 in d3.grids and int(d3.vector_lengths[0]) == 30),
      "from_cubes (dict with var_names): variables in the order of var_names")
try:
    GriddedDataFrame.from_cubes({'EN_NDJ': c_win, 'NAO_JFM': c_psl}, var_names=['SST', 'PSL']); print("FAIL var_names not matching the dict's keys accepted")
except ValueError as e:
    print(ok("are not keys" in str(e)), "from_cubes (dict with var_names that are not its keys): clear error")
# var_names naming only some of the dict's keys: the others are left out, with a warning
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    d4 = GriddedDataFrame.from_cubes({'EN_NDJ': c_win, 'NAO_JFM': c_psl}, var_names=['NAO_JFM'])
left = [str(x.message) for x in w if "left out" in str(x.message)]
print(ok(d4._names() == ['NAO_JFM'] and len(left) == 1), "from_cubes (dict, var_names a subset of its keys): the rest left out, with a warning")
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
v_c = df.gridded_data_to_vector(2, pat_cube); v_a = df.gridded_data_to_vector(2, np.where(land, np.nan, u.reshape(6, 8)))
print(ok(np.allclose(v_c, u[ocean]) and np.allclose(v_a, u[ocean])), "gridded_data_to_vector from a cube and from an array agree")
try:
    df.gridded_data_to_vector(2, c_psl[0]); print("FAIL wrong grid not caught")
except ValueError:
    print("OK  a cube on another grid is refused")
cube_back = df.vector_to_cube(2, v_c, units='K')
print(ok(np.allclose(cube_back.data.compressed(), u[ocean]) and cube_back.data.mask[land].all()), "vector_to_cube: values back, land masked")
print(ok(isinstance(df.vector_to_cube(2, np.vstack([v_c, v_c])), iris.cube.CubeList)), "vector_to_cube with several rows -> CubeList")
try:
    df.gridded_data_to_vector(3, nino); print("FAIL index treated as gridded")
except KeyError:
    print("OK  a non-spatial variable is not treated as gridded")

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
# grids as a list, an entry per variable (None for a non-spatial variable), as with a dict
data_l = np.column_stack([np.where(np.broadcast_to(land.ravel(), (T, 48)), np.nan, winter), psl[:, :1]])
dl = GriddedDataFrame(data_l, [48, 1], grids=[Grid.rectilinear(lat_s, lon_s), None])
print(ok([int(x) for x in dl.vector_lengths] == [n_oc, 1] and list(dl.grids) == [0]),
      "plain-array constructor: grids as a list, None for a non-spatial variable")
try:
    GriddedDataFrame(data_l, [48, 1], grids=[Grid.rectilinear(lat_s, lon_s)]); print("FAIL a short grids list was accepted")
except ValueError as e:
    print(ok("entries for 2 variables" in str(e)), "grids list of the wrong length: clear error")
# data that is not a numpy array is refused, as by tigramite's DataFrame
try:
    GriddedDataFrame(data_l.tolist(), [48, 1], grids=[Grid.rectilinear(lat_s, lon_s), None])
    print("FAIL data as a list was accepted")
except TypeError as e:
    print(ok("must be np.ndarray" in str(e)), "data as a list: clear error")
# a mask of the wrong shape, or too few var_names, are refused against the full data, before
# anything is reduced
try:
    GriddedDataFrame(data_l, [48, 1], grids=[Grid.rectilinear(lat_s, lon_s), None], mask=np.zeros((T, 10)))
    print("FAIL a mask of the wrong shape was accepted")
except ValueError as e:
    print(ok(f"shape of data, ({T}, 49)" in str(e)), "mask of the wrong shape: clear error, with the full shape")
try:
    GriddedDataFrame(data_l, [48, 1], grids=[Grid.rectilinear(lat_s, lon_s), None], var_names=['SST'])
    print("FAIL too few var_names were accepted")
except ValueError as e:
    print(ok("1 var_names given for 2 variables" in str(e)), "too few var_names: clear error")
# grids as a dict keyed by variable name (as in var_names); an unknown name is refused
dk = GriddedDataFrame(data_l, [48, 1], grids={'SST': Grid.rectilinear(lat_s, lon_s)}, var_names=['SST', 'IDX'])
print(ok([int(x) for x in dk.vector_lengths] == [n_oc, 1] and list(dk.grids) == [0]), "plain-array constructor: grids keyed by name")
try:
    GriddedDataFrame(data_l, [48, 1], grids={'TOS': Grid.rectilinear(lat_s, lon_s)}, var_names=['SST', 'IDX']); print("FAIL unknown grids key accepted")
except ValueError as e:
    print(ok("not in var_names" in str(e)), "grids keyed by an unknown name: clear error")
# an index that is not a variable, or a variable given both by name and by index: refused
for bad, text, label in (({5: Grid.rectilinear(lat_s, lon_s)}, "not variable indices", "grids keyed by an index out of range"),
                         ({'SST': Grid.rectilinear(lat_s, lon_s), 0: Grid.rectilinear(lat_s, lon_s)}, "more than once",
                          "grids giving a variable by name and by index")):
    try:
        GriddedDataFrame(data_l, [48, 1], grids=bad, var_names=['SST', 'IDX']); print(f"FAIL {label} accepted")
    except ValueError as e:
        print(ok(text in str(e)), f"{label}: clear error")

# --- full workflow through tigramite --------------------------------------------------------
df3 = GriddedDataFrame.from_cubes([c_fall, c_win, c_psl], var_names=['EN_ASO', 'EN_NDJ', 'NAO_JFM'])
g3 = np.array([[[''], ['-->'], ['-->']], [['<--'], [''], ['-->']], [['<--'], ['<--'], ['']]], dtype='<U3')
ce = CausalEffects(g3, graph_type='stationary_dag', X=[(1, 0)], Y=[(2, 0)])
fit_total_effect_lowrank(ce, df3, estimator=PartialOutLowRank(y_weights=df3.column_weights(2)))
I = np.vstack([np.zeros(n_oc), df3.gridded_data_to_vector(1, pat_cube)])
pred = np.asarray(ce.predict_total_effect(intervention_data=I)).reshape(2, 30)
resp = df3.vector_to_cube(2, pred[1] - pred[0], name='psl_response')
truth = (u @ B).reshape(5, 6)
print(ok(str(resp.units) == 'hPa' and resp.shape == (5, 6)),
      f"fit + predict: response cube {resp.shape} in {resp.units}; corr with truth "
      f"{np.corrcoef(resp.data.ravel(), truth.ravel())[0,1]:.2f}, amplitude ratio {np.linalg.norm(resp.data)/np.linalg.norm(truth):.2f}")
ce.fit_bootstrap_of(method='fit_total_effect',
                    method_args={'dataframe': df3, 'estimator': ce.model.model}, boot_samples=5, boot_blocklength=10)
ci = ce.predict_bootstrap_of(method='predict_total_effect', method_args={'intervention_data': I[1:]}, conf_lev=0.9)
print(ok(np.isfinite(ci).all()), "block bootstrap works with the gridded dataframe")

# --- the columns are in the Grid's order --------------------------------------------------
# each gridpoint holds a value that encodes its own position (lat x 1000 + lon); every column
# must then hold what its Grid entry says, for a (time, lat, lon) cube, the same transposed to
# (lon, time, lat), and a curvilinear (time, j, i) cube and its transpose (i, j, time)
code = lambda la, lo: np.round(la, 3) * 1000 + np.round(lo, 3)
tco = lambda: iris.coords.DimCoord(np.arange(4) * 365.0, standard_name='time',
                                   units=Unit('days since 1850-01-01', calendar='noleap'))


def columns_match(cube):
    """True if every column of the dataframe built from cube holds the code of its Grid entry.

    Input:
        cube: a cube whose values are code(lat, lon) of their gridpoint, at every time step."""
    d = GriddedDataFrame.from_cubes(cube)
    g = d.grids[0]
    return np.allclose(d.values[0], code(g.lat[g.kept], g.lon[g.kept])[None, :])


la1, lo1 = np.linspace(-60, 60, 5), np.arange(0, 360, 45.0)
L1, O1 = np.meshgrid(la1, lo1, indexing='ij')
c_rect = iris.cube.Cube(np.broadcast_to(code(L1, O1), (4,) + L1.shape).copy(), var_name='a', units='1',
                        dim_coords_and_dims=[(tco(), 0),
                                             (iris.coords.DimCoord(la1, standard_name='latitude', units='degrees'), 1),
                                             (iris.coords.DimCoord(lo1, standard_name='longitude', units='degrees'), 2)])
c_rect_t = c_rect.copy(); c_rect_t.transpose([2, 0, 1])
J, I = np.meshgrid(np.arange(4), np.arange(6), indexing='ij')
clat, clon = (-40 + 20 * J + 2 * I).astype(float), (100 + 15 * I + 3 * J).astype(float)
c_curv = iris.cube.Cube(np.broadcast_to(code(clat, clon), (4,) + clat.shape).copy(), var_name='b', units='1',
                        dim_coords_and_dims=[(tco(), 0)])
c_curv.add_aux_coord(iris.coords.AuxCoord(clat, standard_name='latitude', units='degrees'), (1, 2))
c_curv.add_aux_coord(iris.coords.AuxCoord(clon, standard_name='longitude', units='degrees'), (1, 2))
c_curv_t = c_curv.copy(); c_curv_t.transpose([2, 1, 0])
for cube_, label in ((c_rect, "(time, lat, lon)"), (c_rect_t, "(lon, time, lat)"),
                     (c_curv, "curvilinear (time, j, i)"), (c_curv_t, "curvilinear (i, j, time)")):
    print(ok(columns_match(cube_)), f"columns in the Grid's order: {label}")

# a template whose shape is not the grid's is refused when the Grid is made
try:
    Grid(L1, O1, template=c_rect[0, :2]); print("FAIL a template of the wrong shape was accepted")
except ValueError as e:
    print(ok("template has shape" in str(e)), "Grid with a template of the wrong shape: clear error")
