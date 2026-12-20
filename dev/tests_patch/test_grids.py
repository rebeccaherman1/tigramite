"""GriddedDataFrame on every supported grid type: rectilinear (any dimension order, uneven
latitudes), curvilinear (2D latitude/longitude, land, areacello), unstructured, rotated pole,
Grid.rectilinear from numpy axes, and a full workflow from a curvilinear SST variable to a
rectilinear PSL variable. Each check prints OK or FAIL."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
import sys, warnings

import importlib, numpy as np, iris, iris.cube, iris.coords, iris.coord_systems
import iris.analysis.cartography as cart
from cf_units import Unit
import gridded_dataframe; importlib.reload(gridded_dataframe)
from gridded_dataframe import Grid, GriddedDataFrame, EARTH_RADIUS
from tigramite.causal_effects import CausalEffects
from partial_out_lowrank import PartialOutLowRank, fit_total_effect_lowrank
warnings.filterwarnings("ignore", category=FutureWarning)
ok = lambda c: "OK " if c else "FAIL"
rng = np.random.default_rng(2); T = 300
tcoord = lambda t0=0: iris.coords.DimCoord(np.arange(T) * 365.0 + t0, standard_name='time',
                                           units=Unit('days since 1850-01-01', calendar='noleap'))

# ---------- 1. rectilinear, dimensions (time, lon, lat), no cell measure -------------------
lat, lon = np.array([-60., -20., 0., 15., 50.]), np.linspace(0, 330, 12)        # uneven latitudes
d = rng.normal(size=(T, 12, 5))
c_rect = iris.cube.Cube(d, var_name='psl', units='hPa', dim_coords_and_dims=[
    (tcoord(), 0), (iris.coords.DimCoord(lon, standard_name='longitude', units='degrees'), 1),
    (iris.coords.DimCoord(lat, standard_name='latitude', units='degrees'), 2)])
df = GriddedDataFrame.from_cubes(c_rect)
g = df.grids[0]
print(ok(g.kind == 'rectilinear' and g.shape == (12, 5)), f"rectilinear: kind {g.kind}, shape {g.shape} (cube order kept)")
print(ok(np.allclose(df.values[0], d.reshape(T, -1))), "rectilinear: columns follow the cube's own order")
ref = c_rect[0].copy(); [c.guess_bounds() for c in (ref.coord('latitude'), ref.coord('longitude'))]
aw = cart.area_weights(ref).ravel()
print(ok(np.allclose(g.cell_area / g.cell_area.sum(), aw / aw.sum())), "rectilinear: exact areas from bounds match iris area_weights")
print(ok(np.allclose(df.vector_to_cube(0, df.values[0][5]).data, d[5])), "rectilinear: vector_to_cube restores the gridded data")
# an intervention cube in (lat, lon) order is recognised as the same grid
c_int = c_rect[0].copy(); c_int.transpose([1, 0])
print(ok(np.allclose(df.gridded_data_to_vector(0, c_int), d[0].ravel())), "rectilinear: intervention cube with dimensions swapped is matched")

# ---------- 2. curvilinear (ocean-like): 2D aux lat/lon on anonymous dims, areacello, land --
nj, ni = 6, 9
J, I = np.meshgrid(np.arange(nj), np.arange(ni), indexing='ij')
LAT2 = -25 + 10 * J + 1.5 * np.sin(I / 2.0)                    # distorted, not separable
LON2 = 150 + 15 * I + 2.0 * J
area2 = rng.uniform(0.5, 1.5, size=(nj, ni)) * 1e10
land2 = np.zeros((nj, ni), bool); land2[0, :3] = True; land2[4, 7:] = True
ocean2 = ~land2.ravel(); n2 = int(ocean2.sum())
fall = rng.normal(size=(T, nj * ni)); winter = 0.8 * fall + 0.6 * rng.normal(size=(T, nj * ni))

def curvi(data, name, t0):
    """A curvilinear (time, j, i) cube on LAT2/LON2, with land masked and an areacello measure.

    Inputs:
        data: values (T, nj * ni).
        name: the cube's var_name.
        t0: offset of the time points in days."""
    c = iris.cube.Cube(np.ma.masked_array(data.reshape(T, nj, ni), mask=np.broadcast_to(land2, (T, nj, ni))),
                       var_name=name, units='K', dim_coords_and_dims=[(tcoord(t0), 0)])
    c.add_aux_coord(iris.coords.AuxCoord(LAT2, standard_name='latitude', units='degrees'), (1, 2))
    c.add_aux_coord(iris.coords.AuxCoord(LON2, standard_name='longitude', units='degrees'), (1, 2))
    c.add_cell_measure(iris.coords.CellMeasure(area2, standard_name='cell_area', units='m2', measure='area'), (1, 2))
    return c
c_fall, c_win = curvi(fall, 'tos_fall', 240), curvi(winter, 'tos_winter', 350)
dfc = GriddedDataFrame.from_cubes([c_fall, c_win])
gc = dfc.grids[1]
print(ok(gc.kind == 'curvilinear' and int(dfc.vector_lengths[1]) == n2), f"curvilinear: kind {gc.kind}, {n2} ocean points kept")
print(ok(np.allclose(dfc.column_weights(1), area2.ravel()[ocean2])), "curvilinear: areas from the cell measure")
lat_c, lon_c = dfc.column_coords(1)
print(ok(np.allclose(lat_c, LAT2.ravel()[ocean2]) and np.allclose(lon_c, LON2.ravel()[ocean2])), "curvilinear: per-point coordinates")
pat = np.where(land2, np.nan, rng.normal(size=(nj, ni)))
pc = c_win[0].copy(data=np.ma.masked_invalid(pat))
pc_t = pc.copy(); pc_t.transpose([1, 0])
print(ok(np.allclose(dfc.gridded_data_to_vector(1, pc), pat.ravel()[ocean2]) and np.allclose(dfc.gridded_data_to_vector(1, pc_t), pat.ravel()[ocean2])),
      "curvilinear: intervention cube matched, also with its dimensions swapped")
back = dfc.vector_to_cube(1, dfc.gridded_data_to_vector(1, pc))
print(ok(back.coord('latitude').shape == (nj, ni) and np.allclose(back.coord('latitude').points, LAT2)
         and back.data.mask[land2].all()), "curvilinear: vector_to_cube keeps the 2D coordinates and masks land")
moved = pc.copy(); moved.coord('longitude').points = LON2 + 1.0
try:
    dfc.gridded_data_to_vector(1, moved); print("FAIL shifted grid not caught")
except ValueError:
    print("OK  curvilinear: a cube on a slightly different grid is refused")
print(ok(np.allclose(dfc.gridded_data_to_vector(1, np.where(land2, np.nan, pat)), pat.ravel()[ocean2])), "curvilinear: arrays shaped like the grid work too")

# ---------- 3. unstructured: one spatial dimension with 1D aux lat/lon, no cell measure ---
nc = 40
clat, clon = rng.uniform(-80, 80, nc), rng.uniform(0, 360, nc)
du = rng.normal(size=(T, nc))
c_un = iris.cube.Cube(du, var_name='psl', units='hPa', dim_coords_and_dims=[(tcoord(), 0)])
c_un.add_aux_coord(iris.coords.AuxCoord(clat, standard_name='latitude', units='degrees'), 1)
c_un.add_aux_coord(iris.coords.AuxCoord(clon, standard_name='longitude', units='degrees'), 1)
with warnings.catch_warnings(record=True) as wlist:
    warnings.simplefilter("always")
    dfu = GriddedDataFrame.from_cubes(c_un)
warned = any("cos(latitude)" in str(w.message) for w in wlist)
gu = dfu.grids[0]
print(ok(gu.kind == 'unstructured' and gu.shape == (nc,) and warned),
      f"unstructured: kind {gu.kind}, shape {gu.shape}; warns that cos(latitude) is only approximate")
print(ok(np.allclose(dfu.vector_to_cube(0, dfu.values[0][3]).data, du[3]) and dfu.vector_to_gridded_data(0, dfu.values[0][3]).shape == (nc,)),
      "unstructured: vector_to_cube / vector_to_gridded_data")

# ---------- 4. rotated pole ---------------------------------------------------------------
cs = iris.coord_systems.RotatedGeogCS(39.25, 198.0)
rlat, rlon = np.linspace(-20, 20, 7), np.linspace(-30, 30, 9)
dr = rng.normal(size=(T, 7, 9))
c_rot = iris.cube.Cube(dr, var_name='tas', units='K', dim_coords_and_dims=[
    (tcoord(), 0),
    (iris.coords.DimCoord(rlat, standard_name='grid_latitude', units='degrees', coord_system=cs), 1),
    (iris.coords.DimCoord(rlon, standard_name='grid_longitude', units='degrees', coord_system=cs), 2)])
dfr = GriddedDataFrame.from_cubes(c_rot)
gr = dfr.grids[0]
RL, RO = np.meshgrid(rlat, rlon, indexing='ij')
tlon, tlat = cart.unrotate_pole(RO.ravel(), RL.ravel(), 198.0, 39.25)
print(ok(gr.kind == 'rotated' and np.allclose(gr.lat, tlat) and np.allclose(gr.lon, tlon)),
      f"rotated pole: true coordinates computed (lat {gr.lat.min():.1f} to {gr.lat.max():.1f})")
refr = c_rot[0].copy(); [c.guess_bounds() for c in (refr.coord('grid_latitude'), refr.coord('grid_longitude'))]
band = np.abs(np.diff(np.sin(np.deg2rad(refr.coord('grid_latitude').bounds)), axis=1)).ravel()
print(ok(np.allclose(gr.cell_area / EARTH_RADIUS**2, np.outer(band, np.deg2rad(np.diff(refr.coord('grid_longitude').bounds, axis=1)).ravel()).ravel())
         and gr.area_unit == 'm2'),
      "rotated pole: exact areas (m2) from the rotated bounds")

# ---------- 5. numpy-only construction ------------------------------------------------------
gn = Grid.rectilinear(lat, lon)
print(ok(gn.shape == (5, 12) and gn.cell_area.size == 60), "Grid.rectilinear from 1D axes (no iris)")

# ---------- 6. full workflow: curvilinear SST -> rectilinear PSL ----------------------------
u = rng.normal(size=nj * ni); u[~ocean2] = 0; u /= np.linalg.norm(u)
latp, lonp = np.linspace(25, 75, 5), np.linspace(-80, 20, 6)
B = np.outer(u, rng.normal(size=30)) * 0.6
psl = winter @ B + 0.05 * fall @ rng.normal(size=(nj * ni, 30)) + rng.normal(size=(T, 30))
c_psl = iris.cube.Cube(psl.reshape(T, 5, 6), var_name='psl', units='hPa', dim_coords_and_dims=[
    (tcoord(350), 0), (iris.coords.DimCoord(latp, standard_name='latitude', units='degrees'), 1),
    (iris.coords.DimCoord(lonp, standard_name='longitude', units='degrees'), 2)])
df3 = GriddedDataFrame.from_cubes([c_fall, c_win, c_psl], var_names=['EN_ASO', 'EN_NDJ', 'NAO_JFM'])
g3 = np.array([[[''], ['-->'], ['-->']], [['<--'], [''], ['-->']], [['<--'], ['<--'], ['']]], dtype='<U3')
ce = CausalEffects(g3, graph_type='stationary_dag', X=[(1, 0)], Y=[(2, 0)])
fit_total_effect_lowrank(ce, df3, estimator=PartialOutLowRank(y_weights=df3.column_weights(2)))
upc = c_win[0].copy(data=np.ma.masked_array(u.reshape(nj, ni), mask=land2))
Iv = np.vstack([np.zeros(n2), df3.gridded_data_to_vector(1, upc)])
pred = np.asarray(ce.predict_total_effect(intervention_data=Iv)).reshape(2, 30)
resp = df3.vector_to_cube(2, pred[1] - pred[0])
truth = (u @ B).reshape(5, 6)
print(ok(np.corrcoef(resp.data.ravel(), truth.ravel())[0, 1] > 0.95),
      f"workflow (curvilinear SST -> PSL): response corr with truth {np.corrcoef(resp.data.ravel(), truth.ravel())[0,1]:.2f}, "
      f"amplitude ratio {np.linalg.norm(resp.data)/np.linalg.norm(truth):.2f}")
