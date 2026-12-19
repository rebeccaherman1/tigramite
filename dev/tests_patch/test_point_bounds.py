"""One-point grids and cell bounds: an area average as a one-point grid, positions of points
without bounds (point_tolerance_deg), bounds on a regular grid (same, shrunk, reordered, or
missing), and a curvilinear grid with 4-corner bounds. Each check prints OK or FAIL."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
import sys, warnings; warnings.filterwarnings('ignore')

import importlib, numpy as np, iris, iris.cube, iris.coords, iris.analysis
from cf_units import Unit
import gridded_dataframe; importlib.reload(gridded_dataframe)
from gridded_dataframe import GriddedDataFrame, Grid
ok = lambda c: "OK " if c else "FAIL"
T = 40; rng = np.random.default_rng(5)
tc = lambda: iris.coords.DimCoord(np.arange(T) * 365.0, standard_name='time', units=Unit('days since 1850-01-01', calendar='noleap'))

def gridded(lat, lon, data=None, bounds=True):
    """A (time, lat, lon) cube.

    Inputs:
        lat, lon: 1D axes.
        data: values (T, n_lat, n_lon); random if None.
        bounds: if True, guess the cell bounds."""
    la = iris.coords.DimCoord(lat, standard_name='latitude', units='degrees')
    lo = iris.coords.DimCoord(lon, standard_name='longitude', units='degrees')
    if bounds:
        la.guess_bounds(); lo.guess_bounds()
    d = rng.normal(size=(T, len(lat), len(lon))) if data is None else data
    return iris.cube.Cube(d, var_name='ts', units='K', dim_coords_and_dims=[(tc(), 0), (la, 1), (lo, 2)])

def accepted(df, var, cube):
    """True if gridded_data_to_vector accepts the cube as being on the variable's grid.

    Inputs:
        df: a GriddedDataFrame.
        var: the variable (index or name).
        cube: the cube to check."""
    try:
        df.gridded_data_to_vector(var, cube); return True
    except ValueError:
        return False

# ---- 1. an area average (like a Nino3.4 index) as a one-point grid ----------------------
box = gridded(np.arange(-4.5, 5, 1.0), np.arange(190.5, 240, 1.0))          # 5S-5N, 190-240E
nino = box.collapsed(['latitude', 'longitude'], iris.analysis.MEAN)
print("     collapsed cube: shape", nino.shape, "| latitude scalar with bounds", nino.coord('latitude').bounds,
      "| longitude bounds", nino.coord('longitude').bounds)
df = GriddedDataFrame.from_cubes(nino, var_names=['nino34'])
g = df.grids[0]
print(ok(g.kind == 'point' and g.shape == () and int(df.vector_lengths[0]) == 1), f"area average -> one-point grid (kind {g.kind}), one column")
print(ok(np.isclose(np.rad2deg(g.spacing[0]), 10.0, atol=0.05)), f"its scale = shortest side of the box: {np.rad2deg(g.spacing[0]):.2f} deg (box is 10 x 50 deg)")
back = df.vector_to_cube(0, df.values[0][3])
print(ok(back.shape == () and np.isclose(back.data, nino[3].data) and back.coord('latitude').bounds is not None),
      "vector_to_cube gives a 0-d cube that keeps the scalar coordinates and their bounds")
print(ok(accepted(df, 0, nino[3])), "an index over the same box is accepted")
wide = gridded(np.arange(-9.5, 10, 1.0), np.arange(190.5, 240, 1.0)).collapsed(['latitude', 'longitude'], iris.analysis.MEAN)
print(ok(not accepted(df, 0, wide[3])), "an index over 10S-10N (same centre, different box) is refused: bounds differ")
nb = nino[3].copy(); nb.coord('latitude').bounds = None; nb.coord('longitude').bounds = None
print(ok(accepted(df, 0, nb)), "an index without bounds is compared by its centre only: accepted")
print(ok(np.isclose(df.gridded_data_to_vector(0, 1.5)[0], 1.5)), "a plain number works as the intervention for a one-point grid")

# ---- 2. a point without bounds: positions must agree to 0.001 degrees ----------------------
pt = gridded(np.array([10.0, 11.0]), np.array([20.0, 21.0]), bounds=False)[:, 0, 0]
dfp = GriddedDataFrame.from_cubes(pt, var_names=['p'])
print(ok(dfp.grids[0].spacing is None), "one-point grid without bounds has no spacing")
def moved(c, dlat):
    """A copy of the cube c with its latitude moved by dlat degrees."""
    c = c.copy(); c.coord('latitude').points = c.coord('latitude').points + dlat; return c
rounded2 = pt[0].copy(); rounded2.coord('latitude').points = [10.005]; rounded2.coord('longitude').points = [19.995]
print(ok(accepted(dfp, 0, rounded2) and not accepted(dfp, 0, moved(pt[0], 0.008))),
      "  default: off by 0.005 deg in each coordinate (2-decimal rounding) -> accepted; 0.008 deg -> refused")
try:
    dfp.gridded_data_to_vector(0, moved(pt[0], 0.008), point_tolerance_deg=0.01); r1 = True
except ValueError:
    r1 = False
try:
    dfp.gridded_data_to_vector(0, moved(pt[0], 0.0008), point_tolerance_deg=0.0005); r2 = True
except ValueError:
    r2 = False
print(ok(r1 and not r2), "  adjustable: point_tolerance_deg=0.01 accepts 0.008 deg; =0.0005 refuses 0.0008 deg")

# ---- 3. bounds on a regular grid -------------------------------------------------------------
c = gridded(np.linspace(-60, 60, 7), np.arange(0, 360, 30.0))
dfg = GriddedDataFrame.from_cubes(c)
same = c[0].copy()
print(ok(accepted(dfg, 0, same)), "same grid with the same bounds: accepted")
shrunk = c[0].copy()
for name in ('latitude', 'longitude'):
    co = shrunk.coord(name); mid = co.points[:, None]; co.bounds = mid + 0.7 * (co.bounds - mid)
print(ok(not accepted(dfg, 0, shrunk)), "same centres, cells shrunk by 30%: refused")
flipped = c[0].copy(); flipped.coord('longitude').bounds = flipped.coord('longitude').bounds[:, ::-1]
print(ok(accepted(dfg, 0, flipped)), "bounds listed in the opposite order: accepted")
nobounds = c[0].copy(); nobounds.coord('latitude').bounds = None
print(ok(accepted(dfg, 0, nobounds)), "intervention cube without bounds: centres only, accepted")
dfn = GriddedDataFrame.from_cubes(gridded(np.linspace(-60, 60, 7), np.arange(0, 360, 30.0), bounds=False))
print(ok(accepted(dfn, 0, shrunk)), "dataframe grid without bounds (guessed areas only): centres only, accepted")
print(ok(Grid.rectilinear(np.linspace(-60, 60, 7), np.arange(0, 360, 30.0)).vertices[0].shape == (84, 4)),
      "Grid.rectilinear also stores cell corners (guessed halfway between points)")

# ---- 4. curvilinear grid with 4-vertex bounds -----------------------------------------------
nj, ni = 5, 6
J, I = np.meshgrid(np.arange(nj), np.arange(ni), indexing='ij')
LAT = -20 + 10 * J + np.sin(I); LON = 150 + 12 * I + J
VLAT = np.stack([LAT - 5, LAT - 5, LAT + 5, LAT + 5], -1); VLON = np.stack([LON - 6, LON + 6, LON + 6, LON - 6], -1)
def curvi(vlat, vlon, t=T):
    """A curvilinear cube on LAT/LON with the given cell corners.

    Inputs:
        vlat, vlon: corner latitudes and longitudes (nj, ni, 4).
        t: number of time steps; 0 for a cube without a time dimension."""
    cc = iris.cube.Cube(rng.normal(size=(t, nj, ni)), var_name='tos', dim_coords_and_dims=[(tc(), 0)] if t else [])
    d0 = 1 if t else 0
    cc.add_aux_coord(iris.coords.AuxCoord(LAT, bounds=vlat, standard_name='latitude', units='degrees'), (d0, d0 + 1))
    cc.add_aux_coord(iris.coords.AuxCoord(LON, bounds=vlon, standard_name='longitude', units='degrees'), (d0, d0 + 1))
    return cc
dfc = GriddedDataFrame.from_cubes(curvi(VLAT, VLON))
print(ok(dfc.grids[0].vertices[0].shape == (nj * ni, 4)), "curvilinear: 4 corners per cell stored")
rot = (np.roll(VLAT, 1, axis=-1), np.roll(VLON, 1, axis=-1))
print(ok(accepted(dfc, 0, curvi(*rot)[0])), "curvilinear: corners listed starting at another corner: accepted")
print(ok(not accepted(dfc, 0, curvi(VLAT + 2.0, VLON)[0])), "curvilinear: corners moved 2 deg (centres equal): refused")
