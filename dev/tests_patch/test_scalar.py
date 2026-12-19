"""Gridded variables with a scalar latitude and/or longitude: a single row (with and without
bounds), a single column, and a single point. Each check prints OK or FAIL."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
import sys, warnings; warnings.filterwarnings('ignore')

import importlib, numpy as np, iris, iris.cube, iris.coords
import iris.analysis.cartography as cart
from cf_units import Unit
import gridded_dataframe; importlib.reload(gridded_dataframe)
from gridded_dataframe import GriddedDataFrame
ok = lambda c: "OK " if c else "FAIL"
T = 30; rng = np.random.default_rng(0)
t = iris.coords.DimCoord(np.arange(T) * 365.0, standard_name='time', units=Unit('days since 1850-01-01', calendar='noleap'))
la = iris.coords.DimCoord(np.linspace(-60, 60, 5), standard_name='latitude', units='degrees'); la.guess_bounds()
lo = iris.coords.DimCoord(np.arange(8) * 45.0, standard_name='longitude', units='degrees'); lo.guess_bounds()
c = iris.cube.Cube(rng.normal(size=(T, 5, 8)), var_name='psl', units='hPa', dim_coords_and_dims=[(t, 0), (la, 1), (lo, 2)])
full = GriddedDataFrame.from_cubes(c).grids[0].cell_area.reshape(5, 8)

# a single row: scalar latitude 0, with bounds
row = c[:, 2, :]
df = GriddedDataFrame.from_cubes(row); g = df.grids[0]
print(ok(g.shape == (8,) and np.allclose(g.lat, 0) and np.allclose(df.values[0], row.data)), f"scalar latitude: shape {g.shape}, every column at latitude 0")
print(ok(np.allclose(g.cell_area, full[2])), "scalar latitude: areas from its bounds equal that row of the full grid")
cb = df.vector_to_cube(0, df.values[0][4])
print(ok(np.allclose(cb.data, row[4].data) and cb.coords('latitude') and not cb.coord_dims('latitude')), "vector_to_cube gives a row cube that keeps latitude as a scalar coordinate")
print(ok(np.allclose(df.gridded_data_to_vector(0, row[4]), row[4].data)), "gridded_data_to_vector accepts a row cube on the same latitude")
try:
    df.gridded_data_to_vector(0, c[4, 3, :]); print("FAIL a row at another latitude was accepted")
except ValueError:
    print("OK  a row at another latitude is refused")
ex = c.extract(iris.Constraint(latitude=0.0))
print(ok(int(GriddedDataFrame.from_cubes(ex).vector_lengths[0]) == 8), "extract(latitude=0) works the same way")

# the same row without latitude bounds
nb = row.copy(); nb.coord('latitude').bounds = None
gnb = GriddedDataFrame.from_cubes(nb).grids[0]
print(ok(np.allclose(gnb.cell_area / gnb.cell_area.sum(), full[2] / full[2].sum())), "scalar latitude without bounds: relative weights along the row still right")

# a single column: scalar longitude
col = c[:, :, 3]
dfc = GriddedDataFrame.from_cubes(col); gc = dfc.grids[0]
print(ok(gc.shape == (5,) and np.allclose(gc.lon, 135) and np.allclose(gc.cell_area, full[:, 3])), f"scalar longitude: shape {gc.shape}, areas = that column of the full grid")

# a single point: both scalar
pt = c[:, 2, 3]
dpt = GriddedDataFrame.from_cubes(pt)
print(ok(dpt.grids[0].kind == 'point' and int(dpt.vector_lengths[0]) == 1), f"single point (both scalar, cube shape {pt.shape}): one-point grid, one column")
