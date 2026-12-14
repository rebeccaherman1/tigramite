import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
import sys, warnings; warnings.filterwarnings('ignore')

import importlib, numpy as np, iris, iris.cube, iris.coords, iris.analysis
from cf_units import Unit
import gridded_dataframe; importlib.reload(gridded_dataframe)
from gridded_dataframe import GriddedDataFrame
ok = lambda c: "OK " if c else "FAIL"
T = 25; rng = np.random.default_rng(7)
tc = lambda t0: iris.coords.DimCoord(np.arange(T) * 365.0 + t0, standard_name='time', units=Unit('days since 1850-01-01', calendar='noleap'))
la = iris.coords.DimCoord(np.linspace(-20, 20, 5), standard_name='latitude', units='degrees'); la.guess_bounds()
lo = iris.coords.DimCoord(np.arange(150, 270, 20.0), standard_name='longitude', units='degrees'); lo.guess_bounds()
land = np.zeros((5, 6), bool); land[0, :2] = True
sst = iris.cube.Cube(np.ma.masked_array(rng.normal(size=(T, 5, 6)), mask=np.broadcast_to(land, (T, 5, 6))),
                     var_name='tos', units='K', dim_coords_and_dims=[(tc(300), 0), (la, 1), (lo, 2)])
pc = iris.cube.Cube(rng.normal(size=T), var_name='nao_pc', units='1', dim_coords_and_dims=[(tc(30), 0)])
nino = sst.collapsed(['latitude', 'longitude'], iris.analysis.MEAN); nino.var_name = 'nino34'
df = GriddedDataFrame.from_cubes([sst, pc, nino], var_names=['EN', 'NAO_PC', 'NINO'])
blocks = np.split(df.values[0], np.cumsum([int(x) for x in df.vector_lengths])[:-1], axis=1)

c = df.to_cube(0, blocks[0][4])
print(ok(c.shape == (5, 6) and np.allclose(c.data.filled(np.nan)[~land], sst[4].data[~land]) and c.data.mask[land].all()),
      "field: one vector -> one map cube, land masked")
pred = blocks[0][:3]                                  # stands in for predictions for 3 interventions
cl = df.to_cube(0, pred)
print(ok(isinstance(cl, iris.cube.CubeList) and len(cl) == 3 and cl[2].shape == (5, 6)), "field: (3, n) predictions -> CubeList of 3 maps")
p0 = df.to_cube(1, np.array([0.7]), name='nao_response')
print(ok(p0.shape == () and np.isclose(p0.data, 0.7) and p0.name() == 'nao_response'), "plain time series: one predicted value -> a 0-d cube")
p3 = df.to_cube(1, np.array([[0.1], [0.2], [0.3]]))
print(ok(isinstance(p3, iris.cube.CubeList) and len(p3) == 3), "plain time series: predictions for 3 interventions -> CubeList")
n0 = df.to_cube(2, np.array([1.2]))
print(ok(n0.shape == () and n0.coord('latitude').bounds is not None), "area average: one value -> 0-d cube with its scalar coordinates and bounds")
try:
    df.to_cube(0, blocks[0], time=True); print("FAIL time= still accepted")
except TypeError:
    print("OK  the time argument is gone")

# --- variables by name ---
print(ok(np.allclose(df.to_cube('EN', blocks[0][4]).data.compressed(), df.to_cube(0, blocks[0][4]).data.compressed())),
      "to_cube by name equals by index")
print(ok(df.to_vector('EN', sst[4]).shape == (int(df.vector_lengths[0]),)), "to_vector by name")
print(ok(df.to_field('EN', blocks[0][4]).shape == (5, 6)), "to_field by name")
print(ok(np.allclose(df.column_weights('EN'), df.column_weights(0)) and len(df.column_coords('NINO')[0]) == 1),
      "column_weights / column_coords by name")
print(ok(df.to_cube('NAO_PC', 0.3).shape == ()), "a plain time-series variable by name")
print(ok(df.to_cube(np.int64(0), blocks[0][4]).shape == (5, 6)), "numpy integer index works too")
try:
    df.to_cube('EN_typo', blocks[0][4]); print("FAIL unknown name accepted")
except KeyError as e:
    print("OK  unknown name refused:", str(e)[:75])
try:
    df.to_cube(7, blocks[0][4]); print("FAIL index out of range accepted")
except KeyError as e:
    print("OK  index out of range refused:", str(e)[:75])
try:
    df.to_vector('NAO_PC', 1.0); print("FAIL to_vector on a series var accepted")
except KeyError as e:
    print("OK  to_vector on a time-series variable refused:", str(e)[:70])
