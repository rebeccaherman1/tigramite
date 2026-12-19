"""Turning values back into cubes (vector_to_cube) for a gridded variable, a non-spatial
variable and an area average, one row or several; every conversion by variable name as well
as by index; and a non-spatial (time, k) cube, e.g. k principal components. Each check prints
OK or FAIL."""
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
# each variable's columns of the data
columns = df.make_vector_node_dict([int(x) for x in df.vector_lengths], include_lag=False)
blocks = [df.values[0][:, columns[v]] for v in range(len(columns))]

# --- vector_to_cube for a gridded variable, a non-spatial variable and an area average ---
c = df.vector_to_cube(0, blocks[0][4])
print(ok(c.shape == (5, 6) and np.allclose(c.data.filled(np.nan)[~land], sst[4].data[~land]) and c.data.mask[land].all()),
      "gridded: one vector -> one map cube, land masked")
pred = blocks[0][:3]                                  # stands in for predictions for 3 interventions
cl = df.vector_to_cube(0, pred)
print(ok(isinstance(cl, iris.cube.CubeList) and len(cl) == 3 and cl[2].shape == (5, 6)), "gridded: (3, n) predictions -> CubeList of 3 maps")
p0 = df.vector_to_cube(1, np.array([0.7]), name='nao_response')
print(ok(p0.shape == () and np.isclose(p0.data, 0.7) and p0.name() == 'nao_response'), "non-spatial: one predicted value -> a 0-d cube")
p3 = df.vector_to_cube(1, np.array([[0.1], [0.2], [0.3]]))
print(ok(isinstance(p3, iris.cube.CubeList) and len(p3) == 3), "non-spatial: predictions for 3 interventions -> CubeList")
n0 = df.vector_to_cube(2, np.array([1.2]))
print(ok(n0.shape == () and n0.coord('latitude').bounds is not None), "area average: one value -> 0-d cube with its scalar coordinates and bounds")
try:
    df.vector_to_cube(0, blocks[0], time=True); print("FAIL time= still accepted")
except TypeError:
    print("OK  the time argument is gone")

# --- variables by name ---
print(ok(np.allclose(df.vector_to_cube('EN', blocks[0][4]).data.compressed(), df.vector_to_cube(0, blocks[0][4]).data.compressed())),
      "vector_to_cube by name equals by index")
print(ok(df.gridded_data_to_vector('EN', sst[4]).shape == (int(df.vector_lengths[0]),)), "gridded_data_to_vector by name")
print(ok(df.vector_to_gridded_data('EN', blocks[0][4]).shape == (5, 6)), "vector_to_gridded_data by name")
print(ok(np.allclose(df.column_weights('EN'), df.column_weights(0)) and len(df.column_coords('NINO')[0]) == 1),
      "column_weights / column_coords by name")
print(ok(df.vector_to_cube('NAO_PC', 0.3).shape == ()), "a non-spatial variable by name")
print(ok(df.vector_to_cube(np.int64(0), blocks[0][4]).shape == (5, 6)), "numpy integer index works too")
try:
    df.vector_to_cube('EN_typo', blocks[0][4]); print("FAIL unknown name accepted")
except KeyError as e:
    print("OK  unknown name refused:", str(e)[:75])
try:
    df.vector_to_cube(7, blocks[0][4]); print("FAIL index out of range accepted")
except KeyError as e:
    print("OK  index out of range refused:", str(e)[:75])
try:
    df.gridded_data_to_vector('NAO_PC', 1.0); print("FAIL gridded_data_to_vector on a series var accepted")
except KeyError as e:
    print("OK  gridded_data_to_vector on a non-spatial variable refused:", str(e)[:70])

# --- a non-spatial cube with a second dimension, (time, k), e.g. k principal components ------
# k columns, one variable; vector_to_cube gives a cube over the k components; to_cubes gives the
# input back, also with time as the second dimension
k = 3
pcs = iris.cube.Cube(rng.normal(size=(T, k)), var_name='nao_pcs', units='1',
                     dim_coords_and_dims=[(tc(30), 0), (iris.coords.DimCoord(np.arange(k), long_name='pc'), 1)])
pcs_t = pcs.copy(); pcs_t.transpose([1, 0])                              # (pc, time)
dk = GriddedDataFrame.from_cubes([sst, pcs, pcs_t], var_names=['EN', 'PCS', 'PCS_T'])
print(ok([int(x) for x in dk.vector_lengths][1:] == [k, k]), "(time, k) and (k, time) cubes: k columns each")
ck = dk.vector_to_cube('PCS', np.array([0.1, 0.2, 0.3]))
print(ok(ck.shape == (k,) and ck.coords('pc') and np.allclose(ck.data, [0.1, 0.2, 0.3])), "vector_to_cube of k values: a cube over the k components")
print(ok(dk.to_cubes('PCS') == pcs and dk.to_cubes('PCS_T') == pcs_t), "to_cubes: both rebuilt identically, time back in its place")
try:
    dk.vector_to_cube('PCS', np.array([0.1, 0.2])); print("FAIL a wrong number of values was accepted")
except ValueError as e:
    print(ok("has 3 columns" in str(e)), "vector_to_cube with the wrong number of values: clear error")
