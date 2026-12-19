"""What GriddedDataFrame keeps of a cube's metadata for the cubes it builds, and the units of
what goes in and comes out: time-constant information (e.g. the season of seasonal means, cell
methods) is kept while time-varying coordinates and ancillary variables are removed;
intervention cubes are converted to the variable's units; transformed values get unknown
units and a note; vectors_to_cubes takes units and names per variable; to_cubes rebuilds the
input cubes; automatic variable names are made unique (by location, then season, then
position). Each check prints OK or FAIL."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
import warnings

import importlib, numpy as np, iris, iris.cube, iris.coords
import iris.coord_categorisation as cat
from cf_units import Unit
import gridded_dataframe; importlib.reload(gridded_dataframe)
from gridded_dataframe import GriddedDataFrame
warnings.filterwarnings("ignore")
ok = lambda c: "OK " if c else "FAIL"
rng = np.random.default_rng(7)
lat, lon = np.linspace(-60, 60, 5), np.arange(0, 360, 60.0)


def seasonal_cube(n_years, var_name, units, day=258):
    """A (time, lat, lon) cube of seasonal means, one per year, as iris builds them:
    season and season_year coordinates, a 'time: mean within years' cell method, a height
    scalar, and two ancillary variables (one varying in time, one constant).

    Inputs:
        n_years: number of time steps (years).
        var_name, units: of the cube.
        day: day of the year of each time point (default 258, in September: season 'aso';
            e.g. 350, in December: season 'ndjfmamjj')."""
    t = iris.coords.DimCoord(np.arange(n_years) * 365.0 + day, standard_name='time',
                             units=Unit('days since 1850-01-01', calendar='noleap'))
    la = iris.coords.DimCoord(lat, standard_name='latitude', units='degrees')
    lo = iris.coords.DimCoord(lon, standard_name='longitude', units='degrees')
    la.guess_bounds(); lo.guess_bounds()
    c = iris.cube.Cube(rng.normal(size=(n_years, lat.size, lon.size)), var_name=var_name, units=units,
                       dim_coords_and_dims=[(t, 0), (la, 1), (lo, 2)])
    cat.add_season(c, 'time', seasons=['aso', 'ndjfmamjj'])
    cat.add_season_year(c, 'time', seasons=['aso', 'ndjfmamjj'])
    c.add_cell_method(iris.coords.CellMethod('mean', coords='time', intervals='1 year',
                                             comments='within years'))
    c.add_aux_coord(iris.coords.AuxCoord(2.0, standard_name='height', units='m'))
    c.add_ancillary_variable(iris.coords.AncillaryVariable(rng.random((n_years, lat.size, lon.size)),
                                                           long_name='quality', units='1'), (0, 1, 2))
    c.add_ancillary_variable(iris.coords.AncillaryVariable(np.ones((n_years, lat.size, lon.size)),
                                                           long_name='land_fraction', units='1'), (0, 1, 2))
    return c


# ---------- 1. a seasonal-mean gridded variable: what its result cubes keep ----------------
# season (the same every year), cell methods, scalar coordinates and the constant ancillary
# variable stay; time, season_year and the varying ancillary variable are removed
c = seasonal_cube(20, 'tas', 'K')
df = GriddedDataFrame.from_cubes(c)
out = df.vector_to_cube(0, df.values[0][3])
kept = [x.name() for x in out.coords()]
print(ok(out.coords('season') and out.coord('season').points[0] == 'aso'), "seasonal gridded variable: season = 'aso' kept")
print(ok(not out.coords('time') and not out.coords('season_year')), f"seasonal gridded variable: time and season_year removed; coords {kept}")
print(ok(len(out.cell_methods) == 1 and out.cell_methods[0].method == 'mean'), f"seasonal gridded variable: cell method kept: {out.cell_methods[0]}")
print(ok([a.name() for a in out.ancillary_variables()] == ['land_fraction']),
      "seasonal gridded variable: constant ancillary variable kept, varying one removed")
print(ok(out.coords('height') and out.attributes == c.attributes), "seasonal gridded variable: scalar coordinates and attributes kept")

# a non-spatial variable (e.g. an index) keeps its season the same way
ts = c.collapsed(['latitude', 'longitude'], iris.analysis.MEAN)
dts = GriddedDataFrame.from_cubes([ts], var_names=['index'])
tmpl = dts.templates[0]
print(ok(tmpl.coords('season') and not tmpl.coords('season_year') and not tmpl.coords('time')),
      "seasonal non-spatial variable: season kept, time and season_year removed")

# a single time step: nothing varies, so everything is kept
d1 = GriddedDataFrame.from_cubes(seasonal_cube(1, 'tas', 'K'))
t1 = d1.templates[0]
print(ok(t1.coords('time') and t1.coords('season_year') and len(t1.ancillary_variables()) == 2),
      "single time step: time, season_year and both ancillary variables kept")

# ---------- 2. intervention cubes are converted to the variable's units ------------------------
pattern = c[0].copy()
v_k = df.gridded_data_to_vector(0, pattern)
pattern_c = pattern.copy(); pattern_c.convert_units('celsius')
print(ok(np.allclose(df.gridded_data_to_vector(0, pattern_c), v_k)), "intervention cube in degC: converted to K, same vector")
pattern_bad = pattern.copy(); pattern_bad.units = 'hPa'
try:
    df.gridded_data_to_vector(0, pattern_bad); print("FAIL intervention cube in hPa for a K variable was accepted")
except ValueError as e:
    print(ok("cannot be converted" in str(e)), "intervention cube in hPa for a K variable: clear error")

# ---------- 3. transformed values: unknown units and a note -------------------------------------
tr = df.vector_to_cube(0, df.values[0][3], transformed='StandardScaler()')
print(ok(tr.units.is_unknown() and 'StandardScaler()' in tr.attributes['data_transform']),
      f"transformed=...: units {tr.units}, attribute: {tr.attributes['data_transform']}")
tr2 = df.vector_to_cube(0, df.values[0][3], transformed=True, units='1')
print(ok(str(tr2.units) == '1' and 'data_transform' in tr2.attributes), "transformed=True with units: the given units win, note kept")

# ---------- 4. vectors_to_cubes: units and names per Y variable ----------------------------------
c2 = seasonal_cube(20, 'psl', 'hPa')
df2 = GriddedDataFrame.from_cubes([c, c2], var_names=['tas', 'psl'])
row = df2.values[0][0]
cubes = df2.vectors_to_cubes([(0, 0), (1, 0)], row, units=['K s-1', 'hPa s-1'], name=['dtas', 'dpsl'])
print(ok(str(cubes['tas'].units) == 'K s-1' and str(cubes['psl'].units) == 'hPa s-1' and cubes['psl'].name() == 'dpsl'),
      "vectors_to_cubes: units and names per Y variable")
cubes = df2.vectors_to_cubes([(0, 0), (1, 0)], row)
print(ok(str(cubes['tas'].units) == 'K' and str(cubes['psl'].units) == 'hPa'), "vectors_to_cubes: default units are each variable's own")

# ---------- 5. to_cubes: the input cubes rebuilt from the dataframe ---------------------------
# a float32 gridded variable with its dimensions in (lon, time, lat) order, land masked, a gap
# filled with missing_flag, and all the seasonal metadata; and a non-spatial variable: both
# come back identical
f = seasonal_cube(20, 'tos', 'K')
d = np.ma.masked_array(f.data.astype(np.float32), mask=np.zeros(f.shape, bool))
d.mask[:, 0, :2] = True                                                # land
d[4, 2, 3] = np.ma.masked                                              # a gap in an ocean point
f.data = d
f.transpose([2, 0, 1])
idx = ts.copy(); idx.data = idx.data.astype(np.float32)
dr = GriddedDataFrame.from_cubes([f, idx], var_names=['tos', 'index'], missing_flag=-999.)
back = dr.to_cubes()
print(ok(back[0] == f and back[0].dtype == np.float32 and back[0].coord_dims('time') == (1,)),
      "to_cubes: gridded variable identical (data, mask, gap, float32, dimension order, metadata)")
print(ok(back[0].coords('season_year') and len(back[0].ancillary_variables()) == 2),
      "to_cubes: time-varying season_year and ancillary variables kept")
print(ok(back[1] == idx and dr.to_cubes('index') == idx), "to_cubes: non-spatial variable identical; one variable by name")

# ---------- 6. variable names: from a CubeList, made unique, repeated names refused -----------
# fall and winter SST, both var_name 'tos', over the same region: told apart by their season
fall, winter = seasonal_cube(20, 'tos', 'K'), seasonal_cube(20, 'tos', 'K', day=350)
dn = GriddedDataFrame.from_cubes(iris.cube.CubeList([fall, winter]))
print(ok(dn.var_names == ['tos_aso', 'tos_ndjfmamjj']), f"CubeList of fall and winter 'tos': names {dn.var_names}")
# 'tos' from two regions in the same season: told apart by their longitude extent
east, west = fall[:, :, 2:4], fall[:, :, 4:6]
dl = GriddedDataFrame.from_cubes([east, west])
print(ok(dl.var_names == ['tos_90E-210E', 'tos_150W-30W']), f"'tos' from two regions: names {dl.var_names}")
# two regions in two seasons: location first, then season
dls = GriddedDataFrame.from_cubes([east, winter[:, :, 2:4], west, winter[:, :, 4:6]])
print(ok(dls.var_names == ['tos_90E-210E_aso', 'tos_90E-210E_ndjfmamjj', 'tos_150W-30W_aso', 'tos_150W-30W_ndjfmamjj']),
      f"'tos' from two regions in two seasons: names {dls.var_names}")
# two cubes that nothing constant in time tells apart: named by position, with a warning
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    dp = GriddedDataFrame.from_cubes([fall, fall.copy()])
msgs = [str(x.message) for x in w if "Pass var_names" in str(x.message)]
print(ok(dp.var_names == ['tos_0', 'tos_1'] and len(msgs) == 1), f"two indistinguishable 'tos': names {dp.var_names}, one warning")
# repeated names given by the user: a clear error
try:
    GriddedDataFrame.from_cubes([fall, winter], var_names=['SST', 'SST']); print("FAIL repeated var_names accepted")
except ValueError as e:
    print(ok("repeated" in str(e)), "repeated var_names: clear error")
