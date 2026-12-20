"""Where GriddedDataFrame's cell areas come from when a cube has no usable cell-area
measure, and the warnings that say so: areas from the cell bounds or from guessed bounds on
rectilinear grids, areas on the sphere from the cell corners on curvilinear and unstructured
grids, area measures found by measure='area', a cell measure that does not span the horizontal
dimensions, a cell measure that varies along time, and Grid.rectilinear without cell_area; and
the weighting of columns ('area', 'land', 'ocean' from a land or sea area fraction, or custom),
including gridpoints of weight 0, a land fraction that varies along time, and the weights of
non-spatial variables, and which variables count as weighted; and the units of the areas and
weights (m2 where known). Each check prints OK or FAIL."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
import warnings

import importlib, numpy as np, iris, iris.cube, iris.coords
import iris.analysis.cartography as cart
from cf_units import Unit
import gridded_dataframe; importlib.reload(gridded_dataframe)
from gridded_dataframe import Grid, GriddedDataFrame, EARTH_RADIUS
warnings.filterwarnings("ignore", category=FutureWarning)
ok = lambda c: "OK " if c else "FAIL"
rng = np.random.default_rng(5); T = 50
tcoord = lambda: iris.coords.DimCoord(np.arange(T) * 365.0, standard_name='time',
                                      units=Unit('days since 1850-01-01', calendar='noleap'))


def build(c):
    """The GriddedDataFrame of cube c, and the messages of the warnings about cell areas.

    Input:
        c: the cube."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        df = GriddedDataFrame.from_cubes(c)
    return df, [str(x.message) for x in w if "cell area" in str(x.message) or "cell_area" in str(x.message)]


def rect_cube(lat, lon, bounds=True):
    """A (time, lat, lon) cube of random data on a rectilinear grid, without a cell measure.

    Inputs:
        lat, lon: 1D axes in degrees.
        bounds: if True, the coordinates get bounds (guessed halfway between the points)."""
    la = iris.coords.DimCoord(lat, standard_name='latitude', units='degrees')
    lo = iris.coords.DimCoord(lon, standard_name='longitude', units='degrees')
    if bounds:
        la.guess_bounds(); lo.guess_bounds()
    return iris.cube.Cube(rng.normal(size=(T, lat.size, lon.size)), var_name='tas', units='K',
                          dim_coords_and_dims=[(tcoord(), 0), (la, 1), (lo, 2)])


lat, lon = np.linspace(-75, 75, 11), np.arange(0, 360, 30.0)

# ---------- 1. rectilinear cube that lost its cell measure (e.g. in iris arithmetic) -----------
# its areas are computed from its bounds, and a warning says so
df, msgs = build(rect_cube(lat, lon))
aw = cart.area_weights(rect_cube(lat, lon)[0]).ravel()
a = df.grids[0].cell_area
print(ok(len(msgs) == 1 and "computed from the cell bounds" in msgs[0]),
      f"rectilinear, no cell measure: warns; {msgs[0][:60] if msgs else None}...")
print(ok(np.allclose(a / a.sum(), aw / aw.sum())), "rectilinear, no cell measure: areas match iris area_weights")

# without bounds, the warning says that the bounds were guessed
_, msgs = build(rect_cube(lat, lon, bounds=False))
print(ok(len(msgs) == 1 and "guessed from the gridpoints" in msgs[0]),
      "rectilinear, no bounds: warns that the areas come from guessed bounds")

# with a 'cell_area' cell measure: its values are used, and there is no warning
c = rect_cube(lat, lon)
c.add_cell_measure(iris.coords.CellMeasure(aw.reshape(lat.size, lon.size), measure='area', standard_name='cell_area',
                                           var_name='areacella', units='m2'), (1, 2))
df, msgs = build(c)
print(ok(not msgs and np.allclose(df.grids[0].cell_area, aw)), "rectilinear with a cell measure: used, no warning")

# an area measure with only a var_name (no standard name 'cell_area') is found too
c = rect_cube(lat, lon)
c.add_cell_measure(iris.coords.CellMeasure(aw.reshape(lat.size, lon.size), measure='area',
                                           var_name='areacella', units='m2'), (1, 2))
df, msgs = build(c)
print(ok(not msgs and np.allclose(df.grids[0].cell_area, aw)), "area measure named only areacella: used, no warning")

# two area measures, neither named 'cell_area': unclear which to use, so neither is (warning)
c.add_cell_measure(iris.coords.CellMeasure(np.ones((lat.size, lon.size)), measure='area',
                                           var_name='other_area', units='m2'), (1, 2))
df, msgs = build(c)
print(ok(len(msgs) == 2 and "unclear" in msgs[0] and "computed from the cell bounds" in msgs[1]),
      "two unnamed area measures: neither used, with a warning; areas from the bounds")

# ---------- 2. a cell measure that does not span the horizontal dimensions ---------------------
# (here only latitude): it is ignored with a warning, and the areas come from the bounds instead
c = rect_cube(lat, lon)
c.add_cell_measure(iris.coords.CellMeasure(np.ones(lat.size), measure='area', standard_name='cell_area', var_name='areacella',
                                           units='m2'), 1)
df, msgs = build(c)
print(ok(len(msgs) == 2 and "does not span" in msgs[0] and "computed from the cell bounds" in msgs[1]),
      "cell measure over latitude only: ignored, with a warning; areas from the bounds")

# ---------- 3. curvilinear grid with cell bounds, no cell measure ------------------------------
# areas on the sphere from the corners; for cells bounded by latitude circles (not great circles)
# they are close to the exact areas, closer for smaller cells
latc, lonc = np.linspace(-60, 60, 61), np.arange(0, 40, 2.0)            # 2-degree cells
LA, LO = np.meshgrid(latc, lonc, indexing='ij')
lab = np.stack([LA - 1, LA - 1, LA + 1, LA + 1], axis=-1)              # corners in order around the cell
lob = np.stack([LO - 1, LO + 1, LO + 1, LO - 1], axis=-1)
c_cur = iris.cube.Cube(rng.normal(size=(T,) + LA.shape), var_name='tos', units='K',
                       dim_coords_and_dims=[(tcoord(), 0)])
c_cur.add_aux_coord(iris.coords.AuxCoord(LA, standard_name='latitude', units='degrees', bounds=lab), (1, 2))
c_cur.add_aux_coord(iris.coords.AuxCoord(LO, standard_name='longitude', units='degrees', bounds=lob), (1, 2))
df, msgs = build(c_cur)
exact = (np.abs(np.sin(np.deg2rad(LA + 1)) - np.sin(np.deg2rad(LA - 1))) * np.deg2rad(2.0)).ravel()
rel = np.abs(df.grids[0].cell_area / EARTH_RADIUS**2 / exact - 1).max()   # areas in m2
print(ok(len(msgs) == 1 and "cell corners" in msgs[0]), "curvilinear with bounds: warns that the areas come from the corners")
print(ok(rel < 1e-3 and df.grids[0].area_unit == 'm2'),
      f"curvilinear with bounds: areas in m2, within {rel:.1e} of the exact ones (2-degree cells)")

# ---------- 4. unstructured grid of cells with great-circle sides -------------------------------
# the eight octants of the sphere (triangles bounded by the equator and meridians): each has area
# pi/2 R^2 exactly, and together they cover the sphere
clat = np.repeat([45.0, -45.0], 4)
clon = np.tile([45.0, 135.0, 225.0, 315.0], 2)
pole = np.repeat([90.0, -90.0], 4)
vlat = np.column_stack([np.zeros(8), np.zeros(8), pole])
vlon = np.column_stack([clon - 45, clon + 45, clon])
c_un = iris.cube.Cube(rng.normal(size=(T, 8)), var_name='psl', units='hPa', dim_coords_and_dims=[(tcoord(), 0)])
c_un.add_aux_coord(iris.coords.AuxCoord(clat, standard_name='latitude', units='degrees', bounds=vlat), 1)
c_un.add_aux_coord(iris.coords.AuxCoord(clon, standard_name='longitude', units='degrees', bounds=vlon), 1)
df, msgs = build(c_un)
a = df.grids[0].cell_area / EARTH_RADIUS**2             # areas on the unit sphere
print(ok(len(msgs) == 1 and np.allclose(a, np.pi / 2) and np.isclose(a.sum(), 4 * np.pi)),
      f"unstructured octants: areas {a.min():.6f}..{a.max():.6f} R^2 (pi/2 = {np.pi/2:.6f}), sum = 4 pi R^2")

# ---------- 5. Grid.rectilinear without cell_area -----------------------------------------------
# areas from edges guessed halfway between the points, with a warning; none with cell_area
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    g = Grid.rectilinear(lat, lon)
    Grid.rectilinear(lat, lon, cell_area=np.ones((lat.size, lon.size)))
msgs = [str(x.message) for x in w if "cell_area" in str(x.message)]
print(ok(len(msgs) == 1 and "guessed halfway" in msgs[0] and np.allclose(g.cell_area / g.cell_area.sum(), aw / aw.sum())),
      "Grid.rectilinear: warns once without cell_area; areas match iris area_weights")

# ---------- 6. weighting: area (default), land, ocean, unweighted; custom weights -----------
# a land_area_fraction (sftlf, in %) attached as an ancillary variable gives 'land' and 'ocean'
c = rect_cube(lat, lon)
frac = rng.uniform(0, 100, (lat.size, lon.size))
c.add_ancillary_variable(iris.coords.AncillaryVariable(frac, standard_name='land_area_fraction',
                                                       units='%'), (1, 2))
area = GriddedDataFrame.from_cubes(c).grids[0].cell_area
dfa = GriddedDataFrame.from_cubes(c)
dfl = GriddedDataFrame.from_cubes(c, weighting=['land'])
dfo = GriddedDataFrame.from_cubes(c, var_names=['tas'], weighting={'tas': 'ocean'})
f = frac.ravel() / 100
print(ok(np.allclose(dfa.column_weights(0), area)), "default weighting: the cell area")
print(ok(np.allclose(dfl.column_weights(0), area * f)), "weighting='land': area x land fraction (sftlf in %)")
print(ok(np.allclose(dfo.column_weights('tas'), area * (1 - f))), "weighting='ocean' (dict by name): area x (1 - land fraction)")
# only a sea_area_fraction (sftof, masked over land): land fraction = 1 - sftof, masked as 0 sea
c2 = rect_cube(lat, lon)
sea = np.ma.masked_array(100 - frac, mask=frac > 90)
c2.add_ancillary_variable(iris.coords.AncillaryVariable(sea, standard_name='sea_area_fraction', units='%'), (1, 2))
land2 = np.where(frac > 90, 1.0, frac / 100).ravel()
print(ok(np.allclose(GriddedDataFrame.from_cubes(c2, weighting=['land']).column_weights(0), area * land2)),
      "weighting='land' from sftof only (masked over land): land fraction = 1 - sftof")
# no fraction attached: 'land' is refused with a clear error
try:
    GriddedDataFrame.from_cubes(rect_cube(lat, lon), weighting=['land']); print("FAIL weighting='land' accepted without a fraction")
except ValueError as e:
    print(ok("needs a land fraction" in str(e)), "weighting='land' without a fraction: clear error")
# custom weights, one per gridpoint (shaped like the grid)
custom = rng.uniform(1, 2, (lat.size, lon.size))
print(ok(np.allclose(GriddedDataFrame.from_cubes(c, weights=[custom]).column_weights(0), custom.ravel())),
      "custom weights per gridpoint")
# 'unweighted': 1 for every gridpoint, ignoring the cell areas
print(ok(np.allclose(GriddedDataFrame.from_cubes(c, weighting=['unweighted']).column_weights(0), 1.0)),
      "weighting='unweighted': 1 for every column")
# a scheme and custom weights for the same variable: refused
try:
    GriddedDataFrame.from_cubes(c, weighting=['land'], weights=[custom]); print("FAIL weighting and weights both accepted")
except ValueError as e:
    print(ok("not both" in str(e)), "weighting and weights for the same variable: clear error")
# one scheme as a single string: for every gridded variable, except those given custom weights
d1 = GriddedDataFrame.from_cubes(c, weighting='land')
print(ok(np.allclose(d1.column_weights(0), area * f)), "weighting='land' as a single string")
d2 = GriddedDataFrame.from_cubes([c, c.copy()], var_names=['A', 'B'], weighting='ocean', weights=[custom, None])
print(ok(np.allclose(d2.column_weights('A'), custom.ravel()) and np.allclose(d2.column_weights('B'), area * (1 - f))),
      "a single scheme with custom weights for one variable: custom there, the scheme elsewhere")

# ---------- 7. checks on land_fraction and custom weights; Grid.rectilinear's weighting -------
# a land fraction in % (outside 0-1) and negative or NaN custom weights are refused
for kwargs, text, label in (({'land_fraction': frac}, "between 0 and 1", "land_fraction in %"),
                            ({'weights': -custom}, "not negative", "negative custom weights"),
                            ({'weights': np.full(custom.shape, np.nan)}, "not negative", "NaN custom weights")):
    try:
        Grid.rectilinear(lat, lon, cell_area=area, **kwargs); print(f"FAIL {label} accepted")
    except ValueError as e:
        print(ok(text in str(e)), f"Grid with {label}: clear error")
# Grid.rectilinear takes land_fraction and a weighting scheme like the constructor
g = Grid.rectilinear(lat, lon, cell_area=area, land_fraction=f, weighting='land')
print(ok(g.weighting == 'land' and np.allclose(g.weights, area * f)), "Grid.rectilinear with land_fraction and weighting='land'")

# ---------- 8. gridpoints of weight 0 ------------------------------------------------------
# the usual case: an ocean variable, masked over land (land fraction 1), weighted by 'ocean':
# the zero-weight gridpoints have no data anyway, so nothing more is dropped and nothing is said
lf = np.zeros((lat.size, lon.size)); lf[:2] = 1.0                       # two latitude rows all land
co = rect_cube(lat, lon)
co.data = np.ma.masked_array(co.data, mask=np.broadcast_to(lf == 1, co.shape))
co.add_ancillary_variable(iris.coords.AncillaryVariable(lf, standard_name='land_area_fraction', units='1'), (1, 2))
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    do = GriddedDataFrame.from_cubes(co, weighting='ocean')
said = [str(x.message) for x in w if "weight 0" in str(x.message)]
print(ok(not said and do.grids[0].kept.sum() == (lf == 0).sum()), "ocean variable weighted by 'ocean': no warning, land already dropped")
# gridpoints with data but weight 0 (a variable with data everywhere, weighted by 'land'):
# dropped with a warning, so that every column's weight is positive
cl = rect_cube(lat, lon)
cl.add_ancillary_variable(iris.coords.AncillaryVariable(lf, standard_name='land_area_fraction', units='1'), (1, 2))
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    dl0 = GriddedDataFrame.from_cubes(cl, weighting='land')
said = [str(x.message) for x in w if "weight 0" in str(x.message)]
print(ok(len(said) == 1 and dl0.grids[0].kept.sum() == (lf == 1).sum() and (dl0.column_weights(0) > 0).all()),
      "gridpoints with data but weight 0: dropped, with a warning; all column weights positive")

# ---------- 9. a cell measure or land fraction along time ---------------------------------------
# the same at every time step: used, with no warning
aw2 = cart.area_weights(rect_cube(lat, lon)[0])
lf2 = np.zeros((lat.size, lon.size)); lf2[:2] = 1.0
def along_time(area, frac):
    """A cube with a cell_area measure and a land_area_fraction attached along time as well.

    Inputs:
        area, frac: (time, lat, lon) arrays of cell areas and land fractions."""
    c = rect_cube(lat, lon)
    c.add_cell_measure(iris.coords.CellMeasure(area, measure='area', standard_name='cell_area'), (0, 1, 2))
    c.add_ancillary_variable(iris.coords.AncillaryVariable(frac, standard_name='land_area_fraction', units='1'), (0, 1, 2))
    return c
const = along_time(np.broadcast_to(aw2, (T,) + aw2.shape).copy(), np.broadcast_to(lf2, (T,) + lf2.shape).copy())
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    g9 = GriddedDataFrame.from_cubes(const, weighting='land').grids[0]
said = [str(x.message) for x in w if "varies along" in str(x.message)]
print(ok(not said and np.allclose(g9.cell_area, aw2.ravel()) and np.allclose(g9.land_fraction, lf2.ravel())),
      "cell measure and land fraction constant along time: used, no warning")
# different at different time steps: the first time step's values are used, with a warning for each
grow = np.arange(1, T + 1)[:, None, None]
varying = along_time(aw2[None] * grow, np.broadcast_to(lf2, (T,) + lf2.shape) * (grow == 1))
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    g9 = GriddedDataFrame.from_cubes(varying, weighting='land').grids[0]
said = [str(x.message) for x in w if "varies along" in str(x.message)]
print(ok(len(said) == 2 and np.allclose(g9.cell_area, aw2.ravel()) and np.allclose(g9.land_fraction, lf2.ravel())),
      "cell measure and land fraction varying along time: first time step used, with a warning for each")

# ---------- 10. column_weights of non-spatial variables -----------------------------------------
# a field, an index and 3 principal components: every column of a non-spatial variable gets
# weight 1, by index or by name
idx = iris.cube.Cube(rng.normal(size=T), var_name='nao', dim_coords_and_dims=[(tcoord(), 0)])
pcs = iris.cube.Cube(rng.normal(size=(T, 3)), var_name='pcs', dim_coords_and_dims=[(tcoord(), 0)])
df10 = GriddedDataFrame.from_cubes([rect_cube(lat, lon), idx, pcs])
print(ok(np.array_equal(df10.column_weights(1), [1.]) and np.array_equal(df10.column_weights('pcs'), [1., 1., 1.])
         and df10.column_weights(0).shape == (lat.size * lon.size,)),
      "non-spatial variables: weight 1 per column (index: 1 column, 3 PCs: 3 columns); the field as before")
# which variables count as weighted: the field ('area'), not the index or the PCs, and not a
# field with weighting='unweighted'
df10u = GriddedDataFrame.from_cubes([rect_cube(lat, lon), idx], weighting='unweighted')
print(ok(df10.is_weighted(0) and not df10.is_weighted('nao') and not df10.is_weighted(2)
         and not df10u.is_weighted(0)),
      "is_weighted: True for an area-weighted field; False for an index, PCs, and an unweighted field")

# ---------- 11. units of areas and weights -------------------------------------------------------
# areas computed from bounds are in m2, the same as iris's area_weights
df, _ = build(rect_cube(lat, lon))
print(ok(df.grids[0].area_unit == 'm2' and np.allclose(df.grids[0].cell_area, aw)),
      "areas from the bounds: in m2, equal to iris's area_weights")
# a cell measure in km2 is converted to m2
c = rect_cube(lat, lon)
c.add_cell_measure(iris.coords.CellMeasure(aw.reshape(lat.size, lon.size) / 1e6, measure='area',
                                           standard_name='cell_area', units='km2'), (1, 2))
df, msgs = build(c)
print(ok(not msgs and df.grids[0].area_unit == 'm2' and np.allclose(df.grids[0].cell_area, aw)),
      "cell measure in km2: converted to m2, no warning")
# a cell measure whose units are not an area: its values are relative weights, with a warning
c = rect_cube(lat, lon)
c.add_cell_measure(iris.coords.CellMeasure(aw.reshape(lat.size, lon.size), measure='area',
                                           standard_name='cell_area', units='1'), (1, 2))
df, msgs = build(c)
print(ok(len(msgs) == 1 and "not an area unit" in msgs[0] and df.grids[0].area_unit is None
         and np.allclose(df.grids[0].cell_area, aw)),
      "cell measure with units '1': used as relative weights, with a warning")
# cos(latitude) (a curvilinear grid without bounds) gives relative weights
c_nob = iris.cube.Cube(rng.normal(size=(T,) + LA.shape), var_name='tos', dim_coords_and_dims=[(tcoord(), 0)])
c_nob.add_aux_coord(iris.coords.AuxCoord(LA, standard_name='latitude', units='degrees'), (1, 2))
c_nob.add_aux_coord(iris.coords.AuxCoord(LO, standard_name='longitude', units='degrees'), (1, 2))
df_nob, _ = build(c_nob)
print(ok(df_nob.grids[0].area_unit is None), "cos(latitude): relative weights (area_unit None)")
# weight_unit of each kind of variable: area-weighted in m2 or relative, custom, unweighted,
# non-spatial
lf11 = np.zeros((lat.size, lon.size)); lf11[:3] = 1.0
c_l = rect_cube(lat, lon)
c_l.add_ancillary_variable(iris.coords.AncillaryVariable(lf11, standard_name='land_area_fraction', units='1'), (1, 2))
units = [GriddedDataFrame.from_cubes(c_l, weighting='land').weight_unit(0),
         df_nob.weight_unit(0),
         GriddedDataFrame.from_cubes(rect_cube(lat, lon), weights=[np.ones(lat.size * lon.size)]).weight_unit(0),
         GriddedDataFrame.from_cubes(rect_cube(lat, lon), weighting='unweighted').weight_unit(0),
         df10.weight_unit('nao')]
print(ok(units == ['m2', 'relative', 'custom', None, None]),
      "weight_unit: 'm2' (land, from areas in m2), 'relative' (cos(latitude)), 'custom', None (unweighted), None (an index)")
# Grid.rectilinear: computed areas in m2; given areas in the unit given (default: relative)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    g_c = Grid.rectilinear(lat, lon)
g_g = Grid.rectilinear(lat, lon, cell_area=aw, area_unit='m2')
g_r = Grid.rectilinear(lat, lon, cell_area=aw)
print(ok(g_c.area_unit == 'm2' and g_g.area_unit == 'm2' and g_r.area_unit is None),
      "Grid.rectilinear: computed areas in m2; given areas 'm2' if said so, else relative")
try:
    Grid.rectilinear(lat, lon, cell_area=aw, area_unit='km2'); print("FAIL area_unit 'km2' accepted")
except ValueError:
    print("OK  area_unit other than 'm2' or None: refused")
