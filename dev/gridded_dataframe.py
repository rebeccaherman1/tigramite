"""A tigramite DataFrame for gridded data, built from iris cubes in one step.

Sketch for tigramite branch rebeccaherman1/macro_info, written as a subclass of
tigramite.data_processing.DataFrame so it can be tried without changing tigramite.

Usage
-----
    from gridded_dataframe import GriddedDataFrame

    df = GriddedDataFrame.from_cubes([sst, psl], var_names=['SST', 'PSL'])
    # or a CubeList, a dict {'SST': sst, 'PSL': psl}, or one cube; without var_names, the
    # variables are named after their cubes

    I = df.gridded_data_to_vector('SST', sst_pattern)   # a pattern on the SST grid -> vector
    response = df.vector_to_cube('PSL', predicted)       # a vector -> cube on the PSL grid
    weights = df.column_weights('PSL')                   # cell area of each kept PSL column
    cubes = df.to_cubes()                                # the input cubes, rebuilt from the data
    # variables are given by name (as in df.var_names) or by index (e.g. 1)

    # after fitting a CausalEffects `ce` on df: its prediction straight as cube(s) of Y
    response = ce.predict_total_effect(intervention_data=I, as_cube=True)
    # or any array on Y's columns (e.g. a difference of two predictions)
    response = df.vectors_to_cubes(ce.listY, pred[1] - pred[0])
    # effects per unit of each X column, in units of Y per unit of X (PartialOutLowRank fits)
    effects = partial_out_lowrank.effect_to_cubes(ce)

Grids
-----
Any horizontal grid that iris describes with latitude/longitude coordinates:
  * rectilinear: 1D latitude and longitude dimension coordinates (evenly spaced or not);
  * curvilinear: 2D latitude/longitude auxiliary coordinates over two dimensions
    (e.g. ocean-model grids such as CESM's POP or NEMO's ORCA);
  * unstructured: 1D latitude/longitude auxiliary coordinates over one dimension
    (e.g. ICON, FESOM);
  * rotated pole: grid_latitude/grid_longitude with a RotatedGeogCS (true latitude and
    longitude are computed).
  * a single row, column or point, where latitude and/or longitude are scalar coordinates
    (e.g. cube[:, j, :], or an area average whose collapsed coordinates keep the box as bounds).
The spatial dimensions of a cube are the dimensions its latitude/longitude coordinates span;
gridpoints are flattened in the cube's own order of those dimensions.

A variable is gridded if its cube has latitude/longitude coordinates (even a single point,
e.g. an area average), otherwise non-spatial: (time,), one column (e.g. an NAO principal
component), or (time, k), k columns (e.g. k principal components).

A Grid describes a gridded variable's horizontal gridpoints only; time is never part of it.
The same values appear in three forms, which differ only in their spatial part; any other
dimension (time steps, several patterns) comes first, as `...`:
  * gridded data, (..., *grid.shape): shaped like the grid, every gridpoint included (an
    iris cube, whose time dimension may be anywhere, or an array);
  * flattened data, (..., n_full): the same laid flat in the Grid's order, still with every
    gridpoint;
  * vector, (..., n_kept): one value per column the dataframe keeps (gridpoints missing at
    every time step dropped, copies merged).

Cell areas, used for column_weights: a cell measure named 'cell_area' if the cube has one
(e.g. areacella / areacello), or else its only cell measure with measure='area'. Otherwise,
with a warning naming the source (iris can drop cell measures, e.g. in cube arithmetic): on
rectilinear and rotated-pole grids, the exact area of each cell from its bounds (guessed from
the points if missing); on curvilinear and unstructured grids with cell bounds, the area of
each cell on the sphere from its corners; otherwise cos(latitude), which ignores differences
in cell size. Areas are in m2 where known (a cell measure in area units, converted; areas
computed on a sphere of iris's default Earth radius); cos(latitude), and a cell measure
whose units are not an area, give relative weights (Grid.area_unit None).

Checking that a cube is on a variable's grid (gridded_data_to_vector): every gridpoint must lie
within 2% (adjustable: tolerance=...) of the distance to its nearest neighbouring gridpoint,
measured on the sphere; where both the dataframe's grid and the cube have bounds, every cell corner
must too (corners matched in any order), so cells of different size are refused even if
their centres agree. Without bounds on either side, only centres are compared. Rounding and
float32 coordinates pass; a grid shifted by a sizeable part of the spacing is refused. Near
the poles of a lat-lon grid, neighbouring points along a row are very close together, so the
check is strictest there. A one-point grid has no neighbour: its scale is the shortest side
of its cell, from the bounds; without bounds, latitude and longitude must each agree to
within 0.005 degrees (adjustable: point_tolerance_deg=...), enough for 2-decimal rounding.
The bounds themselves are kept: vector_to_cube returns cubes with the original coordinates.

Duplicate gridpoints: no two kept gridpoints of a variable may have the same (latitude,
longitude), compared directly (longitude modulo 360). Duplicated rows or columns, such as the
fold of a tripolar ocean grid or a longitude stored as both 0 and 360, are refused with an
error. A pole row (latitude +-90 listed at every longitude) is allowed: its cells are distinct
wedges around the pole. Gridpoints that lie at the same place on the sphere, like those of a
pole row, are compared by their data: where their time series are identical (copies), only
one is kept as a tigramite column, with the summed area of its copies as its weight, and
vector_to_gridded_data / vector_to_cube restore the copies. A warning says how many were merged.

What else it does
-----------------
* Each gridded variable has one Grid: per-gridpoint coordinates, cell areas, the shape of its
  spatial dimensions and a template cube, all derived from the same cube at the same time.
  Non-spatial variables (e.g. the Nino3.4 index, NAO PCs) have no Grid; one column each, or
  k for a (time, k) cube.
* Gridpoints missing at every time step (e.g. land in an ocean variable such as SST) are
  dropped; gridpoints with data, land or not, are kept, unless their weight is 0 (e.g. no
  land, with weighting 'land'): those are dropped too, with a warning. Gridpoints
  missing only sometimes are kept; tigramite rejects NaNs, so their gaps are passed on as
  missing_flag (tigramite then drops those time steps), or the dataframe stops with an
  error that says so.
* Rows are matched by position: cubes need the same number of time steps, but their time
  points may differ (e.g. fall and winter means of the same year).

iris is imported only where cubes are handled, so the class also works from plain numpy
arrays (GriddedDataFrame(data, vector_vars, grids)) and tigramite need not depend on iris.
Limits: a single dataset (no multiple-dataset mode); vector_vars as grid sizes (whole
grids at lag 0); one horizontal level (no vertical dimension).
TODO: vertical levels (e.g. (time, level, lat, lon) as one variable), so that the class is
useful beyond surface fields; this needs a level coordinate in the Grid, matching of
intervention cubes across levels, and a choice of weights (area per level, or e.g. mass
from the layer thickness).

Code marked "TEMPORARY (subclass)" is needed only while GriddedDataFrame is a subclass that
reduces the data before tigramite's DataFrame.__init__ sees it; it can go once the reduction
happens inside DataFrame.__init__, after tigramite's own checks.
"""

import warnings
import numpy as np
from tigramite.data_processing import DataFrame

__all__ = ["Grid", "GriddedDataFrame"]

EARTH_RADIUS = 6367470.0         # m: iris's default spherical Earth radius (as in iris's
                                # area_weights), for areas computed on the sphere
POINT_TOLERANCE_DEG = 0.005     # default for one-point grids without bounds: how close positions
                                # must be (in degrees); covers coordinates rounded to 2 decimals


# --------------------------------------------------------------------------------------------
# reading horizontal grids from cubes
# --------------------------------------------------------------------------------------------

def _as_float(data):
    """Array of floats, with masked or missing values as NaN.

    Input:
        data: array-like or numpy masked array (e.g. cube.data)."""
    return np.ma.filled(np.ma.asarray(data, dtype=float), np.nan)


def _wrap(lon):
    """Longitudes wrapped into [-180, 180).

    Input:
        lon: longitude(s) in degrees, any convention (e.g. 0..360)."""
    return (lon + 180.0) % 360.0 - 180.0


def _latlon_names(cube):
    """The names of the cube's pair of horizontal coordinates: ('latitude', 'longitude'), or
    ('grid_latitude', 'grid_longitude') on a rotated-pole grid; None if it has neither pair.

    Input:
        cube: iris cube."""
    for pair in (("latitude", "longitude"), ("grid_latitude", "grid_longitude")):
        if cube.coords(pair[0]) and cube.coords(pair[1]):
            return pair
    return None


def _horizontal(cube):
    """Describe a cube's horizontal grid.

    Input:
        cube: iris cube with latitude/longitude (or rotated-pole) coordinates.

    Returns (spatial_dims, kind, lat_coord, lon_coord, rotated_pole), where spatial_dims are
    the cube dimensions the horizontal coordinates span, in the cube's order, and kind is
    'rectilinear', 'curvilinear', 'unstructured', 'rotated' or 'point'."""
    pair = _latlon_names(cube)                           # the coordinates' names, or None
    if pair is None:
        raise ValueError(f"cube '{cube.name()}' has no latitude/longitude (or grid_latitude/"
                         "grid_longitude) coordinates")
    la, lo = cube.coord(pair[0]), cube.coord(pair[1])
    rotated = None                                       # the rotated pole, if any
    if pair[0] == "grid_latitude":
        cs = la.coord_system
        if cs is None or not hasattr(cs, "grid_north_pole_latitude"):
            raise ValueError(f"cube '{cube.name()}': grid_latitude without a rotated-pole "
                             "coordinate system")
        rotated = (cs.grid_north_pole_longitude, cs.grid_north_pole_latitude)
    d_la, d_lo = cube.coord_dims(la), cube.coord_dims(lo)
    dims = sorted(set(d_la) | set(d_lo))
    # A scalar latitude or longitude (e.g. after cube[:, j, :] or extract(latitude=...)) has no
    # dimension: the grid is a single row or column, and that coordinate's one value applies
    # to every gridpoint of it. If both are scalar, the grid is a single point (e.g. an area
    # average, whose collapsed coordinates keep the averaging box as their bounds).
    if not dims:
        kind = "point"
    elif la.ndim == 1 and lo.ndim == 1 and d_la != d_lo:
        kind = "rotated" if rotated else "rectilinear"
    elif la.ndim == 1 and lo.ndim == 1 and d_la == d_lo:
        kind = "unstructured"
    elif la.ndim == 2 and lo.ndim == 2 and d_la == d_lo:
        kind = "curvilinear"
    else:
        raise ValueError(f"cube '{cube.name()}': unsupported layout of the horizontal coordinates")
    return dims, kind, la, lo, rotated


def _points_on(cube, coord, dims):
    """Points of a 1D or 2D coordinate, broadcast onto `dims` (cube order) and flattened.

    Inputs:
        cube: iris cube.
        coord: one of the cube's horizontal coordinates (e.g. la or lo from _horizontal).
        dims: the cube's horizontal dimensions, in cube order (from _horizontal)."""
    cdims = list(cube.coord_dims(coord))
    pts = np.asarray(coord.points, float)
    shape = [cube.shape[d] for d in dims]
    if not cdims:                                        # scalar coordinate: one value for all
        return np.full(int(np.prod(shape)), float(pts.ravel()[0]))
    if pts.ndim == 2 and cdims != dims:
        pts = pts.T
        cdims = cdims[::-1]
    idx = [slice(None) if d in cdims else None for d in dims]
    return np.broadcast_to(pts[tuple(idx)], shape).ravel()


def _latlon_per_point(cube):
    """Flattened true latitude and longitude of every gridpoint, with what _horizontal gives.

    Input:
        cube: iris cube with latitude/longitude (or rotated-pole) coordinates.

    Returns lat and lon (flattened data, unrotated), the horizontal dimensions (cube order), the
    spatial shape, the grid kind, the latitude and longitude coordinates, and the rotated pole
    (or None), the last four as from _horizontal."""
    dims, kind, la, lo, rotated = _horizontal(cube)
    lat = _points_on(cube, la, dims)
    lon = _points_on(cube, lo, dims)
    if rotated:
        from iris.analysis.cartography import unrotate_pole
        lon, lat = unrotate_pole(lon, lat, rotated[0], rotated[1])
    return (np.asarray(lat, float), np.asarray(lon, float), dims, tuple(cube.shape[d] for d in dims),
            kind, la, lo, rotated)


def _bounds_on(cube, coord, dims):
    """Bounds of a coordinate broadcast onto `dims` (cube order): (n_points, n_vertices), or None.

    Inputs:
        cube: iris cube.
        coord: one of the cube's horizontal coordinates (e.g. la or lo from _horizontal).
        dims: the cube's horizontal dimensions, in cube order (from _horizontal)."""
    if coord.bounds is None:
        return None
    b = np.asarray(coord.bounds, float)                 # coord.shape + (n_vertices,)
    nv = b.shape[-1]
    cdims = list(cube.coord_dims(coord))
    shape = [cube.shape[d] for d in dims]
    n = int(np.prod(shape))
    if not cdims:
        return np.broadcast_to(b.reshape(1, nv), (n, nv)).copy()
    if b.ndim == 3 and cdims != dims:
        b = b.transpose(1, 0, 2)
        cdims = cdims[::-1]
    idx = [slice(None) if d in cdims else None for d in dims] + [slice(None)]
    return np.broadcast_to(b[tuple(idx)], shape + [nv]).reshape(n, nv)


def _vertices(cube, dims, kind, la, lo, rotated):
    """Corners of every gridpoint's cell from the coordinates' bounds, as true latitude and
    longitude arrays (n_points, n_corners); None if either coordinate has no bounds.

    Inputs:
        cube: iris cube.
        dims: the cube's horizontal dimensions, in cube order (from _horizontal).
        kind: the grid kind from _horizontal ('rectilinear', 'curvilinear', ...).
        la, lo: the cube's latitude and longitude coordinates (from _horizontal).
        rotated: (pole longitude, pole latitude) of a rotated-pole grid, or None."""
    blat, blon = _bounds_on(cube, la, dims), _bounds_on(cube, lo, dims)
    if blat is None or blon is None:
        return None
    if kind in ("rectilinear", "rotated", "point"):    # separate axes: corners are combinations
        if blat.shape[1] != 2 or blon.shape[1] != 2:
            return None
        vlat, vlon = blat[:, [0, 0, 1, 1]], blon[:, [0, 1, 1, 0]]
    else:                                               # 2D or unstructured: vertices given
        if blat.shape != blon.shape:
            return None
        vlat, vlon = blat, blon
    if rotated:
        from iris.analysis.cartography import unrotate_pole
        lo_t, la_t = unrotate_pole(vlon.ravel(), vlat.ravel(), rotated[0], rotated[1])
        vlat, vlon = np.reshape(la_t, vlat.shape), np.reshape(lo_t, vlon.shape)
    return np.clip(vlat, -90.0, 90.0), vlon


def _chord_to_angle(chord):
    """Great-circle angle (radians) between points on the unit sphere from the straight-line
    distance (chord) between them.

    Input:
        chord: chord length(s), any shape."""
    return 2.0 * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))


def _vertex_mismatch(va, vb):
    """Per point, the largest distance (radians) from a corner of one cell to the nearest corner
    of the other cell, in both directions (so the order in which corners are listed does not
    matter); inf where the cells have different numbers of corners.

    Inputs:
        va, vb: the two grids' cell corners, each (lat, lon) arrays (n_points, n_corners), as
            returned by _vertices."""
    (alat, alon), (blat, blon) = va, vb
    if alat.shape != blat.shape:
        return np.full(alat.shape[0], np.inf)
    n, k = alat.shape
    A = _unit_vectors(alat, alon).reshape(n, k, 1, 3)
    B = _unit_vectors(blat, blon).reshape(n, 1, k, 3)
    ang = _chord_to_angle(np.linalg.norm(A - B, axis=-1))     # (n, k, k)
    return np.maximum(ang.min(axis=2).max(axis=1), ang.min(axis=1).max(axis=1))


def _has_location(cube):
    """True if the cube has latitude/longitude (or rotated-pole grid_latitude/grid_longitude)
    coordinates, i.e. is a gridded variable rather than a non-spatial one.

    Input:
        cube: iris cube."""
    return _latlon_names(cube) is not None


def _band_and_width(blat, blon):
    """Extent (m) of cells bounded by two latitudes and two longitudes, on a sphere of radius
    EARTH_RADIUS: a band is R (sin(lat1) - sin(lat0)) and a width R (lon1 - lon0), so the
    product of a row's band and a column's width is the exact area (m2) of their cell.
    Returns the bands (n_lat,) and the widths (n_lon,); either is None if its bounds are.

    Inputs:
        blat: latitude bounds in degrees (n_lat, 2), or None. Clipped to +-90: guessed bounds
            of a row centred on a pole would reach past it, but no cell extends beyond it.
        blon: longitude bounds in degrees (n_lon, 2), or None."""
    band = width = None
    if blat is not None:
        blat = np.deg2rad(np.clip(blat, -90.0, 90.0))
        band = EARTH_RADIUS * np.abs(np.sin(blat[:, 1]) - np.sin(blat[:, 0]))
    if blon is not None:
        width = EARTH_RADIUS * np.abs(np.diff(np.deg2rad(blon), axis=1)).ravel()
    return band, width


def _same_along(values, axis):
    """True if an array has the same values at every index along `axis` (NaN equal to NaN).

    Inputs:
        values: numpy array (numbers or strings).
        axis: the axis to compare along."""
    first = np.take(values, [0], axis=axis)
    if values.dtype.kind in "fc":
        return bool(np.all((values == first) | (np.isnan(values) & np.isnan(first))))
    return bool(np.all(values == first))


def _static_template(cube, t):
    """The cube at its first time step, keeping only what holds at every time step: a
    template for cubes of values that are not tied to one time step (predictions, effects).

    Coordinates, cell measures and ancillary variables on the time dimension are kept (as
    scalar coordinates, or without the time dimension) if they are the same at every time
    step, e.g. season = 'aso' of seasonal means. Those that vary -- time itself, year,
    forecast_period, ... -- are removed, since the first time step's value would be wrong on
    the result cubes. With a single time step nothing varies, so everything is kept. Cell
    methods (e.g. time: mean within years) and attributes are kept as they are.

    Inputs:
        cube: iris cube with a time dimension.
        t: the time dimension."""
    varying = []                                       # (remover name, item name)
    for c in cube.coords(contains_dimension=t):
        axis = cube.coord_dims(c).index(t)
        if not (_same_along(c.points, axis) and (c.bounds is None or _same_along(c.bounds, axis))):
            varying.append(("remove_coord", c.name()))
    for m in cube.cell_measures():
        mdims = cube.cell_measure_dims(m)
        if t in mdims and not _same_along(np.asarray(m.data), list(mdims).index(t)):
            varying.append(("remove_cell_measure", m.name()))
    for a in cube.ancillary_variables():
        adims = cube.ancillary_variable_dims(a)
        if t in adims and not _same_along(np.asarray(a.data), list(adims).index(t)):
            varying.append(("remove_ancillary_variable", a.name()))
    template = cube[tuple(0 if d == t else slice(None) for d in range(cube.ndim))]
    for remover, name in varying:
        getattr(template, remover)(name)
    return template


def _constant_time_coords(cube):
    """{name: value} of the cube's coordinates on its time dimension that have the same value at
    every time step (e.g. season = 'aso' of seasonal means), time itself excluded; as in
    _static_template. Empty for a cube without a time dimension.

    Input:
        cube: iris cube."""
    if not cube.coords("time", dim_coords=True):
        return {}
    t = cube.coord_dims("time")[0]
    out = {}
    for c in cube.coords(contains_dimension=t):
        if c.name() == "time" or c.ndim != 1:
            continue
        if _same_along(c.points, 0):
            out[c.name()] = c.points[0]
    return out


def _region_labels(cube):
    """Short labels of the latitude and longitude extent of a cube, e.g. ('5S-5N', '170W-120W'),
    from the cell bounds where latitude and longitude have them (an area average keeps its
    box as bounds), else from the gridpoints; ('', '') for a cube without a location.
    Longitudes are written east/west of Greenwich, or 0-360 east if that gives the narrower
    range.

    Input:
        cube: iris cube."""
    if not _has_location(cube):
        return "", ""
    dims, kind, la, lo, rotated = _horizontal(cube)
    if not rotated and la.bounds is not None and lo.bounds is not None:
        lat, lon = np.asarray(la.bounds, float), np.asarray(lo.bounds, float)
    else:
        lat, lon, *_ = _latlon_per_point(cube)
    east = np.mod(lon, 360.0)                            # 0..360
    signed = _wrap(lon)                                  # -180..180

    def label(lo_, hi, pos, neg):
        # "a-b" (or "a" if equal), each rounded to 2 decimals, with a hemisphere letter.
        # Inputs:
        #   lo_, hi: the extent's ends in degrees.
        #   pos, neg: letters for positive and negative values ('N', 'S' or 'E', 'W').
        def one(v):
            r = round(float(v), 2) + 0.0
            return f"{abs(r):g}{pos if r > 0 else neg if r < 0 else ''}"
        return one(lo_) if one(lo_) == one(hi) else f"{one(lo_)}-{one(hi)}"

    lat_label = label(np.min(lat), np.max(lat), "N", "S")
    if np.ptp(signed) <= np.ptp(east):
        lon_label = label(np.min(signed), np.max(signed), "E", "W")
    else:
        lon_label = label(np.min(east), np.max(east), "E", "E")
    return lat_label, lon_label


def _unique_names(names, cubes):
    """Automatic variable names made unique where they collide, e.g. SST from different regions
    or seasons, all 'tos'. Colliding names get, in this order and only as far as needed to
    tell the cubes apart: their latitude extent and longitude extent, where these differ
    (e.g. 'tos_170W-120W', 'tos_60W-0'); then the values of coordinates that are constant in
    time and differ between them (e.g. their season: 'tos_son', 'tos_djf'). If even that does
    not tell them apart, each gets its position in the list of cubes instead (e.g. 'tos_0',
    'tos_2'), with a warning.

    Inputs:
        names: the automatic names (var_name or name() of each cube).
        cubes: the cubes, in the same order."""
    names = list(names)
    for name in sorted(set(names)):
        group = [i for i, n in enumerate(names) if n == name]
        if len(group) < 2:
            continue
        regions = [_region_labels(cubes[i]) for i in group]
        consts = [_constant_time_coords(cubes[i]) for i in group]
        shared = [k for k in consts[0] if all(k in c for c in consts[1:])]
        # candidate parts, in order: latitude extent, longitude extent, constant coordinates
        candidates = [[r[0] for r in regions], [r[1] for r in regions]]
        candidates += [[str(c[k]) for c in consts] for k in shared]
        parts = [[] for _ in group]
        new = None
        for values in candidates:
            if len(set(values)) < 2:                     # the same for all: says nothing
                continue
            for p, v in zip(parts, values):
                if v:
                    p.append(v)
            labels = ["_".join([name] + p) for p in parts]
            if len(set(labels)) == len(labels):
                new = labels
                break
        if new is None:
            new = [f"{name}_{i}" for i in group]
            warnings.warn(f"cubes {group} are all named {name!r} and neither their location nor "
                          f"anything constant in time tells them apart; they are named {new} "
                          "after their position in the list. Pass var_names to choose names.")
        for i, n in zip(group, new):
            names[i] = n
    return names


def _on_horizontal(cube, values, item_dims, dims, what):
    """Values of a cell measure or ancillary variable at each gridpoint, flattened in `dims`
    order; None, with a warning, if it does not span the horizontal dimensions. Along any other
    dimension (e.g. time) the first index is used, with a warning if the values vary along it.

    Inputs:
        cube: iris cube (its name is used in the warnings).
        values: the item's data as a numpy array.
        item_dims: the cube dimensions the item spans (e.g. from cube.cell_measure_dims).
        dims: the cube's horizontal dimensions, in cube order (from _horizontal).
        what: how the warnings name the item, e.g. "'land_area_fraction' ancillary variable"."""
    item_dims = list(item_dims)
    if not set(dims) <= set(item_dims):
        warnings.warn(f"cube {cube.name()!r}: its {what} does not span the horizontal "
                      "dimensions, so it is ignored")
        return None
    if not all(_same_along(values, i) for i, d in enumerate(item_dims) if d not in dims):
        warnings.warn(f"cube {cube.name()!r}: its {what} varies along dimensions other than the "
                      "horizontal ones (e.g. time); only the first index of each is used")
    values = values[tuple(slice(None) if d in dims else 0 for d in item_dims)]   # drop e.g. time
    kept = [d for d in item_dims if d in dims]           # the horizontal ones, in the item's order
    return np.transpose(values, [kept.index(d) for d in dims]).ravel()


def _land_fraction(cube, dims):
    """Land fraction (0 to 1) of each gridpoint's cell, flattened in `dims` order, from the
    cube's 'land_area_fraction' (sftlf) ancillary variable, or else 1 - its 'sea_area_fraction'
    (sftof); None if it has neither. Values in % are converted; missing values count as 0 of
    the given fraction (e.g. sftof masked over land gives land fraction 1).

    Inputs:
        cube: iris cube.
        dims: the cube's horizontal dimensions, in cube order (from _horizontal)."""
    for name, complement in (("land_area_fraction", False), ("sea_area_fraction", True)):
        found = [a for a in cube.ancillary_variables() if a.name() == name]
        if not found:
            continue
        a = found[0]
        values = np.ma.filled(np.ma.masked_invalid(np.ma.asarray(a.data, float)), 0.0)
        values = _on_horizontal(cube, values, cube.ancillary_variable_dims(a), dims,
                                f"{name!r} ancillary variable")
        if values is None:                               # does not span the grid: try the next
            continue
        if str(a.units) == "%":
            values = values / 100.0
        return 1.0 - values if complement else values
    return None


def _metadata_copy(cube):
    """The cube with its data replaced by lazy zeros of the same shape and type: all its
    metadata (coordinates, ancillary variables, cell measures, cell methods, attributes,
    dimension order) at almost no memory cost, for rebuilding it later (to_cubes).

    Input:
        cube: iris cube."""
    import dask.array as da
    return cube.copy(data=da.zeros(cube.shape, dtype=cube.dtype))


def _rectilinear_area(cube, dims, la, lo):
    """Exact cell area (m2) from the cells' bounds, guessed if missing; relative weights where a
    coordinate is a scalar without bounds (nothing to guess from). Valid on rectilinear grids
    and, since rotating the sphere preserves area, on rotated ones.
    Returns the areas, flattened in `dims` order, True if any bounds were guessed, and their
    unit: 'm2', or None for relative weights (as Grid's area_unit).

    Inputs:
        cube: iris cube on a rectilinear, rotated-pole or one-point grid.
        dims: the cube's horizontal dimensions, in cube order (from _horizontal).
        la, lo: the cube's latitude and longitude coordinates (from _horizontal)."""
    # plays the role of add_cell_area (iris area_weights) in the ENSO_NAO notebook
    guessed = []

    def bounds(coord):
        # Bounds (n, 2) of a 1D coordinate, guessed from its points if it has none (noted in
        # `guessed`); None for a scalar coordinate without bounds (nothing to guess from).
        # Input:
        #   coord: latitude or longitude coordinate of `cube`.
        if coord.bounds is not None:
            return coord.bounds
        if not cube.coord_dims(coord):                   # scalar without bounds: cannot be guessed
            return None
        c = coord.copy()
        c.guess_bounds()
        guessed.append(coord.name())
        return c.bounds
    band, width = _band_and_width(bounds(la), bounds(lo))
    unit = "m2" if band is not None and width is not None else None   # m2 only if both are from bounds
    if band is None:                                     # a single latitude: only relative weights
        band = np.cos(np.deg2rad(la.points.ravel()[:1]))
    if width is None:
        width = np.ones(1)
    if not cube.coord_dims(la) and not cube.coord_dims(lo):   # a single point
        area = band[:1] * width[:1]
    elif not cube.coord_dims(la):                        # one latitude: weights along the row
        area = band[0] * width
    elif not cube.coord_dims(lo):                        # one longitude: weights along the column
        area = band * width[0]
    elif cube.coord_dims(la)[0] == dims[0]:
        area = np.outer(band, width).ravel()
    else:
        area = np.outer(width, band).ravel()
    return area, bool(guessed), unit


def _cell_area_measure(cube, dims):
    """Per-gridpoint values of the cube's cell-area measure, flattened in `dims` order, and their
    unit ('m2', or None for relative weights, as Grid's area_unit); (None, None) without a
    usable measure. The measure is the one named
    'cell_area' (as iris names e.g. an areacella read from a CMIP file), or else the only cell
    measure with measure='area' (e.g. one with just a var_name). Values in area units (e.g. km2)
    are converted to m2; other units give relative weights, with a warning.

    Inputs:
        cube: iris cube.
        dims: the cube's horizontal dimensions, in cube order (from _horizontal)."""
    found = cube.cell_measures("cell_area") or [m for m in cube.cell_measures() if m.measure == "area"]
    if not found:
        return None, None
    if len(found) > 1:
        warnings.warn(f"cube {cube.name()!r} has {len(found)} area cell measures "
                      f"({', '.join(m.name() for m in found)}) and none named 'cell_area', so it is "
                      "unclear which holds the cell areas; none is used")
        return None, None
    cm = found[0]
    values = _on_horizontal(cube, _as_float(cm.data), cube.cell_measure_dims(cm), dims,
                            f"cell_area measure {cm.name()!r}")
    if values is None:
        return None, None
    if cm.units.is_convertible("m2"):
        return cm.units.convert(values, "m2"), "m2"
    warnings.warn(f"cube {cube.name()!r}: its cell_area measure {cm.name()!r} has units "
                  f"{str(cm.units)!r}, not an area unit, so its values are used as relative weights")
    return values, None


def _unit_vectors(lat, lon):
    """Unit vectors (n, 3) on the sphere of the given positions.

    Inputs:
        lat, lon: latitudes and longitudes in degrees, any shape (flattened)."""
    la, lo = np.deg2rad(np.ravel(lat)), np.deg2rad(np.ravel(lon))
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def _polygon_area(vlat, vlon):
    """Area (m2) of each cell on a sphere of radius EARTH_RADIUS from its corners, as the sum
    of the spherical triangles fanning out from its first corner (Van Oosterom & Strackee
    1983). Exact for convex cells whose sides are great-circle arcs; sides along latitude
    circles are taken as great-circle arcs, which changes the area slightly (about 1e-4
    relative for 2-degree cells, less for smaller ones). A corner listed twice (e.g. at a pole) adds nothing.

    Inputs:
        vlat, vlon: the corners' latitudes and longitudes in degrees (n_points, n_corners), in
            order around each cell (either direction), as returned by _vertices."""
    n, k = vlat.shape
    V = _unit_vectors(vlat, vlon).reshape(n, k, 3)
    area = np.zeros(n)
    a = V[:, 0]
    for i in range(1, k - 1):
        b, c = V[:, i], V[:, i + 1]
        triple = np.einsum("ij,ij->i", a, np.cross(b, c))
        denom = 1.0 + np.einsum("ij,ij->i", a, b) + np.einsum("ij,ij->i", b, c) + np.einsum("ij,ij->i", c, a)
        area += 2.0 * np.abs(np.arctan2(triple, denom))   # on the unit sphere
    return area * EARTH_RADIUS ** 2


def _angle_between(u, v):
    """Great-circle angle (radians) between corresponding unit vectors.

    Inputs:
        u, v: unit vectors (n, 3), e.g. from _unit_vectors."""
    return _chord_to_angle(np.linalg.norm(u - v, axis=1))


# --------------------------------------------------------------------------------------------
# one gridded variable's grid
# --------------------------------------------------------------------------------------------

class Grid:
    """Horizontal gridpoints of one gridded variable (no time): one entry per gridpoint, all
    gridpoints included, in the order of its flattened data (the cube's spatial dimensions).

    Usually built by GriddedDataFrame.from_cubes (Grid.from_cube); for a regular lat-lon grid
    given by its axes use Grid.rectilinear(lat, lon).

    Parameters
    ----------
    lat, lon : array
        True latitude and longitude of each gridpoint, shaped like the grid (or flat).
    shape : tuple, optional
        Shape of the spatial dimensions, e.g. (n_lat, n_lon), (n_j, n_i) or (n_cells,); by
        default the shape of lat.
    cell_area : array, optional
        Area of each gridpoint's cell (any units); if None, cos(latitude), with a warning.
    area_unit : str, optional
        'm2' if cell_area is in m2 (from_cube and rectilinear set it when they know it); None
        (default) for relative weights or unknown units.
    template : iris cube, optional
        A cube with only the spatial dimensions, used to build result cubes.
    kind : str, optional
        'rectilinear', 'curvilinear', 'unstructured', 'rotated' or 'point' (for information).
    vertices : tuple of two arrays (n_full, n_corners), optional
        Latitudes and longitudes of each cell's corners, from the coordinates' bounds; used to
        check that another cube has the same cells.
    land_fraction : array, optional
        Fraction (0 to 1) of each gridpoint's cell that is land, for weighting 'land' and 'ocean';
        from_cube reads it from a 'land_area_fraction' or 'sea_area_fraction' ancillary variable.
    weighting : str, optional
        The weighting scheme for column_weights: 'area', 'land', 'ocean' or 'unweighted'.
        Defaults to 'area' when weights is None; see set_weighting.
    weights : array, optional
        Custom weights, one per gridpoint, instead of a scheme; see set_weighting.

    Attributes
    ----------
    lat, lon, cell_area : array (n_full,)
        As given, flattened.
    area_unit : str or None
        As given ('m2' or None).
    shape, template, kind, vertices
        As given (shape as a tuple).
    land_fraction : array (n_full,) or None
        As given, flattened.
    weights : array (n_full,)
        The weight of each gridpoint (see set_weighting).
    weighting : str
        'area', 'land', 'ocean', 'unweighted' or 'custom'.
    n_full : int
        Length of the flattened data: the number of gridpoints, dropped ones included.
    Set by the GriddedDataFrame (None until then):
    valid : bool array (n_full,)
        Gridpoints not missing at every time step, and not of weight 0.
    kept : bool array (n_full,)
        Of those, the gridpoints that become columns (one per set of copies).
    source : int array (n_full,)
        For each valid gridpoint, the gridpoint whose column holds its value (itself if kept);
        -1 where missing.
    merged_area : array (n_full,)
        At kept gridpoints, the summed cell area of all the copies they stand for.
    """

    def __init__(self, lat, lon, shape=None, cell_area=None, template=None, kind=None, vertices=None,
                 land_fraction=None, weighting=None, weights=None, area_unit=None):
        """Inputs as described in the class docstring."""
        self.lat = np.asarray(lat, float).ravel()
        self.lon = np.asarray(lon, float).ravel()
        if self.lat.shape != self.lon.shape:
            raise ValueError("lat and lon must give one value per gridpoint")
        self.shape = tuple(np.shape(lat)) if shape is None else tuple(int(s) for s in shape)
        if int(np.prod(self.shape)) != self.lat.size:
            raise ValueError(f"shape {self.shape} does not hold {self.lat.size} gridpoints")
        if cell_area is None:
            warnings.warn("no cell areas given: using cos(latitude), which ignores differences in "
                          "cell size; pass a 'cell_area' cell measure or cell_area for exact weights")
            cell_area = np.cos(np.deg2rad(self.lat))
            area_unit = None                             # relative weights
        if area_unit not in (None, "m2"):
            raise ValueError(f"area_unit must be 'm2' or None, not {area_unit!r}")
        self.area_unit = area_unit
        self.cell_area = np.asarray(cell_area, float).ravel()
        if self.cell_area.size != self.lat.size:
            raise ValueError("cell_area must give one value per gridpoint")
        if template is not None and tuple(template.shape) != self.shape:
            raise ValueError(f"template has shape {tuple(template.shape)}, the grid {self.shape}")
        self.template = template
        self.kind = kind                                 # for information only
        if vertices is not None:
            vlat, vlon = (np.asarray(v, float) for v in vertices)
            if vlat.shape != vlon.shape or vlat.ndim != 2 or vlat.shape[0] != self.lat.size:
                raise ValueError("vertices must be (lat, lon) arrays of shape (n_points, n_corners)")
            vertices = (vlat, vlon)
        self.vertices = vertices
        if land_fraction is not None:
            land_fraction = np.asarray(land_fraction, float).ravel()
            if land_fraction.size != self.lat.size:
                raise ValueError("land_fraction must give one value per gridpoint")
            if not np.all((land_fraction >= 0) & (land_fraction <= 1)):   # also refuses NaN
                raise ValueError("land_fraction must lie between 0 and 1 (a fraction; values in % "
                                 "must be divided by 100)")
        self.land_fraction = land_fraction
        self.set_weighting(weighting, weights)
        self.valid = None                 # set by the dataframe: with data, of weight > 0
        self.kept = None                  # ... and of those, the ones that become columns
        self.source = None                # ... for each gridpoint, the gridpoint holding its value
        self.merged_area = None           # ... summed area of the copies a kept gridpoint stands for
        self._spacing = None              # cache of spacing(): distance to the nearest gridpoint

    @property
    def weight_unit(self):
        """The unit of the weights: 'm2' for areas in m2 (weighting 'area', 'land' or 'ocean'
        with area_unit 'm2'), 'relative' for areas without a known unit (e.g. cos(latitude)),
        'custom' for custom weights, or None for weighting 'unweighted'."""
        if self.weighting == "unweighted":
            return None
        if self.weighting == "custom":
            return "custom"
        return "m2" if self.area_unit == "m2" else "relative"

    def set_weighting(self, weighting=None, weights=None):
        """Choose the weight of each gridpoint, used by GriddedDataFrame.column_weights (e.g. as
        y_weights): a weighting scheme, or custom weights. The weights of merged copies (e.g.
        a pole row) are summed there.

        Inputs:
            weighting: the scheme, if weights is not given: 'area' (default): the cell area;
                'land': the cell area times the land fraction; 'ocean': the cell area times
                (1 - the land fraction); 'unweighted': 1 for every gridpoint, ignoring the
                cell areas.
            weights: custom weights, one per gridpoint (n_full, or shaped like the grid), any
                units, finite and not negative (0 drops a gridpoint when the dataframe is built,
                with a warning); instead of a scheme (giving both is an error). Only their
                ratios matter for y_weights, so they need not sum to 1."""
        if weights is not None:
            if weighting is not None:
                raise ValueError("give either a weighting scheme or custom weights, not both")
            w = np.asarray(weights, float).ravel()
            if w.size != self.lat.size:
                raise ValueError(f"custom weights must give one value per gridpoint ({self.lat.size}), "
                                 f"got {w.size}")
            if not np.all(np.isfinite(w) & (w >= 0)):    # no NaN, infinity or negative weight
                raise ValueError("custom weights must be finite and not negative")
            self.weighting = "custom"
            self.weights = w
            return
        weighting = "area" if weighting is None else weighting
        if weighting not in ("area", "land", "ocean", "unweighted"):
            raise ValueError(f"weighting must be 'area', 'land', 'ocean' or 'unweighted', not {weighting!r}")
        if weighting in ("land", "ocean") and self.land_fraction is None:
            raise ValueError(f"weighting={weighting!r} needs a land fraction: attach a "
                             "'land_area_fraction' (sftlf) or 'sea_area_fraction' (sftof) "
                             "ancillary variable to the cube, or pass land_fraction to Grid")
        if weighting == "area":
            w = self.cell_area
        elif weighting == "land":
            w = self.cell_area * self.land_fraction
        elif weighting == "ocean":
            w = self.cell_area * (1.0 - self.land_fraction)
        else:                                            # 'unweighted'
            w = np.ones(self.lat.size)
        self.weighting = weighting
        self.weights = w

    @property
    def n_full(self):
        """Length of the flattened data: the number of gridpoints, dropped ones included."""
        return self.lat.size

    @classmethod
    def rectilinear(cls, lat, lon, cell_area=None, land_fraction=None, weighting=None,
                    weights=None, area_unit=None):
        """Grid of a regular lat-lon grid from its 1D axes (latitude-major order), with cell
        corners guessed halfway between the points. Without cell_area, exact areas (m2) are
        computed from those corners, with a warning.

        Inputs:
            lat, lon: the 1D axes of latitudes and longitudes in degrees, at least two each.
            cell_area: areas (n_lat, n_lon) or flattened, any units; None to compute them.
            land_fraction, weighting, weights, area_unit: as in the class docstring (area_unit
                only with cell_area)."""
        lat, lon = np.asarray(lat, float), np.asarray(lon, float)
        LAT, LON = np.meshgrid(lat, lon, indexing="ij")  # latitude and longitude of every gridpoint

        def edges(p):
            # Cell edges halfway between the points, and as far beyond the first and last points.
            # Input:
            #   p: 1D axis of points (latitudes or longitudes), at least two.
            if p.size < 2:
                raise ValueError("Grid.rectilinear needs at least two points along each axis")
            mid = (p[1:] + p[:-1]) / 2
            return np.concatenate([[p[0] - (mid[0] - p[0])], mid, [p[-1] + (p[-1] - mid[-1])]])
        le = np.clip(edges(lat), -90, 90)                # latitude edges (n_lat + 1), within +-90
        oe = edges(lon)                                  # longitude edges (n_lon + 1)
        if cell_area is None:
            band, width = _band_and_width(np.column_stack([le[:-1], le[1:]]),
                                          np.column_stack([oe[:-1], oe[1:]]))
            cell_area = np.outer(band, width)
            area_unit = "m2"
            warnings.warn("Grid.rectilinear: no cell_area given: cell areas are computed from cell "
                          "edges guessed halfway between the gridpoints")
        # each cell's lower latitude B0 and longitude O0, and upper latitude B1 and longitude O1
        B0, O0 = np.meshgrid(le[:-1], oe[:-1], indexing="ij")
        B1, O1 = np.meshgrid(le[1:], oe[1:], indexing="ij")
        # the four corners of each cell, in order around it (as _polygon_area needs):
        # (B0, O0), (B0, O1), (B1, O1), (B1, O0)
        vlat = np.stack([B0, B0, B1, B1], axis=-1).reshape(-1, 4)
        vlon = np.stack([O0, O1, O1, O0], axis=-1).reshape(-1, 4)
        return cls(LAT, LON, shape=LAT.shape, cell_area=cell_area, kind="rectilinear",
                   vertices=(vlat, vlon), land_fraction=land_fraction, weighting=weighting,
                   weights=weights, area_unit=area_unit)

    @classmethod
    def from_cube(cls, cube, weighting=None, weights=None):
        """Grid of a cube's horizontal dimensions (other dimensions, e.g. time, are ignored), with
        its land fraction if the cube has a 'land_area_fraction' or 'sea_area_fraction'
        ancillary variable.

        Inputs:
            cube: iris cube.
            weighting, weights: the weighting scheme (default 'area'), or custom weights, as in
                set_weighting."""
        lat, lon, dims, shape, kind, la, lo, rotated = _latlon_per_point(cube)
        # lat, lon: true latitude and longitude of each gridpoint (flattened data)
        # dims: the horizontal dimensions (cube order); shape: their sizes; kind: e.g. 'rectilinear'
        # la, lo: the latitude and longitude coordinates; rotated: the rotated pole, or None
        area, unit = _cell_area_measure(cube, dims)           # from a cell measure, or None
        vertices = _vertices(cube, dims, kind, la, lo, rotated)   # cell corners, or None
        if area is None:
            # no usable cell measure: say where the areas come from instead
            if kind in ("rectilinear", "rotated", "point"):
                area, guessed, unit = _rectilinear_area(cube, dims, la, lo)
                source = ("computed from cell bounds guessed from the gridpoints" if guessed
                          else "computed from the cell bounds")
            elif vertices is not None:
                area, unit = _polygon_area(*vertices), "m2"
                source = "computed from the cell corners (the coordinates' bounds)"
            else:
                area, unit = np.cos(np.deg2rad(lat)), None
                source = "cos(latitude), which ignores differences in cell size"
            warnings.warn(f"cube {cube.name()!r} has no usable cell-area measure (iris can "
                          "drop cell measures, e.g. in cube arithmetic; re-attach one with "
                          f"cube.add_cell_measure): cell areas are {source}")
        # template: time-constant metadata kept (_static_template), other extra dimensions at 0
        times = ([d for d in cube.coord_dims("time") if d not in dims]   # the time dimension, unless
                 if cube.coords("time", dim_coords=True) else [])       # horizontal; [] if none
        template = _static_template(cube, times[0]) if times else cube   # sliced (a new cube) below
        hdims, *_ = _horizontal(template)       # again: removing time shifts the dimension indices
        template = template[tuple(slice(None) if d in hdims else 0 for d in range(template.ndim))]
        return cls(lat, lon, shape=shape, cell_area=area, template=template, kind=kind,
                   vertices=vertices, land_fraction=_land_fraction(cube, dims),
                   weighting=weighting, weights=weights, area_unit=unit)

    @property
    def spacing(self):
        """For each gridpoint, the distance (an angle, radians) to the nearest DISTINCT gridpoint
        of the grid. Coinciding gridpoints -- e.g. a row exactly at a pole -- are skipped, so the
        spacing is never 0. A grid with a single (distinct) point has no neighbour: its spacing is
        the shortest side of its cell, from the bounds -- on a regular grid the same thing as the
        distance to the nearest neighbour -- or None if it has no bounds."""
        if self._spacing is None:
            from scipy.spatial import cKDTree
            xyz = _unit_vectors(self.lat, self.lon)
            uniq, inverse = np.unique(np.round(xyz, 12), axis=0, return_inverse=True)
            if len(uniq) < 2:
                if self.vertices is None:
                    return None
                vlat, vlon = self.vertices
                n, k = vlat.shape
                V = _unit_vectors(vlat, vlon).reshape(n, k, 3)
                ang = _chord_to_angle(np.linalg.norm(V[:, :, None, :] - V[:, None, :, :], axis=-1))
                ang[ang < 1e-12] = np.inf                 # corners that coincide (e.g. at a pole)
                side = ang.min(axis=(1, 2))
                if not np.isfinite(side).all():
                    return None
                self._spacing = side
                return self._spacing
            dist, _ = cKDTree(uniq).query(uniq, k=2)          # [0] is the point itself
            self._spacing = _chord_to_angle(dist[:, 1][np.ravel(inverse)])
        return self._spacing

    def matches(self, lat, lon, tolerance=0.02, vertices=None,
                point_tolerance_deg=POINT_TOLERANCE_DEG):
        """True if every gridpoint of another grid lies within `tolerance` x (the distance from
        the corresponding gridpoint of this grid to its nearest neighbour) of that gridpoint,
        measured as distance on the sphere; and, if both grids' cell corners are known, if
        every corner lies within the same distance of a corner of the corresponding cell (in
        any order). Rounding or float32 storage of coordinates passes, while a grid shifted, or
        with cells resized, by a sizeable part of the spacing does not. Longitude conventions
        (0..360 or -180..180) need no care.

        Inputs:
            lat, lon: true latitude and longitude of the other grid's gridpoints (flattened
                data, or shaped like the grid).
            tolerance: the fraction of the spacing allowed (default 2%).
            vertices: the other grid's cell corners, as from _vertices, or None.
            point_tolerance_deg: for a one-point grid without bounds, which has no spacing: how
                far (degrees) latitude and longitude may each differ (default 0.005, enough for
                coordinates rounded to 2 decimals)."""
        lat, lon = np.ravel(lat), np.ravel(lon)
        if lat.size != self.lat.size:
            return False
        spacing = self.spacing
        if spacing is None:
            # one point without bounds: no scale, so compare each coordinate in degrees, the way
            # rounding to a number of decimals acts (longitude modulo 360; meaningless at a pole)
            slack = point_tolerance_deg * (1 + 1e-9)      # exactly-the-limit differences pass
            dlat = np.abs(lat - self.lat)
            dlon = np.abs(_wrap(lon - self.lon))
            at_pole = np.isclose(np.abs(self.lat), 90.0)
            return bool(np.all(dlat <= slack) and np.all((dlon <= slack) | at_pole))
        limit = tolerance * spacing * (1 + 1e-9)
        d = _angle_between(_unit_vectors(lat, lon), _unit_vectors(self.lat, self.lon))
        if not np.all(d <= limit):
            return False
        if self.vertices is not None and vertices is not None:
            return bool(np.all(_vertex_mismatch(self.vertices, vertices) <= limit))
        return True


def _check_distinct(grid, var_name):
    """Check that no two valid gridpoints have the same (latitude, longitude); raise a ValueError
    if they do. Longitudes are compared modulo 360 (so 0 and 360 are the same) and both
    coordinates after rounding to 1e-6 degrees (so floating-point noise in copied rows still
    counts as the same). Points that coincide only on the sphere -- e.g. the pole row of a grid
    whose latitudes include +-90, where every longitude is listed separately -- have different
    (lat, lon) values and are not duplicates.

    Inputs:
        grid: the variable's Grid, with grid.valid set (gridpoints that are not missing).
        var_name: the variable's name (or index), for the error message."""
    lat = grid.lat[grid.valid]
    lon = np.mod(grid.lon[grid.valid], 360.0)
    lon[np.isclose(lon, 360.0, atol=5e-7)] = 0.0
    pairs = np.column_stack([np.round(lat, 6), np.round(lon, 6)])
    _, first, counts = np.unique(pairs, axis=0, return_index=True, return_counts=True)
    if (counts > 1).any():
        n_dup = int((counts - 1).sum())
        ex = pairs[first[np.argmax(counts > 1)]]
        raise ValueError(f"variable {var_name!r}: {n_dup} gridpoint(s) repeat the (latitude, longitude) of "
                         f"another gridpoint, e.g. ({ex[0]}, {ex[1]}). Remove the duplicated rows or "
                         "columns (e.g. the fold of a tripolar ocean grid, or a longitude stored as both "
                         "0 and 360) before building the dataframe.")


def _merge_copies(grid, block, var_name):
    """Among valid gridpoints that lie at the same place on the sphere although their listed
    (lat, lon) differ -- e.g. the pole row of a grid whose latitudes include +-90 -- find columns
    whose time series are identical (copies) and keep one per set of copies.

    Sets on the grid:
      kept   : bool (n_full,), the gridpoints that become tigramite columns
      source : int (n_full,), for every non-missing gridpoint the gridpoint whose column holds its
               value (itself if kept); -1 where missing
      merged_area : (n_full,), at kept gridpoints the summed cell area of all its copies

    Inputs:
        grid: the variable's Grid, with grid.valid set (gridpoints that are not missing).
        block: the variable's data, (T, n_full), to compare the copies' time series.
        var_name: the variable's name (or index), for the warning."""
    n = grid.n_full
    source = np.full(n, -1)
    idx = np.flatnonzero(grid.valid)
    source[idx] = idx
    kept = grid.valid.copy()
    merged_area = np.where(grid.valid, grid.cell_area, 0.0)

    xyz = np.round(_unit_vectors(grid.lat[idx], grid.lon[idx]), 9)
    _, inverse, counts = np.unique(xyz, axis=0, return_inverse=True, return_counts=True)
    inverse = np.ravel(inverse)
    n_merged = 0
    for g in np.flatnonzero(counts > 1):
        members = idx[inverse == g]
        reps = []
        for m in members:
            for r in reps:
                if np.array_equal(block[:, m], block[:, r], equal_nan=True):
                    source[m] = r
                    kept[m] = False
                    merged_area[r] += merged_area[m]
                    merged_area[m] = 0.0
                    n_merged += 1
                    break
            else:
                reps.append(m)
    if n_merged:
        warnings.warn(f"variable {var_name!r}: {n_merged} gridpoint(s) lie at the same place as another "
                      "gridpoint (e.g. a pole row) and carry identical data; one copy of each is kept "
                      "as a column and the copies are restored by vector_to_gridded_data / "
                      "vector_to_cube")
    grid.kept, grid.source, grid.merged_area = kept, source, merged_area


def _name_list(names):
    """Variable names as a list in variable order.

    Input:
        names: var_names as tigramite takes them: a list, or a dict {variable index: name}."""
    return [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)


def _per_variable(values, n_vars, names, what):
    """A per-variable input as a dict {variable index: value}.

    Inputs:
        values: None; a list with an entry for every variable, in variable order (None for a
            variable the input does not apply to); or a dict keyed by variable index or by name.
        n_vars: the number of variables.
        names: the variables' names as a list in variable order, or None.
        what: the input's name, for the error messages (e.g. 'grids').
    Returns dict {variable index: value}, with only the variables given a value."""
    if values is None:
        return {}
    if isinstance(values, (list, tuple)):
        if len(values) != n_vars:
            raise ValueError(f"{what} has {len(values)} entries for {n_vars} variables; give an entry "
                             "for every variable (None where it does not apply), or a dict")
        # in variable order (as names, if given; else as the data's columns)
        return {v: x for v, x in enumerate(values) if x is not None}
    values = dict(values)                                # a copy, so the dict passed in is not changed
    unknown = [k for k in values.keys() if isinstance(k, str) and (names is None or k not in names)]
    if unknown and names is None:
        raise ValueError(f"{what} is keyed by name, but no var_names were given")
    if unknown:
        raise ValueError(f"{what} has keys {unknown} that are not in var_names {names}")
    out_of_range = [k for k in values.keys() if not isinstance(k, str) and not 0 <= k < n_vars]
    if out_of_range:
        raise ValueError(f"{what} has keys {out_of_range} that are not variable indices (0 to {n_vars - 1})")
    indices = [names.index(k) if isinstance(k, str) else k for k in values.keys()]   # names to indices
    repeated = sorted({v for v in indices if indices.count(v) > 1})
    if repeated:                                         # e.g. {'SST': ..., 0: ...} for variable 0
        raise ValueError(f"{what} gives variables {repeated} more than once (by name and by index)")
    return dict(zip(indices, values.values()))


def _check_copies_agree(grid, values, what, var_name):
    """Raise a ValueError if gridpoints merged as copies (same data, see _merge_copies) differ in
    `values` (the mask or data_type), since the dataframe keeps only one column for them.

    Inputs:
        grid: the variable's Grid, after _merge_copies.
        values: the variable's columns of the mask or data_type, (T, n_full), or None.
        what: 'mask' or 'data_type', for the message.
        var_name: the variable's name (or index), for the message."""
    if values is None:
        return
    copies = np.flatnonzero(grid.valid & ~grid.kept)
    differ = [int(c) for c in copies if not np.array_equal(values[:, c], values[:, grid.source[c]])]
    if differ:
        raise ValueError(f"variable {var_name!r}: gridpoints {differ[:5]} have the same data as other "
                         f"gridpoints at the same place (copies, e.g. a pole row), but a different "
                         f"{what}; make the {what} agree across copies")


# --------------------------------------------------------------------------------------------
# the dataframe
# --------------------------------------------------------------------------------------------

class GriddedDataFrame(DataFrame):
    """tigramite DataFrame whose gridded variables know their grid; gridpoints missing at every
    time step, or of weight 0, are dropped.

    Build it from cubes with GriddedDataFrame.from_cubes(...), which fills every parameter
    below. The constructor itself takes numpy arrays, before any gridpoints are dropped.

    Parameters
    ----------
    data : array of shape (T, N_full)
        One row per time step, each with all variables' flattened data side by side; NaN
        where missing.
    vector_vars : list of int
        The length of each variable's flattened data: the number of gridpoints of a gridded
        variable; for a non-spatial variable, its number of columns (from_cubes: 1 for a
        (time,) cube, k for a (time, k) cube).
    grids : list or dict, optional
        The gridded variables' Grids: a list with an entry for every variable, in variable
        order (None for a non-spatial variable), or a dict {variable: Grid} keyed by variable
        index or by name (as in var_names).
    mask, data_type : array of shape (T, N_full), optional
        As in tigramite's DataFrame, for the flattened data. Gridpoints merged as copies must
        have the same mask and data_type (an error otherwise).
    templates : dict, optional
        {variable index: iris cube without time} for vector_to_cube; gridded variables default
        to their Grid's template.
    sources : dict, optional
        {variable index: the cube the variable was read from, data not needed} for to_cubes.
    weighting : str, list or dict, optional
        The weighting scheme of gridded variables for column_weights: 'area', 'land', 'ocean'
        or 'unweighted' (see Grid.set_weighting). Either one scheme, for every gridded
        variable not given custom weights, or one per variable: a list with an entry for
        every variable, in variable order (None to leave it out), or a dict keyed by index or
        name. A variable given neither weighting nor weights keeps its Grid's weighting, which
        is 'area' unless chosen otherwise.
    weights : list or dict, optional
        Custom weights of gridded variables, one per gridpoint, instead of a scheme: a list
        with an entry for every variable, in variable order (None to leave it out), or a dict
        keyed by index or name. Each variable's weights are gridded data (shaped like its grid)
        or flattened data (n_full). A variable cannot be given both a scheme of its own and
        custom weights.
    **kwargs
        Passed to tigramite's DataFrame (var_names, missing_flag, ...).

    Attributes
    ----------
    As tigramite's DataFrame, for the vectors: values, mask and data_type hold only the
    columns the dataframe keeps (gridpoints missing at every time step dropped, copies
    merged), with missing values left in kept columns replaced by missing_flag, and
    vector_vars gives each variable's number of kept columns. In addition:
    grids : dict
        {variable index: Grid} for the gridded variables. The constructor fills in the following
        attributes for each Grid: valid, kept, source, and merged_area (None on a new Grid),
        which record which gridpoints were dropped and which copies were merged (see Grid).
    templates : dict
        {variable index: iris cube without time}, for vector_to_cube and vectors_to_cubes.
    sources : dict
        {variable index: the input cube, data replaced by lazy zeros}, for to_cubes.
    """

    def __init__(self, data, vector_vars, grids=None, mask=None, data_type=None,
                 templates=None, sources=None, weighting=None, weights=None, **kwargs):
        """Inputs as described in the class docstring."""
        # TEMPORARY (subclass): tigramite's DataFrame.__init__ checks its inputs only after the
        # reduction below, on the reduced arrays; so check here, against the full data, what the
        # reduction itself uses (vector_vars, data, mask, data_type, var_names)
        if not isinstance(vector_vars, list):
            raise TypeError("vector_vars must be a list of integers (the length of each variable's "
                            "flattened data); the dictionary form is not supported here")
        if not isinstance(data, np.ndarray):
            raise TypeError("'data' is of type {}, must be np.ndarray.".format(type(data)))
        for what, values in (("mask", mask), ("data_type", data_type)):
            if values is not None and not isinstance(values, np.ndarray):
                raise TypeError("'{}' is of type {}, must be np.ndarray.".format(what, type(values)))
        if data.ndim != 2:
            raise ValueError(f"data must have shape (T, N_full), got {data.shape}")
        self._check_vector_lengths(vector_vars, data.shape[1])          # as tigramite's DataFrame
        for what, values in (("mask", mask), ("data_type", data_type)):
            if values is not None and np.shape(values) != data.shape:
                raise ValueError(f"{what} must have the shape of data, {data.shape}, got {np.shape(values)}")
        if kwargs.get("var_names") is not None and len(kwargs["var_names"]) != len(vector_vars):
            raise ValueError(f"{len(kwargs['var_names'])} var_names given for {len(vector_vars)} variables")

        # vector_vars as given, under a clearer name: the full length of each variable's
        # flattened data (tigramite's vector_vars will hold the kept lengths)
        vector_sizes = vector_vars
        names = kwargs.get("var_names")                  # as a list in variable order, or None
        if names is not None:
            names = _name_list(names)
            repeated = sorted({n for n in names if names.count(n) > 1})
            if repeated:                                 # a name must find one variable
                raise ValueError(f"var_names must all be different; repeated: {repeated}")
        grids = _per_variable(grids, len(vector_sizes), names, "grids")
        # weighting of the gridded variables: custom weights and/or a scheme, as
        # {variable index: ...}; a variable given both is refused by Grid.set_weighting
        custom = _per_variable(weights, len(vector_sizes), names, "weights")
        if isinstance(weighting, str):
            # one scheme for every gridded variable that has no custom weights
            weighting = {v: weighting for v in grids.keys() if v not in custom.keys()}
        schemes = _per_variable(weighting, len(vector_sizes), names, "weighting")
        for v in schemes.keys() | custom.keys():         # each variable given a scheme or weights
            if v not in grids.keys():
                raise ValueError(f"weighting or weights given for variable {v}, which is not gridded")
            # the variable's scheme and its custom weights, None for what was not given;
            # set_weighting raises an error if both were given
            grids[v].set_weighting(schemes.get(v), custom.get(v))

        # the columns of each variable's flattened data in `data`
        columns = self.make_vector_node_dict(vector_sizes, include_lag=False)
        keep = np.ones(data.shape[1], bool)
        for var, grid in grids.items():
            if grid.n_full != vector_sizes[var]:
                raise ValueError(f"variable {var}: grid has {grid.n_full} gridpoints, vector_vars "
                                 f"says {vector_sizes[var]}")
            cols = columns[var]
            # gridpoints with data at some time step (replaces nnaSST in the ENSO_NAO notebook's
            # flatten_cube)
            valid = ~np.all(np.isnan(data[:, cols]), axis=0)
            name = names[var] if names is not None else var
            # gridpoints with data but weight 0 (e.g. no land, with weighting 'land'): dropped
            # too, since a zero weight cannot be used in a fit (PartialOutLowRank divides by it)
            zero = valid & (grid.weights == 0)
            if zero.any():
                warnings.warn(f"variable {name!r}: {int(zero.sum())} gridpoint(s) with data have "
                              f"weight 0 (weighting {grid.weighting!r}); they are dropped, like "
                              "gridpoints missing at every time step")
                valid = valid & ~zero
            if not valid.any():
                raise ValueError(f"variable {name!r}: every gridpoint is missing (or has weight 0)")
            grid.valid = valid
            _check_distinct(grid, name)
            _merge_copies(grid, data[:, cols], name)
            for what, values in (("mask", mask), ("data_type", data_type)):
                _check_copies_agree(grid, None if values is None else values[:, cols], what, name)
            keep[cols] = grid.kept
        self.grids = grids
        self.templates = {v: g.template for v, g in grids.items() if g.template is not None}
        self.templates.update(templates or {})
        self.sources = dict(sources or {})

        reduced, mask, data_type = (None if a is None else a[:, keep] for a in (data, mask, data_type))
        n_gaps = int(np.isnan(reduced).sum())
        if n_gaps:
            flag = kwargs.get("missing_flag")
            if flag is None:
                raise ValueError(f"{n_gaps} missing values remain in gridpoints that are not missing at "
                                 "every time step. Pass missing_flag (e.g. -999.) to let tigramite drop "
                                 "the affected time steps, or fill them first.")
            reduced[np.isnan(reduced)] = flag
        lengths = [int(grids[v].kept.sum()) if v in grids.keys() else vector_sizes[v]
                   for v in range(len(vector_sizes))]
        super().__init__(reduced, vector_vars=lengths, mask=mask, data_type=data_type, **kwargs)

    # ---- construction from cubes ---------------------------------------------------------

    @classmethod
    def from_cubes(cls, cubes, var_names=None, weighting=None, weights=None, **kwargs):
        """Build the dataframe from iris cubes, one per variable, rows matched by position.

        Inputs:
            cubes: a list of iris cubes, an iris CubeList, a dict {name: cube}, or a single
                cube. Each cube is either non-spatial with shape (time,) or (time, k) (e.g. k
                principal components, as k columns), or gridded: a time dimension plus its
                horizontal dimensions (any grid described in the module docstring, dimensions
                in any order).
            var_names: optional list of the variables' names, all different, one per cube. For
                a dict of cubes, they must be among its keys and give the order of the
                variables; keys not named are left out, with a warning. By default: the dict's
                keys, else each cube's var_name, or name() if it has none; names that collide
                are told apart by location, e.g. 'tos_170W-120W' and 'tos_60W-0', then by a
                coordinate constant in time, e.g. 'tos_son' and 'tos_djf' by season, or else
                by position in the list, with a warning (see _unique_names).
            weighting, weights: optional weighting of the gridded variables for
                column_weights: a scheme ('area', 'land', 'ocean' or 'unweighted'), or custom
                weights per gridpoint; passed to the constructor (see the class docstring).
                Lists follow the variable order: that of the cubes, or for a dict of cubes,
                that of var_names (else of its keys).
            **kwargs: passed to the constructor (tigramite's missing_flag, mask, ...)."""
        import iris.cube
        if isinstance(cubes, dict):
            if var_names is None:
                var_names = list(cubes.keys())
            else:
                unknown = [n for n in var_names if n not in cubes]
                if unknown:
                    raise ValueError(f"var_names {unknown} are not keys of the dict of cubes "
                                     f"{list(cubes.keys())}")
                left_out = [k for k in cubes if k not in var_names]
                if left_out:
                    warnings.warn(f"the cubes {left_out} are left out: their keys are not in var_names")
            cubes = [cubes[n] for n in var_names]          # in the order of var_names
        elif isinstance(cubes, iris.cube.Cube):
            cubes = [cubes]
        cubes = list(cubes)                                # a CubeList (or tuple) as a plain list
        if var_names is None:
            # each cube's var_name, or name() if var_name is None or empty (`or` gives the first
            # of the two that is not None/empty), made unique where they collide
            var_names = _unique_names([c.var_name or c.name() for c in cubes], cubes)
        var_names = list(var_names)                        # e.g. a tuple, as a list
        if len(var_names) != len(cubes):
            raise ValueError(f"{len(var_names)} var_names for {len(cubes)} cubes")

        # replaces make_vectorized_df in the ENSO_NAO notebook (without its regridding); the
        # grids and templates replace its coord_reconstructions
        columns = []          # each variable's flattened data, (T, its length), to put side by side
        vector_sizes = []     # the length of each variable's flattened data (vector_vars)
        grids = {}            # {variable index: Grid}, for the gridded variables
        templates = {}        # {variable index: static template}, for the non-spatial variables
        sources = {}          # {variable index: the cube's metadata copy}, for to_cubes
        n_time = None         # the number of time steps, the same for every cube
        for v, cube in enumerate(cubes):
            if not cube.coords("time", dim_coords=True):
                raise ValueError(f"cube {v} ('{cube.name()}') has no time dimension")
            t = cube.coord_dims("time")[0]                 # index of the cube's time dimension
            if not _has_location(cube):                    # non-spatial, e.g. NAO PC(s)
                if cube.ndim > 2:
                    raise ValueError(f"cube {v} ('{cube.name()}') has no location and {cube.ndim} "
                                     "dimensions; a non-spatial cube must be (time,) or (time, k)")
                templates[v] = _static_template(cube, t)
            else:
                dims, *_ = _horizontal(cube)               # horizontal dimensions, cube order
                if sorted([t] + dims) != list(range(cube.ndim)):
                    raise ValueError(f"cube {v} ('{cube.name()}') has dimensions other than time "
                                     "and its horizontal ones (e.g. a vertical level); select one "
                                     "first")
                grids[v] = Grid.from_cube(cube)
            # time first, then the rest flattened in cube order: a gridded cube's horizontal
            # dimensions (the Grid's order), or a non-spatial cube's k columns
            block = np.moveaxis(_as_float(cube.data), t, 0).reshape(cube.shape[t], -1)
            if n_time is None:                             # only for the first cube:
                n_time = block.shape[0]                    # its number of time steps
            elif block.shape[0] != n_time:
                raise ValueError(f"cube {v} ('{cube.name()}') has {block.shape[0]} time steps, "
                                 f"the first has {n_time}")
            columns.append(block)
            vector_sizes.append(block.shape[1])
            sources[v] = _metadata_copy(cube)
        return cls(np.hstack(columns), vector_sizes, grids=grids, var_names=var_names,
                   templates=templates, sources=sources, weighting=weighting, weights=weights,
                   **kwargs)

    # ---- conversions ---------------------------------------------------------------------

    def _names(self):
        """The variables' names as a list, in index order."""
        return _name_list(self.var_names)

    def _var_index(self, var):
        """Variable index from an index or a name.

        Input:
            var: the variable, by index or by name (as in df.var_names)."""
        names = self._names()
        if isinstance(var, str):
            if var not in names:
                raise KeyError(f"no variable named {var!r}; the variables are {names}")
            return names.index(var)
        if isinstance(var, (int, np.integer)) and 0 <= int(var) < len(names):
            return int(var)
        raise KeyError(f"variable {var!r} is neither an index 0..{len(names) - 1} nor a name in "
                       f"{names}")

    def _grid(self, var):
        """The Grid of a gridded variable; KeyError for a non-spatial variable.

        Input:
            var: the variable, by index or by name (as in df.var_names)."""
        var = self._var_index(var)
        if var not in self.grids.keys():
            raise KeyError(f"variable {var} ({self._names()[var]!r}) is not a gridded variable")
        return self.grids[var]

    def _cube_values(self, grid, cube, tolerance, point_tolerance_deg=POINT_TOLERANCE_DEG):
        """Flattened data (..., n_full) of a cube on `grid`, after checking every gridpoint's
        position (Grid.matches); horizontal dimensions in either order, plus one leading dim.

        Inputs:
            grid: the variable's Grid.
            cube: iris cube with the horizontal dimensions, plus at most one leading dimension.
            tolerance, point_tolerance_deg: passed to Grid.matches (see gridded_data_to_vector)."""
        dims, *_ = _horizontal(cube)
        other = [d for d in range(cube.ndim) if d not in dims]
        if len(other) > 1:
            raise ValueError("expected only the horizontal dimensions, plus at most one leading dimension")
        candidates = [dims] + ([dims[::-1]] if len(dims) == 2 else [])
        for order in candidates:
            c = cube.copy()
            if other + order != list(range(cube.ndim)):
                c.transpose(other + order)
            lat, lon, c_dims, _, kind, la, lo, rotated = _latlon_per_point(c)
            verts = _vertices(c, c_dims, kind, la, lo, rotated)
            same_shape = tuple(c.shape[len(other):]) == grid.shape
            if same_shape and grid.matches(lat, lon, tolerance, verts, point_tolerance_deg):
                return _as_float(c.data).reshape(c.shape[:len(other)] + (grid.n_full,))
        raise ValueError(f"the cube is not on this variable's grid (every gridpoint, and where both "
                         f"have bounds every cell corner, must lie within {tolerance:.0%} of the "
                         "distance to the nearest neighbouring gridpoint); regrid it first, or raise "
                         "`tolerance` if the differences are only rounding")

    def _in_units(self, var, cube):
        """The cube in the units of variable `var` (those of its template), converted if needed.

        Inputs:
            var: the variable's index.
            cube: iris cube with values of the variable, e.g. an intervention pattern."""
        template = self.templates.get(var)
        if template is None or cube.units == template.units:
            return cube
        if not cube.units.is_convertible(template.units):
            raise ValueError(f"the cube's units ({cube.units}) cannot be converted to those of variable "
                             f"{self._names()[var]!r} ({template.units}); set the cube's units, or pass its "
                             "data as an array, which is taken as it is")
        cube = cube.copy()
        cube.convert_units(template.units)
        return cube

    def gridded_data_to_vector(self, var, gridded_data, tolerance=0.02,
                               point_tolerance_deg=POINT_TOLERANCE_DEG):
        """Gridded data -> the vector tigramite uses for variable `var`. A cube is converted to
        the variable's units (those of its cube given to from_cubes); an error is raised if they
        cannot be converted. Arrays are taken as they are, without a check of grid or units.
        Where several gridpoints share one column (copies at the same place, e.g. a pole row),
        the column gets their area-weighted mean, which is their common value when the gridded
        data have the same copies.

        Inputs:
            var: the variable, by index or by name.
            gridded_data: an iris cube on the variable's grid (horizontal dimensions only, or
                one extra leading dimension for several patterns), or an array of gridded data
                (..., *grid.shape) or flattened data (..., n_full).
            tolerance: for a cube, how far (as a fraction of the distance from each gridpoint
                to its nearest neighbour) its gridpoints may lie from the dataframe's and still
                count as the same grid; default 2%.
            point_tolerance_deg: for a one-point grid without bounds (which has no spacing),
                how far apart (degrees) its latitude and its longitude may each be; default
                0.005, enough for 2-decimal rounding.
        Returns array (..., n_kept)."""
        # replaces flatten_cube(...) of intervention patterns in the ENSO_NAO notebook
        var = self._var_index(var)
        grid = self._grid(var)
        if hasattr(gridded_data, "coord"):                           # an iris cube
            f = self._cube_values(grid, self._in_units(var, gridded_data), tolerance,
                                  point_tolerance_deg)
        else:
            f = np.asarray(gridded_data, float)
            k = len(grid.shape)
            if k == 0:                                       # one-point grid: a value per pattern
                f = f[..., None] if (f.ndim == 0 or f.shape[-1] != 1) else f
            elif f.shape[-k:] == grid.shape and (k > 1 or f.shape[-1] == grid.n_full):
                f = f.reshape(f.shape[:f.ndim - k] + (grid.n_full,))
        if f.shape[-1] != grid.n_full:
            raise ValueError(f"the gridded data have {f.shape[-1]} gridpoints, variable {var} has "
                             f"{grid.n_full}")
        valid = grid.valid
        if np.isnan(f[..., valid]).any():
            raise ValueError("the gridded data have missing values at gridpoints that the "
                             "dataframe keeps")
        if (valid & ~grid.kept).any():                       # merge copies: area-weighted mean
            w = np.where(valid, grid.cell_area, 0.0)
            acc = np.zeros(f.shape[:-1] + (grid.n_full,))
            np.add.at(acc, (..., grid.source[valid]), f[..., valid] * w[valid])
            return acc[..., grid.kept] / grid.merged_area[grid.kept]
        return f[..., grid.kept]

    def vector_to_gridded_data(self, var, vector, fill=np.nan):
        """Vector(s) (..., n_kept) of variable `var` (index or name) -> gridded data array(s)
        (..., *grid.shape): `fill` where gridpoints were dropped as missing, and each merged copy
        (e.g. in a pole row) restored from the column that holds its value.

        Inputs:
            var: the variable, by index or by name.
            vector: values (..., n_kept), one per column of the variable.
            fill: value for gridpoints dropped as missing (default NaN)."""
        var = self._var_index(var)
        grid = self._grid(var)
        v = np.asarray(vector, float)
        n_kept = int(grid.kept.sum())
        if v.shape[-1] != n_kept:
            raise ValueError(f"vector has {v.shape[-1]} entries, variable {var} keeps {n_kept}")
        out = np.full(v.shape[:-1] + (grid.n_full,), fill, float)
        out[..., grid.kept] = v
        copies = grid.valid & ~grid.kept
        out[..., copies] = out[..., grid.source[copies]]
        return out.reshape(v.shape[:-1] + grid.shape)

    def vector_to_cube(self, var, vector, units=None, name=None, transformed=False):
        """Turn values of one variable back into an iris cube on that variable's grid, with its
        coordinates (and bounds, cell measures), masked where gridpoints were dropped as missing
        at every time step (e.g. land in an ocean variable) and with merged copies (e.g. a pole
        row) restored. Needs a dataframe built with from_cubes, which keeps a template cube for
        every variable.

        Inputs:
            var: the variable, by name or by index. The name is the one in df.var_names (given
                as var_names to from_cubes, or the dict keys, or else each cube's var_name); the
                index is its position there, i.e. in the list of cubes given to from_cubes. For
                example, with from_cubes([sst, psl], var_names=['SST', 'PSL']) the PSL variable
                is var='PSL' or var=1.
            vector: values for this variable's columns in the dataframe -- one value per
                column, in the dataframe's column order for the variable. The number of columns
                is n = df.vector_lengths[index]: for a gridded variable, its gridpoints minus
                those dropped as missing at every time step and minus merged copies (1 for an
                area average); for a non-spatial variable, 1 for a (time,) cube or k for a
                (time, k) cube.
                  * shape (n,)    -> one cube with the variable's shape without time: spatial,
                                     (k,) for k columns, or 0-d for a single column
                  * shape (m, n)  -> an iris CubeList of m such cubes, one per row
                  * a plain number, for a variable with one column -> one 0-d cube
                Typical sources:
                  * one row of the variable's data, df.values[0][t, start:start + n], where
                    `start` is the variable's first column, sum(df.vector_lengths[:index]);
                  * tigramite's predict_total_effect output for an intervention on X, shape
                    (n_interventions, n) when Y is this single variable (with several Y
                    variables, use vectors_to_cubes);
                  * any other pattern on the same columns, e.g. an effect map or an
                    intervention.
                The values are put on the cube as they are: if the dataframe was transformed
                (data_transform=...), back-transform them first, e.g. predict with
                transform_interventions_and_prediction=True. NaN values become masked points.
            units, name: optional units and name for the cube (default: the variable's own,
                from its original cube). The defaults suit values of the variable itself: its
                data, a prediction, a difference of predictions. Give them for anything else,
                e.g. a statistic per gridpoint (for effects per unit of X,
                partial_out_lowrank.effect_to_cubes sets them).
            transformed: False (default); or True, or the transform itself (e.g. the
                data_transform given to fit_total_effect), if the values are in the transformed
                space of a data_transform and were not back-transformed: the cube then gets
                units 'unknown' (unless units is given) and an attribute 'data_transform'
                saying so.
        Returns an iris cube, or an iris CubeList for several rows."""
        # replaces make_unstacked_cube in the ENSO_NAO notebook
        import iris.cube
        var = self._var_index(var)
        template = self.templates.get(var)
        if template is None:
            raise ValueError(f"variable {var} has no template cube; build the dataframe with "
                             "GriddedDataFrame.from_cubes")
        v = np.asarray(vector, float)
        if var in self.grids.keys():
            values = self.vector_to_gridded_data(var, v)                       # (..., *grid.shape)
        else:                                    # non-spatial: its columns, shaped as the template
            n_cols = int(np.prod(template.shape))                # 1, or k for a (time, k) cube
            if n_cols == 1 and (v.ndim == 0 or v.shape[-1] != 1):
                v = v[..., None]                         # one value per row, for one column
            if v.shape[-1] != n_cols:
                raise ValueError(f"variable {var} has {n_cols} columns, the values {v.shape[-1]}")
            values = v.reshape(v.shape[:-1] + template.shape)
        values = np.ma.masked_invalid(values)
        k = template.ndim                       # dimensions of one cube (spatial, or the k columns)

        def one(data):
            # One cube from the template, with the given values (and units, name if given;
            # unknown units and a note if the values are transformed).
            # Input:
            #   data: values with the template's spatial shape (masked where missing).
            c = template.copy(data=data)
            if transformed is not False and transformed is not None:
                c.units = "unknown"
                c.attributes["data_transform"] = (
                    "values in the transformed space, not back-transformed" if transformed is True
                    else f"values in the space of {transformed}, not back-transformed")
            if units is not None:
                c.units = units
            if name is not None:
                c.rename(name)
            return c

        if values.ndim == k:
            return one(values)
        rows = values.reshape((-1,) + values.shape[values.ndim - k:])
        return iris.cube.CubeList([one(r) for r in rows])

    def vectors_to_cubes(self, variables, values, units=None, name=None, transformed=False):
        """Values for the columns of several variables side by side into static cubes (spatial
        only: rows are not time steps, and no time axis is rebuilt), with vector_to_cube for
        each variable. The most common case is a CausalEffects prediction, whose columns are
        those of its Y variables: variables = ce.listY.

        Inputs:
            variables: list of (variable, lag), in the order of their columns in values
                (variable by index or name; e.g. CausalEffects.listY).
            values: (n_columns,) or (k, n_columns).
            units, name: optional units and name for the cubes (default: each variable's own),
                as in vector_to_cube: one value for all, or a list with one per entry of
                variables.
            transformed: as in vector_to_cube.
        Returns what vector_to_cube returns for a single variable; for several, a dict of those
        keyed by variable name (by (name, lag) if a variable appears at more than one lag)."""
        p = np.asarray(values, float)
        variables = [(self._var_index(v), lag) for v, lag in variables]

        def per_entry(x, what):
            # x for each entry of variables: a list as given (checked), else x for every entry.
            # Inputs:
            #   x: units or name, a single value or a list.
            #   what: 'units' or 'name', for the error message.
            if isinstance(x, (list, tuple)):
                if len(x) != len(variables):
                    raise ValueError(f"{what} has {len(x)} entries, variables has {len(variables)}")
                return list(x)
            return [x] * len(variables)
        units, name = per_entry(units, "units"), per_entry(name, "name")
        lengths = [int(self.vector_lengths[v]) for v, lag in variables]
        if p.ndim == 0 or p.shape[-1] != sum(lengths):
            n_values = p.shape[-1] if p.ndim else 1      # the number of columns given
            raise ValueError(f"the values have {n_values} columns, but the variables {variables} "
                             f"have {sum(lengths)} in the dataframe. If a data_transform was used, "
                             "predict with transform_interventions_and_prediction=True.")
        columns = self.make_vector_node_dict(lengths, include_lag=False)  # by position in variables
        parts = [p[..., columns[i]] for i in range(len(variables))]
        if len(variables) == 1:
            return self.vector_to_cube(variables[0][0], parts[0], units=units[0], name=name[0],
                                       transformed=transformed)
        names = self._names()
        counts = {}
        for v, lag in variables:
            counts[v] = counts.get(v, 0) + 1
        return {(names[v] if counts[v] == 1 else (names[v], lag)):
                self.vector_to_cube(v, part, units=u, name=n, transformed=transformed)
                for (v, lag), part, u, n in zip(variables, parts, units, name)}

    def to_cubes(self, var=None):
        """The cubes the dataframe was built from (from_cubes), rebuilt from its data: the
        values with their full time axis, on the original cubes' coordinates, with all their
        metadata (time-varying coordinates such as year, ancillary variables, cell measures,
        cell methods, attributes), dimensions in the original order and the original data
        type. Gridpoints dropped as missing at every time step (e.g. land in an ocean
        variable) and gaps filled with missing_flag are masked; merged copies (e.g. a pole
        row) are restored.

        Input:
            var: a variable (index or name) for its cube alone; None for all of them.
        Returns an iris cube for one variable, or an iris CubeList of all, in variable order."""
        import iris.cube
        if var is None:
            return iris.cube.CubeList([self.to_cubes(v) for v in range(len(self._names()))])
        var = self._var_index(var)
        source = self.sources.get(var)
        if source is None:
            raise ValueError(f"variable {var} has no source cube; build the dataframe with "
                             "GriddedDataFrame.from_cubes")
        columns = self.make_vector_node_dict([int(n) for n in self.vector_lengths], include_lag=False)
        values = np.array(self.values[0][:, columns[var]], float)
        if self.missing_flag is not None:
            values[values == self.missing_flag] = np.nan
        t = source.coord_dims("time")[0]                 # the cube's time dimension
        if var in self.grids.keys():
            # vector_to_gridded_data gives (time, *horizontal dims): put them back in cube order
            dims, *_ = _horizontal(source)
            data = np.transpose(self.vector_to_gridded_data(var, values), np.argsort([t] + dims))
        else:
            # (time, k columns) as the cube's shape without time, then time back in its place
            rest = tuple(n for d, n in enumerate(source.shape) if d != t)
            data = np.moveaxis(values.reshape((values.shape[0],) + rest), 0, t)
        missing = np.isnan(data)
        if source.dtype != data.dtype:
            data = np.where(missing, 0, data).astype(source.dtype)
        if missing.any():
            data = np.ma.masked_array(data, mask=missing)
        return source.copy(data=data)

    # ---- per-column information ----------------------------------------------------------

    def column_weights(self, var):
        """Weight of each column of variable `var` (index or name), e.g. y_weights for
        PartialOutLowRank: the weight of its gridpoint as chosen with the Grid's weighting (the
        cell area by default; see Grid.set_weighting), or for a column that stands for several
        merged copies (e.g. a pole row), their summed weights (e.g. the land area of the polar
        cap). Each column of a non-spatial variable (e.g. an index, or k principal components)
        gets weight 1. Areas are in m2 where known, otherwise relative (see weight_unit); land
        and ocean weighting multiply them by a fraction; custom weights are as given.

        Input:
            var: the variable, by index or by name."""
        v = self._var_index(var)
        if v not in self.grids.keys():                   # non-spatial: no grid, so no area
            return np.ones(int(self.vector_lengths[v]))
        grid = self._grid(v)
        w = np.zeros(grid.n_full)
        np.add.at(w, grid.source[grid.valid], grid.weights[grid.valid])
        return w[grid.kept]

    def is_weighted(self, var):
        """Whether variable `var` was given weights on purpose: True for a gridded variable whose
        weighting is not 'unweighted' (e.g. 'area', 'land', 'ocean', or custom weights), even if
        its weights happen to be equal; False for 'unweighted' and for non-spatial variables.
        Used by tigramite's Models to warn when a data_transform cannot take the weights.

        Input:
            var: the variable, by index or by name."""
        return self.weight_unit(var) is not None

    def weight_unit(self, var):
        """The unit of variable `var`'s column weights: 'm2' (areas in m2), 'relative' (areas
        without a known unit, e.g. cos(latitude)), 'custom' (custom weights), or None (weighting
        'unweighted', or a non-spatial variable). Weights of the same unit can be compared
        between variables (see Grid.weight_unit).

        Input:
            var: the variable, by index or by name."""
        v = self._var_index(var)
        return self.grids[v].weight_unit if v in self.grids.keys() else None

    def column_coords(self, var):
        """True (lat, lon) of each column of variable `var` (index or name); for merged copies,
        those of the copy that was kept.

        Input:
            var: a gridded variable, by index or by name."""
        grid = self._grid(var)
        return grid.lat[grid.kept], grid.lon[grid.kept]
