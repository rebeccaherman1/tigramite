"""A tigramite DataFrame for gridded fields, built from iris cubes in one step.

Sketch for tigramite branch rebeccaherman1/macro_info, written as a subclass of
tigramite.data_processing.DataFrame so it can be tried without changing tigramite.

Usage
-----
    from gridded_dataframe import GriddedDataFrame

    df = GriddedDataFrame.from_cubes([fall_sst, fall_psl, winter_sst, winter_psl],
                                     var_names=['EN_ASO', 'NAO_OND', 'EN_NDJ', 'NAO_JFM'])
    # or: GriddedDataFrame.from_cubes({'EN_ASO': fall_sst, ...}), or one cube on its own

    I = df.to_vector('EN_NDJ', cp_el_nino_cube)   # intervention pattern (cube or array) -> vector
    response = df.to_cube('NAO_JFM', predicted)   # result vector -> cube on the PSL grid, land masked
    weights = df.column_weights('NAO_JFM')        # cell area of each kept PSL column (y_weights)
    # variables are given by name (as in df.var_names) or by index (e.g. 3)

    # after fitting a CausalEffects `ce` on df: its prediction straight to cube(s) of Y
    response = prediction_to_cube(ce, ce.predict_total_effect(intervention_data=I))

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
gridpoints are flattened in the cube's own order of those dimensions. A time series without any
latitude/longitude (e.g. an NAO principal component) is a plain one-column variable.

Cell areas, used for column_weights: a 'cell_area' cell measure if the cube has one (e.g.
areacella / areacello); otherwise, on rectilinear and rotated-pole grids, the exact relative
area of each cell from its bounds (guessed if missing); otherwise cos(latitude), with a
warning, since that ignores differences in cell size.

Checking that a cube is on a field's grid (to_vector): every gridpoint must lie within 2%
(adjustable: tolerance=...) of the distance to its nearest neighbouring gridpoint, measured
on the sphere; where both the dataframe's grid and the cube have bounds, every cell corner
must too (corners matched in any order), so cells of different size are refused even if
their centres agree. Without bounds on either side, only centres are compared. Rounding and
float32 coordinates pass; a grid shifted by a sizeable part of the spacing is refused. Near
the poles of a lat-lon grid, neighbouring points along a row are very close together, so the
check is strictest there. A one-point grid has no neighbour: its scale is the shortest side
of its cell, from the bounds; without bounds, latitude and longitude must each agree to
within 0.005 degrees (adjustable: point_tolerance_deg=...), enough for 2-decimal rounding.
The bounds themselves are kept: to_cube returns cubes with the original coordinates.

Duplicate gridpoints: no two kept gridpoints of a field may have the same (latitude,
longitude), compared directly (longitude modulo 360). Duplicated rows or columns, such as the
fold of a tripolar ocean grid or a longitude stored as both 0 and 360, are refused with an
error. A pole row (latitude +-90 listed at every longitude) is allowed: its cells are distinct
wedges around the pole. Gridpoints that lie at the same place on the sphere, like those of a
pole row, are compared by their data: where their time series are identical (copies), only
one is kept as a tigramite column, with the summed area of its copies as its weight, and
to_field / to_cube restore the copies. A warning says how many were merged.

What else it does
-----------------
* Each field variable has one Grid: per-gridpoint coordinates, cell areas, the shape of its
  spatial dimensions and a template cube, all derived from the same cube at the same time.
  Time-series variables (e.g. the Nino3.4 index, an NAO PC) have no Grid, one column each.
* Gridpoints missing at every time step (land) are dropped -- the nnaSST rule. Gridpoints
  missing only sometimes are kept; tigramite rejects NaNs, so their gaps are passed on as
  missing_flag (tigramite then drops those time steps), or the dataframe stops with an
  error that says so.
* Rows are matched by position: cubes need the same number of time steps, but their time
  points may differ (e.g. fall and winter means of the same year).

iris is imported only where cubes are handled, so the class also works from plain numpy
arrays (GriddedDataFrame(data, vector_vars, grids)) and tigramite need not depend on iris.
Limits: a single dataset (no multiple-dataset mode); vector_vars as field sizes (whole
fields at lag 0); one horizontal level (no vertical dimension).
"""

import warnings
import numpy as np
from tigramite.data_processing import DataFrame

__all__ = ["Grid", "GriddedDataFrame", "prediction_to_cube"]


# --------------------------------------------------------------------------------------------
# reading horizontal grids from cubes
# --------------------------------------------------------------------------------------------

def _as_float(data):
    return np.ma.filled(np.ma.asarray(data, dtype=float), np.nan)


def _wrap(lon):
    return (np.asarray(lon, float) + 180.0) % 360.0 - 180.0


def _horizontal(cube):
    """Describe a cube's horizontal grid.

    Returns (spatial_dims, kind, lat_coord, lon_coord, rotated_pole), where spatial_dims are
    the cube dimensions the horizontal coordinates span, in the cube's order, and kind is
    'rectilinear', 'curvilinear', 'unstructured', 'rotated' or 'point'."""
    if cube.coords("latitude") and cube.coords("longitude"):
        la, lo = cube.coord("latitude"), cube.coord("longitude")
        rotated = None
    elif cube.coords("grid_latitude") and cube.coords("grid_longitude"):
        la, lo = cube.coord("grid_latitude"), cube.coord("grid_longitude")
        cs = la.coord_system
        if cs is None or not hasattr(cs, "grid_north_pole_latitude"):
            raise ValueError(f"cube '{cube.name()}': grid_latitude without a rotated-pole coordinate system")
        rotated = (cs.grid_north_pole_longitude, cs.grid_north_pole_latitude)
    else:
        raise ValueError(f"cube '{cube.name()}' has no latitude/longitude (or grid_latitude/"
                         "grid_longitude) coordinates")
    d_la, d_lo = cube.coord_dims(la), cube.coord_dims(lo)
    dims = sorted(set(d_la) | set(d_lo))
    # A scalar latitude or longitude (e.g. after cube[:, j, :] or extract(latitude=...)) has no
    # dimension: the field is a single row or column, and that coordinate's one value applies
    # to every gridpoint of it. If both are scalar, the field is a single point (e.g. an area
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
    """Points of a 1D or 2D coordinate, broadcast onto `dims` (cube order) and flattened."""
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
    """Flattened true latitude and longitude of every gridpoint, and spatial dims/shape/kind."""
    dims, kind, la, lo, rotated = _horizontal(cube)
    lat = _points_on(cube, la, dims)
    lon = _points_on(cube, lo, dims)
    if rotated:
        from iris.analysis.cartography import unrotate_pole
        lon, lat = unrotate_pole(lon, lat, rotated[0], rotated[1])
    return np.asarray(lat, float), np.asarray(lon, float), dims, tuple(cube.shape[d] for d in dims), kind


def _bounds_on(cube, coord, dims):
    """Bounds of a coordinate broadcast onto `dims` (cube order): (n_points, n_vertices), or None."""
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
    longitude arrays (n_points, n_corners); None if either coordinate has no bounds."""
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
    return np.clip(vlat, -90.0, 90.0), np.asarray(vlon, float)


def _vertex_mismatch(va, vb):
    """Per point, the largest distance (radians) from a corner of one cell to the nearest corner
    of the other cell, in both directions (so the order in which corners are listed does not
    matter); inf where the cells have different numbers of corners."""
    (alat, alon), (blat, blon) = va, vb
    if alat.shape != blat.shape:
        return np.full(alat.shape[0], np.inf)
    n, k = alat.shape
    A = _unit_vectors(alat, alon).reshape(n, k, 1, 3)
    B = _unit_vectors(blat, blon).reshape(n, 1, k, 3)
    chord = np.linalg.norm(A - B, axis=-1)
    ang = 2.0 * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))      # (n, k, k)
    return np.maximum(ang.min(axis=2).max(axis=1), ang.min(axis=1).max(axis=1))


def _has_location(cube):
    return bool((cube.coords("latitude") and cube.coords("longitude")) or
                (cube.coords("grid_latitude") and cube.coords("grid_longitude")))


def _rectilinear_area(cube, dims, la, lo):
    """Exact relative cell area (unit sphere) from the cells' bounds, guessed if missing.
    Valid on rectilinear grids and, since rotating the sphere preserves area, on rotated ones."""
    def bounds(coord):
        if coord.bounds is not None:
            return np.asarray(coord.bounds, float)
        if not cube.coord_dims(coord):                   # scalar without bounds: cannot be guessed
            return None
        c = coord.copy()
        c.guess_bounds()
        return np.asarray(c.bounds, float)
    blat, blon = bounds(la), bounds(lo)
    if blat is not None:
        # guessed bounds of a row centred on a pole would reach past it: no cell extends beyond +-90
        blat = np.deg2rad(np.clip(blat, -90.0, 90.0))
        band = np.abs(np.sin(blat[:, 1]) - np.sin(blat[:, 0]))       # per latitude row
    else:                                                # a single latitude: only relative weights
        band = np.cos(np.deg2rad(la.points.ravel()[:1]))
    width = np.abs(np.diff(np.deg2rad(blon), axis=1)).ravel() if blon is not None else np.ones(1)
    if not cube.coord_dims(la) and not cube.coord_dims(lo):   # a single point
        return band[:1] * width[:1]
    if not cube.coord_dims(la):                          # one latitude: weights along the row
        return band[0] * width
    if not cube.coord_dims(lo):                          # one longitude: weights along the column
        return band * width[0]
    if cube.coord_dims(la)[0] == dims[0]:
        return np.outer(band, width).ravel()
    return np.outer(width, band).ravel()


def _cell_area_measure(cube, dims):
    """Per-gridpoint values of a 'cell_area' cell measure, flattened in `dims` order, or None."""
    if not cube.cell_measures("cell_area"):
        return None
    cm = cube.cell_measure("cell_area")
    mdims = list(cube.cell_measure_dims(cm))
    if not set(dims) <= set(mdims):
        return None
    a = _as_float(cm.data)
    a = a[tuple(slice(None) if d in dims else 0 for d in mdims)]       # drop e.g. time
    kept = [d for d in mdims if d in dims]
    return np.transpose(a, [kept.index(d) for d in dims]).ravel()


POINT_TOLERANCE_DEG = 0.005     # default for one-point grids without bounds: how close positions
                                # must be (in degrees); covers coordinates rounded to 2 decimals


def _unit_vectors(lat, lon):
    la, lo = np.deg2rad(np.ravel(lat)), np.deg2rad(np.ravel(lon))
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def _angle_between(u, v):
    """Great-circle angle (radians) between corresponding unit vectors."""
    chord = np.linalg.norm(u - v, axis=1)
    return 2.0 * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))


# --------------------------------------------------------------------------------------------
# one field variable's grid
# --------------------------------------------------------------------------------------------

class Grid:
    """Horizontal gridpoints of one field variable: one entry per gridpoint of the FULL field
    (land included), flattened in the order of the field's spatial dimensions.

    lat, lon   : arrays of shape `shape` (or flat), true latitude and longitude of each gridpoint
    shape      : shape of the spatial dimensions, e.g. (n_lat, n_lon), (n_j, n_i) or (n_cells,)
    cell_area  : per-gridpoint areas (any units) or None -> cos(latitude), with a warning
    template   : optional iris cube with only the spatial dimensions, used to build result cubes
    kind       : 'rectilinear', 'curvilinear', 'unstructured', 'rotated', 'point' (information)
    vertices   : optional (lat, lon) arrays (n_points, n_corners): the corners of each cell, from
                 the coordinates' bounds; used to check that another field has the same cells

    For a regular lat-lon grid given by its axes use Grid.rectilinear(lat, lon).
    """

    def __init__(self, lat, lon, shape=None, cell_area=None, template=None, kind=None, vertices=None):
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
        self.cell_area = np.asarray(cell_area, float).ravel()
        if self.cell_area.size != self.lat.size:
            raise ValueError("cell_area must give one value per gridpoint")
        self.template = template
        self.kind = kind
        if vertices is not None:
            vlat, vlon = (np.asarray(v, float) for v in vertices)
            if vlat.shape != vlon.shape or vlat.ndim != 2 or vlat.shape[0] != self.lat.size:
                raise ValueError("vertices must be (lat, lon) arrays of shape (n_points, n_corners)")
            vertices = (vlat, vlon)
        self.vertices = vertices
        self.valid = None                 # set by the dataframe: gridpoints not missing (land dropped)
        self.kept = None                  # ... and of those, the ones that become columns
        self.source = None                # ... for each gridpoint, the gridpoint holding its value
        self.merged_area = None           # ... summed area of the copies a kept gridpoint stands for
        self._spacing = None

    @property
    def n_full(self):
        return self.lat.size

    @classmethod
    def rectilinear(cls, lat, lon, cell_area=None):
        """Grid of a regular lat-lon grid from its 1D axes (latitude-major order), with cell
        corners guessed halfway between the points. Without cell_area, exact relative areas
        are computed from those corners."""
        lat, lon = np.asarray(lat, float), np.asarray(lon, float)
        LAT, LON = np.meshgrid(lat, lon, indexing="ij")

        def edges(p):
            if p.size < 2:
                raise ValueError("Grid.rectilinear needs at least two points along each axis")
            mid = (p[1:] + p[:-1]) / 2
            return np.concatenate([[p[0] - (mid[0] - p[0])], mid, [p[-1] + (p[-1] - mid[-1])]])
        if cell_area is None:
            le = np.deg2rad(np.clip(edges(lat), -90, 90))
            band = np.abs(np.diff(np.sin(le)))
            width = np.abs(np.diff(np.deg2rad(edges(lon))))
            cell_area = np.outer(band, width)
        le, oe = np.clip(edges(lat), -90, 90), edges(lon)
        B0, O0 = np.meshgrid(le[:-1], oe[:-1], indexing="ij")
        B1, O1 = np.meshgrid(le[1:], oe[1:], indexing="ij")
        vlat = np.stack([B0, B0, B1, B1], axis=-1).reshape(-1, 4)
        vlon = np.stack([O0, O1, O1, O0], axis=-1).reshape(-1, 4)
        return cls(LAT, LON, shape=LAT.shape, cell_area=cell_area, kind="rectilinear",
                   vertices=(vlat, vlon))

    @classmethod
    def from_cube(cls, cube):
        """Grid of a cube's horizontal dimensions (other dimensions, e.g. time, are ignored)."""
        lat, lon, dims, shape, kind = _latlon_per_point(cube)
        _, _, la, lo, rotated = _horizontal(cube)
        area = _cell_area_measure(cube, dims)
        if area is None and kind in ("rectilinear", "rotated", "point"):
            area = _rectilinear_area(cube, dims, la, lo)
        vertices = _vertices(cube, dims, kind, la, lo, rotated)
        other = [d for d in range(cube.ndim) if d not in dims]
        template = cube[tuple(0 if d in other else slice(None) for d in range(cube.ndim))]
        for coord in template.coords("time"):
            template.remove_coord(coord)
        return cls(lat, lon, shape=shape, cell_area=area, template=template, kind=kind,
                   vertices=vertices)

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
                chord = np.linalg.norm(V[:, :, None, :] - V[:, None, :, :], axis=-1)
                ang = 2.0 * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))
                ang[ang < 1e-12] = np.inf                 # corners that coincide (e.g. at a pole)
                side = ang.min(axis=(1, 2))
                if not np.isfinite(side).all():
                    return None
                self._spacing = side
                return self._spacing
            dist, _ = cKDTree(uniq).query(uniq, k=2)          # [0] is the point itself
            chord = dist[:, 1][np.ravel(inverse)]
            self._spacing = 2.0 * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))
        return self._spacing

    def matches(self, lat, lon, tolerance=0.02, vertices=None, point_tolerance_deg=POINT_TOLERANCE_DEG):
        """True if every gridpoint (lat, lon) lies within `tolerance` x (the distance from the
        corresponding gridpoint of this grid to its nearest neighbour) of that gridpoint,
        measured as distance on the sphere; and, if both this grid and `vertices` (the other
        field's cell corners) are known, if every corner lies within the same distance of a
        corner of the corresponding cell (in any order). Rounding or float32 storage of
        coordinates passes, while a grid shifted, or with cells resized, by a sizeable part of
        the spacing does not. Longitude conventions (0..360 or -180..180) need no care.
        A one-point grid without bounds has no spacing: there latitude and longitude must each
        agree to within `point_tolerance_deg` degrees (default 0.005, enough for coordinates
        rounded to 2 decimals)."""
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


def _check_distinct(grid, var, var_names=None):
    """Raise if two kept gridpoints have the same (latitude, longitude). Longitudes are compared
    modulo 360 (so 0 and 360 are the same) and both coordinates after rounding to 1e-6 degrees
    (so floating-point noise in copied rows still counts as the same). Points that coincide only
    on the sphere -- e.g. the pole row of a grid whose latitudes include +-90, where every
    longitude is listed separately -- have different (lat, lon) values and are not duplicates."""
    lat = grid.lat[grid.valid]
    lon = np.mod(grid.lon[grid.valid], 360.0)
    lon[np.isclose(lon, 360.0, atol=5e-7)] = 0.0
    pairs = np.column_stack([np.round(lat, 6), np.round(lon, 6)])
    _, first, counts = np.unique(pairs, axis=0, return_index=True, return_counts=True)
    if (counts > 1).any():
        name = var_names[var] if var_names is not None else var
        n_dup = int((counts - 1).sum())
        ex = pairs[first[np.argmax(counts > 1)]]
        raise ValueError(f"variable {name!r}: {n_dup} gridpoint(s) repeat the (latitude, longitude) of "
                         f"another gridpoint, e.g. ({ex[0]}, {ex[1]}). Remove the duplicated rows or "
                         "columns (e.g. the fold of a tripolar ocean grid, or a longitude stored as both "
                         "0 and 360) before building the dataframe.")


def _merge_copies(grid, block, var_name):
    """Among kept gridpoints that lie at the same place on the sphere although their listed
    (lat, lon) differ -- e.g. the pole row of a grid whose latitudes include +-90 -- find columns
    whose time series are identical (copies) and keep one per set of copies.

    Sets on the grid:
      kept   : bool (n_full,), the gridpoints that become tigramite columns
      source : int (n_full,), for every non-missing gridpoint the gridpoint whose column holds its
               value (itself if kept); -1 where missing
      merged_area : (n_full,), at kept gridpoints the summed cell area of all its copies
    """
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
                      "as a column and the copies are restored by to_field / to_cube")
    grid.kept, grid.source, grid.merged_area = kept, source, merged_area


# --------------------------------------------------------------------------------------------
# the dataframe
# --------------------------------------------------------------------------------------------

class GriddedDataFrame(DataFrame):
    """tigramite DataFrame whose field variables know their grid; land columns are dropped.

    Build it from cubes with GriddedDataFrame.from_cubes(...). The constructor below takes
    numpy arrays instead:

    data        : (T, N_full) array, all variables' FULL fields side by side (each field
                  flattened in its Grid's order), NaN where missing
    vector_vars : list of int, the FULL size of each variable (1 for a time series)
    grids       : {variable index: Grid} for the field variables
    mask, data_type : optional, shape of data (full columns); reduced like the data
    templates   : optional {variable index: iris cube without time} for to_cube; field
                  variables default to their Grid's template (from_cubes fills both)
    **kwargs    : passed to tigramite's DataFrame (var_names, missing_flag, ...)
    """

    def __init__(self, data, vector_vars, grids=None, mask=None, data_type=None,
                 templates=None, **kwargs):
        if not (isinstance(vector_vars, list) and all(isinstance(v, (int, np.integer)) for v in vector_vars)):
            raise TypeError("vector_vars must be a list of field sizes")
        data = np.asarray(data, float)
        sizes = [int(v) for v in vector_vars]
        if data.ndim != 2 or data.shape[1] != sum(sizes):
            raise ValueError(f"data must have shape (T, {sum(sizes)}), got {data.shape}")
        grids = {} if grids is None else dict(grids)

        starts = np.cumsum([0] + sizes)[:-1]
        keep = np.ones(data.shape[1], bool)
        for var, grid in grids.items():
            if grid.n_full != sizes[var]:
                raise ValueError(f"variable {var}: grid has {grid.n_full} gridpoints, vector_vars says {sizes[var]}")
            cols = slice(starts[var], starts[var] + sizes[var])
            valid = ~np.all(np.isnan(data[:, cols]), axis=0)        # the nnaSST rule
            if not valid.any():
                raise ValueError(f"variable {var}: every gridpoint is missing")
            grid.valid = valid
            names = kwargs.get("var_names")
            _check_distinct(grid, var, names)
            _merge_copies(grid, data[:, cols], names[var] if names is not None else var)
            keep[cols] = grid.kept
        self.grids = grids
        self.templates = {v: g.template for v, g in grids.items() if g.template is not None}
        self.templates.update(templates or {})

        reduced = data[:, keep].copy()
        n_gaps = int(np.isnan(reduced).sum())
        if n_gaps:
            flag = kwargs.get("missing_flag")
            if flag is None:
                raise ValueError(f"{n_gaps} missing values remain in gridpoints that are not missing at "
                                 "every time step. Pass missing_flag (e.g. -999.) to let tigramite drop "
                                 "the affected time steps, or fill them first.")
            reduced[np.isnan(reduced)] = flag
        lengths = [int(grids[v].kept.sum()) if v in grids else sizes[v] for v in range(len(sizes))]
        sub = lambda a: None if a is None else np.asarray(a)[:, keep]
        super().__init__(reduced, vector_vars=lengths, mask=sub(mask), data_type=sub(data_type), **kwargs)

    # ---- construction from cubes ---------------------------------------------------------

    @classmethod
    def from_cubes(cls, cubes, var_names=None, **kwargs):
        """Build the dataframe from iris cubes, one per variable, rows matched by position.

        cubes : a list of cubes, a dict {name: cube}, or a single cube. Each is either a time
                series (time,) or a field with a time dimension plus its horizontal dimensions
                (any grid described in the module docstring, dimensions in any order).
        var_names : names of the variables (default: dict keys, else each cube's var_name).
        Extra keyword arguments go to the constructor (missing_flag, mask, ...)."""
        import iris.cube
        if isinstance(cubes, dict):
            if var_names is None:
                var_names = list(cubes.keys())
            cubes = list(cubes.values())
        elif isinstance(cubes, iris.cube.Cube):
            cubes = [cubes]
        cubes = list(cubes)
        if var_names is None:
            var_names = [c.var_name or c.name() for c in cubes]

        columns, sizes, grids, n_time = [], [], {}, None
        templates = {}
        for v, cube in enumerate(cubes):
            if not cube.coords("time", dim_coords=True):
                raise ValueError(f"cube {v} ('{cube.name()}') has no time dimension")
            t = cube.coord_dims("time")[0]
            if cube.ndim == 1 and not _has_location(cube):      # e.g. an NAO principal component
                block = _as_float(cube.data)[:, None]
                tmpl = cube[0]
                for coord in tmpl.coords("time"):
                    tmpl.remove_coord(coord)
                templates[v] = tmpl
            else:
                dims, *_ = _horizontal(cube)
                if sorted([t] + dims) != list(range(cube.ndim)):
                    raise ValueError(f"cube {v} ('{cube.name()}') has dimensions other than time and "
                                     "its horizontal ones (e.g. a vertical level); select one first")
                c = cube.copy()
                if t != 0:
                    c.transpose([t] + dims)
                grids[v] = Grid.from_cube(c)
                block = _as_float(c.data).reshape(c.shape[0], -1)
            if n_time is None:
                n_time = block.shape[0]
            elif block.shape[0] != n_time:
                raise ValueError(f"cube {v} ('{cube.name()}') has {block.shape[0]} time steps, "
                                 f"the first has {n_time}")
            columns.append(block)
            sizes.append(block.shape[1])
        return cls(np.hstack(columns), sizes, grids=grids, var_names=list(var_names),
                   templates=templates, **kwargs)

    # ---- conversions ---------------------------------------------------------------------

    def _names(self):
        names = self.var_names
        return [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)

    def _var_index(self, var):
        """Variable index from an index or a name (as in df.var_names)."""
        names = self._names()
        if isinstance(var, str):
            if var not in names:
                raise KeyError(f"no variable named {var!r}; the variables are {names}")
            return names.index(var)
        if isinstance(var, (int, np.integer)) and 0 <= int(var) < len(names):
            return int(var)
        raise KeyError(f"variable {var!r} is neither an index 0..{len(names) - 1} nor a name in {names}")

    def _grid(self, var):
        var = self._var_index(var)
        if var not in self.grids:
            raise KeyError(f"variable {var} ({self._names()[var]!r}) is not a field variable")
        return self.grids[var]

    def _cube_values(self, grid, cube, tolerance, point_tolerance_deg=POINT_TOLERANCE_DEG):
        """Values of a cube on `grid`, shape (..., n_full), after checking every gridpoint's
        position (Grid.matches); horizontal dimensions in either order, plus one leading dim."""
        dims, *_ = _horizontal(cube)
        other = [d for d in range(cube.ndim) if d not in dims]
        if len(other) > 1:
            raise ValueError("expected only the horizontal dimensions, plus at most one leading dimension")
        candidates = [dims] + ([dims[::-1]] if len(dims) == 2 else [])
        for order in candidates:
            c = cube.copy()
            if other + order != list(range(cube.ndim)):
                c.transpose(other + order)
            lat, lon, c_dims, _, kind = _latlon_per_point(c)
            _, _, la, lo, rotated = _horizontal(c)
            verts = _vertices(c, c_dims, kind, la, lo, rotated)
            if tuple(c.shape[len(other):]) == grid.shape and grid.matches(lat, lon, tolerance, verts, point_tolerance_deg):
                return _as_float(c.data).reshape(c.shape[:len(other)] + (grid.n_full,))
        raise ValueError(f"the cube is not on this variable's grid (every gridpoint, and where both "
                         f"have bounds every cell corner, must lie within {tolerance:.0%} of the "
                         "distance to the nearest neighbouring gridpoint); regrid it first, or raise "
                         "`tolerance` if the differences are only rounding")

    def to_vector(self, var, field, tolerance=0.02, point_tolerance_deg=POINT_TOLERANCE_DEG):
        """A full field -> the vector tigramite uses for variable `var` (index or name).
        field: an iris cube on the variable's grid (horizontal dimensions only, or one extra
        leading dimension for several patterns), or an array (..., *grid.shape) / (..., n_full).
        tolerance: for a cube, how far (as a fraction of the distance from each gridpoint to its
        nearest neighbour) its gridpoints may lie from the dataframe's and still count as the
        same grid; default 2%.
        point_tolerance_deg: for a one-point grid without bounds (which has no spacing), how far
        apart (degrees) its latitude and its longitude may each be; default 0.005, enough for
        2-decimal rounding.
        Arrays are taken as they are, without a check. Where several gridpoints share one column
        (copies at the same place, e.g. a pole row), the column gets their area-weighted mean,
        which is their common value when the field has the same copies. Returns (..., n_kept)."""
        var = self._var_index(var)
        grid = self._grid(var)
        if hasattr(field, "coord"):                                  # an iris cube
            f = self._cube_values(grid, field, tolerance, point_tolerance_deg)
        else:
            f = np.asarray(field, float)
            k = len(grid.shape)
            if k == 0:                                       # one-point grid: a value per pattern
                f = f[..., None] if (f.ndim == 0 or f.shape[-1] != 1) else f
            elif f.shape[-k:] == grid.shape and (k > 1 or f.shape[-1] == grid.n_full):
                f = f.reshape(f.shape[:f.ndim - k] + (grid.n_full,))
        if f.shape[-1] != grid.n_full:
            raise ValueError(f"field has {f.shape[-1]} gridpoints, variable {var} has {grid.n_full}")
        valid = grid.valid
        if np.isnan(f[..., valid]).any():
            raise ValueError("the field has missing values at gridpoints that the dataframe keeps")
        if (valid & ~grid.kept).any():                       # merge copies: area-weighted mean
            w = np.where(valid, grid.cell_area, 0.0)
            acc = np.zeros(f.shape[:-1] + (grid.n_full,))
            np.add.at(acc, (..., grid.source[valid]), f[..., valid] * w[valid])
            return acc[..., grid.kept] / grid.merged_area[grid.kept]
        return f[..., grid.kept]

    def to_field(self, var, vector, fill=np.nan):
        """Vector(s) (..., n_kept) of variable `var` (index or name) -> full-field array(s)
        (..., *grid.shape): `fill` where gridpoints were dropped as missing, and each merged copy
        (e.g. in a pole row) restored from the column that holds its value."""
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

    def to_cube(self, var, vector, units=None, name=None):
        """Turn values of one variable back into an iris cube on that variable's grid, with its
        coordinates (and bounds, cell measures), masked where gridpoints were dropped (e.g. land)
        and with merged copies (e.g. a pole row) restored. Needs a dataframe built with
        from_cubes, which keeps a template cube for every variable.

        Parameters
        ----------
        var : int or str
            The variable, by name or by index. The name is the one in df.var_names (given as
            var_names to from_cubes, or the dict keys, or else each cube's var_name); the index
            is its position there, i.e. in the list of cubes given to from_cubes. For example,
            with from_cubes([fall_sst, fall_psl, winter_sst, winter_psl],
            var_names=['EN_ASO', 'NAO_OND', 'EN_NDJ', 'NAO_JFM']) the winter PSL field is
            var='NAO_JFM' or var=3.
        vector : array-like
            Values for this variable's columns in the dataframe -- one value per column, in the
            dataframe's column order for the variable. The number of columns is
            n = df.vector_lengths[index]: the variable's gridpoints minus those dropped as missing
            (land) and minus merged copies; 1 for a plain time series or an area average.
              * shape (n,)    -> one cube with the variable's spatial shape (a 0-d cube if n == 1)
              * shape (k, n)  -> an iris CubeList of k such cubes, one per row
              * a plain number, for a variable with one column -> one 0-d cube
            Typical sources:
              * one row of the variable's data, df.values[0][t, start:start + n], where `start`
                is the variable's first column, sum(df.vector_lengths[:index]);
              * tigramite's predict_total_effect output for an intervention on X, shape
                (n_interventions, n) when Y is this single variable (with several Y variables,
                take this variable's columns first);
              * any other pattern on the same columns, e.g. an effect map or an intervention.
            The values are put on the cube as they are: if the dataframe was transformed
            (data_transform=...), back-transform them first, e.g. predict with
            transform_interventions_and_prediction=True. NaN values become masked points.
        units, name : optional
            Units and name for the cube (default: the variable's own, from its original cube).

        Returns
        -------
        iris.cube.Cube, or iris.cube.CubeList for several rows."""
        import iris.cube
        var = self._var_index(var)
        template = self.templates.get(var)
        if template is None:
            raise ValueError(f"variable {var} has no template cube; build the dataframe with "
                             "GriddedDataFrame.from_cubes")
        v = np.asarray(vector, float)
        if var in self.grids:
            values = self.to_field(var, v)                       # (..., *grid.shape)
        else:                                                    # a plain time series: 1 column
            values = v[..., 0] if (v.ndim >= 1 and v.shape[-1] == 1) else v
        values = np.ma.masked_invalid(values)
        k = template.ndim                                        # number of spatial dimensions

        def one(data):
            c = template.copy(data=data)
            if units is not None:
                c.units = units
            if name is not None:
                c.rename(name)
            return c

        if values.ndim == k:
            return one(values)
        rows = values.reshape((-1,) + values.shape[values.ndim - k:])
        return iris.cube.CubeList([one(r) for r in rows])

    def to_static_cubes(self, listY, values, units=None, name=None):
        """Values for the columns of several variables side by side -- e.g. a CausalEffects
        prediction, whose columns are those of its Y variables in the order of listY -- into
        static cubes (spatial only: rows are not time steps, and no time axis is rebuilt).
        listY: list of (variable, lag) as in CausalEffects.listY (variable by index or
        name). values: (n_columns,) or (k, n_columns).
        Returns what to_cube returns for a single variable; for several, a dict of those keyed
        by variable name (by (name, lag) if a variable appears at more than one lag)."""
        p = np.asarray(values, float)
        listY = [(self._var_index(v), lag) for v, lag in listY]
        lengths = [int(self.vector_lengths[v]) for v, lag in listY]
        if p.ndim == 0 or p.shape[-1] != sum(lengths):
            raise ValueError(f"the values have {p.shape[-1] if p.ndim else 1} columns, but Y {listY} has "
                             f"{sum(lengths)} in the dataframe. If a data_transform was used, predict "
                             "with transform_interventions_and_prediction=True.")
        parts = np.split(p, np.cumsum(lengths)[:-1], axis=-1)
        if len(listY) == 1:
            return self.to_cube(listY[0][0], parts[0], units=units, name=name)
        names = self._names()
        counts = {}
        for v, lag in listY:
            counts[v] = counts.get(v, 0) + 1
        return {(names[v] if counts[v] == 1 else (names[v], lag)): self.to_cube(v, part, units=units, name=name)
                for (v, lag), part in zip(listY, parts)}

    # ---- per-column information ----------------------------------------------------------

    def column_weights(self, var):
        """Area of each column of variable `var` (index or name), e.g. y_weights for
        PartialOutLowRank: the cell area, or for a column that stands for several merged copies
        (e.g. a pole row), their summed area."""
        grid = self._grid(var)
        return grid.merged_area[grid.kept]

    def column_coords(self, var):
        """True (lat, lon) of each column of variable `var` (index or name); for merged copies,
        those of the copy that was kept."""
        grid = self._grid(var)
        return grid.lat[grid.kept], grid.lon[grid.kept]


# --------------------------------------------------------------------------------------------
# predictions of a fitted CausalEffects -> cubes
# --------------------------------------------------------------------------------------------

def prediction_to_cube(ce, prediction, units=None, name=None):
    """Turn the output of ce.predict_total_effect(...) into iris cube(s) on the grid of the
    effect variable(s) Y, taken from ce.listY. `ce` must have been fitted on a GriddedDataFrame
    built with from_cubes. (With the patched tigramite, ce.predict_total_effect(..., as_cube=True)
    does the same in one step.)

    prediction : the predict_total_effect output, shape (n_interventions, n_Y_columns), or one row
        (n_Y_columns,). With a data_transform, predict with
        transform_interventions_and_prediction=True so that the columns are the variables'
        columns in their original units again.
    Returns, for one Y variable, what df.to_cube returns: a cube for one row, an iris CubeList
    for several. For several Y variables, a dict of those, keyed by variable name (by
    (name, lag) if a variable appears at more than one lag)."""
    df = getattr(ce, "dataframe", None)
    if not isinstance(df, GriddedDataFrame):
        raise TypeError("the CausalEffects object must have been fitted on a GriddedDataFrame "
                        "(fit_total_effect(dataframe=...) first)")
    return df.to_static_cubes(list(ce.listY), np.asarray(prediction, float), units=units, name=name)
