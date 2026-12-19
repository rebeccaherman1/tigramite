"""Duplicate gridpoints: pole rows are allowed, a longitude stored as both 0 and 360 or a
duplicated row (tripolar fold) is refused, a duplicated row over land is ignored, and close but
distinct points are fine. Each check prints OK or FAIL."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
import sys, warnings; warnings.filterwarnings('ignore')

import importlib, numpy as np
import gridded_dataframe; importlib.reload(gridded_dataframe)
from gridded_dataframe import Grid, GriddedDataFrame
rng = np.random.default_rng(0); T = 50

def build(lat2d, lon2d, land=None):
    """A GriddedDataFrame with one gridded variable on the given 2D coordinates (random data).

    Inputs:
        lat2d, lon2d: 2D latitudes and longitudes.
        land: optional boolean array of the same shape, True where the data are missing."""
    n = lat2d.size
    d = rng.normal(size=(T, n))
    if land is not None:
        d[:, land.ravel()] = np.nan
    g = Grid(lat2d, lon2d, shape=lat2d.shape, cell_area=np.ones(lat2d.shape))
    return GriddedDataFrame(d, [n], grids={0: g}, var_names=['tos'])

def expect(name, f, ok_expected):
    """Print OK if building is accepted or refused as expected.

    Inputs:
        name: description of the case, printed.
        f: function that builds the dataframe (raises ValueError if refused).
        ok_expected: True if it should be accepted."""
    try:
        f(); ok = True; msg = ""
    except ValueError as e:
        ok = False; msg = str(e)[:110]
    print(("OK  " if ok == ok_expected else "FAIL") + f" {name:55s} -> {'accepted' if ok else 'refused: ' + msg}")

# CESM2-like global grid with pole rows (lat = -90 .. 90)
L, O = np.meshgrid(np.linspace(-90, 90, 20), np.arange(36) * 10.0, indexing='ij')
expect("grid with rows at exactly +-90 (pole rows)", lambda: build(L, O), True)
# longitude stored as both 0 and 360
L2, O2 = np.meshgrid(np.linspace(-60, 60, 10), np.arange(37) * 10.0, indexing='ij')   # 0 ... 360
expect("longitudes 0 and 360 both present", lambda: build(L2, O2), False)
# duplicated last row (like the fold of a tripolar grid), with tiny float noise
J, I = np.meshgrid(np.arange(8), np.arange(12), indexing='ij')
LAT = -30 + 8 * J + np.sin(I / 3.0); LON = 100 + 10 * I + 0.5 * J
LAT3 = np.vstack([LAT, LAT[-1:] + 1e-9]); LON3 = np.vstack([LON, LON[-1:]])
expect("duplicated row with 1e-9 float noise", lambda: build(LAT3, LON3), False)
# the same duplicated row, but over land only -> not checked
land = np.zeros(LAT3.shape, bool); land[-1, :] = True
expect("duplicated row that is all land (dropped anyway)", lambda: build(LAT3, LON3, land), True)
# genuinely different points very close together are fine
LAT4 = LAT.copy(); LAT4[0, 0] = LAT4[0, 1] + 1e-4; LON4 = LON.copy(); LON4[0, 0] = LON4[0, 1]
expect("two distinct points 1e-4 degrees apart", lambda: build(LAT4, LON4), True)
# longitudes -180..180 vs 0..360 conventions do not create false duplicates
L5, O5 = np.meshgrid(np.linspace(-60, 60, 10), np.arange(-180, 180, 10.0), indexing='ij')
expect("longitudes -180..170, no duplicates", lambda: build(L5, O5), True)
