"""Grid.matches: which coordinates still count as the same grid (float32, rounding, other
longitude conventions) and which do not (shifts by part of a cell), on a 1-degree global grid,
a 0.1-degree regional grid, a curvilinear grid, an unstructured grid, a grid with pole rows,
and a grid with a duplicated row. Each check prints OK or FAIL."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
import sys, warnings; warnings.filterwarnings('ignore')

import importlib, numpy as np
import gridded_dataframe; importlib.reload(gridded_dataframe)
from gridded_dataframe import Grid

def check(name, g, lat, lon, expect):
    """Print OK if Grid.matches gives the expected answer.

    Inputs:
        name: description of the case, printed.
        g: the Grid.
        lat, lon: the other coordinates to compare with g.
        expect: True if they should count as the same grid."""
    res = g.matches(lat, lon)
    print(("OK  " if res == expect else "FAIL") + f" {name:60s} -> {'same grid' if res else 'refused'}")

# 1-degree grid reaching close to the poles, coordinates not round numbers
lat = np.linspace(-89.5, 89.5, 180) + 0.00049; lon = np.arange(360) + 0.5      # 3-decimal rounding moves latitudes by ~0.0005
g = Grid.rectilinear(lat, lon); L, O = np.meshgrid(lat, lon, indexing='ij')
print("1-degree grid (rows at +-89.5)")
check("float32 coordinates", g, L.astype(np.float32), O.astype(np.float32), True)
check("rounded to 4 decimals", g, np.round(L, 4), np.round(O, 4), True)
rows = np.abs(lat) < 89
print("     rounded to 3 decimals, rows away from the poles only:", g.matches(np.round(L, 3) * 0 + np.where(np.abs(L) < 89, np.round(L, 3), L), O))
check("rounded to 3 decimals (rows at +-89.5: about 2x the 2% limit there)", g, np.round(L, 3), np.round(O, 3), False)
print("     tolerance=0.05 instead:", g.matches(np.round(L, 3), np.round(O, 3), tolerance=0.05))
check("rounded to 2 decimals", g, np.round(L, 2), np.round(O, 2), False)
check("longitudes -180..180", g, L, np.where(O > 180, O - 360, O), True)
check("shifted by half a cell in longitude", g, L, O + 0.5, False)
check("shifted by half a cell in latitude", g, L + 0.5, O, False)
check("shifted by a tenth of a cell in latitude", g, L + 0.1, O, False)

# 0.1-degree regional grid
lat = np.arange(20, 80, 0.1) + 0.0123; lon = np.arange(-90, 40, 0.1) + 0.0456
g = Grid.rectilinear(lat, lon); L, O = np.meshgrid(lat, lon, indexing='ij')
print("0.1-degree grid")
check("rounded to 3 decimals", g, np.round(L, 3), np.round(O, 3), True)
check("rounded to 2 decimals (0.005 deg = 5% of a cell)", g, np.round(L, 2), np.round(O, 2), False)
check("shifted by half a cell", g, L, O + 0.05, False)

# curvilinear grid with cell areas in m2 (as from areacello)
nj, ni = 30, 40
J, I = np.meshgrid(np.arange(nj), np.arange(ni), indexing='ij')
LAT2 = -60 + 4 * J + 0.8 * np.sin(I / 3.0); LON2 = 100 + 4 * I + 0.5 * J
dlat, dlon = np.deg2rad(4), np.deg2rad(4)
area_m2 = (6371000.0 ** 2) * dlat * dlon * np.cos(np.deg2rad(LAT2))
g = Grid(LAT2, LON2, shape=(nj, ni), cell_area=area_m2)
print("curvilinear 4-degree grid")
check("rounded to 3 decimals", g, np.round(LAT2, 3), np.round(LON2, 3), True)
check("shifted by a quarter of a cell", g, LAT2 + 1.0, LON2, False)

# unstructured grid without areas: falls back to the typical neighbour distance
rng = np.random.default_rng(0)
xyz = rng.normal(size=(2000, 3)); xyz /= np.linalg.norm(xyz, axis=1)[:, None]
ulat, ulon = np.rad2deg(np.arcsin(xyz[:, 2])), np.rad2deg(np.arctan2(xyz[:, 1], xyz[:, 0]))
g = Grid(ulat, ulon, shape=(2000,))
print(f"unstructured grid (median spacing {np.rad2deg(np.median(g.spacing)):.2f} deg)")
check("rounded to 3 decimals", g, np.round(ulat, 3), np.round(ulon, 3), True)
check("every point moved by 1 degree", g, ulat + 1.0, ulon, False)

# grid with rows exactly at the poles (all points of those rows coincide)
lat = np.linspace(-90, 90, 181); lon = np.arange(360.)
g = Grid.rectilinear(lat, lon); L, O = np.meshgrid(lat, lon, indexing='ij')
print(f"1-degree grid with rows at exactly +-90 (smallest spacing {np.rad2deg(g.spacing.min()):.4f} deg, never 0)")
check("rounded to 4 decimals", g, np.round(L, 4), np.round(O, 4), True)
check("shifted by half a cell in latitude", g, np.clip(L + 0.5, -90, 90), O, False)
# curvilinear grid with a duplicated last row (like the fold of a tripolar ocean grid)
LAT3 = np.vstack([LAT2, LAT2[-1:]]); LON3 = np.vstack([LON2, LON2[-1:]])
g = Grid(LAT3, LON3, shape=LAT3.shape)
print(f"curvilinear grid with a duplicated row (smallest spacing {np.rad2deg(g.spacing.min()):.2f} deg, never 0)")
check("rounded to 3 decimals", g, np.round(LAT3, 3), np.round(LON3, 3), True)
