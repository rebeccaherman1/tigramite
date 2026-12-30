"""Smoothness (roughness) penalty of PartialOutLowRank: grid_roughness on masked and global
rectilinear grids, the penalty it encodes, the estimator against the closed-form generalized
ridge, length 0 against the fit without smoothing, and fit_total_effect_lowrank(smoothness='grid')
end to end on synthetic gridded data with a smooth true effect. Each check prints OK or FAIL."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
import warnings; warnings.filterwarnings('ignore')

import numpy as np
from sklearn.preprocessing import StandardScaler
from tigramite import data_processing as dp
from tigramite.causal_effects import CausalEffects
from gridded_dataframe import GriddedDataFrame, Grid
import partial_out_lowrank as pol
from partial_out_lowrank import PartialOutLowRank, fit_total_effect_lowrank, grid_roughness
ok = lambda c: "OK " if c else "FAIL"
R_EARTH = 6371.0

def haversine(la1, lo1, la2, lo2):
    # Great-circle distance (km), written out separately from the code under test.
    # Inputs: latitudes and longitudes in degrees (scalars or arrays).
    la1, lo1, la2, lo2 = map(np.deg2rad, (la1, lo1, la2, lo2))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(h))

# ---- a regional grid shaped like the ENSO box, with a "Central America" land block ----------
lat = np.arange(-20.0, 21.0, 4.0)                 # 11 latitudes
lon = np.arange(160.0, 280.0, 6.0)                # 20 longitudes, not global
LAT, LON = np.meshgrid(lat, lon, indexing='ij')
land = (LAT >= 8) & (LON >= 262)                   # masked cells (all-missing data)
nlat, nlon = LAT.shape
n_full = LAT.size

rng = np.random.default_rng(0)
n = 400                                            # years
sea = ~land.ravel()
pts_lat, pts_lon = LAT.ravel()[sea], LON.ravel()[sea]
D = haversine(pts_lat[:, None], pts_lon[:, None], pts_lat[None, :], pts_lon[None, :])
Lc = np.linalg.cholesky(np.exp(-D / 1500.0) + 1e-8 * np.eye(sea.sum()))   # smooth SST variability
nz, ny = 3, 4
Zf = rng.normal(size=(n, nz))                                              # confounder (fall SST modes)
Xs = Zf @ rng.normal(size=(nz, sea.sum())) * 0.5 + rng.normal(size=(n, sea.sum())) @ Lc.T \
     + 0.3 * rng.normal(size=(n, sea.sum()))                               # winter SST at sea cells
X_full = np.full((n, n_full), np.nan)
X_full[:, sea] = Xs

def make_gdf(Y):
    # GriddedDataFrame with Z (3 columns), X (gridded, land masked), Y (ny columns).
    # Input: Y, the (n, ny) targets.
    grid = Grid.rectilinear(lat, lon)              # exact cell areas from the guessed corners
    data = np.column_stack([Zf, X_full, Y])
    return GriddedDataFrame(data, vector_vars=[nz, n_full, ny], grids={1: grid},
                            var_names=['Z', 'X', 'Y'])

gdf0 = make_gdf(np.zeros((n, ny)))
w_raw = gdf0.column_weights(1)
w = w_raw / w_raw.mean()
kept_full = np.flatnonzero(gdf0._grid(1).kept)
col_of = {f: c for c, f in enumerate(kept_full)}   # full index -> column
n_x = kept_full.size

# A1: grid_roughness has the right size, and only sea cells are columns
R = grid_roughness(gdf0, 1)
print(ok(R.shape == (n_x, n_x) and n_x == sea.sum()), f"A1 R is {R.shape}; {sea.sum()} sea cells")

# A2: its quadratic form equals the density formula, with neighbors found by hand
edges = []
for i in range(nlat):
    for j in range(nlon):
        for di, dj in ((1, 0), (0, 1)):
            ii, jj = i + di, j + dj
            if ii < nlat and jj < nlon and not land[i, j] and not land[ii, jj]:
                edges.append((col_of[i * nlon + j], col_of[ii * nlon + jj],
                              haversine(LAT[i, j], LON[i, j], LAT[ii, jj], LON[ii, jj])))
b = rng.normal(size=n_x)
by_hand = sum(0.5 * (w[a] + w[c]) * (b[a] / np.sqrt(w[a]) - b[c] / np.sqrt(w[c])) ** 2 / d ** 2
              for a, c, d in edges)
q = b @ (R @ b)
print(ok(np.isclose(q, by_hand, rtol=1e-10)), f"A2 b'Rb = {q:.6g}, density formula by hand = {by_hand:.6g}")

# A3: the same number of links, and none to a masked cell or across the land block
nnz_off = (R.nnz - np.count_nonzero(R.diagonal())) // 2
print(ok(nnz_off == len(edges)), f"A3 {nnz_off} links in R, {len(edges)} counted by hand")

# A4: a uniform density (b = c sqrt(w)) has zero roughness although the cell areas differ
bu = np.sqrt(w)
print(ok(abs(bu @ (R @ bu)) < 1e-12 * (b @ (R @ b)) and np.ptp(w) > 0.05),
      f"A4 uniform density: b'Rb = {bu @ (R @ bu):.2e} (cell weights range {w.min():.3f}-{w.max():.3f})")

# A5: no wrap on this regional grid; a global grid wraps longitude
print(ok(R[col_of[0], col_of[nlon - 1]] == 0), "A5 regional grid: no link between the first and last longitude")
glat, glon = np.array([-45.0, -15.0, 15.0, 45.0]), np.arange(0.0, 360.0, 30.0)
g = GriddedDataFrame(rng.normal(size=(50, glat.size * glon.size)), vector_vars=[glat.size * glon.size],
                     grids={0: Grid.rectilinear(glat, glon)}, var_names=['G'])
Rg = grid_roughness(g, 0)
first, last = 1 * glon.size + 0, 1 * glon.size + glon.size - 1   # second latitude, lon 0 and 330
dg = haversine(glat[1], 0.0, glat[1], 330.0)
wg = g.column_weights(0); wg = wg / wg.mean()
expect = -0.5 * (wg[first] + wg[last]) / dg ** 2 / np.sqrt(wg[first] * wg[last])
print(ok(np.isclose(Rg[first, last], expect, rtol=1e-10)), f"A5 global grid: link 330E-0E = {Rg[first, last]:.4g}, expected {expect:.4g}")

# ---- estimator on arrays (no adjustment set): closed form, and length 0 ---------------------
Rd = R.toarray()
Xc = Xs[:, :]                                       # columns in kept order (sea cells in order)
Yt = Xc @ rng.normal(size=(n_x, ny)) * 0.05 + rng.normal(size=(n, ny))

def closed_form(Xa, Ya, alpha, length, p):
    # Generalized ridge (Xc'Xc + alpha (I + length^2 R)^p)^-1 Xc'Yc on centered data.
    # Inputs: Xa (n, n_x), Ya (n, ny), alpha, length, p (1 or 2).
    Xm, Ym = Xa - Xa.mean(0), Ya - Ya.mean(0)
    P = np.linalg.matrix_power(np.eye(n_x) + length ** 2 * Rd, p)
    return np.linalg.solve(Xm.T @ Xm + alpha * P, Xm.T @ Ym)

for nn in (n, 150):                                 # more years than cells, and fewer (as in her data)
    for p in (1, 2):
        est = PartialOutLowRank(n_x=n_x, rank=ny, alpha=3.0, roughness=R, length=400.0,
                                smoothness_order=p).fit(Xc[:nn], Yt[:nn])
        B = closed_form(Xc[:nn], Yt[:nn], 3.0, 400.0, p)
        rel = np.linalg.norm(est.effect_matrix_ - B) / np.linalg.norm(B)
        # B1: full rank, no W: the estimator is the closed-form generalized ridge
        print(ok(rel < 1e-8), f"B1 n={nn}, p={p}: effect_matrix_ vs closed form, relative difference {rel:.1e}")

# B2: length 0 with roughness = the fit without roughness (CV over alpha and rank too)
e0 = PartialOutLowRank(n_x=n_x).fit(Xc, Yt)
e1 = PartialOutLowRank(n_x=n_x, roughness=R, lengths=[0.0]).fit(Xc, Yt)
rel = np.linalg.norm(e1.effect_matrix_ - e0.effect_matrix_) / np.linalg.norm(e0.effect_matrix_)
pr = np.abs(e1.predict(Xc) - e0.predict(Xc)).max() / np.abs(e0.predict(Xc)).max()
print(ok(rel < 1e-8 and pr < 1e-8 and e1.alpha_ == e0.alpha_ and e1.rank_ == e0.rank_),
      f"B2 length 0 vs no roughness: effect {rel:.1e}, predictions {pr:.1e}, same alpha/rank {e1.alpha_ == e0.alpha_ and e1.rank_ == e0.rank_}")
print(ok(e0.cv_scores_.ndim == 2 and e1.cv_scores_.ndim == 3 and np.allclose(e1.cv_scores_[0], e0.cv_scores_)),
      f"B2 CV scores: {e0.cv_scores_.shape} without, {e1.cv_scores_.shape} with roughness, equal at length 0")

# B3: lengths without roughness is an error
try:
    PartialOutLowRank(n_x=n_x, lengths=[0, 100]).fit(Xc, Yt); raised = False
except ValueError:
    raised = True
print(ok(raised), "B3 lengths without roughness raises ValueError")

# ---- end to end through tigramite, with a smooth true effect --------------------------------
def bump(la0, lo0, sla, slo):
    # A smooth density on the sea cells (Gaussian bump).
    # Inputs: center latitude/longitude, widths (degrees).
    return np.exp(-((pts_lat - la0) / sla) ** 2 - ((pts_lon - lo0) / slo) ** 2)

dens = np.outer(bump(0, 210, 6, 20), [1.0, -0.6, 0.3, 0.8]) + np.outer(bump(-6, 250, 5, 12), [0.2, 0.7, -0.5, 0.1])
beta = dens * w[:, None] * 0.1                      # per K per cell = density x cell size
Y = Xs @ beta + Zf @ rng.normal(size=(nz, ny)) * 0.3 + rng.normal(size=(n, ny))
gdf = make_gdf(Y)
graph = np.array([[[''], ['-->'], ['-->']], [['<--'], [''], ['-->']], [['<--'], ['<--'], ['']]], dtype='<U3')
make_ce = lambda: CausalEffects(graph, graph_type='stationary_dag', X=[(1, 0)], Y=[(2, 0)])
dt = dp.StandardTotalVarianceScaler()

def phys_err(ce):
    # Relative error of the estimated effects (per K per cell) against the true beta.
    # Input: a fitted CausalEffects.
    E = pol._effects_from_matrix(ce, n_x, ny)
    return np.linalg.norm(E - beta) / np.linalg.norm(beta), E

ce_plain = make_ce(); fit_total_effect_lowrank(ce_plain, gdf, data_transform=dt)
err_plain, _ = phys_err(ce_plain)
results = {}
for p in (1, 2):
    ce_s = make_ce()
    fit_total_effect_lowrank(ce_s, gdf, data_transform=dt, smoothness='grid',
                             estimator=PartialOutLowRank(smoothness_order=p))
    m = ce_s.model.fit_results['model']
    e, E = phys_err(ce_s)
    results[p] = (ce_s, m, e, E)
    # C1: CV picks a length > 0 and the effect error drops against the fit without smoothing
    print(ok(m.length_ > 0 and e < err_plain),
          f"C1 p={p}: length {m.length_:g} km, alpha {m.alpha_:.3g}, rank {m.rank_}; effect error {e:.3f} (without smoothing {err_plain:.3f})")

# C2: tigramite's predictions agree with the back-transformed weights (predict path)
ce_s, m, e, E = results[2]
Ep = pol._effects_by_prediction(ce_s, n_x, 0)
rel = np.linalg.norm(Ep - E) / np.linalg.norm(E)
print(ok(rel < 1e-8), f"C2 effects from predict_total_effect vs from x_maps_ @ y_patterns_: {rel:.1e}")

# C3: a scaler that divides by each column's own std is refused
try:
    fit_total_effect_lowrank(make_ce(), gdf, data_transform=StandardScaler(), smoothness='grid'); raised = False
except ValueError as ex:
    raised = 'c / sqrt' in str(ex)
print(ok(raised), "C3 sklearn StandardScaler with smoothness='grid' raises ValueError")

# C4: pooled_alpha_rank refuses smoothed fits
try:
    pol.pooled_alpha_rank([m, m]); raised = False
except NotImplementedError:
    raised = True
print(ok(raised), "C4 pooled_alpha_rank raises NotImplementedError for smoothed fits")

# C5: fixed length (as for a bootstrap) reuses the chosen value without CV over length
ce_f = make_ce()
fit_total_effect_lowrank(ce_f, gdf, data_transform=dt, smoothness='grid',
                         estimator=PartialOutLowRank(length=m.length_, alpha=m.alpha_, rank=m.rank_))
mf = ce_f.model.fit_results['model']
print(ok(mf.cv_scores_ is None and np.allclose(mf.effect_matrix_, m.effect_matrix_)),
      f"C5 fixed length/alpha/rank: no CV, same effect matrix as the tuned fit")

# C6: with every candidate length 0 the scaler check is skipped (plain ridge), so sklearn's
# StandardScaler is accepted, and the fit equals the fit without smoothing
ce_a = make_ce(); fit_total_effect_lowrank(ce_a, gdf, data_transform=StandardScaler())
ce_b = make_ce()
try:
    fit_total_effect_lowrank(ce_b, gdf, data_transform=StandardScaler(), smoothness='grid',
                             estimator=PartialOutLowRank(lengths=[0.0]))
    ma, mb = ce_a.model.fit_results['model'], ce_b.model.fit_results['model']
    rel = np.linalg.norm(mb.effect_matrix_ - ma.effect_matrix_) / np.linalg.norm(ma.effect_matrix_)
    good = rel < 1e-8 and mb.alpha_ == ma.alpha_ and mb.rank_ == ma.rank_
    msg = f"effect matrices differ by {rel:.1e}"
except ValueError as ex:
    good, msg = False, f"raised: {ex}"
print(ok(good), f"C6 StandardScaler with lengths=[0] accepted; same fit as without smoothing ({msg})")

# C7: an X without neighbors (an index: a single point with a position, or a single column
# without a grid) gets no smoothing: smoothness='grid' warns and gives the fit without
# smoothing, also when lengths are set (as when one args dict is used for every dataset)
x_idx = Xs @ bump(0, 210, 6, 20) / bump(0, 210, 6, 20).sum()   # an area-mean "Nino" index
Y_idx = np.outer(x_idx, [0.5, -0.3, 0.2, 0.4]) + Zf @ rng.normal(size=(nz, ny)) * 0.3 + rng.normal(size=(n, ny))
point = Grid(np.array([0.0]), np.array([210.0]), shape=(), cell_area=np.array([1.0]), kind='point')
for label, grids in [("point grid", {1: point}), ("no grid", {})]:
    gdf_i = GriddedDataFrame(np.column_stack([Zf, x_idx, Y_idx]), vector_vars=[nz, 1, ny], grids=grids,
                             var_names=['Z', 'X', 'Y'])
    R0 = grid_roughness(gdf_i, 1)
    ce_a = make_ce(); fit_total_effect_lowrank(ce_a, gdf_i, data_transform=dt)
    ce_b = make_ce()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fit_total_effect_lowrank(ce_b, gdf_i, data_transform=dt, smoothness='grid',
                                 estimator=PartialOutLowRank(lengths=[0.0, 500.0]))
    ma, mb = ce_a.model.fit_results['model'], ce_b.model.fit_results['model']
    warned = any('no neighboring gridpoints' in str(c.message) for c in caught)
    same = np.allclose(mb.effect_matrix_, ma.effect_matrix_, rtol=1e-12, atol=0)
    print(ok(R0.shape == (1, 1) and R0.count_nonzero() == 0 and warned and same and mb.length_ is None
             and mb.roughness is None),
          f"C7 {label}: R is zero, a warning, length_ {mb.length_}, same fit as without smoothing")

# C8: a non-gridded X with several columns has unknown neighbors: grid_roughness raises
gdf_m = GriddedDataFrame(np.column_stack([Zf, Zf, Y]), vector_vars=[nz, nz, ny], grids={},
                         var_names=['Z', 'X', 'Y'])
try:
    grid_roughness(gdf_m, 1); raised = False
except ValueError as ex:
    raised = 'not gridded' in str(ex)
print(ok(raised), "C8 non-gridded X with 3 columns: grid_roughness raises ValueError")
