import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
import sys, warnings; warnings.filterwarnings('ignore')

import importlib, numpy as np, iris, iris.cube, iris.coords
from cf_units import Unit
import gridded_dataframe; importlib.reload(gridded_dataframe)
from gridded_dataframe import GriddedDataFrame, prediction_to_cube
from tigramite import data_processing as dp
from tigramite.causal_effects import CausalEffects
from sklearn.linear_model import LinearRegression
from sklearn.decomposition import PCA
from partial_out_lowrank import PartialOutLowRank, fit_total_effect_lowrank
ok = lambda c: "OK " if c else "FAIL"
T = 300; rng = np.random.default_rng(11)
tc = lambda: iris.coords.DimCoord(np.arange(T) * 365.0, standard_name='time', units=Unit('days since 1850-01-01', calendar='noleap'))
def field(data, lat, lon, name, units, mask=None):
    la = iris.coords.DimCoord(lat, standard_name='latitude', units='degrees'); la.guess_bounds()
    lo = iris.coords.DimCoord(lon, standard_name='longitude', units='degrees'); lo.guess_bounds()
    d = data if mask is None else np.ma.masked_array(data, mask=np.broadcast_to(mask, data.shape))
    return iris.cube.Cube(d, var_name=name, units=units, dim_coords_and_dims=[(tc(), 0), (la, 1), (lo, 2)])

# X: SST field with land; Z: fall SST; Y: PSL field (and a second Y: an index)
land = np.zeros((4, 5), bool); land[0, :2] = True; ocean = ~land.ravel()
Z = rng.normal(size=(T, 20)); X = 0.7 * Z + 0.7 * rng.normal(size=(T, 20))
B = np.outer(np.where(ocean, rng.normal(size=20), 0), rng.normal(size=12)) * 0.3
Y = X @ B + 0.1 * Z @ rng.normal(size=(20, 12)) + rng.normal(size=(T, 12))
Y2 = X[:, ocean].mean(1) * 0.5 + rng.normal(size=T)
cZ = field(Z.reshape(T, 4, 5), np.linspace(-15, 15, 4), np.arange(160, 260, 20.0), 'tos_fall', 'K', land)
cX = field(X.reshape(T, 4, 5), np.linspace(-15, 15, 4), np.arange(160, 260, 20.0), 'tos', 'K', land)
cY = field(Y.reshape(T, 3, 4), np.linspace(30, 70, 3), np.arange(-60, 0, 15.0), 'psl', 'hPa')
cY2 = iris.cube.Cube(Y2, var_name='nao', units='1', dim_coords_and_dims=[(tc(), 0)])
df = GriddedDataFrame.from_cubes([cZ, cX, cY, cY2], var_names=['EN_ASO', 'EN_NDJ', 'NAO_JFM', 'NAO_IDX'])
g = np.array([[[''], ['-->'], ['-->'], ['-->']], [['<--'], [''], ['-->'], ['-->']],
              [['<--'], ['<--'], [''], ['']], [['<--'], ['<--'], [''], ['']]], dtype='<U3')
pattern = np.where(land, np.nan, rng.normal(size=(4, 5)))
I = np.vstack([np.zeros(int(ocean.sum())), df.to_vector('EN_NDJ', pattern)])

# one Y variable
ce = CausalEffects(g, graph_type='stationary_dag', X=[(1, 0)], Y=[(2, 0)])
fit_total_effect_lowrank(ce, df)
pred = ce.predict_total_effect(intervention_data=I)
out = prediction_to_cube(ce, pred)
print(ok(isinstance(out, iris.cube.CubeList) and len(out) == 2 and out[0].shape == (3, 4) and str(out[0].units) == 'hPa'),
      "one Y, 2 interventions -> CubeList of 2 PSL maps in hPa")
one = prediction_to_cube(ce, pred[1], name='psl_response')
print(ok(isinstance(one, iris.cube.Cube) and one.name() == 'psl_response'), "one Y, one row -> one cube, renamed")
diff = prediction_to_cube(ce, pred[1] - pred[0])
truth = (np.where(ocean, np.nan_to_num(pattern.ravel()), 0) @ B).reshape(3, 4)
print(f"     response vs truth: corr {np.corrcoef(diff.data.ravel(), truth.ravel())[0,1]:.2f}")

# with a data_transform: back-transformed predictions work, transformed ones are explained
ce_s = CausalEffects(g, graph_type='stationary_dag', X=[(1, 0)], Y=[(2, 0)])
fit_total_effect_lowrank(ce_s, df, data_transform=dp.StandardTotalVarianceScaler())
ps = ce_s.predict_total_effect(intervention_data=I, transform_interventions_and_prediction=True)
d_s = prediction_to_cube(ce_s, ps[1] - ps[0])
print(ok(d_s.shape == (3, 4) and np.corrcoef(d_s.data.ravel(), truth.ravel())[0, 1] > 0.95),
      f"StandardTotalVarianceScaler, back-transformed prediction -> PSL map in hPa (corr with truth {np.corrcoef(d_s.data.ravel(), truth.ravel())[0,1]:.2f})")
ce_t = CausalEffects(g, graph_type='stationary_dag', X=[(1, 0)], Y=[(2, 0)])
fit_total_effect_lowrank(ce_t, df, data_transform=PCA(n_components=3))
try:
    prediction_to_cube(ce_t, ce_t.predict_total_effect(intervention_data=I)); print("FAIL transformed prediction accepted")
except ValueError as e:
    print("OK  prediction in transformed (PCA) space refused:", str(e)[:85], "...")

# two Y variables -> dict by name
ce2 = CausalEffects(g, graph_type='stationary_dag', X=[(1, 0)], Y=[(2, 0), (3, 0)])
ce2.fit_total_effect(dataframe=df, estimator=LinearRegression())
p2 = ce2.predict_total_effect(intervention_data=I)
o2 = prediction_to_cube(ce2, p2)
print(ok(set(o2) == {'NAO_JFM', 'NAO_IDX'} and o2['NAO_JFM'][0].shape == (3, 4) and o2['NAO_IDX'][0].shape == ()),
      "two Y variables -> dict {'NAO_JFM': maps, 'NAO_IDX': 0-d cubes}")
try:
    prediction_to_cube(CausalEffects(g, graph_type='stationary_dag', X=[(1, 0)], Y=[(2, 0)]), p2); print("FAIL unfitted accepted")
except TypeError:
    print("OK  an unfitted CausalEffects is refused")
try:
    prediction_to_cube(ce, np.zeros((2, 3))); print("FAIL wrong width accepted")
except ValueError as e:
    print("OK  helper refuses a prediction with the wrong number of columns:", str(e)[:80], "...")
