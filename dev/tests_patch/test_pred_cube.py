"""Predictions turned into cubes with GriddedDataFrame.vectors_to_cubes: one Y variable (a
CubeList, one cube per intervention, or one cube for one row), a back-transformed prediction
after a data_transform, two Y variables (a dict by name), and predictions of the wrong width
(e.g. in a PCA space). Each check prints OK or FAIL."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
import warnings; warnings.filterwarnings('ignore')

from _example_cubes import *
from tigramite import data_processing as dp
from tigramite.causal_effects import CausalEffects
from sklearn.linear_model import LinearRegression
from sklearn.decomposition import PCA
from partial_out_lowrank import fit_total_effect_lowrank
ok = lambda c: "OK " if c else "FAIL"

# one Y variable: a CubeList of PSL maps for two interventions, or one cube for one row
ce = CausalEffects(g, graph_type='stationary_dag', X=[(1, 0)], Y=[(2, 0)])
fit_total_effect_lowrank(ce, df)
pred = ce.predict_total_effect(intervention_data=I)
out = df.vectors_to_cubes(ce.listY, pred)
print(ok(isinstance(out, iris.cube.CubeList) and len(out) == 2 and out[0].shape == (3, 4)
         and str(out[0].units) == 'hPa'), "one Y, 2 interventions -> CubeList of 2 PSL maps in hPa")
one = df.vectors_to_cubes(ce.listY, pred[1], name='psl_response')
print(ok(isinstance(one, iris.cube.Cube) and one.name() == 'psl_response'), "one Y, one row -> one cube, renamed")
diff = df.vectors_to_cubes(ce.listY, pred[1] - pred[0])
truth = (np.where(ocean, np.nan_to_num(pattern.ravel()), 0) @ B).reshape(3, 4)
corr = np.corrcoef(diff.data.ravel(), truth.ravel())[0, 1]
print(ok(corr > 0.95), f"difference of predictions -> response map (corr with truth {corr:.2f})")

# with a data_transform: back-transformed predictions give maps in the original units
ce_s = CausalEffects(g, graph_type='stationary_dag', X=[(1, 0)], Y=[(2, 0)])
fit_total_effect_lowrank(ce_s, df, data_transform=dp.StandardTotalVarianceScaler())
ps = ce_s.predict_total_effect(intervention_data=I, transform_interventions_and_prediction=True)
d_s = df.vectors_to_cubes(ce_s.listY, ps[1] - ps[0])
corr = np.corrcoef(d_s.data.ravel(), truth.ravel())[0, 1]
print(ok(d_s.shape == (3, 4) and str(d_s.units) == 'hPa' and corr > 0.95),
      f"StandardTotalVarianceScaler, back-transformed prediction -> PSL map in hPa (corr {corr:.2f})")

# a prediction in PCA space has fewer columns than Y: refused, with a hint to back-transform
ce_t = CausalEffects(g, graph_type='stationary_dag', X=[(1, 0)], Y=[(2, 0)])
fit_total_effect_lowrank(ce_t, df, data_transform=PCA(n_components=3))
I_pca = ce_t.model.fit_results['fitted_data_transform'][(1, 0)].transform(I)   # I in X's PCA space
p_pca = ce_t.predict_total_effect(intervention_data=I_pca)                       # 3 columns, in Y's PCA space
try:
    df.vectors_to_cubes(ce_t.listY, p_pca); print("FAIL prediction in PCA space accepted")
except ValueError as e:
    print(ok("transform_interventions_and_prediction=True" in str(e)), "prediction in PCA space: refused, with a hint to back-transform")

# two Y variables -> dict by name: PSL maps and 0-d index cubes
ce2 = CausalEffects(g, graph_type='stationary_dag', X=[(1, 0)], Y=[(2, 0), (3, 0)])
ce2.fit_total_effect(dataframe=df, estimator=LinearRegression())
o2 = df.vectors_to_cubes(ce2.listY, ce2.predict_total_effect(intervention_data=I))
print(ok(set(o2) == {'NAO_JFM', 'NAO_IDX'} and o2['NAO_JFM'][0].shape == (3, 4) and o2['NAO_IDX'][0].shape == ()),
      "two Y variables -> dict {'NAO_JFM': maps, 'NAO_IDX': 0-d cubes}")

# values of the wrong width: refused
try:
    df.vectors_to_cubes(ce.listY, np.zeros((2, 3))); print("FAIL wrong width accepted")
except ValueError:
    print("OK  values with the wrong number of columns: refused")
