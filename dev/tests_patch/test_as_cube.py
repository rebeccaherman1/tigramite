"""predict_total_effect(..., as_cube=True) on a GriddedDataFrame: cubes instead of arrays for
one or two Y variables, with and without a data_transform, with further prediction results,
without a causal path (with and without conditions S), the shapes of arrays and cubes for
every kind of input, and an ordinary DataFrame (refused). Each check prints OK or FAIL."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
import warnings; warnings.filterwarnings('ignore')

from _example_cubes import *
from tigramite import data_processing as dp
from tigramite.causal_effects import CausalEffects
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from partial_out_lowrank import fit_total_effect_lowrank
ok = lambda c: "OK " if c else "FAIL"

# one Y variable: the array is unchanged by default; as_cube gives PSL maps with the same values
ce = CausalEffects(g, graph_type='stationary_dag', X=[(1, 0)], Y=[(2, 0)])
fit_total_effect_lowrank(ce, df)
arr = ce.predict_total_effect(intervention_data=I)
print(ok(isinstance(arr, np.ndarray) and arr.shape == (2, 12)), "default as_cube=False: unchanged array")
cubes = ce.predict_total_effect(intervention_data=I, as_cube=True)
print(ok(isinstance(cubes, iris.cube.CubeList) and len(cubes) == 2 and cubes[0].shape == (3, 4)
         and np.allclose(cubes[1].data, arr[1].reshape(3, 4))), "as_cube=True: CubeList of PSL maps, same values")
single = ce.predict_total_effect(intervention_data=I[1], as_cube=True)
print(ok(isinstance(single, iris.cube.Cube)), "as_cube=True, one intervention -> one cube")

# with a data_transform: refused unless the prediction is back-transformed
ce_s = CausalEffects(g, graph_type='stationary_dag', X=[(1, 0)], Y=[(2, 0)])
fit_total_effect_lowrank(ce_s, df, data_transform=dp.StandardTotalVarianceScaler())
try:
    ce_s.predict_total_effect(intervention_data=I, as_cube=True); print("FAIL transformed prediction accepted")
except ValueError:
    print("OK  with a data_transform but without back-transform: refused")
cs = ce_s.predict_total_effect(intervention_data=I, transform_interventions_and_prediction=True, as_cube=True)
print(ok(str(cs[0].units) == 'hPa' and cs[0].shape == (3, 4)), "with transform_interventions_and_prediction=True: maps in hPa")

# two Y variables -> dict by name
ce2 = CausalEffects(g, graph_type='stationary_dag', X=[(1, 0)], Y=[(2, 0), (3, 0)])
ce2.fit_total_effect(dataframe=df, estimator=LinearRegression())
o2 = ce2.predict_total_effect(intervention_data=I, as_cube=True)
print(ok(isinstance(o2, dict) and set(o2) == {'NAO_JFM', 'NAO_IDX'}), "two Y variables -> dict by name")

# further prediction results (here the standard deviation of a Gaussian process) come along
ce_gp = CausalEffects(g, graph_type='stationary_dag', X=[(1, 0)], Y=[(3, 0)])
ce_gp.fit_total_effect(dataframe=df, estimator=GaussianProcessRegressor())
res = ce_gp.predict_total_effect(intervention_data=I, pred_params={'return_std': True},
                                 return_further_pred_results=True, as_cube=True)
print(ok(isinstance(res, tuple) and isinstance(res[0], iris.cube.CubeList)), "with return_further_pred_results: (cubes, further results)")

# no causal path, no S: every intervention gets the mean of Y (an offset of 1013 hPa makes it visible)
g0 = np.array([[[''], ['-->'], [''], ['']], [['<--'], [''], [''], ['']],
               [[''], [''], [''], ['']], [[''], [''], [''], ['']]], dtype='<U3')
cY_off = field((Y + 1013.0).reshape(T, 3, 4), np.linspace(30, 70, 3), np.arange(-60, 0, 15.0), 'psl', 'hPa')
df_off = GriddedDataFrame.from_cubes([cZ, cX, cY_off, cY2], var_names=['EN_ASO', 'EN_NDJ', 'NAO_JFM', 'NAO_IDX'])
ce0 = CausalEffects(g0, graph_type='stationary_dag', X=[(1, 0)], Y=[(2, 0)])
ce0.fit_total_effect(dataframe=df_off, estimator=LinearRegression())
z_arr = ce0.predict_total_effect(intervention_data=I)
z_cube = ce0.predict_total_effect(intervention_data=I, as_cube=True)
ymean = (Y + 1013.0).mean(axis=0)
print(ok(ce0.no_causal_path and z_arr.shape == (2, 12) and np.allclose(z_arr, ymean) and np.allclose(z_cube[1].data.ravel(), ymean)),
      f"no causal path: every intervention gets the mean of Y (about {ymean.mean():.0f} hPa here), shape {z_arr.shape}, also as cubes")
ce0b = CausalEffects(g0, graph_type='stationary_dag', X=[(1, 0)], Y=[(3, 0)])
ce0b.fit_total_effect(dataframe=df_off, estimator=LinearRegression())
print(ok(np.allclose(ce0b.predict_total_effect(intervention_data=I), Y2.mean())), "no causal path, index Y: its mean")

# no causal path, with S (the SST field): the regression of PSL on the SST field, at conditions_data
ce_ns = CausalEffects(g, graph_type='stationary_dag', X=[(3, 0)], Y=[(2, 0)], S=[(1, 0)])
ce_ns.fit_total_effect(df, LinearRegression())
iv = np.array([[0.], [5.]])
arr = ce_ns.predict_total_effect(iv, conditions_data=I)
cubes = ce_ns.predict_total_effect(iv, conditions_data=I, as_cube=True)
ref = LinearRegression().fit(X[:, ocean], Y)            # direct regression of PSL on ocean SST
print(ok(ce_ns.no_causal_path and isinstance(cubes, iris.cube.CubeList) and cubes[0].shape == (3, 4)
         and np.allclose(np.stack([c.data for c in cubes]).reshape(2, -1), arr)),
      "no causal path, with S (SST field), as_cube: CubeList of 2 PSL maps (3, 4), same values")
print(ok(np.allclose(arr, ref.predict(I), atol=1e-6)), "  = direct regression of PSL on the SST field, at conditions_data")

# shapes for every kind of input: with and without an adjustment set; Y an index (1 column),
# PSL (12) or both (13); no transform, StandardScaler or PCA (PSL only); 1D, (1, dimX) and
# (2, dimX) interventions. The array has n rows (n = 1 for a 1D input), with the index's single
# column squeezed; as_cube gives a cube for a 1D input, else a CubeList (a dict of them for two
# Y variables), holding the same values as the array.
g_noadj = g.copy()
for (a, b) in [(0, 1), (0, 2), (0, 3)]:
    g_noadj[a, b, 0] = ''; g_noadj[b, a, 0] = ''
for adj, graph in [('with', g), ('without', g_noadj)]:
    for Yname, Ys, width in [('index', [(3, 0)], None), ('PSL', [(2, 0)], 12), ('PSL + index', [(2, 0), (3, 0)], 13)]:
        for tname, tf in [('no transform', None), ('StandardScaler', StandardScaler()), ('PCA', PCA(n_components=3))]:
            if tname == 'PCA' and Yname != 'PSL':
                continue
            c = CausalEffects(graph, graph_type='stationary_dag', X=[(1, 0)], Y=Ys)
            c.fit_total_effect(df, estimator=LinearRegression(), data_transform=tf)
            good = True
            for iv in [I[1], I[1:2], I]:
                n = 1 if iv.ndim == 1 else len(iv)       # the number of interventions
                p = c.predict_total_effect(iv, transform_interventions_and_prediction=tf is not None)
                res = c.predict_total_effect(iv, transform_interventions_and_prediction=tf is not None, as_cube=True)
                kind = iris.cube.Cube if iv.ndim == 1 else iris.cube.CubeList
                parts = list(res.values()) if isinstance(res, dict) else [res]
                as_list = [[x] if iv.ndim == 1 else list(x) for x in parts]   # cubes per Y, per intervention
                values = np.hstack([np.stack([x.data.reshape(-1) for x in cl]) for cl in as_list])
                good &= (p.shape == ((n,) if width is None else (n, width))
                         and all(isinstance(x, kind) for x in parts) and len(parts) == len(Ys)
                         and np.allclose(values, p.reshape(n, -1)))
            print(ok(good), f"shapes, {adj} adjustment set, Y {Yname}, {tname}: array and cubes as expected")

# an ordinary tigramite DataFrame cannot build cubes: as_cube is refused, the array unchanged
plain = dp.DataFrame(rng.normal(size=(T, 4)))
g4 = np.array([[[''], ['-->'], [''], ['']], [['<--'], [''], ['-->'], ['']], [[''], ['<--'], [''], ['']], [[''], [''], [''], ['']]], dtype='<U3')
cep = CausalEffects(g4, graph_type='stationary_dag', X=[(1, 0)], Y=[(2, 0)])
cep.fit_total_effect(dataframe=plain, estimator=LinearRegression())
try:
    cep.predict_total_effect(intervention_data=np.array([[1.0]]), as_cube=True); print("FAIL plain dataframe accepted")
except ValueError:
    print("OK  ordinary tigramite DataFrame: as_cube refused")
print(ok(cep.predict_total_effect(intervention_data=np.array([[1.0]])).shape == (1,)), "ordinary DataFrame without as_cube: unchanged")
