import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
import sys, warnings; warnings.filterwarnings('ignore')
exec(open(os.path.join(_setup.HERE, 'test_pred_cube.py')).read().split("# one Y variable")[0])
from sklearn.gaussian_process import GaussianProcessRegressor
ok = lambda c: "OK " if c else "FAIL"

ce = CausalEffects(g, graph_type='stationary_dag', X=[(1, 0)], Y=[(2, 0)])
fit_total_effect_lowrank(ce, df)
arr = ce.predict_total_effect(intervention_data=I)
print(ok(isinstance(arr, np.ndarray) and arr.shape == (2, 12)), "default as_cube=False: unchanged array")
cubes = ce.predict_total_effect(intervention_data=I, as_cube=True)
print(ok(isinstance(cubes, iris.cube.CubeList) and len(cubes) == 2 and cubes[0].shape == (3, 4)
         and np.allclose(cubes[1].data, arr[1].reshape(3, 4))), "as_cube=True: CubeList of PSL maps, same values")
single = ce.predict_total_effect(intervention_data=I[1], as_cube=True)
print(ok(isinstance(single, iris.cube.Cube)), "as_cube=True, one intervention -> one cube")

ce_s = CausalEffects(g, graph_type='stationary_dag', X=[(1, 0)], Y=[(2, 0)])
fit_total_effect_lowrank(ce_s, df, data_transform=dp.StandardTotalVarianceScaler())
try:
    ce_s.predict_total_effect(intervention_data=I, as_cube=True); print("FAIL transformed prediction accepted")
except ValueError as e:
    print("OK  with a data_transform but without back-transform: refused:", str(e)[:60], "...")
cs = ce_s.predict_total_effect(intervention_data=I, transform_interventions_and_prediction=True, as_cube=True)
print(ok(str(cs[0].units) == 'hPa' and cs[0].shape == (3, 4)), "with transform_interventions_and_prediction=True: maps in hPa")

ce2 = CausalEffects(g, graph_type='stationary_dag', X=[(1, 0)], Y=[(2, 0), (3, 0)])
ce2.fit_total_effect(dataframe=df, estimator=LinearRegression())
o2 = ce2.predict_total_effect(intervention_data=I, as_cube=True)
print(ok(isinstance(o2, dict) and set(o2) == {'NAO_JFM', 'NAO_IDX'}), "two Y variables -> dict by name")

ce_gp = CausalEffects(g, graph_type='stationary_dag', X=[(1, 0)], Y=[(3, 0)])
ce_gp.fit_total_effect(dataframe=df, estimator=GaussianProcessRegressor())
res = ce_gp.predict_total_effect(intervention_data=I, pred_params={'return_std': True},
                                 return_further_pred_results=True, as_cube=True)
print(ok(isinstance(res, tuple) and isinstance(res[0], iris.cube.CubeList)), "with return_further_pred_results: (cubes, further results)")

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
plain = dp.DataFrame(rng.normal(size=(T, 4)))
g4 = np.array([[[''], ['-->'], [''], ['']], [['<--'], [''], ['-->'], ['']], [[''], ['<--'], [''], ['']], [[''], [''], [''], ['']]], dtype='<U3')
cep = CausalEffects(g4, graph_type='stationary_dag', X=[(1, 0)], Y=[(2, 0)])
cep.fit_total_effect(dataframe=plain, estimator=LinearRegression())
try:
    cep.predict_total_effect(intervention_data=np.array([[1.0]]), as_cube=True); print("FAIL plain dataframe accepted")
except ValueError as e:
    print("OK  ordinary tigramite DataFrame: refused:", str(e)[:60], "...")
print(ok(cep.predict_total_effect(intervention_data=np.array([[1.0]])).shape == (1,)), "ordinary DataFrame without as_cube: unchanged")
