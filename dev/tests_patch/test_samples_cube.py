import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
exec(open(os.path.join(_setup.HERE, 'test_pred_cube.py')).read().split("# one Y variable")[0])
import iris.cube
ident = lambda x, axis=0: x
qs = [0.05, 0.5, 0.95]
quant = lambda x, axis=0: np.quantile(x, qs, axis=axis)
def fit(Y):
    ce = CausalEffects(g, graph_type='stationary_dag', X=[(1, 0)], Y=Y)
    ce.fit_total_effect(df, estimator=LinearRegression()); return ce
ce = fit([(2, 0)])
mean = ce.predict_total_effect(I)
arr = ce.predict_total_effect(I, aggregation_func=ident)
cubes = ce.predict_total_effect(I, aggregation_func=ident, as_cube=True)
print(ok(isinstance(cubes, iris.cube.CubeList) and len(cubes) == 2 and cubes[0].shape == (300, 3, 4)
         and cubes[0].coord('sample').points[-1] == 299), "PSL, all samples: CubeList of 2 cubes (sample=300, 3, 4)")
print(ok(np.allclose(cubes[1].data, arr[1].reshape(300, 3, 4))), "  values = array prediction, sample by sample")
print(ok(np.allclose(cubes[1].collapsed('sample', iris.analysis.MEAN).data.ravel(), mean[1])), "  mean over 'sample' = default (mean) prediction")
one = ce.predict_total_effect(I[1], aggregation_func=ident, as_cube=True)
print(ok(isinstance(one, iris.cube.Cube) and one.shape == (300, 3, 4) and np.allclose(one.data, cubes[1].data)), "  1D intervention -> one cube (300, 3, 4)")
q = ce.predict_total_effect(I, aggregation_func=quant, as_cube=True)
qa = ce.predict_total_effect(I, aggregation_func=quant)
print(ok(q[0].shape == (3, 3, 4) and np.allclose(q[1].data, qa[1].reshape(3, 3, 4)) and np.all(np.diff(q[1].data, axis=0) >= 0)),
      "PSL, 3 quantiles: cubes (sample=3, 3, 4), same values, increasing along 'sample'")
d = ce.predict_total_effect(I, as_cube=True)
print(ok(isinstance(d, iris.cube.CubeList) and d[0].shape == (3, 4) and not d[0].coords('sample')), "default mean: unchanged, no 'sample' coordinate")
ci = fit([(3, 0)])
c_idx = ci.predict_total_effect(I, aggregation_func=ident, as_cube=True)
a_idx = ci.predict_total_effect(I, aggregation_func=ident)
print(ok(c_idx[0].shape == (300,) and np.allclose(c_idx[1].data, a_idx[1])), "index (1 column, squeezed), all samples: cubes (300,), same values; array shape %s" % (a_idx.shape,))
cb = fit([(2, 0), (3, 0)])
dd = cb.predict_total_effect(I, aggregation_func=quant, as_cube=True)
print(ok(isinstance(dd, dict) and dd['NAO_JFM'][0].shape == (3, 3, 4) and dd['NAO_IDX'][0].shape == (3,)
         and isinstance(dd['NAO_JFM'], iris.cube.CubeList) and len(dd['NAO_JFM']) == 2), "PSL + index, quantiles: dict of CubeLists, (3, 3, 4) and (3,)")
d1 = cb.predict_total_effect(I[0], aggregation_func=quant, as_cube=True)
print(ok(isinstance(d1['NAO_JFM'], iris.cube.Cube) and d1['NAO_JFM'].shape == (3, 3, 4)), "  1D intervention: dict of cubes")
bad = lambda x, axis=0: x.T   # Y columns first: same size, cannot be detected
try:
    ce.predict_total_effect(I, aggregation_func=lambda x, axis=0: x[:, :5], as_cube=True); print("FAIL wrong size accepted")
except ValueError as e: print("OK  aggregation output not fitting the Y columns ->", str(e)[:95], "...")
