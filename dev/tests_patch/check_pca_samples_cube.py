import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
exec(open(os.path.join(_setup.HERE, 'test_pred_cube.py')).read().split("# one Y variable")[0])
ce = CausalEffects(g, graph_type='stationary_dag', X=[(1, 0)], Y=[(2, 0)])
ce.fit_total_effect(df, estimator=LinearRegression(), data_transform=PCA(n_components=3))
ident = lambda x, axis=0: x
c = ce.predict_total_effect(I, transform_interventions_and_prediction=True, aggregation_func=ident, as_cube=True)
a = ce.predict_total_effect(I, transform_interventions_and_prediction=True, aggregation_func=ident)
m = ce.predict_total_effect(I, transform_interventions_and_prediction=True)
print(ok(c[0].shape == (300, 3, 4) and np.allclose(c[1].data, a[1].reshape(300, 3, 4))
         and np.allclose(c[1].data.mean(0).ravel(), m[1])), "PCA + all samples: cubes (300, 3, 4), values and mean consistent")
