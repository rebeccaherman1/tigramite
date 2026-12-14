import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
exec(open(os.path.join(_setup.HERE, 'test_pred_cube.py')).read().split("# one Y variable")[0])
import iris.cube
def check(label, graph, X, Y):
    ce = CausalEffects(graph, graph_type='stationary_dag', X=X, Y=Y)
    ce.fit_total_effect(df, estimator=LinearRegression(), data_transform=PCA(n_components=3))
    adj = ce.model.Z if hasattr(ce.model, 'Z') else '?'
    print(label, "| adjustment set:", adj, "| widths:", ce.model.fit_results['transformed_lengths'])
    arr = ce.predict_total_effect(I, transform_interventions_and_prediction=True)
    cubes = ce.predict_total_effect(I, transform_interventions_and_prediction=True, as_cube=True)
    print(ok(isinstance(cubes, iris.cube.CubeList) and len(cubes) == 2 and cubes[0].shape == (3, 4)),
          "  as_cube=True with PCA: CubeList of 2 PSL maps (3, 4); array shape", arr.shape)
    print(ok(np.allclose(np.stack([c.data for c in cubes]).reshape(2, -1), arr)), "  cube values = array prediction")
    one = ce.predict_total_effect(I[1], transform_interventions_and_prediction=True, as_cube=True)
    print(ok(isinstance(one, iris.cube.Cube) and np.allclose(one.data.ravel(), arr[1])), "  1D intervention -> one cube, same values")
    # consistency: predicting in PCA space and inverting by hand gives the same
    T_ = ce.model.fit_results['fitted_data_transform']
    xk = [k for k in T_ if k[0] == df._var_index('EN_NDJ')][0]; yk = [k for k in T_ if k[0] == df._var_index('NAO_JFM')][0]
    p_pca = ce.predict_total_effect(T_[xk].transform(I), transform_interventions_and_prediction=False)
    print(ok(np.allclose(T_[yk].inverse_transform(np.atleast_2d(p_pca)), arr)), "  = prediction in PCA space, inverted by hand")
    try:
        ce.predict_total_effect(I, transform_interventions_and_prediction=False, as_cube=True); print("FAIL  as_cube without flag accepted")
    except ValueError as e: print("OK    as_cube with flag False -> error:", str(e)[:70], "...")
check("WITH adjustment set", g, [(1, 0)], [(2, 0)])
g0 = g.copy(); g0[0, 1, 0] = ''; g0[1, 0, 0] = ''; g0[0, 2, 0] = ''; g0[2, 0, 0] = ''; g0[0, 3, 0] = ''; g0[3, 0, 0] = ''
check("EMPTY adjustment set", g0, [(1, 0)], [(2, 0)])
