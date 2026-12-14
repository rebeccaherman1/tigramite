import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
exec(open(os.path.join(_setup.HERE, 'test_pred_cube.py')).read().split("# one Y variable")[0])
import iris.cube
ce = CausalEffects(g, graph_type='stationary_dag', X=[(3, 0)], Y=[(2, 0)], S=[(1, 0)])
print('no causal path:', ce.no_causal_path)
ce.fit_total_effect(df, LinearRegression())
iv = np.array([[0.], [5.]])
arr = ce.predict_total_effect(iv, conditions_data=I)
cubes = ce.predict_total_effect(iv, conditions_data=I, as_cube=True)
ref = LinearRegression().fit(df.values[0][:, [i for i in range(df.values[0].shape[1]) if df.vector_nodes_of(1)]] if False else X[:, ocean], Y)  # direct regression of PSL on ocean SST
print(ok(isinstance(cubes, iris.cube.CubeList) and cubes[0].shape == (3, 4) and np.allclose(np.stack([c.data for c in cubes]).reshape(2, -1), arr)),
      "with S (SST field), as_cube: CubeList of 2 PSL maps (3, 4), same values")
print(ok(np.allclose(arr, ref.predict(I), atol=1e-6)), "  = direct regression of PSL on the SST field, evaluated at conditions_data")
