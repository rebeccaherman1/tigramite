import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
exec(open(os.path.join(_setup.HERE, 'test_pred_cube.py')).read().split("# one Y variable")[0])
ok = lambda c: 'OK  ' if c else 'FAIL'
ident = lambda x, axis=0: x
for Y, name in [([(2,0)], 'PSL'), ([(3,0)], 'index')]:
    ce = CausalEffects(g, graph_type='stationary_dag', X=[(1,0)], Y=Y)
    ce.fit_total_effect(df, estimator=LinearRegression())
    p = ce.predict_total_effect(I, aggregation_func=ident)
    print(name, '| array with non-reducing aggregation_func:', p.shape)
    cubes = ce.predict_total_effect(I, aggregation_func=ident, as_cube=True)
    print(ok(cubes[0].shape[0] == 300 and cubes[0].coords('sample')),
          '   as_cube: one cube per intervention with a leading sample dimension,', cubes[0].shape)
