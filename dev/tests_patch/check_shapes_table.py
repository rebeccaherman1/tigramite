import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
exec(open(os.path.join(_setup.HERE, 'test_pred_cube.py')).read().split("# one Y variable")[0])
from sklearn.preprocessing import StandardScaler
g0 = g.copy()
for (a,b) in [(0,1),(0,2),(0,3)]: g0[a,b,0]=''; g0[b,a,0]=''
rows=[]
for adj, graph in [('yes', g), ('no', g0)]:
  for Yname, Y in [('index (1 col)', [(3,0)]), ('PSL (12 cols)', [(2,0)]), ('PSL+index (13)', [(2,0),(3,0)])]:
    for tname, tf in [('none', None), ('StdScaler', StandardScaler()), ('PCA', PCA(n_components=3))]:
      if tname=='PCA' and Yname!='PSL (12 cols)': continue
      ce = CausalEffects(graph, graph_type='stationary_dag', X=[(1,0)], Y=Y)
      ce.fit_total_effect(df, estimator=LinearRegression(), data_transform=tf)
      for iname, iv in [('1D', I[1]), ('(1,dimX)', I[1:2]), ('(2,dimX)', I)]:
        flag = tf is not None
        p = ce.predict_total_effect(iv, transform_interventions_and_prediction=flag)
        n = 1 if iv.ndim==1 else len(iv)
        r = p.reshape(n, -1)
        res = ce.predict_total_effect(iv, transform_interventions_and_prediction=flag, as_cube=True)
        kind = type(res).__name__ if not isinstance(res, dict) else 'dict(' + ','.join(type(v).__name__ for v in res.values()) + ')'
        rows.append((adj, Yname, tname, iname, p.shape, r.shape, np.array_equal(r.ravel(), np.ravel(p)), kind))
print('%-4s %-15s %-9s %-9s %-10s %-10s %-6s %s' % ('adj','Y','transform','input','raw shape','reshaped','same?','as_cube'))
for r in rows: print('%-4s %-15s %-9s %-9s %-10s %-10s %-6s %s' % (r[0], r[1], r[2], r[3], str(r[4]), str(r[5]), r[6], r[7]))
