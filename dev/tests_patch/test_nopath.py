import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
import numpy as np, sys, warnings; warnings.filterwarnings('ignore')

from tigramite.data_processing import DataFrame
from tigramite.causal_effects import CausalEffects
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
ok = lambda c, m: print(('OK  ' if c else 'FAIL') + ' ' + m)
rng = np.random.default_rng(0); T = 2000
s = rng.normal(size=T); x = rng.normal(size=T); y = 5 + 2*s + rng.normal(size=T)
iv = np.array([[0.], [3.]])
def ce(graph, S=None): return CausalEffects(graph, graph_type='stationary_dag', X=[(0, 0)], Y=[(1, 0)], S=S)
g = np.zeros((3, 3, 2), dtype='<U3'); g[:] = ''
g[2, 1, 0] = '-->'; g[1, 2, 0] = '<--'                     # S -> Y, no X -> Y
g[0, 0, 1] = '-->'                                        # an X autolink, so tau_max = 1
# 1) mask on Y: the masked half is offset by 100
mask = np.zeros((T, 3), bool); mask[:1000, 1] = True; y_off = y.copy(); y_off[:1000] += 100
c = ce(g); c.fit_total_effect(DataFrame(np.c_[x, y_off, s], mask=mask), LinearRegression(), mask_type='y')
p = c.predict_total_effect(iv)
ok(np.allclose(p, y[1000:].mean()), "mask, no S: %s = mean of unmasked Y %.3f (plain mean of all: %.1f)" % (p.ravel().round(3), y[1000:].mean(), y_off.mean()))
# 2) missing values
y_mis = y.copy(); y_mis[::7] = -999.
c = ce(g); c.fit_total_effect(DataFrame(np.c_[x, y_mis, s], missing_flag=-999.), LinearRegression())
p = c.predict_total_effect(iv)
ok(np.allclose(p, y[np.arange(T) % 7 != 0].mean()), "missing values, no S: %s = mean of non-missing Y" % p.ravel().round(3))
# 3) no lag cut-off: tau_max = 1 but all T samples used
c = ce(g); c.fit_total_effect(DataFrame(np.c_[x, y, s]), LinearRegression())
ok(c.tau_max >= 1 and np.isclose(c.predict_total_effect(iv)[0, 0], y.mean()), "tau_max = %d, no S: mean over all %d time steps" % (c.tau_max, T))
# 4) with S: E[Y | S = s] = 5 + 2 s, whatever x
c = ce(g, S=[(2, 0)]); c.fit_total_effect(DataFrame(np.c_[x, y, s]), LinearRegression())
p = c.predict_total_effect(iv, conditions_data=np.array([[0.], [1.]]))
ok(np.allclose(p.ravel(), [5, 7], atol=0.1), "with S, s = 0, 1: %s (truth 5, 7), independent of x" % p.ravel().round(3))
p2 = c.predict_total_effect(np.array([[3.], [0.]]), conditions_data=np.array([[0.], [1.]]))
ok(np.allclose(p, p2), "  same prediction for other x values")
# 5) with S and a mask
c = ce(g, S=[(2, 0)]); c.fit_total_effect(DataFrame(np.c_[x, y_off, s], mask=mask), LinearRegression(), mask_type='y')
p = c.predict_total_effect(iv, conditions_data=np.array([[0.], [1.]]))
ok(np.allclose(p.ravel(), [5, 7], atol=0.15), "with S and mask: %s (truth 5, 7)" % p.ravel().round(3))
# 6) with S and a StandardScaler, flag True
c = ce(g, S=[(2, 0)]); c.fit_total_effect(DataFrame(np.c_[x, y, s]), LinearRegression(), data_transform=StandardScaler())
p = c.predict_total_effect(iv, conditions_data=np.array([[0.], [1.]]), transform_interventions_and_prediction=True)
ok(np.allclose(p.ravel(), [5, 7], atol=0.1), "with S and StandardScaler (flag True): %s" % p.ravel().round(3))
# 7) bootstrap, both cases
for S, cd in [(None, None), ([(2, 0)], np.array([[0.], [1.]]))]:
    c = ce(g, S=S); c.fit_bootstrap_of('fit_total_effect', dict(dataframe=DataFrame(np.c_[x, y, s]), estimator=LinearRegression()), boot_samples=20, seed=1)
    args = {'intervention_data': iv} if S is None else {'intervention_data': iv, 'conditions_data': cd}
    ci = c.predict_bootstrap_of('predict_total_effect', args)
    ok(np.allclose(ci[0], ci[1]), "bootstrap, %s: zero-width interval %s" % ('no S' if S is None else 'with S', ci[0].ravel().round(3)))
