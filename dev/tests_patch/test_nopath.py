"""Total effects without a causal path from X to Y: the prediction is the mean of Y without
conditions S, or E[Y | S] with them, whatever the intervention. Checked with a mask, missing
values, lags (no samples cut off), a StandardScaler, and the bootstrap (a real interval around
the estimate). Each check prints OK or FAIL."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
import numpy as np, warnings; warnings.filterwarnings('ignore')

from tigramite.data_processing import DataFrame
from tigramite.causal_effects import CausalEffects
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
ok = lambda c: "OK " if c else "FAIL"
rng = np.random.default_rng(0); T = 2000
s = rng.normal(size=T); x = rng.normal(size=T); y = 5 + 2*s + rng.normal(size=T)
iv = np.array([[0.], [3.]])                             # two interventions on X
cd = np.array([[0.], [1.]])                             # two values of S
g = np.zeros((3, 3, 2), dtype='<U3'); g[:] = ''
g[2, 1, 0] = '-->'; g[1, 2, 0] = '<--'                  # S -> Y, no X -> Y
g[0, 0, 1] = '-->'                                      # an X autolink, so tau_max = 1


def ce(S=None):
    """A CausalEffects of X = variable 0 on Y = variable 1 in the graph g.

    Input:
        S: optional conditions, as (variable, lag) pairs."""
    return CausalEffects(g, graph_type='stationary_dag', X=[(0, 0)], Y=[(1, 0)], S=S)


# a mask on Y: the masked half is offset by 100, so only the unmasked half may count
mask = np.zeros((T, 3), bool); mask[:1000, 1] = True; y_off = y.copy(); y_off[:1000] += 100
c = ce(); c.fit_total_effect(DataFrame(np.c_[x, y_off, s], mask=mask), LinearRegression(), mask_type='y')
p = c.predict_total_effect(iv)
print(ok(np.allclose(p, y[1000:].mean())), "mask, no S: %s = mean of unmasked Y %.3f (plain mean of all: %.1f)" % (p.round(3), y[1000:].mean(), y_off.mean()))

# missing values: the mean of the values that are not missing
y_mis = y.copy(); y_mis[::7] = -999.
c = ce(); c.fit_total_effect(DataFrame(np.c_[x, y_mis, s], missing_flag=-999.), LinearRegression())
p = c.predict_total_effect(iv)
print(ok(np.allclose(p, y[np.arange(T) % 7 != 0].mean())), "missing values, no S: %s = mean of non-missing Y" % p.round(3))

# no lag cut-off: tau_max = 1, but all T samples are used; one Y column gives shape (n,)
c = ce(); c.fit_total_effect(DataFrame(np.c_[x, y, s]), LinearRegression())
p = c.predict_total_effect(iv)
print(ok(c.tau_max >= 1 and p.shape == (2,) and np.allclose(p, y.mean())), "tau_max = %d, no S: mean over all %d time steps, shape %s" % (c.tau_max, T, p.shape))

# with S: E[Y | S = s] = 5 + 2 s, whatever x
c = ce(S=[(2, 0)]); c.fit_total_effect(DataFrame(np.c_[x, y, s]), LinearRegression())
p = c.predict_total_effect(iv, conditions_data=cd)
print(ok(np.allclose(p.ravel(), [5, 7], atol=0.1)), "with S, s = 0, 1: %s (truth 5, 7), independent of x" % p.ravel().round(3))
p2 = c.predict_total_effect(np.array([[3.], [0.]]), conditions_data=cd)
print(ok(np.allclose(p, p2)), "  same prediction for other x values")

# with S and a mask
c = ce(S=[(2, 0)]); c.fit_total_effect(DataFrame(np.c_[x, y_off, s], mask=mask), LinearRegression(), mask_type='y')
p = c.predict_total_effect(iv, conditions_data=cd)
print(ok(np.allclose(p.ravel(), [5, 7], atol=0.15)), "with S and mask: %s (truth 5, 7)" % p.ravel().round(3))

# with S and a StandardScaler, flag True
c = ce(S=[(2, 0)]); c.fit_total_effect(DataFrame(np.c_[x, y, s]), LinearRegression(), data_transform=StandardScaler())
p = c.predict_total_effect(iv, conditions_data=cd, transform_interventions_and_prediction=True)
print(ok(np.allclose(p.ravel(), [5, 7], atol=0.1)), "with S and StandardScaler (flag True): %s" % p.ravel().round(3))

# the bootstrap: an interval of positive width around the estimate (the mean of Y, or
# E[Y | S]), the same for every intervention
for S, args in [(None, {'intervention_data': iv}), ([(2, 0)], {'intervention_data': iv, 'conditions_data': cd})]:
    c = ce(S=S)
    c.fit_bootstrap_of('fit_total_effect', dict(dataframe=DataFrame(np.c_[x, y, s]), estimator=LinearRegression()), boot_samples=20, seed=1)
    c.fit_total_effect(DataFrame(np.c_[x, y, s]), LinearRegression())
    est = c.predict_total_effect(**args)
    lo, hi = c.predict_bootstrap_of('predict_total_effect', args)
    same = np.allclose(lo, lo.ravel()[0]) and np.allclose(hi, hi.ravel()[0]) if S is None else True
    print(ok(np.all(lo < hi) and np.all((lo <= est) & (est <= hi)) and same),
          "bootstrap, %s: interval %s to %s around %s" % ('no S' if S is None else 'with S', lo.ravel().round(3), hi.ravel().round(3), np.ravel(est).round(3)))
