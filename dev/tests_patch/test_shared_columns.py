"""Vector variables that share an input column: two X variables X1 = (a, b) and X2 = (b, c),
or two S variables sharing a column. The fit warns unless a data_transform reduces each
variable's dimension; with transform_by_vector=False each shared column is given once; an
intervention giving a shared column two different values is refused. Each check prints OK or
FAIL."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
import numpy as np, warnings

from tigramite.data_processing import DataFrame
from tigramite.causal_effects import CausalEffects
from sklearn.linear_model import LinearRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
ok = lambda c: "OK " if c else "FAIL"
rng = np.random.default_rng(0); T = 2000
a, b, c, x = (rng.normal(size=T) for _ in range(4))
y = x + a + 2*b + 3*c + rng.normal(size=T)
ones = np.array([[1., 1., 1., 1.]])                     # do(X1 = (1, 1), X2 = (1, 1))


def fit(df, graph, X, S=None, **kwargs):
    """A CausalEffects on Y = the last variable, fitted by linear regression; with the
    warnings of the fit about shared columns.

    Inputs:
        df: the DataFrame.
        graph: the causal graph.
        X, S: the intervention variables and the optional conditions, as (variable, lag) pairs.
        **kwargs: passed to fit_total_effect (e.g. data_transform, transform_by_vector)."""
    ce = CausalEffects(graph, graph_type='stationary_dag', X=X, Y=[(len(graph) - 1, 0)], S=S)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        ce.fit_total_effect(df, LinearRegression(), **kwargs)
    return ce, [str(m.message) for m in w if "share the input columns" in str(m.message)]


# two X variables sharing column b: X1 = (a, b), X2 = (b, c); Y = a + 2b + 3c + noise
df = DataFrame(np.c_[a, b, c, y], vector_vars={0: [(0, 0), (1, 0)], 1: [(1, 0), (2, 0)], 2: [(3, 0)]})
g = np.zeros((3, 3, 1), dtype='<U3'); g[:] = ''
for v in (0, 1):
    g[v, 2, 0] = '-->'; g[2, v, 0] = '<--'

# no transform: b is in the fitted array twice (collinear), with a warning; the prediction is right
ce, said = fit(df, g, [(0, 0), (1, 0)])
p = ce.predict_total_effect(ones)
print(ok(len(said) == 1 and "collinear" in said[0] and np.allclose(p, 6, atol=0.1)),
      "no transform: warns of collinear columns; do(all = 1) predicts %.2f (truth 6)" % p[0])
# a StandardScaler does not reduce the dimension either: the same warning
_, said = fit(df, g, [(0, 0), (1, 0)], data_transform=StandardScaler())
print(ok(len(said) == 1 and "collinear" in said[0]), "StandardScaler: warns of collinear columns")
# a PCA keeping 1 column per variable: 2 columns for 3 distinct input columns, no warning
_, said = fit(df, g, [(0, 0), (1, 0)], data_transform=PCA(n_components=1))
print(ok(not said), "PCA with 1 component per variable: no warning")

# transform_by_vector=False: b is kept once, so interventions give each input column once
ce, said = fit(df, g, [(0, 0), (1, 0)], transform_by_vector=False)
print(ok(len(said) == 1 and "one value per distinct input column (3 columns" in said[0]),
      "transform_by_vector=False: warns that intervention_data has one value per distinct column")
p = ce.predict_total_effect(np.array([[1., 1., 1.]]))
print(ok(np.allclose(p, 6, atol=0.1)), "  intervention (a, b, c) = (1, 1, 1) predicts %.2f (truth 6)" % p[0])

# an intervention giving the shared column b two different values is refused
ce, _ = fit(df, g, [(0, 0), (1, 0)])
try:
    ce.predict_total_effect(np.array([[1., 1., 2., 1.]])); print("FAIL conflicting values of b accepted")
except ValueError as e:
    print(ok("(1, 0)" in str(e)), "intervention giving b the values 1 and 2: refused, naming input column (1, 0)")
# also after a per-variable PCA, with transform_interventions_and_prediction=True
ce, _ = fit(df, g, [(0, 0), (1, 0)], data_transform=PCA(n_components=1))
try:
    ce.predict_total_effect(np.array([[1., 1., 2., 1.]]), transform_interventions_and_prediction=True)
    print("FAIL conflicting values of b accepted after PCA")
except ValueError:
    print("OK  after a per-variable PCA (values in the original space): refused too")

# two S variables sharing column b: S1 = (a, b), S2 = (b, c); X = x
df_s = DataFrame(np.c_[x, a, b, c, y], vector_vars={0: [(0, 0)], 1: [(1, 0), (2, 0)], 2: [(2, 0), (3, 0)], 3: [(4, 0)]})
g_s = np.zeros((4, 4, 1), dtype='<U3'); g_s[:] = ''
for v in (0, 1, 2):
    g_s[v, 3, 0] = '-->'; g_s[3, v, 0] = '<--'
ce, said = fit(df_s, g_s, [(0, 0)], S=[(1, 0), (2, 0)])
print(ok(len(said) == 1 and said[0].startswith("S variables")), "S variables sharing a column: warns too")
try:
    ce.predict_total_effect(np.array([[1.]]), conditions_data=np.array([[1., 1., 2., 1.]])); print("FAIL conflicting conditions accepted")
except ValueError as e:
    print(ok("conditions_data" in str(e)), "conditions_data giving b two different values: refused")
