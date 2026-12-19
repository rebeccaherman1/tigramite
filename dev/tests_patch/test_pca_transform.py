"""Vector variables with a data_transform that changes their number of columns (PCA) or not
(StandardScaler): the widths after the transform, predictions in the original space against
the truth, inputs in the PCA space with transform_interventions_and_prediction=False, inputs of
the wrong width (refused), and the same prediction without a transform. Each check prints OK or
FAIL."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
import numpy as np, warnings; warnings.filterwarnings('ignore')

from tigramite.data_processing import DataFrame
from tigramite.causal_effects import CausalEffects
from sklearn.linear_model import LinearRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
ok = lambda c: "OK " if c else "FAIL"
rng = np.random.default_rng(0); T = 3000
x = rng.normal(size=T)
X = np.c_[x, x]                                         # rank-1 vector X
Y1 = np.c_[x, 2*x] + 0.01*rng.normal(size=(T, 2))       # rank-1 response, 2 columns
u = rng.normal(size=T)
Y2 = np.c_[3*x, u, x+u] + 0.01*rng.normal(size=(T, 3))  # rank-2, 3 columns (u not caused by X)
df = DataFrame(np.c_[X, Y1, Y2, u], vector_vars={0: [(0, 0), (1, 0)], 1: [(2, 0), (3, 0)], 2: [(4, 0), (5, 0), (6, 0)]})
g = np.zeros((3, 3, 1), dtype='<U3'); g[:] = ''
for j in (1, 2):
    g[0, j, 0] = '-->'; g[j, 0, 0] = '<--'

# PCA keeping 99.9% of the variance: X and Y1 shrink to 1 column, Y2 to 2
ce = CausalEffects(g, graph_type='stationary_dag', X=[(0, 0)], Y=[(1, 0), (2, 0)])
ce.fit_total_effect(df, estimator=LinearRegression(), data_transform=PCA(n_components=0.999))
tl = ce.model.get_transformed_lengths([(0, 0), (1, 0), (2, 0)])
print(ok(tl == [1, 1, 2]), "widths after the PCA: %s" % tl)
# truth for do(X=(1,1)) i.e. x=1: Y1=(1,2), Y2=(3, E[u]=0, 1); and 0 for x=0
truth = np.array([1, 2, 3, 0, 1.]); truth0 = np.zeros(5)
pred = ce.predict_total_effect(np.array([[1., 1.], [0., 0.]]), transform_interventions_and_prediction=True)
print(ok(pred.shape == (2, 5)), "transform flag True: prediction in the original space, shape %s" % (pred.shape,))
print(ok(np.allclose(pred[0], truth, atol=0.05) and np.allclose(pred[1], truth0, atol=0.05)),
      "  values match the truth: %s and %s" % (pred[0].round(3), pred[1].round(3)))

# flag False: inputs in the PCA space (1 column for X), prediction in the PCA space (1 + 2 columns)
z = ce.model.fit_results['fitted_data_transform'][(0, 0)].transform(np.array([[1., 1.]]))
p2 = ce.predict_total_effect(z, transform_interventions_and_prediction=False)
print(ok(p2.shape[-1] == 3), "transform flag False: 1-column input accepted, prediction with 1+2 columns: %s" % (np.shape(p2),))

# inputs of the wrong width: refused, with a message saying which space the widths refer to
try:
    ce.predict_total_effect(np.array([[1., 1.]]), transform_interventions_and_prediction=False); print("FAIL 2 columns with flag False accepted")
except ValueError as e:
    print(ok("after the data_transform" in str(e)), "flag False, 2 columns: refused, widths after the data_transform")
try:
    ce.predict_total_effect(np.array([[1.]]), transform_interventions_and_prediction=True); print("FAIL 1 column with flag True accepted")
except ValueError as e:
    print(ok("after" not in str(e)), "flag True, 1 column: refused, widths in the original space")

# no transform: the same prediction
ce2 = CausalEffects(g, graph_type='stationary_dag', X=[(0, 0)], Y=[(1, 0), (2, 0)])
ce2.fit_total_effect(df, estimator=LinearRegression())
p3 = ce2.predict_total_effect(np.array([[1., 1.]]))
print(ok(np.allclose(p3[0], truth, atol=0.05)), "no transform: same prediction %s" % p3[0].round(3))

# vector X and Y with a StandardScaler and an empty adjustment set, flag True: back in the
# original space (this once gave wrong values, from a squeeze of the columns)
x3 = rng.normal(size=T)
df_v = DataFrame(np.c_[x3, x3, x3, 2*x3 + 0.01*rng.normal(size=T)], vector_vars={0: [(0, 0), (1, 0)], 1: [(2, 0), (3, 0)]})
g2 = np.zeros((2, 2, 1), dtype='<U3'); g2[:] = ''; g2[0, 1, 0] = '-->'; g2[1, 0, 0] = '<--'
ce3 = CausalEffects(g2, graph_type='stationary_dag', X=[(0, 0)], Y=[(1, 0)])
ce3.fit_total_effect(df_v, estimator=LinearRegression(), data_transform=StandardScaler())
p4 = ce3.predict_total_effect(np.array([[1., 1.]]), transform_interventions_and_prediction=True)
print(ok(np.allclose(p4, [[1, 2]], atol=0.05)), "vector X and Y, StandardScaler, no adjustment set: %s (truth [[1, 2]])" % np.round(p4, 3))
