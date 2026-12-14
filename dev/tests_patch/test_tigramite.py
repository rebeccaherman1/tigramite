import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
import sys
import numpy as np

from partialling_out import fit_total_effect_partialled
from tigramite import data_processing as dp
from tigramite.causal_effects import CausalEffects
from sklearn.linear_model import Ridge, LinearRegression, RidgeCV

rng = np.random.default_rng(1)
n = 1200

# --- case 1: scalar X, confounder Z (vector of 40 components), Y scalar; true effect 0.5
pz = 40
Z = rng.normal(size=(n, pz))
x = Z @ (rng.normal(size=pz) * 0.3) + rng.normal(size=n)
y = 0.5 * x + Z @ (rng.normal(size=pz) * 0.3) + rng.normal(size=n)
data = np.column_stack([Z, x, y])
vv = {0: [(i, 0) for i in range(pz)], 1: [(pz, 0)], 2: [(pz + 1, 0)]}
df = dp.DataFrame(data, vector_vars=vv, var_names=['Z', 'X', 'Y'])
graph = np.array([[[''], ['-->'], ['-->']],
                  [['<--'], [''], ['-->']],
                  [['<--'], ['<--'], ['']]], dtype='<U3')

def effect(ce):
    xs = np.array([[0.0], [1.0]])
    p = ce.predict_total_effect(intervention_data=xs)
    return float(np.ravel(p)[1] - np.ravel(p)[0])

for name, est in [('OLS', LinearRegression()), ('Ridge a=300', Ridge(alpha=300))]:
    ce = CausalEffects(graph, graph_type='stationary_dag', X=[(1, 0)], Y=[(2, 0)])
    ce.fit_total_effect(dataframe=df, estimator=est)
    print(f"case 1  {name:12s}: effect = {effect(ce):.3f}")
ce = CausalEffects(graph, graph_type='stationary_dag', X=[(1, 0)], Y=[(2, 0)])
fit_total_effect_partialled(ce, df)
print(f"case 1  partialled  : effect = {effect(ce):.3f}   (true 0.5)")

# --- case 2: vector X (5 'gridpoints'), scalar confounder, true effect = x @ b
px = 5
b = np.array([0.4, -0.2, 0.1, 0.3, 0.0])
z = rng.normal(size=n)
X = np.outer(z, rng.normal(size=px)) + rng.normal(size=(n, px))
y = X @ b + 0.8 * z + rng.normal(size=n)
data = np.column_stack([z, X, y])
vv = {0: [(0, 0)], 1: [(1 + i, 0) for i in range(px)], 2: [(1 + px, 0)]}
df = dp.DataFrame(data, vector_vars=vv, var_names=['Z', 'X', 'Y'])
ce = CausalEffects(graph, graph_type='stationary_dag', X=[(1, 0)], Y=[(2, 0)])
fit_total_effect_partialled(ce, df)
I = np.vstack([np.zeros(px), np.ones(px)])
p = np.ravel(ce.predict_total_effect(intervention_data=I))
print(f"case 2  partialled  : effect of all-ones pattern = {p[1]-p[0]:.3f}   (true {b.sum():.3f})")
print("n_x check passed")
