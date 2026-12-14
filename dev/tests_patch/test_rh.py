import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
"""Test partialling_out.py against tigramite rebeccaherman1/macro_info."""
import sys, warnings
warnings.filterwarnings('ignore')


import numpy as np
import tigramite
from tigramite import data_processing as dp
from tigramite.causal_effects import CausalEffects
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.decomposition import PCA
from partialling_out import fit_total_effect_partialled
print("tigramite from", tigramite.__file__)

# Fields shaped like the ENSO-NAO setup: Z = fall SST field (pz), X = winter SST field (px), Y = winter PSL field (py)
rng = np.random.default_rng(3)
n, pz, px, py = 1199, 30, 20, 15
modes = rng.normal(size=(3, pz))
Zf = rng.normal(size=(n, 3)) @ modes + 0.5 * rng.normal(size=(n, pz))          # fall SST
A = rng.normal(size=(pz, px)) * 0.15
Xw = Zf @ A + 0.7 * rng.normal(size=(n, px))                                      # winter SST, persistent from fall
B = np.outer(rng.normal(size=px), rng.normal(size=py)) * 0.1                      # true effect, rank 1
C = rng.normal(size=(pz, py)) * 0.05                                              # direct confounding Z -> Y
Yw = Xw @ B + Zf @ C + rng.normal(size=(n, py))
data = np.column_stack([Zf, Xw, Yw])
df = dp.DataFrame(data, vector_vars=[pz, px, py], var_names=['EN_fall', 'EN_win', 'PSL_win'])
graph = np.array([[[''], ['-->'], ['-->']],
                  [['<--'], [''], ['-->']],
                  [['<--'], ['<--'], ['']]], dtype='<U3')
x_pattern = rng.normal(size=(1, px))
true_resp = (x_pattern @ B).ravel()

def make_ce():
    return CausalEffects(graph, graph_type='stationary_dag', X=[(1, 0)], Y=[(2, 0)])

def resp(ce, transform=False, itype='hard'):
    zero = np.zeros((1, px))
    if itype == 'soft':
        d = np.ravel(ce.predict_total_effect(intervention_data=x_pattern, intervention_type='soft',
                                             transform_interventions_and_prediction=transform))
        d0 = np.ravel(ce.predict_total_effect(intervention_data=zero, intervention_type='soft',
                                              transform_interventions_and_prediction=transform))
    else:
        d = np.ravel(ce.predict_total_effect(intervention_data=x_pattern, transform_interventions_and_prediction=transform))
        d0 = np.ravel(ce.predict_total_effect(intervention_data=zero, transform_interventions_and_prediction=transform))
    return d - d0

def effect_matrix(ce, transform=False, itype='hard'):
    # response to a unit intervention on each X component, via tigramite's predict_total_effect
    I = np.vstack([np.zeros((1, px)), np.eye(px)])
    kw = dict(transform_interventions_and_prediction=transform)
    if itype == 'soft':
        kw['intervention_type'] = 'soft'
    P = np.asarray(ce.predict_total_effect(intervention_data=I, **kw)).reshape(px + 1, py)
    return P[1:] - P[0]

def err(ce, transform=False, itype='hard'):
    Bh = effect_matrix(ce, transform, itype)
    return np.linalg.norm(Bh - B) / np.linalg.norm(B)

# 1. no transform
ce = make_ce(); ce.fit_total_effect(dataframe=df, estimator=LinearRegression())
print(f"1  OLS (joint), no transform           rel. error = {err(ce):.3f}")
ce = make_ce(); fit_total_effect_partialled(ce, df)
print(f"1  partialled,  no transform           rel. error = {err(ce):.3f}  n_x={ce.model.model.n_x}")

# 2. StandardTotalVarianceScaler (per vector, as in the notebook), predictions back-transformed
dt = dp.StandardTotalVarianceScaler()
ce = make_ce(); ce.fit_total_effect(dataframe=df, estimator=RidgeCV(alphas=np.logspace(-2, 4, 30)), data_transform=dt)
print(f"2  joint RidgeCV, TotalVarianceScaler  rel. error = {err(ce, transform=True):.3f}")
ce = make_ce(); fit_total_effect_partialled(ce, df, data_transform=dt)
print(f"2  partialled,  TotalVarianceScaler    rel. error = {err(ce, transform=True):.3f}  n_x={ce.model.model.n_x}")

# 3. soft intervention
print(f"3  partialled,  soft intervention      rel. error = {err(ce, transform=True, itype='soft'):.3f}")

# 4. dimension-changing per-vector transform (PCA keeps fewer columns): n_x must follow the transform
try:
    ce = make_ce(); fit_total_effect_partialled(ce, df, data_transform=PCA(n_components=8))
    xyz = ce.model.fit_results['xyz']
    print(f"4  partialled,  PCA(8) per vector      n_x={ce.model.model.n_x} (vector_vars says {px}); "
          f"array has {len(xyz)} rows")
except Exception as e:
    print("4  PCA transform:", type(e).__name__, str(e)[:200])

# 5. block bootstrap reusing the configured estimator
ce = make_ce(); fit_total_effect_partialled(ce, df, data_transform=dt)
ce.fit_bootstrap_of(method='fit_total_effect',
                    method_args={'dataframe': df, 'estimator': ce.model.model, 'data_transform': dt},
                    boot_samples=20, boot_blocklength=10)
ci = ce.predict_bootstrap_of(method='predict_total_effect',
                             method_args={'intervention_data': x_pattern,
                                          'transform_interventions_and_prediction': True},
                             conf_lev=0.9)
print(f"5  bootstrap CI shape {np.shape(ci)}; finite: {np.isfinite(ci).all()}")
