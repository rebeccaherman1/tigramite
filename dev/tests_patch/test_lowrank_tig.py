"""PartialOutLowRank through tigramite: fit_total_effect_lowrank on synthetic gridded data shaped like
the ENSO-NAO setup (Z = fall SST, X = winter SST, Y = winter PSL, a rank-1 true effect), with a
data transform, a fixed rank, per-vector PCA, an empty adjustment set, a block bootstrap, and
no causal path with conditions S. Each check prints OK or FAIL."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
import sys, warnings; warnings.filterwarnings('ignore')

import numpy as np
from tigramite import data_processing as dp
from tigramite.causal_effects import CausalEffects
from sklearn.decomposition import PCA
from partial_out_lowrank import PartialOutLowRank, fit_total_effect_lowrank
ok = lambda c: "OK " if c else "FAIL"
dt = dp.StandardTotalVarianceScaler()

# Gridded data shaped like the ENSO-NAO setup: Z = fall SST (pz gridpoints), X = winter SST (px),
# Y = winter PSL (py); X persists from Z, Z also affects Y directly (confounding)
rng = np.random.default_rng(3)
n, pz, px, py = 1199, 30, 20, 15
modes = rng.normal(size=(3, pz))
Zf = rng.normal(size=(n, 3)) @ modes + 0.5 * rng.normal(size=(n, pz))          # fall SST
A = rng.normal(size=(pz, px)) * 0.15
Xw = Zf @ A + 0.7 * rng.normal(size=(n, px))                                      # winter SST, persistent from fall
B = np.outer(rng.normal(size=px), rng.normal(size=py)) * 0.1                      # true effect, rank 1
C = rng.normal(size=(pz, py)) * 0.05                                              # direct confounding Z -> Y
Yw = Xw @ B + Zf @ C + rng.normal(size=(n, py))
df = dp.DataFrame(np.column_stack([Zf, Xw, Yw]), vector_vars=[pz, px, py],
                  var_names=['EN_fall', 'EN_win', 'PSL_win'])
graph = np.array([[[''], ['-->'], ['-->']],
                  [['<--'], [''], ['-->']],
                  [['<--'], ['<--'], ['']]], dtype='<U3')
x_pattern = rng.normal(size=(1, px))

def make_ce():
    """A CausalEffects object for X = winter SST (variable 1), Y = winter PSL (variable 2)."""
    return CausalEffects(graph, graph_type='stationary_dag', X=[(1, 0)], Y=[(2, 0)])

def effect_matrix(ce, transform=False, itype='hard'):
    """Estimated effect matrix (px, py): the response to a unit intervention on each X
    component, via tigramite's predict_total_effect.

    Inputs:
        ce: a fitted CausalEffects object.
        transform: passed as transform_interventions_and_prediction.
        itype: intervention_type, 'hard' or 'soft'."""
    I = np.vstack([np.zeros((1, px)), np.eye(px)])
    kw = dict(transform_interventions_and_prediction=transform)
    if itype == 'soft':
        kw['intervention_type'] = 'soft'
    P = np.asarray(ce.predict_total_effect(intervention_data=I, **kw)).reshape(px + 1, py)
    return P[1:] - P[0]

def err(ce, transform=False, itype='hard'):
    """Relative error of the estimated effect matrix against the true B.

    Inputs: as for effect_matrix."""
    Bh = effect_matrix(ce, transform, itype)
    return np.linalg.norm(Bh - B) / np.linalg.norm(B)

# with a data transform: X columns detected, alphas tuned, effect recovered

ce = make_ce(); fit_total_effect_lowrank(ce, df, data_transform=dt)
m = ce.model.fit_results['model']
print(ok(m.n_x == px), f"scaler: n_x={m.n_x}, rank={m.rank_}, alpha={m.alpha_:.3g}, "
      f"nuisance alphas Y/X = {m.nuisance_alpha_y_:.3g}/{m.nuisance_alpha_x_:.3g}, effect error {err(ce, transform=True):.3f}")
print(ok(np.isfinite(err(ce, transform=True, itype='soft'))), f"soft intervention, effect error {err(ce, transform=True, itype='soft'):.3f}")

# fixed rank and leave-one-out tuning of the adjustment regressions
ce = make_ce(); fit_total_effect_lowrank(ce, df, data_transform=dt, estimator=PartialOutLowRank(rank=3, nuisance_cv='loo'))
m = ce.model.fit_results['model']
print(ok(m.rank_ == 3 and m.x_maps_.shape == (px, 3) and m.y_patterns_.shape == (3, py)),
      f"fixed rank 3 + LOO nuisance: x_maps_ {m.x_maps_.shape}, y_patterns_ {m.y_patterns_.shape}")

# per-vector PCA: the number of X columns after the transform is detected
ce = make_ce(); fit_total_effect_lowrank(ce, df, data_transform=PCA(n_components=8))
m = ce.model.fit_results['model']
print(ok(m.n_x == 8), f"per-vector PCA(8): n_x detected = {m.n_x}")

# empty adjustment set: graph where X -> Y and nothing confounds
g2 = np.array([[[''], [''], ['']], [[''], [''], ['-->']], [[''], ['<--'], ['']]], dtype='<U3')
ce = CausalEffects(g2, graph_type='stationary_dag', X=[(1, 0)], Y=[(2, 0)])
fit_total_effect_lowrank(ce, df, data_transform=dt)
m = ce.model.fit_results['model']
print(ok(not m.has_w_), f"empty adjustment set: has_w_={m.has_w_}, rank {m.rank_}")

# block bootstrap, reusing the configured estimator
ce = make_ce(); fit_total_effect_lowrank(ce, df, data_transform=dt)
ce.fit_bootstrap_of(method='fit_total_effect',
                    method_args={'dataframe': df, 'estimator': ce.model.model, 'data_transform': dt},
                    boot_samples=10, boot_blocklength=10)
ci = ce.predict_bootstrap_of(method='predict_total_effect',
                             method_args={'intervention_data': x_pattern, 'transform_interventions_and_prediction': True},
                             conf_lev=0.9)
print(ok(np.isfinite(ci).all()), f"block bootstrap: CI shape {np.shape(ci)}")

# no causal path from X to Y, with conditions S = fall SST: the estimator fits a reduced-rank
# ridge of Y on S (S is then its leading block), and the prediction does not depend on do(X)
g3 = np.array([[[''], ['-->'], ['-->']], [['<--'], [''], ['']], [['<--'], [''], ['']]], dtype='<U3')
ce = CausalEffects(g3, graph_type='stationary_dag', X=[(1, 0)], Y=[(2, 0)], S=[(0, 0)])
fit_total_effect_lowrank(ce, df, data_transform=dt)
m = ce.model.fit_results['model']
s_pattern = rng.normal(size=(1, pz))
p1 = ce.predict_total_effect(intervention_data=np.zeros((1, px)), conditions_data=s_pattern,
                             transform_interventions_and_prediction=True)
p2 = ce.predict_total_effect(intervention_data=x_pattern, conditions_data=s_pattern,
                             transform_interventions_and_prediction=True)
print(ok(ce.no_causal_path and m.n_x == pz and np.allclose(p1, p2)),
      f"no causal path, with S: estimator on S (n_x = {m.n_x} = dim(S)), rank {m.rank_}, "
      "prediction independent of do(X)")
