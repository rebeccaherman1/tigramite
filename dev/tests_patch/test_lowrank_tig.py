import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
import sys, warnings; warnings.filterwarnings('ignore')

exec(open(os.path.join(_setup.HERE, 'test_rh.py')).read().split('# 1. no transform')[0])
from partial_out_lowrank import PartialOutLowRank, fit_total_effect_lowrank
ok = lambda c: "OK " if c else "FAIL"
dt = dp.StandardTotalVarianceScaler()

ce = make_ce(); fit_total_effect_lowrank(ce, df, data_transform=dt)
m = ce.model.fit_results['model']
print(ok(m.n_x == px), f"scaler: n_x={m.n_x}, rank={m.rank_}, alpha={m.alpha_:.3g}, "
      f"nuisance alphas Y/X = {m.nuisance_alpha_y_:.3g}/{m.nuisance_alpha_x_:.3g}, effect error {err(ce, transform=True):.3f}")
print(ok(np.isfinite(err(ce, transform=True, itype='soft'))), f"soft intervention, effect error {err(ce, transform=True, itype='soft'):.3f}")

ce = make_ce(); fit_total_effect_lowrank(ce, df, data_transform=dt, estimator=PartialOutLowRank(rank=3, nuisance_cv='loo'))
m = ce.model.fit_results['model']
print(ok(m.rank_ == 3 and m.x_maps_.shape == (px, 3) and m.y_patterns_.shape == (3, py)),
      f"fixed rank 3 + LOO nuisance: x_maps_ {m.x_maps_.shape}, y_patterns_ {m.y_patterns_.shape}")

ce = make_ce(); fit_total_effect_lowrank(ce, df, data_transform=PCA(n_components=8))
m = ce.model.fit_results['model']
print(ok(m.n_x == 8), f"per-vector PCA(8): n_x detected = {m.n_x}")

# empty adjustment set: graph where X -> Y and nothing confounds
g2 = np.array([[[''], [''], ['']], [[''], [''], ['-->']], [[''], ['<--'], ['']]], dtype='<U3')
ce = CausalEffects(g2, graph_type='stationary_dag', X=[(1, 0)], Y=[(2, 0)])
fit_total_effect_lowrank(ce, df, data_transform=dt)
m = ce.model.fit_results['model']
print(ok(not m.has_w_), f"empty adjustment set: has_w_={m.has_w_}, rank {m.rank_}")

ce = make_ce(); fit_total_effect_lowrank(ce, df, data_transform=dt)
ce.fit_bootstrap_of(method='fit_total_effect',
                    method_args={'dataframe': df, 'estimator': ce.model.model, 'data_transform': dt},
                    boot_samples=10, boot_blocklength=10)
ci = ce.predict_bootstrap_of(method='predict_total_effect',
                             method_args={'intervention_data': x_pattern, 'transform_interventions_and_prediction': True},
                             conf_lev=0.9)
print(ok(np.isfinite(ci).all()), f"block bootstrap: CI shape {np.shape(ci)}")
