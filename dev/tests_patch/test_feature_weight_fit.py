"""Column weights passed to the data_transform during the fit: with a GriddedDataFrame and
StandardTotalVarianceScaler (transform_by_vector=True), each variable's transform gets its
column weights as feature_weight; area-weighting Y this way gives the same prediction as
y_weights in PartialOutLowRank; transforms without feature_weight (PCA, with a warning for
variables given weights on purpose) are fitted as before; with transform_by_vector=False the
weights of all variables of a node type are passed together, as they are, if they are in the
same unit, and otherwise refused with an error. Each check prints OK or FAIL."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
import warnings; warnings.filterwarnings('ignore')

from _example_cubes import *
from tigramite.data_processing import StandardTotalVarianceScaler
from tigramite.causal_effects import CausalEffects
from sklearn.decomposition import PCA
from partial_out_lowrank import PartialOutLowRank, fit_total_effect_lowrank
ok = lambda c: "OK " if c else "FAIL"


class UnweightedScaler(StandardTotalVarianceScaler):
    """StandardTotalVarianceScaler whose fit has no feature_weight, so Models passes none."""
    def fit(self, X, y=None, sample_weight=None):
        """Inputs: as in StandardTotalVarianceScaler.fit."""
        return super().fit(X, y=y, sample_weight=sample_weight)


# X = 3 principal components of SST (non-spatial, weight 1 each), Y = the PSL field; no
# adjustment set
cP = iris.cube.Cube(X[:, ocean][:, :3], var_name='pcs', dim_coords_and_dims=[(tc(), 0)])
df2 = GriddedDataFrame.from_cubes([cP, cY], var_names=['PCS', 'PSL'])
g2 = np.zeros((2, 2, 1), dtype='<U3'); g2[:] = ''
g2[0, 1, 0] = '-->'; g2[1, 0, 0] = '<--'
w_psl = df2.column_weights('PSL')                       # cell areas of the PSL gridpoints
iv = np.array([[0., 0., 0.], [1., -1., 0.5]])           # two interventions on the PCs


def fitted(transform, y_weights=None):
    """A CausalEffects of the PCs on PSL, fitted with PartialOutLowRank (rank 2, alpha 1).

    Inputs:
        transform: the data_transform.
        y_weights: optional y_weights of the estimator."""
    ce = CausalEffects(g2, graph_type='stationary_dag', X=[(0, 0)], Y=[(1, 0)])
    fit_total_effect_lowrank(ce, df2, estimator=PartialOutLowRank(rank=2, alpha=1.0, y_weights=y_weights),
                             data_transform=transform)
    return ce


# the fitted transform of Y gets the PSL cell areas (m2, as they are): scale_ proportional to
# 1 / sqrt(weight)
ce_a = fitted(StandardTotalVarianceScaler())
T_y = ce_a.model.fit_results['fitted_data_transform'][(1, 0)]
ratio = T_y.scale_ * np.sqrt(w_psl)                    # the same constant for every column
print(ok(np.allclose(ratio, ratio[0]) and not np.allclose(T_y.scale_, T_y.scale_[0])),
      "Y's StandardTotalVarianceScaler got the PSL column weights (scale_ * sqrt(w) constant)")
T_x = ce_a.model.fit_results['fitted_data_transform'][(0, 0)]
print(ok(T_x.scale_.shape == (3,) and np.allclose(T_x.scale_, T_x.scale_[0])), "the PCs (X): weight 1 each, one constant scale as before")

# area-weighting Y in the transform = y_weights in the estimator (Y scaled by a constant otherwise)
p_a = ce_a.predict_total_effect(iv, transform_interventions_and_prediction=True)
ce_b = fitted(UnweightedScaler(), y_weights=w_psl)
p_b = ce_b.predict_total_effect(iv, transform_interventions_and_prediction=True)
print(ok(np.allclose(p_a, p_b)), "weights in the transform give the same prediction as y_weights in the estimator")
ce_c = fitted(UnweightedScaler())
p_c = ce_c.predict_total_effect(iv, transform_interventions_and_prediction=True)
print(ok(not np.allclose(p_a, p_c)), "  and a different one from no weights at all")

# a transform whose fit has no feature_weight (PCA): fitted as before, no weights passed, with
# a warning for PSL (area-weighted) but not for the PCs (non-spatial)
ce_p = CausalEffects(g2, graph_type='stationary_dag', X=[(0, 0)], Y=[(1, 0)])
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    fit_total_effect_lowrank(ce_p, df2, data_transform=PCA(n_components=2))
said = sorted({str(m.message).split()[1] for m in w if "does not accept feature_weight" in str(m.message)})
print(ok(ce_p.model.get_transformed_lengths([(1, 0)]) == [2]), "PCA (no feature_weight): fitted as before")
print(ok(said == ['1']), "  with a warning that PSL's column weights are not used (none for the PCs)")
# PSL with weighting='unweighted': no weights asked for, so no warning
df2u = GriddedDataFrame.from_cubes([cP, cY], var_names=['PCS', 'PSL'], weighting='unweighted')
ce_u = CausalEffects(g2, graph_type='stationary_dag', X=[(0, 0)], Y=[(1, 0)])
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    fit_total_effect_lowrank(ce_u, df2u, data_transform=PCA(n_components=2))
print(ok(not any("does not accept feature_weight" in str(m.message) for m in w)),
      "  PSL with weighting='unweighted': no warning")

# transform_by_vector=False: one transform per node type, here Y with two variables
cI = iris.cube.Cube(Y2, var_name='nao', dim_coords_and_dims=[(tc(), 0)])
g3 = np.zeros((3, 3, 1), dtype='<U3'); g3[:] = ''
for v in (1, 2):
    g3[0, v, 0] = '-->'; g3[v, 0, 0] = '<--'


def fit_y_together(cubes, **kwargs):
    """The fitted transform of Y (the second and third cubes) with transform_by_vector=False,
    or the ValueError raised.

    Inputs:
        cubes: three cubes (X, and the two variables of Y).
        kwargs: passed to GriddedDataFrame.from_cubes (e.g. weighting, weights)."""
    df = GriddedDataFrame.from_cubes(cubes, var_names=['PCS', 'Y1', 'Y2'], **kwargs)
    ce = CausalEffects(g3, graph_type='stationary_dag', X=[(0, 0)], Y=[(1, 0), (2, 0)])
    try:
        fit_total_effect_lowrank(ce, df, data_transform=StandardTotalVarianceScaler(), transform_by_vector=False)
    except ValueError as e:
        return e
    return ce.model.fit_results['fitted_data_transform']['Y']


# two area-weighted fields (cell areas in m2): their weights are passed together, as they are
cY2 = cY.copy(); cY2.var_name = 'psl2'
T_f = fit_y_together([cP, cY, cY2])
fw = np.concatenate([w_psl, w_psl])                     # the weights expected for Y's columns
ratio = T_f.scale_ * np.sqrt(fw)
print(ok(T_f.scale_.shape == (24,) and np.allclose(ratio, ratio[0])),
      "transform_by_vector=False: two fields with areas in m2 get their weights together, as they are")
# the field next to an index (no weights on purpose): weights not comparable, so an error
e = fit_y_together([cP, cY, cI])
print(ok(isinstance(e, ValueError) and "cannot be compared" in str(e)), "  a field (m2) and an index: error")
# custom weights for both: passed as they are
cw = {'Y1': np.arange(1., 13.), 'Y2': np.full(12, 2.)}
T_c = fit_y_together([cP, cY, cY2], weights=cw)
ratio = T_c.scale_ * np.sqrt(np.concatenate([cw['Y1'], cw['Y2']]))
print(ok(not isinstance(T_c, ValueError) and np.allclose(ratio, ratio[0])), "  custom weights for both: passed as they are")
# the field and the index, both unweighted: no weights asked for, so no weights and no error
T_u = fit_y_together([cP, cY, cI], weighting='unweighted')
print(ok(not isinstance(T_u, ValueError) and np.allclose(T_u.scale_, T_u.scale_[0])),
      "  field and index, weighting='unweighted': no weights, no error")
