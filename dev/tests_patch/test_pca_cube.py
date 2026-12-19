"""predict_total_effect(..., as_cube=True) after a PCA data_transform, with and without an
adjustment set: the widths after the transform, cubes with the same values as the array
(also for all samples), agreement with a prediction in PCA space inverted by hand, and
as_cube refused for a prediction left in PCA space. Each check prints OK or FAIL."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
import warnings; warnings.filterwarnings('ignore')

from _example_cubes import *
from tigramite.causal_effects import CausalEffects
from sklearn.linear_model import LinearRegression
from sklearn.decomposition import PCA
ok = lambda c: "OK " if c else "FAIL"
ident = lambda x, axis=0: x                            # keeps every sample


def check(label, graph, adjusted):
    """The checks for X = EN_NDJ and Y = NAO_JFM, fitted with PCA(n_components=3).

    Inputs:
        label: the case, for the messages (e.g. 'with adjustment set').
        graph: the causal graph.
        adjusted: True if the graph gives an adjustment set (EN_ASO), so predictions average
            over its samples."""
    ce = CausalEffects(graph, graph_type='stationary_dag', X=[(1, 0)], Y=[(2, 0)])
    ce.fit_total_effect(df, estimator=LinearRegression(), data_transform=PCA(n_components=3))
    print(ok(ce.model.get_transformed_lengths([(1, 0), (2, 0)]) == [3, 3]),
          f"{label}: X and Y have 3 columns each after the PCA")
    arr = ce.predict_total_effect(I, transform_interventions_and_prediction=True)
    cubes = ce.predict_total_effect(I, transform_interventions_and_prediction=True, as_cube=True)
    print(ok(isinstance(cubes, iris.cube.CubeList) and len(cubes) == 2 and cubes[0].shape == (3, 4)),
          "  as_cube=True with PCA: CubeList of 2 PSL maps (3, 4); array shape", arr.shape)
    print(ok(np.allclose(np.stack([c.data for c in cubes]).reshape(2, -1), arr)), "  cube values = array prediction")
    one = ce.predict_total_effect(I[1], transform_interventions_and_prediction=True, as_cube=True)
    print(ok(isinstance(one, iris.cube.Cube) and np.allclose(one.data.ravel(), arr[1])), "  1D intervention -> one cube, same values")
    # all samples: with an adjustment set, cubes (sample, 3, 4) whose mean is the default
    # prediction; without, there is one value per intervention, so nothing changes
    c = ce.predict_total_effect(I, transform_interventions_and_prediction=True, aggregation_func=ident, as_cube=True)
    a = ce.predict_total_effect(I, transform_interventions_and_prediction=True, aggregation_func=ident)
    if adjusted:
        print(ok(c[0].shape == (300, 3, 4) and np.allclose(c[1].data, a[1].reshape(300, 3, 4))
                 and np.allclose(c[1].data.mean(0).ravel(), arr[1])), "  all samples: cubes (300, 3, 4), values and mean consistent")
    else:
        print(ok(c[0].shape == (3, 4) and np.allclose(a, arr)), "  all samples: no samples to keep, the same as the default prediction")
    # consistency: predicting in PCA space and inverting by hand gives the same
    T_ = ce.model.fit_results['fitted_data_transform']
    xk = [k for k in T_ if k[0] == df._var_index('EN_NDJ')][0]; yk = [k for k in T_ if k[0] == df._var_index('NAO_JFM')][0]
    p_pca = ce.predict_total_effect(T_[xk].transform(I), transform_interventions_and_prediction=False)
    print(ok(np.allclose(T_[yk].inverse_transform(np.atleast_2d(p_pca)), arr)), "  = prediction in PCA space, inverted by hand")
    # a prediction left in PCA space cannot be put on the PSL grid
    try:
        ce.predict_total_effect(T_[xk].transform(I), transform_interventions_and_prediction=False, as_cube=True)
        print("FAIL  as_cube without back-transform accepted")
    except ValueError:
        print("OK    as_cube with transform_interventions_and_prediction=False: refused")


check("with adjustment set", g, True)
g0 = g.copy(); g0[0, 1, 0] = ''; g0[1, 0, 0] = ''; g0[0, 2, 0] = ''; g0[2, 0, 0] = ''; g0[0, 3, 0] = ''; g0[3, 0, 0] = ''
check("empty adjustment set", g0, False)
