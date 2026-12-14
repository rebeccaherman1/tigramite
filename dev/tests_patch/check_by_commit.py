"""One small check per commit of the series (numbers as in dev/HANDOFF.md, section 1).

Run after each commit while reviewing: every line before and at the current commit should
show the new behaviour, every later line the old one (an error). With all commits, all lines
show the new behaviour. This script never fails on its own; read its output.
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
import warnings; warnings.filterwarnings('ignore')
import numpy as np
from tigramite.data_processing import DataFrame
from tigramite.causal_effects import CausalEffects
from sklearn.linear_model import LinearRegression
from sklearn.decomposition import PCA


def check(label, new_behaviour, f):
    try:
        result = repr(f())
    except Exception as e:
        result = '%s: %s' % (type(e).__name__, str(e)[:70])
    print('%-46s -> %s\n%-46s    (new behaviour: %s)' % (label, result, '', new_behaviour))


rng = np.random.default_rng(0); T = 1000; x = rng.normal(size=T)
path = np.zeros((2, 2, 1), dtype='<U3'); path[:] = ''; path[0, 1, 0] = '-->'; path[1, 0, 0] = '<--'
nopath = np.zeros((2, 2, 1), dtype='<U3'); nopath[:] = ''
vec = DataFrame(np.c_[x, x, x, 2*x + 0.01*rng.normal(size=T)],
                vector_vars={0: [(0, 0), (1, 0)], 1: [(2, 0), (3, 0)]})
df = DataFrame(np.c_[x, 5 + x + rng.normal(size=T)])
ce = lambda graph: CausalEffects(graph, graph_type='stationary_dag', X=[(0, 0)], Y=[(1, 0)])


def pca(flag):
    c = ce(path); c.fit_total_effect(vec, LinearRegression(), data_transform=PCA(1))
    i = np.array([[1., 1.]]) if flag else np.array([[1.]])
    return np.round(c.predict_total_effect(i, transform_interventions_and_prediction=flag), 2).tolist()


def mixed():
    c = ce(path); c.fit_total_effect(df, LinearRegression()); return c.predict_wright_effect(np.array([[1.]]))


def boot_wright():
    c = ce(nopath); c.fit_bootstrap_of('fit_wright_effect', dict(dataframe=df), boot_samples=5, seed=1)
    return c.predict_bootstrap_of('predict_wright_effect', {'intervention_data': np.array([[1.]])}).ravel().tolist()


def mean_nopath():
    c = ce(nopath); c.fit_total_effect(df, LinearRegression())
    return np.round(c.predict_total_effect(np.array([[1.]])), 3).tolist()


def wright_vector():
    ce(nopath).fit_wright_effect(vec); return 'accepted'


def cube():
    c = ce(path); c.fit_total_effect(df, LinearRegression())
    return c.predict_total_effect(np.array([[1.]]), as_cube=True)


check('2: PCA, transform flag True (truth [[1, 2]])', 'about [[1.0, 2.0]]', lambda: pca(True))
check('3: PCA, flag False, 1-column input', 'a prediction in PCA space', lambda: pca(False))
check('4: fit total, predict Wright', "ValueError naming fit_wright_effect", mixed)
check('5: Wright bootstrap without a causal path', 'zero-width interval [0.0, 0.0]', boot_wright)
check('6: total effect without a causal path', 'the mean of Y, about [[4.9]]', mean_nopath)
check('7: Wright, vector data, no causal path', 'ValueError about vector_vars', wright_vector)
check('8: as_cube keyword (plain dataframe)', 'ValueError: cannot build cubes', cube)
