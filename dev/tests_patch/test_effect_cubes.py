"""effect_to_cubes: the effect of one unit of X on a gridded Y, as cubes in units of Y per unit of
X, from a fit_total_effect_lowrank fit on a GriddedDataFrame: without a data_transform, with
an affine one (the same effect, in original units), with a nonlinear one (an error), and
without a causal path (zero); and method='matrix' (from the estimator's effect_matrix_)
against the default method='predict'. Each check prints OK or FAIL."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
import warnings

import importlib, numpy as np, iris, iris.cube, iris.coords
from cf_units import Unit
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from tigramite.data_processing import StandardTotalVarianceScaler
import gridded_dataframe; importlib.reload(gridded_dataframe)
import partial_out_lowrank; importlib.reload(partial_out_lowrank)
from gridded_dataframe import GriddedDataFrame
from partial_out_lowrank import PartialOutLowRank, fit_total_effect_lowrank, effect_to_cubes
from tigramite.causal_effects import CausalEffects
warnings.filterwarnings("ignore")
ok = lambda c: "OK " if c else "FAIL"
rng = np.random.default_rng(11); T = 400
lat, lon = np.linspace(-40, 40, 5), np.arange(0, 360, 45.0)
tc = lambda: iris.coords.DimCoord(np.arange(T) * 365.0, standard_name='time',
                                  units=Unit('days since 1850-01-01', calendar='noleap'))

# an index X in hPa (e.g. the NAO) and gridded temperatures Y in K with Y = X * b + noise, so the
# effect of one hPa is the map b (K / hPa)
x = 5.0 * rng.normal(size=T)
b = np.outer(np.cos(np.deg2rad(lat)), 1 + 0.5 * np.sin(np.deg2rad(lon))) * 0.3      # K per hPa
y = x[:, None, None] * b + 0.5 * rng.normal(size=(T,) + b.shape)
cx = iris.cube.Cube(x, var_name='nao', units='hPa', dim_coords_and_dims=[(tc(), 0)])
la = iris.coords.DimCoord(lat, standard_name='latitude', units='degrees')
lo = iris.coords.DimCoord(lon, standard_name='longitude', units='degrees')
la.guess_bounds(); lo.guess_bounds()
cy = iris.cube.Cube(y, var_name='tas', units='K', dim_coords_and_dims=[(tc(), 0), (la, 1), (lo, 2)])
df = GriddedDataFrame.from_cubes([cx, cy], var_names=['NAO', 'TAS'])
graph = np.array([[[''], ['-->']], [['<--'], ['']]], dtype='<U3')


def fitted(data_transform=None, graph=graph):
    """A CausalEffects of NAO on TAS, fitted with fit_total_effect_lowrank (rank 1).

    Inputs:
        data_transform: passed on (None, or e.g. StandardScaler()).
        graph: the causal graph (default NAO --> TAS)."""
    ce = CausalEffects(graph, graph_type='stationary_dag', X=[(0, 0)], Y=[(1, 0)])
    return fit_total_effect_lowrank(ce, df, estimator=PartialOutLowRank(rank=1, alpha=1e-6),
                                    data_transform=data_transform)


# ---------- 1. without a data_transform -------------------------------------------------------
eff = effect_to_cubes(fitted())
err = np.abs(eff.data - b).max()
print(ok(eff.units == Unit('K / hPa') and eff.shape == b.shape and err < 0.02),
      f"no transform: one cube {eff.shape} in {eff.units}, '{eff.name()}'; max error vs b {err:.3f}")

# the predictions give exactly the estimator's own effect matrix, on Y's grid
ce1 = fitted()
mat = ce1.model.fit_results['model'].effect_matrix_
print(ok(np.allclose(eff.data.ravel(), mat.ravel())), "no transform: equals the estimator's effect_matrix_")

# ---------- 2. with an affine data_transform: the same effect, in original units --------------
eff_s = effect_to_cubes(fitted(StandardScaler()))
print(ok(eff_s.units == Unit('K / hPa') and np.allclose(eff_s.data, eff.data, rtol=1e-3, atol=1e-4)),
      f"StandardScaler: same effect in original units (max diff {np.abs(eff_s.data - eff.data).max():.1e})")

# ---------- 3. with a nonlinear data_transform: no per-unit effect, a clear error -------------
cubic = FunctionTransformer(func=np.cbrt, inverse_func=lambda v: v ** 3, check_inverse=False)
try:
    effect_to_cubes(fitted(cubic)); print("FAIL nonlinear transform accepted")
except ValueError as e:
    print(ok("not defined" in str(e)), "nonlinear data_transform: clear error")

# ---------- 4. without a causal path: zero effect ---------------------------------------------
no_path = np.array([[[''], ['']], [[''], ['']]], dtype='<U3')
eff0 = effect_to_cubes(fitted(graph=no_path))
print(ok(np.allclose(eff0.data, 0) and eff0.units == Unit('K / hPa')), "no causal path: zero effect, units K/hPa")

# ---------- 5. method='matrix': the same effects from effect_matrix_, rescaled ---------------
# without a transform, with StandardScaler and with StandardTotalVarianceScaler it agrees with
# the predictions; a nonlinear transform is refused; without a causal path it is zero
for dt in (None, StandardScaler(), StandardTotalVarianceScaler()):
    ce_dt = fitted(dt)
    a, m = effect_to_cubes(ce_dt), effect_to_cubes(ce_dt, method='matrix')
    print(ok(m.units == Unit('K / hPa') and np.allclose(a.data, m.data, rtol=1e-6, atol=1e-8)),
          f"method='matrix' with {type(dt).__name__ if dt is not None else 'no transform'}: same as 'predict' "
          f"(max diff {np.abs(a.data - m.data).max():.1e})")
try:
    effect_to_cubes(fitted(cubic), method='matrix'); print("FAIL method='matrix' accepted a nonlinear transform")
except ValueError as e:
    print(ok("StandardScaler" in str(e)), "method='matrix' with a nonlinear transform: clear error")
print(ok(np.allclose(effect_to_cubes(fitted(graph=no_path), method='matrix').data, 0)), "method='matrix' without a causal path: zero")
