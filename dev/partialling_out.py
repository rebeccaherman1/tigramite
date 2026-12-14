"""Partialling-out (double ML) regressor that plugs into tigramite as an ordinary sklearn estimator.

tigramite's Models.get_general_fitted_model calls estimator.fit(X=predictor_array, y=target_array)
with predictor columns ordered [X | Z | S], and get_general_prediction calls
estimator.predict(np.hstack((intervention_array, z_array[, conditions_array]))).
So the estimator only needs to know how many leading columns belong to X.

Model (partially linear):  Y = X B + g(Z) + e
    l(Z) = E[Y|Z],  m(Z) = E[X|Z]
    B is estimated by regressing (Y - l_hat(Z)) on (X - m_hat(Z)), with l_hat and m_hat
    cross-fitted on held-out contiguous folds (no shuffling, to respect autocorrelation).
Prediction:  E[Y | X=x, Z=z] = x B + l(z) - m(z) B
"""
import numpy as np
from copy import deepcopy
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import KFold


class PartiallingOutRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, n_x, nuisance_y=None, nuisance_x=None, final=None, n_folds=5):
        self.n_x = n_x                    # number of leading predictor columns that are X
        self.nuisance_y = nuisance_y      # model for E[Y|Z]; default RidgeCV
        self.nuisance_x = nuisance_x      # model for E[X|Z]; default RidgeCV
        self.final = final                # residual-on-residual model; default OLS (use Ridge if X is high-dimensional)
        self.n_folds = n_folds

    def _split(self, A):
        return A[:, :self.n_x], A[:, self.n_x:]

    def _new(self, est):
        return deepcopy(est) if est is not None else RidgeCV(alphas=np.logspace(-3, 4, 36))

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        y2 = y.reshape(len(y), -1)
        Xx, Xz = self._split(X)
        if Xz.shape[1] == 0:
            raise ValueError("No adjustment variables (Z) found; use plain regression instead.")

        # cross-fitted nuisance predictions
        res_y = np.empty_like(y2, dtype=float)
        res_x = np.empty_like(Xx, dtype=float)
        for train, test in KFold(n_splits=self.n_folds, shuffle=False).split(Xz):
            ly = self._new(self.nuisance_y).fit(Xz[train], y2[train])
            mx = self._new(self.nuisance_x).fit(Xz[train], Xx[train])
            res_y[test] = y2[test] - ly.predict(Xz[test]).reshape(len(test), -1)
            res_x[test] = Xx[test] - mx.predict(Xz[test]).reshape(len(test), -1)

        final = deepcopy(self.final) if self.final is not None else LinearRegression(fit_intercept=False)
        self.final_ = final.fit(res_x, res_y)
        self.coef_ = np.atleast_2d(self.final_.coef_)            # shape (n_targets, n_x)

        # nuisance models refit on all data for prediction
        self.l_ = self._new(self.nuisance_y).fit(Xz, y2)
        self.m_ = self._new(self.nuisance_x).fit(Xz, Xx)
        self._y_1d = (y.ndim == 1)
        return self

    def predict(self, X):
        X = np.asarray(X)
        Xx, Xz = self._split(X)
        l = self.l_.predict(Xz).reshape(len(X), -1)
        m = self.m_.predict(Xz).reshape(len(X), -1)
        pred = l + (Xx - m) @ self.coef_.T
        return pred.ravel() if self._y_1d else pred


class _ColumnProbe(BaseEstimator, RegressorMixin):
    """Placeholder estimator: records nothing, lets tigramite build its arrays once."""
    def fit(self, X, y):
        return self

    def predict(self, X):
        raise RuntimeError("_ColumnProbe is only used to inspect tigramite's column layout.")


def _count_x_columns(ce):
    """Number of X columns in the predictor array tigramite built in the last fit."""
    try:
        from tigramite.data_processing import _get_indices      # rebeccaherman1/macro_info and later
        return len(_get_indices(ce.model.fit_results['xyz'], 'x'))
    except ImportError:                                          # older tigramite: xyz code 0 = X
        return int(np.sum(np.asarray(ce.model.fit_results['xyz']) == 0))


def fit_total_effect_partialled(ce, dataframe, data_transform=None, nuisance_y=None, nuisance_x=None,
                                final=None, n_folds=5, **kwargs):
    """Drop-in replacement for ce.fit_total_effect(...) that uses partialling out.

    The number of X columns is read from the array tigramite actually builds (after any
    data_transform, including per-vector transforms that change the number of columns, e.g. PCA),
    so the user never sets it. tigramite stacks the predictors as [X | adjustment set | conditions];
    conditions S, if any, are treated as part of the adjustment.
    Extra keyword arguments (adjustment_set, mask_type, transform_by_vector, ...) are passed on.

    For bootstraps, reuse the configured estimator:
        ce.fit_bootstrap_of(method='fit_total_effect',
                            method_args={'dataframe': df, 'estimator': ce.model.model, 'data_transform': dt},
                            boot_samples=200, boot_blocklength=...)
    """
    # pass 1: let tigramite build (and transform) the arrays with a placeholder estimator
    ce.fit_total_effect(dataframe=dataframe, estimator=_ColumnProbe(), data_transform=data_transform, **kwargs)
    n_x = _count_x_columns(ce)
    n_pred = len(ce.model.fit_results['regressor_indices']) if 'regressor_indices' in ce.model.fit_results else None
    if n_pred is not None and n_pred == n_x:
        raise ValueError("The adjustment set is empty; plain regression already gives the effect.")

    # pass 2: the real fit
    est = PartiallingOutRegressor(n_x=n_x, nuisance_y=nuisance_y, nuisance_x=nuisance_x,
                                  final=final, n_folds=n_folds)
    ce.fit_total_effect(dataframe=dataframe, estimator=est, data_transform=data_transform, **kwargs)
    if _count_x_columns(ce) != n_x:
        raise RuntimeError("The number of X columns changed between the two passes; refusing to continue.")
    return ce


if __name__ == "__main__":
    # sanity check: confounded linear system with known effect b = 0.5
    rng = np.random.default_rng(0)
    n, pz = 1200, 50
    Z = rng.normal(size=(n, pz))
    a = rng.normal(size=pz) * 0.3
    c = rng.normal(size=pz) * 0.3
    x = Z @ a + rng.normal(size=n)
    yv = 0.5 * x + Z @ c + rng.normal(size=n)
    XZ = np.column_stack([x, Z])

    from sklearn.linear_model import Ridge
    for alpha in [1, 100, 1000]:
        r = Ridge(alpha=alpha).fit(XZ, yv)
        print(f"ridge alpha={alpha:5}: effect = {r.coef_[0]:.3f}")
    po = PartiallingOutRegressor(n_x=1).fit(XZ, yv)
    print(f"partialling out     : effect = {po.coef_[0,0]:.3f}  (true 0.5)")
    # effect via predict, the way tigramite uses it: average over observed Z
    d1 = po.predict(np.column_stack([np.ones(n), Z])).mean() - po.predict(np.column_stack([np.zeros(n), Z])).mean()
    print(f"via predict         : effect = {d1:.3f}")
