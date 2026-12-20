"""Partialling-out (double-ML style) reduced-rank ridge for tigramite CausalEffects.

A rank-constrained effect step after partialling out the adjustment set, with the number of
X columns read automatically from the array tigramite builds, and these choices:
  * no internal standardization: the data are used exactly as tigramite passes them, i.e. after
    your data_transform (e.g. StandardTotalVarianceScaler) and nothing else;
  * empty adjustment sets are allowed (the effect step then runs on centered X and Y);
  * the rank can be tuned by blocked CV or fixed by you; the same for the effect-step alpha;
  * the alpha of the two adjustment regressions is tuned by blocked CV or by leave-one-out;
  * all ridge fits go through one SVD per data split, so the cost stays manageable when the
    number of gridpoints is much larger than the number of years.

Usage
-----
    from partial_out_lowrank import PartialOutLowRank, fit_total_effect_lowrank

    ce = CausalEffects(graph, graph_type='stationary_dag', X=[(2, 0)], Y=[(3, 0)])
    fit_total_effect_lowrank(ce, tdf, data_transform=dt)                          # rank tuned
    fit_total_effect_lowrank(ce, tdf, data_transform=dt,
                             estimator=PartialOutLowRank(rank=2))                 # rank fixed
    effect = ce.predict_total_effect(intervention_data=I, transform_interventions_and_prediction=True)

    est = ce.model.fit_results['model']     # the fitted estimator
    est.rank_, est.alpha_                   # chosen rank and effect-step alpha
    est.x_maps_, est.y_patterns_            # the k channels (see PartialOutLowRank)

    # effect per unit of each X column, as cubes of Y in units of Y per unit of X
    # (needs a GriddedDataFrame built with from_cubes)
    effects = effect_to_cubes(ce)

    # without a causal path from X to Y and with conditions S, the same call fits a
    # reduced-rank ridge of Y on S (see fit_total_effect_lowrank)

    # bootstrap: reuse the configured estimator (n_x already set)
    ce.fit_bootstrap_of(method='fit_total_effect',
                        method_args={'dataframe': tdf, 'estimator': ce.model.model, 'data_transform': dt},
                        boot_samples=200, boot_blocklength=...)

Model
-----
    Y = m_Y(W) + (X - m_X(W)) @ B + noise,    W = adjustment set (+ conditions S, if any)
m_Y(W) = E[Y|W] and m_X(W) = E[X|W] are multi-output ridge regressions. B is estimated from
cross-fitted residuals R_Y = Y - m_Y(W), R_X = X - m_X(W) by ridge, then projected onto the k
directions of Y-space that carry most of the fitted signal (reduced rank). tigramite predicts
    E[Y | do(X = x), W] = m_Y(W) + (x - m_X(W)) @ B + offset
and averages over the observed W.
"""

import numpy as np
from copy import deepcopy
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import KFold

__all__ = ["PartialOutLowRank", "fit_total_effect_lowrank", "effect_to_cubes", "pooled_alpha_rank"]

DEFAULT_ALPHAS = np.logspace(-3, 5, 33)


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------

def _blocked_folds(n, n_splits):
    """Contiguous folds in time order (no shuffling).

    Inputs:
        n: number of samples.
        n_splits: number of folds."""
    return list(KFold(n_splits=n_splits, shuffle=False).split(np.arange(n)))


class _RidgePath:
    """Ridge of Y on A (both centred internally, intercept unpenalised) for any alpha,
    from one thin SVD of the centred A. The p x q coefficient matrix is never formed."""

    def __init__(self, A, Y):
        """Inputs:
            A: predictor array (n_samples, p).
            Y: target array (n_samples, q)."""
        self.mA = A.mean(0)
        self.mY = Y.mean(0)
        Ac = A - self.mA
        self.Yc = Y - self.mY
        U, s, Vt = np.linalg.svd(Ac, full_matrices=False)
        keep = s > (s[0] * 1e-10 if s.size else 0)
        self.U, self.s, self.Vt = U[:, keep], s[keep], Vt[keep]
        self.UtY = self.U.T @ self.Yc                   # (r, q)
        self.n = A.shape[0]

    def shrink(self, alpha):                            # s / (s^2 + alpha): coefficients in SVD basis
        """Input: alpha, the ridge penalty."""
        return self.s / (self.s ** 2 + alpha)

    def project(self, A_new):                           # (n_new, r)
        """Input: A_new, new predictor rows (n_new, p), projected onto the SVD basis."""
        return (A_new - self.mA) @ self.Vt.T

    def predict_proj(self, P, alpha, cols=slice(None)):
        """Ridge predictions from projected predictors.

        Inputs:
            P: projected predictor rows, from project (n_new, r).
            alpha: the ridge penalty.
            cols: the target columns to predict (default all)."""
        return self.mY[cols] + P @ (self.shrink(alpha)[:, None] * self.UtY[:, cols])

    def fitted_centred(self, alpha, cols=slice(None)):
        """Centred fitted values on the training rows.

        Inputs:
            alpha: the ridge penalty.
            cols: the target columns (default all)."""
        g = self.s ** 2 / (self.s ** 2 + alpha)
        return self.U @ (g[:, None] * self.UtY[:, cols])

    def loo_sq_errors(self, alpha):
        """Exact leave-one-out squared errors per target column (mean over samples).

        Input:
            alpha: the ridge penalty."""
        g = self.s ** 2 / (self.s ** 2 + alpha)
        h = 1.0 / self.n + (self.U ** 2) @ g             # leverage incl. intercept
        resid = self.Yc - self.U @ (g[:, None] * self.UtY)
        return np.mean((resid / (1.0 - h)[:, None]) ** 2, axis=0)


def _tune_alpha_per_block(A, Y, blocks, alphas, mode, n_splits, col_weights):
    """Choose one alpha per column block of Y (e.g. the Y block and the X block of the
    adjustment regressions), by leave-one-out or by contiguous-block CV. Returns a list.

    Inputs:
        A: predictor array (n_samples, p), e.g. the adjustment set W.
        Y: target array (n_samples, q), e.g. [Y | X] for the two adjustment regressions.
        blocks: list of column-index arrays of Y; one alpha is chosen per block.
        alphas: candidate penalties.
        mode: 'loo' (exact leave-one-out) or 'blocked' (contiguous-block CV).
        n_splits: number of folds for 'blocked'.
        col_weights: weight of each column of Y in the error (n_y weights, then ones)."""
    err = np.zeros((len(alphas), Y.shape[1]))
    if mode == "loo":
        path = _RidgePath(A, Y)
        for i, a in enumerate(alphas):
            err[i] = path.loo_sq_errors(a)
    elif mode == "blocked":
        for tr, te in _blocked_folds(len(A), n_splits):
            path = _RidgePath(A[tr], Y[tr])
            P = path.project(A[te])
            for i, a in enumerate(alphas):
                err[i] += np.mean((Y[te] - path.predict_proj(P, a)) ** 2, axis=0) / n_splits
    else:
        raise ValueError("nuisance_cv must be 'blocked' or 'loo'")
    err = err * col_weights
    return [alphas[np.argmin(err[:, b].mean(axis=1))] for b in blocks]


# --------------------------------------------------------------------------------------------
# estimator
# --------------------------------------------------------------------------------------------

class PartialOutLowRank(BaseEstimator, RegressorMixin):
    """Partialling-out reduced-rank ridge (see module docstring).

    Parameters
    ----------
    n_x : int or None
        Number of leading predictor columns that belong to X. Leave None and use
        fit_total_effect_lowrank(), which reads it from the array tigramite builds.
    rank : int or None
        None: chosen by blocked CV from `ranks`. int: fixed rank (only alpha is tuned).
    ranks : list of int or None
        Candidate ranks when rank is None. None: 1..10, 20, 50 and full rank.
    alpha : float or None
        None: effect-step ridge penalty chosen by blocked CV from `alphas`. float: fixed.
    alphas : array-like or None
        Candidate penalties for the effect step. None: DEFAULT_ALPHAS (33 values, 1e-3 to 1e5).
    nuisance_alphas : array-like or None
        Candidate penalties for the adjustment regressions E[Y|W] and E[X|W] (one alpha each).
        None: DEFAULT_ALPHAS.
    nuisance_alpha_y, nuisance_alpha_x : float or None
        None: the alpha of E[Y|W] (resp. E[X|W]) chosen from `nuisance_alphas`, in each
        cross-fitting fold and on all data. float: fixed, everywhere (e.g. the
        nuisance_alpha_y_ and nuisance_alpha_x_ of an earlier fit, to bootstrap with fixed
        hyperparameters).
    nuisance_cv : {'blocked', 'loo'}
        How those two alphas are tuned: contiguous-block CV (robust to year-to-year
        autocorrelation of the residuals) or exact leave-one-out (faster).
    n_splits : int
        Number of contiguous folds, used for cross-fitting and for all blocked CV.
    y_weights : array-like (n_y,) or None
        Optional weights of the Y columns, e.g. cos(latitude) of each PSL gridpoint, so that
        the choice of rank, of the channel patterns and of the alphas counts area rather than
        gridpoints. None: every Y column counts equally.

    Fitted attributes
    -----------------
    effect_matrix_ : (n_x, n_y)  change of E[Y|do(X)] per unit change of each X column, in the
                     units tigramite passes to the estimator (after data_transform).
    x_maps_        : (n_x, k)    for each channel, the X pattern whose projection sets the
                     channel's amplitude (weights applied to an intervention x).
    y_patterns_    : (k, n_y)    for each channel, the Y response pattern per unit amplitude.
                     effect_matrix_ == x_maps_ @ y_patterns_.
    channel_strengths_ : (k,)    how much fitted (residual) Y variance each channel carries,
                     as singular values of the fitted values; ordered strongest first.
    rank_, alpha_  : chosen (or fixed) rank and effect-step alpha.
    cv_scores_     : CV error grid (len(alphas), len(ranks)) when anything was tuned.
    cv_alphas_, cv_ranks_ : the candidate alphas and ranks that label the rows and columns of
                     cv_scores_ (used by pooled_alpha_rank).
    nuisance_alpha_y_, nuisance_alpha_x_ : alphas of E[Y|W] and E[X|W] (None if W is empty).
    """

    # Defaults are None, not arrays: sklearn's printing (e.g. displaying the estimator in a
    # notebook) compares each default with a placeholder, which fails for a numpy array.
    def __init__(self, n_x=None, rank=None, ranks=None, alpha=None, alphas=None,
                 nuisance_alphas=None, nuisance_alpha_y=None, nuisance_alpha_x=None,
                 nuisance_cv="blocked", n_splits=5, y_weights=None):
        """Inputs: as described under Parameters in the class docstring."""
        self.n_x = n_x
        self.rank = rank
        self.ranks = ranks
        self.alpha = alpha
        self.alphas = alphas
        self.nuisance_alphas = nuisance_alphas
        self.nuisance_alpha_y = nuisance_alpha_y
        self.nuisance_alpha_x = nuisance_alpha_x
        self.nuisance_cv = nuisance_cv
        self.n_splits = n_splits
        self.y_weights = y_weights

    # ---- fitting ---------------------------------------------------------------------------

    def _y_weights(self, n_y):
        """Normalised Y-column weights (mean 1), or ones if y_weights is None.

        Input:
            n_y: number of Y columns, to check y_weights against."""
        if self.y_weights is None:
            return np.ones(n_y)
        w = np.asarray(self.y_weights)
        if w.shape != (n_y,):
            raise ValueError(f"y_weights has {w.size} entries but Y has {n_y} columns")
        if not np.all(np.isfinite(w) & (w > 0)):         # the fit divides by sqrt(w)
            raise ValueError("y_weights must be finite and positive; a Y column of weight 0 cannot "
                             "be predicted (GriddedDataFrame drops gridpoints of weight 0)")
        return w / w.mean()

    def _candidate_ranks(self, max_rank):
        """The ranks to try: [rank] if fixed, else the candidates up to max_rank.
        
        Input:
            max_rank: the largest possible rank, min(n_x, n_y, n_samples - 1)."""
        if self.rank is not None:
            k = int(self.rank)
            if not 1 <= k <= max_rank:
                raise ValueError(f"rank={k} is not between 1 and the largest possible rank {max_rank}")
            return [k]
        ranks = self.ranks
        if ranks is None:
            ranks = list(range(1, 11)) + [20, 50, max_rank]
        ranks = sorted({int(k) for k in ranks if 1 <= int(k) <= max_rank})
        if not ranks:
            raise ValueError(f"no candidate rank between 1 and {max_rank}")
        return ranks

    def _residuals(self, Xb, W, Y, w):
        """Cross-fitted residuals of Y and X on W, and the full-data adjustment model.

        Inputs:
            Xb: the X block of the predictors (n_samples, n_x).
            W: the adjustment block (n_samples, n_w), possibly with no columns.
            Y: the targets (n_samples, n_y).
            w: normalised Y-column weights (from _y_weights)."""
        n, n_y = Y.shape
        if W.shape[1] == 0:
            self.has_w_ = False
            self.y_mean_, self.x_mean_ = Y.mean(0), Xb.mean(0)
            self.nuisance_alpha_y_ = self.nuisance_alpha_x_ = None
            return Y - self.y_mean_, Xb - self.x_mean_
        self.has_w_ = True
        T = np.hstack([Y, Xb])                                   # targets of both adjustment regressions
        blocks = [np.arange(n_y), np.arange(n_y, T.shape[1])]
        col_w = np.concatenate([w, np.ones(Xb.shape[1])])
        nu_alphas = DEFAULT_ALPHAS if self.nuisance_alphas is None else self.nuisance_alphas
        fixed = [self.nuisance_alpha_y, self.nuisance_alpha_x]

        def tune(A, B):
            # The alphas of E[Y|W] and E[X|W]: each fixed one as given, the others tuned on A, B.
            # Inputs:
            #   A: rows of the adjustment set W.
            #   B: the same rows of the targets [Y | X].
            if None not in fixed:
                return fixed
            tuned = _tune_alpha_per_block(A, B, blocks, nu_alphas, self.nuisance_cv,
                                          self.n_splits, col_w)
            return [t if f is None else f for f, t in zip(fixed, tuned)]
        That = np.empty_like(T)
        for tr, te in _blocked_folds(n, self.n_splits):
            a_y, a_x = tune(W[tr], T[tr])
            path = _RidgePath(W[tr], T[tr])
            P = path.project(W[te])
            That[te, :n_y] = path.predict_proj(P, a_y, slice(0, n_y))
            That[te, n_y:] = path.predict_proj(P, a_x, slice(n_y, None))
        # full-data adjustment model, used for prediction
        self.nuisance_alpha_y_, self.nuisance_alpha_x_ = tune(W, T)
        self._wpath = _RidgePath(W, T)
        self._n_y = n_y
        # cache the adjustment predictions on the training W (tigramite predicts on that same W)
        Pw = self._wpath.project(W)
        self._w_fingerprint = (W.shape, W.sum(0), (W ** 2).sum(1))
        self._mw_cache = (self._wpath.predict_proj(Pw, self.nuisance_alpha_y_, slice(0, n_y)),
                          self._wpath.predict_proj(Pw, self.nuisance_alpha_x_, slice(n_y, None)))
        return Y - That[:, :n_y], Xb - That[:, n_y:]

    def fit(self, X, y):
        """Inputs:
            X: predictor array as tigramite passes it, [X | adjustment set | conditions]
                (n_samples, n_x + n_w); its first n_x columns are X.
            y: targets (n_samples, n_y)."""
        if self.n_x is None:
            raise ValueError("n_x is not set; fit through fit_total_effect_lowrank(), which sets it")
        n, n_y = y.shape
        Xb, W = X[:, :self.n_x], X[:, self.n_x:]
        w = self._y_weights(n_y)
        s_w = np.sqrt(w)

        RY, RX = self._residuals(Xb, W, y, w)

        max_rank = min(self.n_x, n_y, n - 1)
        ranks = self._candidate_ranks(max_rank)
        if self.alpha is not None:
            alphas = [float(self.alpha)]
        else:
            alphas = DEFAULT_ALPHAS if self.alphas is None else self.alphas

        # ---- tune (alpha, rank) of the effect step by blocked CV on the residuals ------------
        self.cv_scores_ = None
        self.cv_alphas_, self.cv_ranks_ = np.array(alphas), np.array(ranks)
        if len(alphas) > 1 or len(ranks) > 1:
            scores = np.zeros((len(alphas), len(ranks)))
            for tr, te in _blocked_folds(n, self.n_splits):
                path = _RidgePath(RX[tr], RY[tr])
                P = path.project(RX[te])
                for i, a in enumerate(alphas):
                    _, _, Vt = np.linalg.svd(path.fitted_centred(a) * s_w, full_matrices=False)
                    pred_c = (path.predict_proj(P, a) - path.mY) * s_w      # weighted, centred
                    target = (RY[te] - path.mY) * s_w
                    for j, k in enumerate(ranks):
                        Vk = Vt[:k]
                        scores[i, j] += np.mean((target - pred_c @ Vk.T @ Vk) ** 2) / self.n_splits
            self.cv_scores_ = scores
            i, j = np.unravel_index(np.argmin(scores), scores.shape)
            self.alpha_, self.rank_ = alphas[i], ranks[j]
        else:
            self.alpha_, self.rank_ = alphas[0], ranks[0]

        # ---- final effect step on all residuals --------------------------------------------
        path = _RidgePath(RX, RY)
        _, sv, Vt = np.linalg.svd(path.fitted_centred(self.alpha_) * s_w, full_matrices=False)
        k = min(self.rank_, Vt.shape[0])
        Vk = Vt[:k]
        M = (path.shrink(self.alpha_)[:, None] * path.UtY) * s_w @ Vk.T        # (r, k)
        self.x_maps_ = path.Vt.T @ M                                           # (n_x, k)
        self.y_patterns_ = Vk / s_w                                            # (k, n_y)
        self.channel_strengths_ = sv[:k]
        self.residual_offset_ = path.mY - path.mA @ self.x_maps_ @ self.y_patterns_
        return self

    @property
    def effect_matrix_(self):
        """(n_x, n_y) change of E[Y|do(X)] per unit change of each X column."""
        return self.x_maps_ @ self.y_patterns_

    # ---- prediction ------------------------------------------------------------------------

    def _adjustment_predictions(self, W):
        """E[Y|W] and E[X|W] at the given adjustment rows (cached for the training W).

        Input:
            W: adjustment block (n_samples, n_w)."""
        if not self.has_w_:
            return self.y_mean_, self.x_mean_
        shape, colsum, rowsq = self._w_fingerprint
        if W.shape == shape and np.allclose(W.sum(0), colsum) and np.allclose((W ** 2).sum(1), rowsq):
            return self._mw_cache
        P = self._wpath.project(W)
        return (self._wpath.predict_proj(P, self.nuisance_alpha_y_, slice(0, self._n_y)),
                self._wpath.predict_proj(P, self.nuisance_alpha_x_, slice(self._n_y, None)))

    def predict(self, X):
        """Input:
            X: predictor array [X | adjustment set | conditions] (n_samples, n_x + n_w)."""
        Xb, W = X[:, :self.n_x], X[:, self.n_x:]
        m_y, m_x = self._adjustment_predictions(W)
        return m_y + ((Xb - m_x) @ self.x_maps_) @ self.y_patterns_ + self.residual_offset_


# --------------------------------------------------------------------------------------------
# tigramite helper
# --------------------------------------------------------------------------------------------

class _ColumnProbe(BaseEstimator, RegressorMixin):
    """Placeholder estimator: lets tigramite build its arrays once, fits nothing."""
    def fit(self, X, y):
        """Inputs: X, y as tigramite passes them; not used."""
        return self

    def predict(self, X):
        """Input: X, not used; a probe cannot predict."""
        raise RuntimeError("_ColumnProbe is only used to inspect tigramite's column layout.")


def _count_leading_columns(ce):
    """Number of leading predictor columns that the estimator treats as its X block, after the
    data_transform: those of X; without a causal path from X to Y (X is then not a predictor,
    see Models.get_general_fitted_model, X_as_predictor), those of the conditions S, so that
    the estimator fits a reduced-rank ridge of Y on S.

    Input:
        ce: a CausalEffects object fitted by fit_total_effect (here with _ColumnProbe)."""
    return ce.model.get_transformed_length('X' if ce.model.X_as_predictor else 'S')


def fit_total_effect_lowrank(ce, dataframe, estimator=None, data_transform=None, **kwargs):
    """ce.fit_total_effect(...) with a PartialOutLowRank estimator whose n_x is read from the
    predictor array tigramite actually builds (after data_transform, including per-vector
    transforms that change the number of columns). tigramite orders the predictors
    [X | adjustment set | conditions].

    Without a causal path from X to Y, X is not a predictor: with conditions S, the estimator
    then fits a reduced-rank ridge of Y on S (E[Y | S=s]); without S, tigramite fits the mean
    of Y and does not use the estimator.

    Inputs:
        ce: CausalEffects object to fit.
        dataframe: tigramite DataFrame (e.g. a GriddedDataFrame).
        estimator: a configured PartialOutLowRank (its n_x is set here), or None for the
            default PartialOutLowRank().
        data_transform: passed to fit_total_effect, e.g. StandardTotalVarianceScaler().
        **kwargs: further arguments of fit_total_effect (adjustment_set, mask_type, ...).
    Returns ce."""
    est = PartialOutLowRank() if estimator is None else deepcopy(estimator)
    ce.fit_total_effect(dataframe=dataframe, estimator=_ColumnProbe(), data_transform=data_transform, **kwargs)
    n_x = _count_leading_columns(ce)
    est.set_params(n_x=n_x)
    ce.fit_total_effect(dataframe=dataframe, estimator=est, data_transform=data_transform, **kwargs)
    if _count_leading_columns(ce) != n_x:
        raise RuntimeError("The number of X columns changed between the two passes; refusing to continue.")
    return ce


def _effects_by_prediction(ce, n_x, n_s):
    """Effects (n_x, n_Y columns) in original units from predictions: E[Y | do(X = e_j)] -
    E[Y | do(X = 0)] for each X column j (with conditions S at S = 0, which does not change
    the difference for an estimator in which X and S enter additively, as here), checked
    against do(X = 2 e_j) to be the same at every value of X.

    Inputs:
        ce: the fitted CausalEffects (see effect_to_cubes).
        n_x, n_s: numbers of X and S columns in the dataframe (original units)."""
    eye = np.eye(n_x)
    interventions = np.vstack([np.zeros((1, n_x)), eye, 2 * eye])
    conditions = np.zeros((len(interventions), n_s)) if n_s else None
    transformed = ce.model.fit_results["fitted_data_transform"] is not None
    pred = np.asarray(ce.predict_total_effect(intervention_data=interventions, conditions_data=conditions,
                                              transform_interventions_and_prediction=transformed))
    pred = pred.reshape(len(interventions), -1)
    effects = pred[1:n_x + 1] - pred[0]
    second = pred[n_x + 1:] - pred[1:n_x + 1]
    scale = max(np.abs(effects).max(), np.abs(pred).max() * 1e-12, 1e-300)
    if not np.allclose(effects, second, rtol=1e-6, atol=1e-9 * scale):
        raise ValueError("the effect of X is not the same at every value of X (a nonlinear "
                         "data_transform or estimator), so an effect per unit of X is not defined; "
                         "compare predictions at the X values of interest instead")
    return effects


def _effects_from_matrix(ce, n_x, n_y):
    """Effects (n_x, n_y) in original units from the fitted PartialOutLowRank's
    effect_matrix_, rescaled for a StandardScaler-type data_transform (StandardScaler,
    StandardTotalVarianceScaler): with x' = (x - m_x) / s_x and y' = (y - m_y) / s_y per
    column, an effect B' in transformed units is s_y / s_x * B' in original units.

    Inputs:
        ce: the fitted CausalEffects (see effect_to_cubes).
        n_x, n_y: numbers of X and Y columns in the dataframe (original units)."""
    from sklearn.preprocessing import StandardScaler
    if not ce.model.X_as_predictor:                     # no causal path: no effect
        return np.zeros((n_x, n_y))
    est = ce.model.fit_results["model"]
    if not hasattr(est, "effect_matrix_"):
        raise ValueError("method='matrix' needs an estimator with effect_matrix_ (PartialOutLowRank); "
                         "use method='predict'")
    effects = est.effect_matrix_
    fitted = ce.model.fit_results["fitted_data_transform"]
    if fitted is None:
        return effects

    def scales(name, nodes, n):
        # Per-column scale of the fitted transform(s) of node type `name`, in column order.
        # Inputs:
        #   name: 'X' or 'Y'.
        #   nodes: the (var, lag) nodes of that type (ce.model.X or ce.model.Y), for transforms
        #       fitted per vector.
        #   n: the expected number of columns.
        transforms = [fitted[v] for v in nodes] if ce.model.transform_by_vector else [fitted[name]]
        if not all(isinstance(t, StandardScaler) for t in transforms):
            raise ValueError("method='matrix' handles StandardScaler-type data_transforms only; "
                             "use method='predict'")
        s = np.concatenate([t.scale_ if t.scale_ is not None else np.ones(t.n_features_in_)
                            for t in transforms])
        if s.size != n:
            raise ValueError(f"the {name} transform has {s.size} columns, the dataframe {n}; "
                             "use method='predict'")
        return s
    s_x, s_y = scales("X", ce.model.X, n_x), scales("Y", ce.model.Y, n_y)
    return effects / s_x[:, None] * s_y[None, :]


def effect_to_cubes(ce, method="predict"):
    """The effect on Y of one unit of each X column, in the variables' original units, as
    cubes on Y's grid with units of Y per unit of X (e.g. K / hPa) and a name saying so.
    Without a causal path the effects are zero. Meant for an X with few columns (e.g. an
    index); for a gridded X it gives one map per X gridpoint.

    Inputs:
        ce: a CausalEffects fitted (e.g. with fit_total_effect_lowrank) on a GriddedDataFrame
            built with from_cubes.
        method: how the effects are computed.
            'predict' (default): from predictions, E[Y | do(X = e_j)] - E[Y | do(X = 0)] for
                each X column j, so that tigramite's own data_transform handling gives
                original units for any affine transform and any linear estimator; an error if
                the effect is not the same at every value of X (a nonlinear transform or
                estimator), since a per-unit effect is then not defined. 2 n_x + 1
                predictions.
            'matrix': from the fitted PartialOutLowRank's effect_matrix_, rescaled for a
                StandardScaler-type transform (or none); faster, but an error for other
                estimators or transforms.
    Returns, for a single X column, what df.vectors_to_cubes returns (a cube for one Y
    variable, a dict of cubes by name for several); for several X columns, a list of those,
    one per X column."""
    df = getattr(ce, "dataframe", None)
    if df is None or not hasattr(df, "vectors_to_cubes"):
        raise ValueError("ce must be fitted on a GriddedDataFrame built with from_cubes")
    names = df._names()
    listX = [(df._var_index(v), lag) for v, lag in ce.listX]
    listY = [(df._var_index(v), lag) for v, lag in ce.listY]
    lengths_x = [int(df.vector_lengths[v]) for v, lag in listX]
    n_x = sum(lengths_x)
    if method == "predict":
        n_s = sum(int(df.vector_lengths[df._var_index(v)]) for v, lag in ce.listS)
        effects = _effects_by_prediction(ce, n_x, n_s)
    elif method == "matrix":
        effects = _effects_from_matrix(ce, n_x, sum(int(df.vector_lengths[v]) for v, lag in listY))
    else:
        raise ValueError(f"method must be 'predict' or 'matrix', not {method!r}")
    def per_unit(y_units, x_units):
        # Units of Y per unit of X, written with the variables' own unit names (e.g. K / hPa,
        # (m s-1) / hPa); unknown if either is.
        # Inputs:
        #   y_units, x_units: cf_units Units of a Y and an X variable.
        from cf_units import Unit
        if y_units.is_unknown() or x_units.is_unknown():
            return Unit("unknown")
        word = lambda u: str(u) if str(u).replace("-", "").replace("_", "").isalnum() else f"({u})"
        return Unit(f"{word(y_units)} / {word(x_units)}")

    columns = df.make_vector_node_dict(lengths_x, include_lag=False)   # X columns by X entry
    out = []
    for i, (vx, lag_x) in enumerate(listX):
        x_units = df.templates[vx].units
        for k, j in enumerate(np.arange(n_x)[columns[i]]):
            x_name = names[vx] if lengths_x[i] == 1 else f"{names[vx]} column {k}"
            units = [per_unit(df.templates[vy].units, x_units) for vy, lag in listY]
            labels = [f"change of {names[vy]} per unit of {x_name}" for vy, lag in listY]
            out.append(df.vectors_to_cubes(listY, effects[j], units=units, name=labels))
    return out[0] if n_x == 1 else out


def pooled_alpha_rank(estimators):
    """One (alpha, rank) for several fits of the same setup (e.g. the chunks of one record
    length and resolution): the pair with the smallest CV error summed over all of them.

    `estimators` are fitted PartialOutLowRank objects, e.g. ce.model.fit_results['model'] of
    each chunk. They must have been tuned over the same candidate alphas and ranks. Refit
    each chunk with PartialOutLowRank(alpha=alpha, rank=rank) to use the pooled choice.
    Returns (alpha, rank, summed_scores).

    Input:
        estimators: iterable of fitted PartialOutLowRank objects (see above)."""
    estimators = list(estimators)
    if any(e.cv_scores_ is None for e in estimators):
        raise ValueError("every estimator must have tuned alpha and/or rank (cv_scores_ is None)")
    a0, r0 = estimators[0].cv_alphas_, estimators[0].cv_ranks_
    for e in estimators[1:]:
        if not (np.array_equal(e.cv_alphas_, a0) and np.array_equal(e.cv_ranks_, r0)):
            raise ValueError("the estimators were tuned over different candidate alphas or ranks")
    S = sum(e.cv_scores_ for e in estimators)
    i, j = np.unravel_index(np.argmin(S), S.shape)
    return float(a0[i]), int(r0[j]), S
