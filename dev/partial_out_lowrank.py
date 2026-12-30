"""Partialling-out (double-ML style) reduced-rank ridge for tigramite CausalEffects.

A rank-constrained effect step after partialling out the adjustment set, with the number of
X columns read automatically from the array tigramite builds, and these choices:
  * no internal standardization: the data are used exactly as tigramite passes them, i.e. after
    your data_transform (e.g. StandardTotalVarianceScaler) and nothing else;
  * empty adjustment sets are allowed (the effect step then runs on centered X and Y);
  * the rank can be tuned by blocked CV or fixed by you; the same for the effect-step alpha;
  * the alpha of the two adjustment regressions is tuned by blocked CV or by leave-one-out;
  * all ridge fits go through one SVD per data split, so the cost stays manageable when the
    number of gridpoints is much larger than the number of years;
  * optionally, the effect weights of a gridded X are kept smooth in space by a roughness
    penalty on differences between neighboring gridpoints, with its length scale tuned by the
    same blocked CV as alpha and rank (see fit_total_effect_lowrank, smoothness='grid'); by
    default the largest length whose CV score is not clearly worse than the best is chosen
    (see "Choosing the length" below).

Usage
-----
    from partial_out_lowrank import PartialOutLowRank, fit_total_effect_lowrank

    ce = CausalEffects(graph, graph_type='stationary_dag', X=[(2, 0)], Y=[(3, 0)])
    fit_total_effect_lowrank(ce, tdf, data_transform=dt)                          # rank tuned
    fit_total_effect_lowrank(ce, tdf, data_transform=dt,
                             estimator=PartialOutLowRank(rank=2))                 # rank fixed
    fit_total_effect_lowrank(ce, tdf, data_transform=dt, smoothness='grid')       # smooth weights
    fit_total_effect_lowrank(ce, tdf, data_transform=dt, smoothness='grid',
                             length_anchor=125)                                   # same candidate
                                                                                  # lengths on any grid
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

With a roughness matrix R (n_x, n_x), the ridge penalty alpha * |b|^2 on each column b of B
becomes alpha * b' (I + length^2 R)^p b, with p = smoothness_order. grid_roughness builds R for
a gridded X so that, for p = 1, the penalty is alpha times a constant times a discretization of
integral of (rho^2 + length^2 |grad rho|^2) dA, where rho is the effect per unit of X per unit
of (ocean) area and length is in km (p = 2: the second-order version, (I + length^2 R)^2).
This is ridge plus a graph-Laplacian penalty (GraphNet without its L1 term: Grosenick et al. 2013,
doi:10.1016/j.neuroimage.2012.12.062), with the lumped mass and stiffness matrices of Lindgren,
Rue and Lindstrom 2011 (doi:10.1111/j.1467-9868.2011.00777.x): p = 1 and p = 2 are their
precision matrices for SPDE order 1 and 2 with kappa = 1 / length (Matern smoothness 0 and 1 in
two dimensions). It is fitted as ordinary ridge on X @ Q diag(f), with R = Q diag(lam) Q' and
f = (1 + length^2 lam)^(-p/2), so length = 0 is exactly the fit without smoothing.

Choosing the length
-------------------
The CV score measures how well Y is predicted for the observed variability of X, and it barely
depends on structure of the weights at scales where X varies little, so several lengths often
score almost the same. With length_rule='paired' (the default) the largest length is taken
whose score is within one standard error of the best score, where the standard error is that of
the paired difference between the two lengths' per-sample CV losses (the difference-based form
of the modified one-standard-error rule: Yates et al. 2023, doi:10.1002/ecm.1557, eq. 9; rule
introduced by Yates, Richards and Brook 2021, doi:10.1002/ecy.3475; the original rule, Breiman
et al. 1984, uses the standard error of the best score alone, which ignores that all lengths are
scored on the same samples, and tends to choose too much regularization). The samples are in time order and
neighboring ones are correlated, so the standard error is computed from the means of consecutive
batches of samples (batch means; se_batch_size, default round(sqrt(n))). Alpha and rank are then
the best ones at the chosen length. length_rule='min' takes the minimum CV score.

The candidate lengths that fit_total_effect_lowrank uses with smoothness='grid' are derived from
the grid (grid_lengths): 0, then a ladder that doubles at each step, from a quarter of the
median spacing of neighboring gridpoints (shorter lengths have little effect) up to the
region's shorter extent divided by 2 pi (the penalty damps a pattern of wavelength L by
(1 + (2 pi length / L)^2)^p, so at that length a full oscillation across the region is damped
by 2^p). length_anchor puts the ladder through a given value, so that grids of different
resolution share their candidate values; max_length replaces the upper end.
"""

import warnings
import numpy as np
from copy import deepcopy
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import KFold

__all__ = ["PartialOutLowRank", "fit_total_effect_lowrank", "effect_to_cubes", "pooled_alpha_rank",
           "grid_roughness", "grid_lengths"]

DEFAULT_ALPHAS = np.logspace(-3, 5, 33)
DEFAULT_LENGTHS = [0.0, 125.0, 250.0, 500.0, 1000.0, 2000.0]   # km; used when a roughness matrix
                                                               # is given without a grid (meaningful
                                                               # only for an R in 1/km^2, see roughness)
EARTH_RADIUS_KM = 6371.0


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


def _rank_losses(path, P, target, s_w, alphas, ranks):
    """Per-sample CV losses of the reduced-rank ridge on held-out rows, for every candidate
    alpha and rank: the squared error of each row, averaged over the (weighted) Y columns.
    Equal to projecting the ridge predictions onto the leading right singular vectors of the
    weighted fitted values, but those vectors come from the small (r, r) Gram matrix of the
    ridge path, and the largest rank (all directions with a nonzero singular value, i.e.
    plain ridge) needs no projection.

    Inputs:
        path: _RidgePath of the training rows (predictors, targets).
        P: held-out predictor rows projected by path.project (n_te, r).
        target: held-out targets, centered by path.mY and multiplied by s_w (n_te, n_y).
        s_w: square roots of the normalized Y-column weights (n_y,).
        alphas, ranks: candidate effect-step alphas and ranks.
    Returns an array (len(alphas), len(ranks), n_te)."""
    UtYw = path.UtY * s_w                                       # (r, n_y)
    K = UtYw @ UtYw.T                                           # (r, r) Gram matrix of the rows
    n_y = UtYw.shape[1]
    tt = (target ** 2).sum(axis=1)                              # squared size of each held-out row
    s2 = path.s ** 2
    out = np.empty((len(alphas), len(ranks), target.shape[0]))
    for i, a in enumerate(alphas):
        g = s2 / (s2 + a)                                       # fitted values = U diag(g) UtYw
        ev, u = np.linalg.eigh(g[:, None] * K * g[None, :])
        ev, u = ev[::-1], u[:, ::-1]                            # largest first
        m = int(np.sum(ev > ev[0] * 1e-12)) if ev.size and ev[0] > 0 else 0   # nonzero directions
        pred_c = (path.predict_proj(P, a) - path.mY) * s_w      # weighted, centered predictions
        full = ((target - pred_c) ** 2).sum(axis=1)             # loss at rank >= m: plain ridge
        part = [k for k in ranks if k < m]
        if part:
            kk = max(part)
            V = (u[:, :kk].T * g) @ UtYw / np.sqrt(ev[:kk])[:, None]   # leading right singular vectors
            Ap, Tp = pred_c @ V.T, target @ V.T                 # coordinates along them
            cum = np.cumsum(Ap ** 2 - 2 * Ap * Tp, axis=1)      # |t - proj_k(p)|^2 - |t|^2 for k = 1..kk
        for j, k in enumerate(ranks):
            out[i, j] = tt + cum[:, k - 1] if k < m else full
    return out / n_y


def _choose_length(lengths, losses_best, rule, batch_size):
    """The chosen length (see "Choosing the length" in the module docstring).

    Inputs:
        lengths: the candidate lengths (L,), or [None] without roughness.
        losses_best: per-sample CV losses of each length at its best alpha and rank (L, n),
            in time order, scaled so that their mean is the length's CV score.
        rule: 'paired' (largest length within one standard error of the paired difference
            from the best) or 'min' (lowest score).
        batch_size: consecutive samples per batch for the standard error; None:
            round(sqrt(n)).
    Returns (index of the chosen length, each length's score (L,), standard error of each
    length's difference from the best (L,))."""
    scores = losses_best.mean(axis=1)
    best = int(np.argmin(scores))
    L, n = losses_best.shape
    se = np.zeros(L)
    if L == 1:
        return best, scores, se
    b = int(round(np.sqrt(n))) if batch_size is None else int(batch_size)
    n_batches = n // b if b >= 1 else 0
    if n_batches < 2:
        raise ValueError(f"se_batch_size={batch_size} leaves fewer than 2 batches of {n} samples")
    for h in range(L):
        d = losses_best[h] - losses_best[best]                  # paired differences, per sample
        means = np.array([x.mean() for x in np.array_split(d, n_batches)])
        se[h] = means.std(ddof=1) / np.sqrt(n_batches)
    if rule == "min":
        return best, scores, se
    ok = np.flatnonzero(scores - scores[best] <= se)            # not clearly worse than the best
    return int(ok[np.argmax(np.asarray(lengths, float)[ok])]), scores, se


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
    roughness : (n_x, n_x) symmetric positive semi-definite matrix (dense or scipy.sparse) or None
        Roughness penalty R of the effect weights, in the units of the X columns the estimator
        sees (see the module docstring). Leave None and use fit_total_effect_lowrank with
        smoothness='grid', which builds it with grid_roughness. None: no smoothing (plain
        ridge, as before). The penalty adds length^2 R to the identity, so R is in units of
        1 / length^2 and fixes the unit of the lengths: grid_roughness's R is in 1/km^2
        (lengths in km); a graph Laplacian with unit edge weights gives lengths in grid steps;
        multiplying R by c divides every length by sqrt(c). A matrix passed here directly must
        be built for the columns the estimator actually sees, i.e. after the data_transform
        (grid_roughness's R assumes StandardTotalVarianceScaler's scaling c / sqrt(column
        weight)); it is not checked against the transform. Only the matrix that
        fit_total_effect_lowrank builds with smoothness='grid' is checked (on the fitted X
        transform), because the estimator itself sees neither the dataframe nor the transform.
    lengths : list of float or None
        Candidate length scales (in the unit that roughness fixes: km for grid_roughness's R)
        when length is None and roughness is given; 0 means no smoothing. None: DEFAULT_LENGTHS,
        which are km and therefore suit only an R in 1/km^2 like grid_roughness's; for another
        R, pass lengths in its unit (fit_total_effect_lowrank with smoothness='grid' sets them
        from the grid with grid_lengths instead).
    length : float or None
        None: chosen by blocked CV from `lengths`. float: fixed (e.g. the length_ of an earlier
        fit, to bootstrap with fixed hyperparameters).
    smoothness_order : {1, 2}
        p in the penalty b' (I + length^2 R)^p b: 1 penalizes squared gradients; 2 is the
        second-order (Matern smoothness 1) version, which penalizes roughness more strongly.
    length_rule : {'paired', 'min'}
        How the length is chosen from `lengths` (see "Choosing the length" in the module
        docstring). 'paired': the largest length whose CV score is within one standard error
        of the best, the standard error being that of the paired per-sample differences.
        'min': the length with the lowest CV score.
    se_batch_size : int or None
        Number of consecutive samples averaged together for that standard error (batch
        means). None: round(sqrt(n_samples)).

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
    length_        : chosen (or fixed) length scale; None without roughness.
    cv_scores_     : CV error grid (len(alphas), len(ranks)) when anything was tuned; with
                     roughness, (len(lengths), len(alphas), len(ranks)).
    cv_alphas_, cv_ranks_ : the candidate alphas and ranks that label the rows and columns of
                     cv_scores_ (used by pooled_alpha_rank).
    cv_lengths_    : the candidate lengths that label the first axis of cv_scores_ (None
                     without roughness).
    cv_length_scores_ : (len(lengths),) each length's best CV score (over alpha and rank);
                     None without roughness or without tuning.
    cv_length_se_  : (len(lengths),) standard error of each length's score difference from
                     the best length (0 for the best); None as cv_length_scores_.
    nuisance_alpha_y_, nuisance_alpha_x_ : alphas of E[Y|W] and E[X|W] (None if W is empty).
    """

    # Defaults are None, not arrays: sklearn's printing (e.g. displaying the estimator in a
    # notebook) compares each default with a placeholder, which fails for a numpy array.
    def __init__(self, n_x=None, rank=None, ranks=None, alpha=None, alphas=None,
                 nuisance_alphas=None, nuisance_alpha_y=None, nuisance_alpha_x=None,
                 nuisance_cv="blocked", n_splits=5, y_weights=None, roughness=None, lengths=None,
                 length=None, smoothness_order=2, length_rule="paired", se_batch_size=None):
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
        self.roughness = roughness
        self.lengths = lengths
        self.length = length
        self.smoothness_order = smoothness_order
        self.length_rule = length_rule
        self.se_batch_size = se_batch_size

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

    def _smoothing_basis(self):
        """Eigenvectors Q and non-negative eigenvalues lam of the roughness matrix, and the
        candidate lengths; (None, None, [None]) without roughness."""
        if self.roughness is None:
            if self.length is not None or self.lengths is not None:
                raise ValueError("length or lengths is set but roughness is None; use "
                                 "fit_total_effect_lowrank(..., smoothness='grid') or pass roughness")
            return None, None, [None]
        R = self.roughness.toarray() if hasattr(self.roughness, "toarray") else np.asarray(self.roughness, float)
        if R.shape != (self.n_x, self.n_x):
            raise ValueError(f"roughness has shape {R.shape}, but X has {self.n_x} columns")
        if not np.allclose(R, R.T, rtol=0, atol=1e-10 * max(np.abs(R).max(), 1e-300)):
            raise ValueError("roughness must be symmetric")
        lam, Q = np.linalg.eigh(R)
        if lam.min() < -1e-8 * max(lam.max(), 1e-300):
            raise ValueError("roughness must be positive semi-definite")
        lam = np.clip(lam, 0.0, None)                           # rounding below 0
        if self.smoothness_order not in (1, 2):
            raise ValueError("smoothness_order must be 1 or 2")
        if self.length is not None:
            lengths = [float(self.length)]
        else:
            lengths = [float(l) for l in (DEFAULT_LENGTHS if self.lengths is None else self.lengths)]
        if not lengths or min(lengths) < 0:
            raise ValueError("lengths must be a non-empty list of values >= 0")
        return Q, lam, lengths

    def _length_factors(self, lam, length):
        """Column factors f = (1 + length^2 lam)^(-p/2) of X @ Q for one length scale.

        Inputs:
            lam: eigenvalues of the roughness matrix (n_x,).
            length: the length scale."""
        return (1.0 + length ** 2 * lam) ** (-self.smoothness_order / 2.0)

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

        # Smoothing: ridge on RX @ Q diag(f) is ridge on RX with the penalty b' (I + l^2 R)^p b
        # (Q rotates, f rescales; ridge does not change under the rotation, so the CV works in
        # the rotated coordinates). Without roughness, design(None) is RX itself.
        Q, lam, lengths = self._smoothing_basis()
        RXq = None if Q is None else RX @ Q

        def design(l):
            # The effect-step predictors for length scale l (None: no smoothing).
            # Input:
            #   l: the length scale, or None.
            return RX if l is None else RXq * self._length_factors(lam, l)

        # ---- tune (length, alpha, rank) of the effect step by blocked CV on the residuals ---
        if self.length_rule not in ("paired", "min"):
            raise ValueError(f"length_rule must be 'paired' or 'min', not {self.length_rule!r}")
        self.cv_scores_ = self.cv_length_scores_ = self.cv_length_se_ = None
        self.cv_alphas_, self.cv_ranks_ = np.array(alphas), np.array(ranks)
        self.cv_lengths_ = None if Q is None else np.array(lengths)
        if len(alphas) > 1 or len(ranks) > 1 or len(lengths) > 1:
            scores = np.zeros((len(lengths), len(alphas), len(ranks)))
            losses = np.zeros((len(lengths), len(alphas), len(ranks), n))   # per-sample CV losses
            for tr, te in _blocked_folds(n, self.n_splits):
                for h, l in enumerate(lengths):
                    A = design(l)
                    path = _RidgePath(A[tr], RY[tr])
                    P = path.project(A[te])
                    target = (RY[te] - path.mY) * s_w                       # weighted, centered
                    lt = _rank_losses(path, P, target, s_w, alphas, ranks)  # (alphas, ranks, n_te)
                    scores[h] += lt.mean(axis=2) / self.n_splits
                    losses[h][..., te] = lt * (n / (self.n_splits * len(te)))   # mean over samples = score
            self.cv_scores_ = scores if Q is not None else scores[0]
            best_ij = [np.unravel_index(np.argmin(scores[h]), scores[h].shape) for h in range(len(lengths))]
            losses_best = np.array([losses[h, i, j] for h, (i, j) in enumerate(best_ij)])
            h, length_scores, length_se = _choose_length(lengths, losses_best, self.length_rule,
                                                         self.se_batch_size)
            if Q is not None:
                self.cv_length_scores_, self.cv_length_se_ = length_scores, length_se
            i, j = best_ij[h]
            self.length_, self.alpha_, self.rank_ = lengths[h], alphas[i], ranks[j]
        else:
            self.length_, self.alpha_, self.rank_ = lengths[0], alphas[0], ranks[0]

        # ---- final effect step on all residuals --------------------------------------------
        path = _RidgePath(design(self.length_), RY)
        _, sv, Vt = np.linalg.svd(path.fitted_centred(self.alpha_) * s_w, full_matrices=False)
        k = min(self.rank_, Vt.shape[0])
        Vk = Vt[:k]
        M = (path.shrink(self.alpha_)[:, None] * path.UtY) * s_w @ Vk.T        # (r, k)
        maps = path.Vt.T @ M                                                   # (n_x, k), in design units
        if Q is None:
            self.x_maps_ = maps
        else:                                                                  # back to the X columns
            self.x_maps_ = Q @ (self._length_factors(lam, self.length_)[:, None] * maps)
        self.y_patterns_ = Vk / s_w                                            # (k, n_y)
        self.channel_strengths_ = sv[:k]
        self.residual_offset_ = path.mY - RX.mean(0) @ self.x_maps_ @ self.y_patterns_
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


def _great_circle_km(lat1, lon1, lat2, lon2):
    """Great-circle distance (km) on a sphere of radius EARTH_RADIUS_KM (haversine formula).

    Inputs: latitudes and longitudes of the two points, in degrees (arrays of the same shape)."""
    la1, lo1, la2, lo2 = (np.deg2rad(x) for x in (lat1, lon1, lat2, lon2))
    hav = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(hav, 0, 1)))


def _wrap_axis(grid):
    """The index axis (0 or 1) along which a rectilinear grid's longitude goes once around the
    globe, so that its first and last gridpoints are neighbors; None otherwise.

    Input:
        grid: a 2-D Grid (rectilinear or rotated)."""
    if grid.kind != "rectilinear":
        return None
    LAT, LON = grid.lat.reshape(grid.shape), np.mod(grid.lon.reshape(grid.shape), 360.0)
    for ax in (0, 1):
        other = 1 - ax
        if np.allclose(np.diff(LAT, axis=ax), 0) and grid.shape[ax] > 2:   # longitude varies along ax
            lon1 = np.sort(np.unique(np.round(np.take(LON, 0, axis=other), 6)))
            step = np.median(np.diff(lon1))
            if abs(lon1.size * step - 360.0) < 0.5 * step:
                return ax
    return None


def _grid_2d(dataframe, var, purpose):
    """The Grid of a gridded variable, checked to be a 2-D rectilinear or rotated-pole grid.

    Inputs:
        dataframe: a GriddedDataFrame.
        var: the variable's index in the dataframe.
        purpose: the calling function's name, for the error message."""
    grid = dataframe.grids[var]
    if grid.kind not in ("rectilinear", "rotated") or len(grid.shape) != 2:
        # TODO (general): curvilinear (e.g. tripolar) and unstructured grids need their own
        # neighbor rules (fold, wrap, shared cell corners)
        raise NotImplementedError(f"{purpose} handles rectilinear and rotated-pole 2-D grids, "
                                  f"not kind={grid.kind!r} with shape {grid.shape}")
    return grid


def grid_roughness(dataframe, var):
    """Roughness matrix R (sparse, n_cols x n_cols) of a gridded variable's columns, for
    PartialOutLowRank's roughness: b' R b = sum over pairs of neighboring gridpoints of
    w_pair * (b_i / sqrt(w_i) - b_j / sqrt(w_j))^2 / d_ij^2, where b are the coefficients of the
    scaled columns, w the column weights normalized to mean 1 (as StandardTotalVarianceScaler
    normalizes them), w_pair = (w_i + w_j) / 2 and d_ij the great-circle distance (km) between
    the two gridpoints. With StandardTotalVarianceScaler's scale c / sqrt(w), b / sqrt(w) is
    proportional to the effect per unit of X per unit of (ocean) area, so b' R b is a
    discretized integral of its squared gradient, comparable with the ridge term |b|^2 (see the
    module docstring); w_pair / d^2 is the lumped finite-element (stiffness) weight of the
    Laplacian on a rectangular cell.

    Neighbors are gridpoints next to each other along either index of a rectilinear or
    rotated-pole grid, among the variable's columns: dropped gridpoints (land, masked) break
    the link, and merged copies (e.g. a repeated longitude) count as their column. Longitude
    wraps around only on a global rectilinear grid. A variable at a single point (grid kind
    'point', e.g. an area-mean index with its position) or a single-column variable without a
    grid has no neighbors, so its R is zero.

    Inputs:
        dataframe: a GriddedDataFrame.
        var: the variable, by index or by name.
    Returns a scipy.sparse.csr_matrix."""
    from scipy import sparse
    v = dataframe._var_index(var)
    n = len(dataframe.column_weights(v))
    if v not in dataframe.grids.keys():                         # not gridded
        if n == 1:                                              # a single column (an index): no neighbors
            return sparse.csr_matrix((1, 1))
        raise ValueError(f"variable {var!r} is not gridded and has {n} columns, so its neighbors are "
                         "unknown; pass PartialOutLowRank(roughness=...) instead")
    if dataframe.grids[v].kind == "point":                      # a single gridpoint: no neighbors
        return sparse.csr_matrix((n, n))
    grid = _grid_2d(dataframe, v, "grid_roughness")
    n_full = grid.n_full
    col = np.full(n_full, -1)                                   # column of each gridpoint (-1: dropped)
    col[grid.kept] = np.arange(int(grid.kept.sum()))
    col[grid.valid] = col[grid.source[grid.valid]]              # copies count as their column
    idx = np.arange(n_full).reshape(grid.shape)
    pairs = [(idx[1:, :].ravel(), idx[:-1, :].ravel()), (idx[:, 1:].ravel(), idx[:, :-1].ravel())]
    ax = _wrap_axis(grid)
    if ax is not None:                                          # wrap a global longitude axis
        first, last = np.take(idx, 0, axis=ax).ravel(), np.take(idx, -1, axis=ax).ravel()
        pairs.append((first, last))
    a = np.concatenate([p[0] for p in pairs])
    b = np.concatenate([p[1] for p in pairs])
    ca, cb = col[a], col[b]
    ok = (ca >= 0) & (cb >= 0) & (ca != cb)
    a, b, ca, cb = a[ok], b[ok], ca[ok], cb[ok]
    lo_, hi_ = np.minimum(ca, cb), np.maximum(ca, cb)           # one edge per pair of columns
    _, first = np.unique(lo_ * (col.max() + 1) + hi_, return_index=True)
    a, b, ca, cb = a[first], b[first], ca[first], cb[first]
    d = _great_circle_km(grid.lat[a], grid.lon[a], grid.lat[b], grid.lon[b])   # km
    if np.any(d <= 0):
        raise ValueError("two neighboring gridpoints have the same position")
    w = np.asarray(dataframe.column_weights(var), float)
    w = w / w.mean()
    g = 0.5 * (w[ca] + w[cb]) / d ** 2                          # edge weight w_pair / d^2
    n = w.size
    G = sparse.coo_matrix((np.concatenate([g, g, -g, -g]),
                           (np.concatenate([ca, cb, ca, cb]), np.concatenate([ca, cb, cb, ca]))),
                          shape=(n, n)).tocsr()                 # graph Laplacian, in density units
    s = sparse.diags(1.0 / np.sqrt(w))
    return (s @ G @ s).tocsr()                                  # in units of the scaled columns


def grid_lengths(dataframe, var, length_anchor=None, max_length=None):
    """Candidate length scales (km) for a gridded variable's roughness penalty: 0, then a
    ladder that doubles at each step, from a quarter of the median distance between
    neighboring gridpoints (shorter lengths have little effect on the grid) up to the
    region's shorter extent divided by 2 pi (see "Choosing the length" in the module
    docstring).

    Inputs:
        dataframe: a GriddedDataFrame.
        var: the variable, by index or by name; a 2-D rectilinear or rotated-pole grid.
        length_anchor: a value the ladder passes through (km), so that grids of different
            resolution share their candidate values (e.g. 125: ..., 31.25, 62.5, 125, 250,
            ...). None: the lower end itself.
        max_length: the upper end (km). None: the region's shorter extent / (2 pi), the
            extent along each grid index being the median length of the grid lines (masked
            gridpoints included, so it is the extent of the region, not of the valid cells).
    Returns a list of floats starting with 0."""
    v = dataframe._var_index(var)
    if v not in dataframe.grids.keys() or dataframe.grids[v].kind == "point":
        raise ValueError(f"variable {var!r} has no neighboring gridpoints, so it has no length scales")
    grid = _grid_2d(dataframe, v, "grid_lengths")
    LAT, LON = grid.lat.reshape(grid.shape), grid.lon.reshape(grid.shape)
    kept = np.asarray(grid.kept, bool).reshape(grid.shape)
    steps, extents = [], []
    for ax in (0, 1):
        a = [slice(None), slice(None)]; a[ax] = slice(1, None)
        b = [slice(None), slice(None)]; b[ax] = slice(None, -1)
        a, b = tuple(a), tuple(b)
        d = _great_circle_km(LAT[a], LON[a], LAT[b], LON[b])   # neighbor distances along ax
        line = d.sum(axis=ax)                                   # length of each grid line along ax
        if _wrap_axis(grid) == ax:                              # around the globe: add the closing step
            first, last = np.take(np.arange(grid.n_full).reshape(grid.shape), 0, axis=ax), \
                          np.take(np.arange(grid.n_full).reshape(grid.shape), -1, axis=ax)
            line = line + _great_circle_km(grid.lat[first], grid.lon[first], grid.lat[last], grid.lon[last])
        extents.append(np.median(line))
        both = kept[a] & kept[b]                                # links between valid gridpoints
        steps.append(d[both & (d > 0)])
    steps = np.concatenate(steps)
    if steps.size == 0:
        raise ValueError(f"variable {var!r} has no neighboring valid gridpoints")
    low = np.median(steps) / 4.0
    high = min(extents) / (2 * np.pi) if max_length is None else float(max_length)
    anchor = low if length_anchor is None else float(length_anchor)
    if anchor <= 0 or high <= 0:
        raise ValueError("length_anchor and max_length must be positive")
    k0 = int(np.ceil(np.log2(low / anchor) - 1e-9))
    k1 = int(np.floor(np.log2(high / anchor) + 1e-9))
    ladder = [anchor * 2.0 ** k for k in range(k0, k1 + 1)]
    if not ladder:
        warnings.warn(f"no candidate length between {low:.3g} km (a quarter of the grid spacing) and "
                      f"{high:.3g} km: the fit will not be smoothed")
    return [0.0] + ladder


def _check_scaled_by_weight(ce, dataframe):
    """Raise unless the fitted data_transform of the (single) X variable scales each column as
    c / sqrt(w) with w the column weights, as StandardTotalVarianceScaler with feature_weight
    does: grid_roughness's matrix relies on it (see its docstring).

    Inputs:
        ce: a CausalEffects fitted by fit_total_effect (the first pass, with _ColumnProbe).
        dataframe: the GriddedDataFrame it was fitted on."""
    var, lag = ce.listX[0]
    fitted = ce.model.fit_results["fitted_data_transform"]
    T = fitted.get((var, lag)) if isinstance(fitted, dict) else None   # None: no per-variable transform
    if T is None or getattr(T, "scale_", None) is None:
        raise ValueError("smoothness='grid' needs a per-variable data_transform with a per-column scale_ "
                         "(StandardTotalVarianceScaler, transform_by_vector=True)")
    w = np.asarray(dataframe.column_weights(var), float)
    r = np.asarray(T.scale_, float) * np.sqrt(w / w.mean())
    if r.shape != w.shape or not np.allclose(r, r[0], rtol=1e-6, atol=0):
        raise ValueError("smoothness='grid' needs the X columns scaled as c / sqrt(column weight) (as "
                         "StandardTotalVarianceScaler does with the dataframe's weights); this data_transform "
                         "scales them otherwise, so the roughness penalty would not match the ridge term")


def fit_total_effect_lowrank(ce, dataframe, estimator=None, data_transform=None, smoothness=None,
                             length_anchor=None, max_length=None, **kwargs):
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
        smoothness: None (default): the estimator's roughness as it is (None: no smoothing).
            'grid': keep the effect weights smooth in space, with the roughness matrix built
            from the X variable's grid by grid_roughness and the length scale (km) tuned by CV
            from the estimator's lengths (default: grid_lengths); needs one gridded X variable
            on a GriddedDataFrame, a causal path from X to Y, and a data_transform that scales
            X as StandardTotalVarianceScaler does (checked on the fitted transform, unless every
            candidate length is 0). An X variable without neighboring gridpoints (e.g. an index
            at a single point) has a zero roughness matrix, so every length gives the same fit:
            it is fitted without smoothing (length_ None), with a warning.
        length_anchor, max_length: with smoothness='grid' and neither lengths nor length set
            on the estimator, passed to grid_lengths to build the candidate lengths (km).
            None: grid_lengths's defaults.
        **kwargs: further arguments of fit_total_effect (adjustment_set, mask_type, ...).
    Returns ce."""
    est = PartialOutLowRank() if estimator is None else deepcopy(estimator)
    ce.fit_total_effect(dataframe=dataframe, estimator=_ColumnProbe(), data_transform=data_transform, **kwargs)
    n_x = _count_leading_columns(ce)
    est.set_params(n_x=n_x)
    if smoothness != "grid" and (length_anchor is not None or max_length is not None):
        raise ValueError("length_anchor and max_length need smoothness='grid'")
    if smoothness == "grid":
        if not ce.model.X_as_predictor:
            raise ValueError("smoothness='grid' needs a causal path from X to Y (X is not a predictor here)")
        if len(ce.listX) != 1:
            # TODO (general): several X variables (one block of R per gridded variable)
            raise NotImplementedError("smoothness='grid' handles one X variable")
        R = grid_roughness(dataframe, ce.listX[0][0])
        if R.shape[0] != n_x:
            raise RuntimeError(f"the X variable has {R.shape[0]} columns but tigramite passes {n_x}")
        if R.count_nonzero() == 0:                              # no neighbors: R = 0, all lengths equal
            warnings.warn("smoothness='grid': the X variable has no neighboring gridpoints (e.g. an index), "
                          "so smoothing has no effect; fitting without it (length_ is None)")
            est.set_params(roughness=None, lengths=None, length=None)
        else:
            if est.lengths is None and est.length is None:     # candidates from the grid
                est.set_params(lengths=grid_lengths(dataframe, ce.listX[0][0], length_anchor, max_length))
            elif length_anchor is not None or max_length is not None:
                raise ValueError("length_anchor and max_length build the candidate lengths; they "
                                 "cannot be combined with the estimator's lengths or length")
            if est.length is not None:
                candidates = [est.length]
            else:
                candidates = DEFAULT_LENGTHS if est.lengths is None else est.lengths
            if any(float(l) != 0 for l in candidates):          # length 0 is plain ridge: any scaler works
                _check_scaled_by_weight(ce, dataframe)
            est.set_params(roughness=R)
    elif smoothness is not None:
        raise ValueError(f"smoothness must be None or 'grid', not {smoothness!r}")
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
    if any(e.cv_scores_.ndim != 2 for e in estimators):
        # TODO (general): pool (length, alpha, rank) for fits with a roughness penalty
        raise NotImplementedError("pooled_alpha_rank does not handle fits with a roughness penalty yet")
    a0, r0 = estimators[0].cv_alphas_, estimators[0].cv_ranks_
    for e in estimators[1:]:
        if not (np.array_equal(e.cv_alphas_, a0) and np.array_equal(e.cv_ranks_, r0)):
            raise ValueError("the estimators were tuned over different candidate alphas or ranks")
    S = sum(e.cv_scores_ for e in estimators)
    i, j = np.unravel_index(np.argmin(S), S.shape)
    return float(a0[i]), int(r0[j]), S
