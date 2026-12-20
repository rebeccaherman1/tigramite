"""PartialOutLowRank on its own (no tigramite): it agrees exactly with a naive implementation,
its prediction cache gives the uncached result, its alpha tuning matches sklearn's RidgeCV, it
works with an empty adjustment set, it refuses a zero y_weight, and it keeps fixed alphas of
the adjustment regressions. Each check prints OK or FAIL."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
import sys, warnings, time
warnings.filterwarnings('ignore')

import numpy as np
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import KFold
from partial_out_lowrank import PartialOutLowRank, fit_total_effect_lowrank, _tune_alpha_per_block

ok = lambda c: "OK " if c else "FAIL"
rng = np.random.default_rng(0)
n, pw, px, py = 240, 40, 12, 9
W = rng.normal(size=(n, pw))
Xb = W[:, :px] * 0.6 + rng.normal(size=(n, px))
Btrue = rng.normal(size=(px, 2)) @ rng.normal(size=(2, py)) * 0.3
Y = Xb @ Btrue + W[:, :py] * 0.4 + rng.normal(size=(n, py))
A = np.column_stack([Xb, W])
wts = np.cos(np.linspace(0.3, 1.3, py))

# --- 1. exact agreement with a naive implementation (fixed alphas, fixed rank) ---------------
a_nu, a_fin, k = 7.0, 3.0, 2
est = PartialOutLowRank(n_x=px, rank=k, alpha=a_fin, nuisance_alphas=[a_nu], y_weights=wts).fit(A, Y)
RY, RX = np.empty_like(Y), np.empty_like(Xb)
for tr, te in KFold(5, shuffle=False).split(A):
    RY[te] = Y[te] - Ridge(alpha=a_nu).fit(W[tr], Y[tr]).predict(W[te])
    RX[te] = Xb[te] - Ridge(alpha=a_nu).fit(W[tr], Xb[tr]).predict(W[te])
mrx, mry = RX.mean(0), RY.mean(0)
G = (RX - mrx).T @ (RX - mrx) + a_fin * np.eye(px)
B = np.linalg.solve(G, (RX - mrx).T @ (RY - mry))
s = np.sqrt(wts / wts.mean())
_, _, Vt = np.linalg.svd(((RX - mrx) @ B) * s, full_matrices=False)
Bk = (B * s) @ Vt[:k].T @ Vt[:k] / s
off = mry - mrx @ Bk
my_full, mx_full = Ridge(alpha=a_nu).fit(W, Y), Ridge(alpha=a_nu).fit(W, Xb)
Anew = np.column_stack([rng.normal(size=(30, px)), W[:30] + 0.1])
pred_ref = my_full.predict(Anew[:, px:]) + (Anew[:, :px] - mx_full.predict(Anew[:, px:])) @ Bk + off
print(ok(np.allclose(est.effect_matrix_, Bk)), "effect matrix equals naive reference   max diff",
      f"{np.abs(est.effect_matrix_ - Bk).max():.1e}")
print(ok(np.allclose(est.predict(Anew), pred_ref)), "predictions equal naive reference      max diff",
      f"{np.abs(est.predict(Anew) - pred_ref).max():.1e}")
print(ok(np.allclose(est.x_maps_ @ est.y_patterns_, est.effect_matrix_)), "effect_matrix_ == x_maps_ @ y_patterns_")

# --- 2. prediction cache on the training W equals the uncached computation ------------------
est2 = PartialOutLowRank(n_x=px, rank=k).fit(A, Y)
p_cached = est2.predict(A)
est2._w_fingerprint = ((0,), None, None)                     # disable cache
print(ok(np.allclose(p_cached, est2.predict(A))), "cached and uncached predictions agree")

# --- 3. alpha tuning matches sklearn -----------------------------------------------------------
alphas = np.logspace(-3, 5, 33)
a_loo = _tune_alpha_per_block(W, Y, [np.arange(py)], alphas, "loo", 5, np.ones(py))[0]
a_skl = RidgeCV(alphas=alphas).fit(W, Y).alpha_
print(ok(np.isclose(a_loo, a_skl)), f"LOO alpha {a_loo:.4g} vs sklearn RidgeCV {a_skl:.4g}")
a_blk = _tune_alpha_per_block(W, Y, [np.arange(py)], alphas, "blocked", 5, np.ones(py))[0]
a_skb = RidgeCV(alphas=alphas, cv=KFold(5, shuffle=False), scoring="neg_mean_squared_error").fit(W, Y).alpha_  # sklearn scores R^2 by default
print(ok(np.isclose(a_blk, a_skb)), f"blocked alpha {a_blk:.4g} vs sklearn RidgeCV(KFold) {a_skb:.4g}")

# --- 4. empty adjustment set, tuned rank -------------------------------------------------------
e = PartialOutLowRank(n_x=px).fit(Xb, Y)
print(ok(np.isfinite(e.predict(Xb)).all()), f"empty adjustment set works; chosen rank {e.rank_}, alpha {e.alpha_:.3g}")

# --- 5. y_weights must be positive ------------------------------------------------------------
# a Y column of weight 0 cannot be predicted (the fit divides by sqrt(weight)): a clear error
w0 = np.ones(Y.shape[1]); w0[-1] = 0.0
try:
    PartialOutLowRank(n_x=px, rank=1, alpha=1.0, y_weights=w0).fit(Xb, Y); print("FAIL a zero y_weight was accepted")
except ValueError as err:
    print(ok("finite and positive" in str(err)), "a zero y_weight: clear error")

# --- 6. fixed alphas of the adjustment regressions ---------------------------------------------
# different fixed alphas for E[Y|W] and E[X|W] give the naive reference with those alphas
a_ny, a_nx = 7.0, 2.0
est6 = PartialOutLowRank(n_x=px, rank=k, alpha=a_fin, nuisance_alpha_y=a_ny, nuisance_alpha_x=a_nx,
                         y_weights=wts).fit(A, Y)
for tr, te in KFold(5, shuffle=False).split(A):
    RY[te] = Y[te] - Ridge(alpha=a_ny).fit(W[tr], Y[tr]).predict(W[te])
    RX[te] = Xb[te] - Ridge(alpha=a_nx).fit(W[tr], Xb[tr]).predict(W[te])
mrx, mry = RX.mean(0), RY.mean(0)
B = np.linalg.solve((RX - mrx).T @ (RX - mrx) + a_fin * np.eye(px), (RX - mrx).T @ (RY - mry))
_, _, Vt = np.linalg.svd(((RX - mrx) @ B) * s, full_matrices=False)
Bk6 = (B * s) @ Vt[:k].T @ Vt[:k] / s
print(ok(np.allclose(est6.effect_matrix_, Bk6) and (est6.nuisance_alpha_y_, est6.nuisance_alpha_x_) == (a_ny, a_nx)),
      "fixed nuisance_alpha_y and nuisance_alpha_x: used everywhere, equal to the naive reference")
# only the alpha of E[Y|W] fixed: it is kept, and the alpha of E[X|W] is tuned (as without fixing)
est7 = PartialOutLowRank(n_x=px, rank=k, alpha=a_fin, nuisance_alpha_y=a_ny).fit(A, Y)
est8 = PartialOutLowRank(n_x=px, rank=k, alpha=a_fin).fit(A, Y)
print(ok(est7.nuisance_alpha_y_ == a_ny and est7.nuisance_alpha_x_ == est8.nuisance_alpha_x_),
      "only nuisance_alpha_y fixed: kept; the alpha of E[X|W] tuned as before")
