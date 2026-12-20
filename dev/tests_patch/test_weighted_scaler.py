"""StandardTotalVarianceScaler with feature_weight: without weights the scaling is unchanged;
with weights each column is scaled by sqrt(weight) and the total variance is the weighted sum
of the column variances; inverse_transform restores the data; fit_transform passes the weights
on; wrong weights are refused. Also: the scaler lives in tigramite.scalers, is still reached
through tigramite.data_processing, and data_processing imports without sklearn. Each check
prints OK or FAIL."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
import numpy as np

from tigramite.data_processing import StandardTotalVarianceScaler
ok = lambda c: "OK " if c else "FAIL"
rng = np.random.default_rng(0)
X = rng.normal(size=(500, 4)) * np.array([1., 2., 3., 4.]) + 10.   # 4 columns, different variances
w = np.array([1., 2., 3., 6.])                                      # e.g. cell areas
wn = w / w.mean()                                                   # the weights normalized to mean 1

# no feature_weight: the same constant scale for every column as before, sqrt(sum of variances)
T = StandardTotalVarianceScaler().fit(X)
print(ok(np.allclose(T.scale_, np.sqrt(X.var(0).sum()))), "no weights: one constant scale, sqrt(total variance)")

# with feature_weight: column j becomes (x_j - mean_j) * sqrt(w_j) / sqrt(sum_k w_k var_k)
T = StandardTotalVarianceScaler().fit(X, feature_weight=w)
expected = (X - X.mean(0)) * np.sqrt(wn) / np.sqrt(np.sum(wn * X.var(0)))
print(ok(np.allclose(T.transform(X), expected)), "weights: each column scaled by sqrt(weight), divided by the weighted total variance")
print(ok(np.isclose(np.sum(T.transform(X).var(0)), 1.)), "  total variance of the transformed data is 1")
print(ok(np.allclose(T.inverse_transform(T.transform(X)), X)), "  inverse_transform restores the data")
# only the ratios of the weights matter
T2 = StandardTotalVarianceScaler().fit(X, feature_weight=10 * w)
print(ok(np.allclose(T2.scale_, T.scale_)), "  weights times 10: the same scaling")

# fit_transform passes feature_weight on to fit
print(ok(np.allclose(StandardTotalVarianceScaler().fit_transform(X, feature_weight=w), expected)),
      "fit_transform(X, feature_weight=...) gives the same")

# preserve_relative_scaling=False: each column standardized, times sqrt(weight / number of columns)
T = StandardTotalVarianceScaler().fit(X, preserve_relative_scaling=False, feature_weight=w)
expected = (X - X.mean(0)) / X.std(0) * np.sqrt(wn / 4)
print(ok(np.allclose(T.transform(X), expected) and np.allclose(T.inverse_transform(T.transform(X)), X)),
      "preserve_relative_scaling=False: standardized columns times sqrt(weight / 4), invertible")

# weights of the wrong length, or not positive, are refused
for bad, what in [(w[:3], "wrong length"), (np.array([1., 0., 1., 1.]), "a weight of 0"), (np.array([1., np.nan, 1., 1.]), "NaN")]:
    try:
        StandardTotalVarianceScaler().fit(X, feature_weight=bad); print("FAIL %s accepted" % what)
    except ValueError:
        print("OK  feature_weight with %s: refused" % what)

# the scaler is in tigramite.scalers; tigramite.data_processing gives the same class
import tigramite.scalers, tigramite.data_processing
print(ok(tigramite.data_processing.StandardTotalVarianceScaler is tigramite.scalers.StandardTotalVarianceScaler),
      "data_processing.StandardTotalVarianceScaler is scalers.StandardTotalVarianceScaler")

# without sklearn, data_processing still imports; only asking for the scaler needs sklearn
import subprocess
code = ("import sys; sys.modules['sklearn'] = None\n"          # makes 'import sklearn' fail
        "import tigramite.data_processing as dp\n"
        "try:\n    dp.StandardTotalVarianceScaler\n    print('scaler without sklearn')\n"
        "except ImportError:\n    print('ImportError for the scaler')\n")
out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                     env=dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path)))
print(ok(out.returncode == 0 and out.stdout.strip() == "ImportError for the scaler"),
      "without sklearn: data_processing imports, the scaler raises ImportError when asked for")
