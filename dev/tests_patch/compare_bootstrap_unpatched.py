"""Bootstrap intervals of a scalar total effect and a Wright effect, printed for comparison
with unpatched tigramite: run_all.py checks that the output equals
expected_bootstrap_unpatched.txt."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
import numpy as np

from tigramite.data_processing import DataFrame
from tigramite.causal_effects import CausalEffects
from sklearn.linear_model import LinearRegression
rng=np.random.default_rng(0); T=500
x=rng.normal(size=T); y=5+0.7*x+rng.normal(size=T)
df=DataFrame(np.c_[x,y]); iv=np.array([[1.],[2.]])
gp=np.zeros((2,2,1),dtype='<U3'); gp[:]=''; gp[0,1,0]='-->'; gp[1,0,0]='<--'
for fm,pm,a in [('fit_total_effect','predict_total_effect',dict(dataframe=df,estimator=LinearRegression())),('fit_wright_effect','predict_wright_effect',dict(dataframe=df))]:
    c=CausalEffects(gp,graph_type='stationary_dag',X=[(0,0)],Y=[(1,0)])
    c.fit_bootstrap_of(fm, a, boot_samples=200, seed=1)
    print(fm, np.ravel(c.predict_bootstrap_of(pm, {'intervention_data':iv})).round(6))
