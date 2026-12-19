"""Predictions of total effects (scalar and vector Y, with a confounder; with and without a
StandardScaler and transform_interventions_and_prediction; hard and soft interventions),
printed for comparison with unpatched tigramite: run_all.py checks that the output equals
expected_regression_unpatched.txt."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
import numpy as np, warnings
warnings.filterwarnings('ignore')
from tigramite.data_processing import DataFrame
from tigramite.causal_effects import CausalEffects
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
rng=np.random.default_rng(1); T=1000
z=rng.normal(size=T); x=z+rng.normal(size=T); y=3+0.5*x+z+rng.normal(size=T); y2=y+rng.normal(size=T)
out=[]
# scalar, confounder Z (adjustment set), and without
g=np.zeros((3,3,1),dtype='<U3'); g[:]=''
g[2,0,0]='-->'; g[0,2,0]='<--'; g[2,1,0]='-->'; g[1,2,0]='<--'; g[0,1,0]='-->'; g[1,0,0]='<--'
df=DataFrame(np.c_[x,y,z])
for tf in [None, StandardScaler()]:
  for flag in [False, True]:
    ce=CausalEffects(g,graph_type='stationary_dag',X=[(0,0)],Y=[(1,0)])
    ce.fit_total_effect(df, estimator=LinearRegression(), data_transform=tf)
    for it in ['hard','soft']:
      r=ce.predict_total_effect(np.array([[1.],[2.]]), transform_interventions_and_prediction=flag, intervention_type=it)
      out.append(('scalar+Z', tf is not None, flag, it, np.shape(r), np.round(np.ravel(r),5).tolist()))
# vector Y with confounder
dfv=DataFrame(np.c_[x,y,y2,z], vector_vars={0:[(0,0)],1:[(1,0),(2,0)],2:[(3,0)]})
for tf in [None, StandardScaler()]:
  for flag in [False, True]:
    ce=CausalEffects(g,graph_type='stationary_dag',X=[(0,0)],Y=[(1,0)])
    ce.fit_total_effect(dfv, estimator=LinearRegression(), data_transform=tf)
    r=ce.predict_total_effect(np.array([[1.],[2.]]), transform_interventions_and_prediction=flag)
    out.append(('vectorY+Z', tf is not None, flag, np.shape(r), np.round(np.ravel(r),5).tolist()))
for o in out: print(o)
