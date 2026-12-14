import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
import numpy as np, sys, warnings
warnings.filterwarnings('ignore')
pass  # tigramite from the repository root (see _setup.py)
from tigramite.data_processing import DataFrame
from tigramite.causal_effects import CausalEffects
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
rng=np.random.default_rng(0); T=3000; x=rng.normal(size=T)
df=DataFrame(np.c_[x, x, x, 2*x+0.01*rng.normal(size=T)], vector_vars={0:[(0,0),(1,0)],1:[(2,0),(3,0)]})
g=np.zeros((2,2,1),dtype='<U3'); g[:]=''; g[0,1,0]='-->'; g[1,0,0]='<--'
ce=CausalEffects(g,graph_type='stationary_dag',X=[(0,0)],Y=[(1,0)])
ce.fit_total_effect(df, estimator=LinearRegression(), data_transform=StandardScaler())
print('StandardScaler, no adjustment set, flag True, do(X=(1,1)) ->', np.round(ce.predict_total_effect(np.array([[1.,1.]]), transform_interventions_and_prediction=True),3), ' (truth [[1, 2]])')
