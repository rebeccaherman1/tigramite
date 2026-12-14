import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import _setup
import numpy as np, sys, warnings
warnings.filterwarnings('ignore')

from tigramite.data_processing import DataFrame
from tigramite.causal_effects import CausalEffects
from sklearn.linear_model import LinearRegression
from sklearn.decomposition import PCA
def ok(c, msg): print(('OK  ' if c else 'FAIL') + ' ' + msg)
rng=np.random.default_rng(0); T=3000
x=rng.normal(size=T)
X=np.c_[x, x]                                   # rank-1 vector X
Y1=np.c_[x, 2*x] + 0.01*rng.normal(size=(T,2))   # rank-1 response, 2 columns
u=rng.normal(size=T)
Y2=np.c_[3*x, u, x+u] + 0.01*rng.normal(size=(T,3))  # rank-2, 3 columns (u not caused by X)
data=np.c_[X, Y1, Y2, u]
df=DataFrame(data, vector_vars={0:[(0,0),(1,0)], 1:[(2,0),(3,0)], 2:[(4,0),(5,0),(6,0)]})
g=np.zeros((3,3,1),dtype='<U3'); g[:]=''
for j in (1,2): g[0,j,0]='-->'; g[j,0,0]='<--'
ce=CausalEffects(g,graph_type='stationary_dag',X=[(0,0)],Y=[(1,0),(2,0)])
ce.fit_total_effect(df, estimator=LinearRegression(), data_transform=PCA(n_components=0.999))
tl=ce.model.fit_results['transformed_lengths']
ok(tl[(0,0)]==1 and tl[(1,0)]==1 and tl[(2,0)]==2, "widths recorded during the fit: %s" % tl)
# truth for do(X=(1,1)) i.e. x=1: Y1=(1,2), Y2=(3, E[u]=0, 1)
truth=np.array([1,2,3,0,1.]); truth0=np.zeros(5)
pred=ce.predict_total_effect(np.array([[1.,1.],[0.,0.]]), transform_interventions_and_prediction=True)
ok(pred.shape==(2,5), "transform flag True: prediction in original space, shape %s" % (pred.shape,))
ok(np.allclose(pred[0],truth,atol=0.05) and np.allclose(pred[1],truth0,atol=0.05),
   "  values match the truth: %s and %s" % (pred[0].round(3), pred[1].round(3)))
# flag False: inputs in PCA space (1 column for X)
try:
    z=ce.model.fit_results['fitted_data_transform'][(0,0)].transform(np.array([[1.,1.]]))
    p2=ce.predict_total_effect(z, transform_interventions_and_prediction=False)
    ok(p2.shape[-1]==3, "transform flag False: 1-column input accepted, prediction in PCA space with 1+2 columns: %s" % (np.shape(p2),))
except Exception as e: ok(False, "transform flag False: %s %s" % (type(e).__name__, e))
try: ce.predict_total_effect(np.array([[1.,1.]]), transform_interventions_and_prediction=False); ok(False,"2 columns with flag False accepted")
except ValueError as e: ok("after the data_transform" in str(e), "flag False, 2 columns -> %s" % e)
try: ce.predict_total_effect(np.array([[1.]]), transform_interventions_and_prediction=True); ok(False,"1 column with flag True accepted")
except ValueError as e: ok("after" not in str(e), "flag True, 1 column -> %s" % e)
# no transform: unchanged checks
ce2=CausalEffects(g,graph_type='stationary_dag',X=[(0,0)],Y=[(1,0),(2,0)]); ce2.fit_total_effect(df, estimator=LinearRegression())
p3=ce2.predict_total_effect(np.array([[1.,1.]]))
ok(np.allclose(p3[0],truth,atol=0.05), "no transform: same prediction %s" % p3[0].round(3))
