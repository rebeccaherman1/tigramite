"""Custom sklearn-based transformations, for use as data_transform in tigramite.

Kept apart from data_processing.py so that only those who use them need sklearn;
tigramite.data_processing still gives access to them (imported when first asked for).
"""

# Authors: Rebecca Herman <rebecca.herman@uni-potsdam.de>
# License: GNU General Public License v3.0

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.utils import check_array

class StandardTotalVarianceScaler(StandardScaler):
    #As in sklearn's StandardScaler, but total variance is scaled rather than 
    #feature variance. Total variance of an array A_ij with I samples and J 
    #features is defined to be sum_ij(a_ij)/I.
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    
    def fit(self, X, y=None, sample_weight=None, preserve_relative_scaling=True, feature_weight=None):
        #When preserve_relative_scaling is True, only the total variance of the entire 
        #dataset is used to determine a constant scaling for all columns. When False,
        #columns are normalized individually and then further scaled down to account for
        #the number of columns.
        #feature_weight (optional) gives each column a weight (e.g. its area), normalized here to
        #mean 1, so that heavier columns count more: each column is multiplied by the square root
        #of its weight, and the total variance is that of the weighted columns (the weighted sum
        #of the column variances). The transformed data thus still have a total variance of 1,
        #in both cases. Without feature_weight, all weights are 1 (as before).
        T = super().fit(X, sample_weight=sample_weight)
        if feature_weight is not None:
            #as sklearn checks its inputs: a float array without NaN or inf
            feature_weight = check_array(feature_weight, ensure_2d=False, dtype=float, input_name="feature_weight")
            if feature_weight.shape != T.scale_.shape:
                raise ValueError("feature_weight has shape %s, but X has %d features." % (feature_weight.shape, T.n_features_in_))
            if not np.all(feature_weight > 0):
                raise ValueError("feature_weight must be positive.")
        w = 1.0 if feature_weight is None else feature_weight/np.mean(feature_weight)
        if preserve_relative_scaling:
            #The original StandardScaler checks for constant features
            #and will have trouble if all features are constant
            #here, we care only about the total variance, which should not
            #have this problem.
            T.scale_ = np.sqrt(np.sum(w*T.var_))*np.ones(T.var_.shape)
        else:
            #Usually np.sqrt(var). Here, we artificially inflate
            #this by np.sqrt(the number of features) so the data 
            #will be further scaled down for a total variance of 1.
            #as implemented here, this still scales features individually.
            #could instead scale the whole vector by the total variance,
            #and thus preserve relative scaling within the vector.
            T.scale_ *= np.sqrt(T.n_features_in_)
        #dividing by the scale multiplies each column by sqrt(weight)
        T.scale_ /= np.sqrt(w)
        return T

