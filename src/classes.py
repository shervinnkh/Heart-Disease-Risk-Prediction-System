from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics.pairwise import rbf_kernel
import numpy as np

class SexMapper(BaseEstimator, TransformerMixin):
    def fit(self,X,y=None):
        return self
    def transform(self,X):
        s = X['sex']
        out = s.map({'Male': 1, 'Female': 0}).to_numpy().reshape(-1,1)
        return  out
    
class SkewProcess(BaseEstimator,TransformerMixin):
    def fit(self,X,y=None):
        return self
    def transform (self,X):
        X = np.asarray(X, dtype=float)
        X_new = X.max(axis=0) + 1 - X
        return np.sqrt(X_new)
    
class CholProcess(BaseEstimator , TransformerMixin):
    def __init__(self,modes , gamma):
        self.modes = modes
        self.gamma = gamma

    def fit(self,X,y=None):
        return self
    def transform (self,X):
        
        rbf_chol = rbf_kernel(X,self.modes , gamma=self.gamma)
        return rbf_chol
    
class IntProcess(BaseEstimator , TransformerMixin):
    def fit(self,X,y=None):
        return self
    def transform(self,X):
        return np.array(X).astype(int)