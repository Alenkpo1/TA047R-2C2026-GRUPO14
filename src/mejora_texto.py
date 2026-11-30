"""Clasificadores lineales y NB-logístico para sentimiento, sin corpus externo."""
import numpy as np
from scipy.special import expit,softmax
from sklearn.base import BaseEstimator,ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer,CountVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.multiclass import OneVsRestClassifier

def vectorizer(kind):
    if kind=='nb':
        return CountVectorizer(ngram_range=(1,2),min_df=2,max_features=200000,binary=True,dtype=np.float64)
    return FeatureUnion([
        ('word',TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=150000,sublinear_tf=True,dtype=np.float64)),
        ('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=3,max_features=150000,sublinear_tf=True,dtype=np.float64))],transformer_weights={'word':1.0,'char':0.6})

class NBLogistic(ClassifierMixin,BaseEstimator):
    """OVR logístico sobre razones NB; adaptación, no réplica exacta de NB-SVM."""
    def __init__(self,C=4.0):self.C=C
    def fit(self,X,y):
        self.classes_=np.unique(y);self.ratios_=[];self.models_=[]
        for c in self.classes_:
            yes=np.asarray(y)==c
            p=np.asarray(X[yes].sum(axis=0)).ravel()+1
            q=np.asarray(X[~yes].sum(axis=0)).ravel()+1
            ratio=np.log((p/p.sum())/(q/q.sum()))
            model=LogisticRegression(C=self.C,solver='liblinear',max_iter=600,random_state=2026)
            model.fit(X.multiply(ratio).tocsr(),yes.astype(int))
            self.ratios_.append(ratio);self.models_.append(model)
        return self
    def predict_proba(self,X):
        p=np.column_stack([m.predict_proba(X.multiply(r).tocsr())[:,1] for m,r in zip(self.models_,self.ratios_)])
        return p/p.sum(axis=1,keepdims=True)
    def predict(self,X):return self.classes_[self.predict_proba(X).argmax(axis=1)]

def make_classifier(kind,C):
    if kind=='nb':return NBLogistic(C)
    if kind=='logit':return OneVsRestClassifier(LogisticRegression(C=C,class_weight='balanced',solver='liblinear',max_iter=600,random_state=2026),n_jobs=1)
    return LinearSVC(C=C,class_weight='balanced',dual='auto',max_iter=6000,random_state=2026)

def probabilities(model,X,temperature=1.0):
    if hasattr(model,'predict_proba'):return model.predict_proba(X)
    return softmax(model.decision_function(X)/temperature,axis=1)

def predict_bundle(bundle,texts):
    total=np.zeros((len(texts),3),dtype=np.float64)
    matrices={kind:vec.transform(texts) for kind,vec in bundle['vectorizers'].items()}
    for component in bundle['components']:
        total+=component['weight']*probabilities(component['model'],matrices[component['kind']],component['temperature'])
    total/=sum(c['weight'] for c in bundle['components'])
    total[:,1]*=bundle['neutral_multiplier']
    total/=total.sum(axis=1,keepdims=True)
    return total.argmax(axis=1).astype(int),total
