"""Preference learners using only features and observed binary responses."""
import time, warnings
import numpy as np
from scipy.special import expit, ndtr, log_ndtr
from scipy.optimize import minimize

def _positive_design(X,pairs,y):
    p=np.asarray(pairs,dtype=int);lab=np.asarray(y,float)
    d=X[p[:,0]]-X[p[:,1]]
    return np.vstack([d,-d]),np.hstack([(lab>0).astype(int),(lab<0).astype(int)])

def _laplace_fit(Z,labels,kind='logistic',ridge=2.):
    y=2*np.asarray(labels)-1
    def obj(w):
        v=Z@w
        if kind=='probit':
            a=y*v;lp=log_ndtr(a);r=np.exp(-.5*a*a-.5*np.log(2*np.pi)-lp)
            val=-lp.sum()+ridge*np.dot(w,w)/2
            grad=-(Z.T@(y*r))+ridge*w
        else:
            a=y*v;val=np.logaddexp(0,-a).sum()+ridge*np.dot(w,w)/2
            grad=-(Z.T@(y*expit(-a)))+ridge*w
        return val,grad
    opt=minimize(obj,np.zeros(Z.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':80,'ftol':1e-8})
    w=opt.x
    p=expit(Z@w) if kind=='logistic' else ndtr(Z@w)
    weights=np.maximum(p*(1-p),1e-5)
    h=(Z.T*weights)@Z + ridge*np.eye(len(w))
    cov=np.linalg.inv(h)
    return w,cov,bool(opt.success),str(opt.message)

class GaussianUtility:
    """B01–B04 Gaussian moment models."""
    def __init__(self,code,X):
        self.code=code;self.X=X
        self.feature=None;self.mean=None;self.cov=None;self.fit_note=''
    def _features(self,seed):
        X=self.X
        if self.code=='B01':return np.hstack([np.ones((len(X),1)),X])
        if self.code=='B02':
            # Fixed random Fourier features, source-independent, not fitted to oracle utilities.
            r=np.random.default_rng(1309);D=64
            w=r.normal(size=(X.shape[1],D));b=r.uniform(0,2*np.pi,D)
            return np.hstack([np.ones((len(X),1)),np.sqrt(2/D)*np.cos(X@w+b)])
        if self.code in ('B03','B04'):return np.hstack([np.ones((len(X),1)),X])
        raise ValueError(self.code)
    def fit(self,pairs,labels,seed):
        st=time.perf_counter()
        self.feature=self._features(seed)
        Z=self.feature[np.asarray(pairs)[:,0]]-self.feature[np.asarray(pairs)[:,1]]
        y=(np.asarray(labels)>0).astype(int)
        if self.code in ('B01','B02'):
            # Pairwise Gaussian regression proxy; original BayesLinear/RFF-Bayes code unavailable.
            lam=2.;A=Z.T@Z+lam*np.eye(Z.shape[1]);self.cov=np.linalg.inv(A)
            self.mean=self.cov@(Z.T@(2*y-1))
            ok=True;note='Gaussian pair-difference ridge approximation'
        else:
            kind='probit' if self.code=='B04' else 'logistic'
            self.mean,self.cov,ok,note=_laplace_fit(Z,y,kind=kind)
        self.fit_note=note
        return {'fit_seconds':time.perf_counter()-st,'converged':ok,'fit_detail':note}
    def posterior(self,ids):
        f=self.feature[np.asarray(ids,int)];return f@self.mean,f@self.cov@f.T
    def pair_prob(self,ids_i,ids_j):
        d=(self.feature[np.asarray(ids_i,int)]-self.feature[np.asarray(ids_j,int)])@self.mean
        v=np.einsum('ij,jk,ik->i',self.feature[np.asarray(ids_i,int)]-self.feature[np.asarray(ids_j,int)],self.cov,self.feature[np.asarray(ids_i,int)]-self.feature[np.asarray(ids_j,int)])
        return np.clip(ndtr(d/np.sqrt(np.maximum(2+v,1e-9))),1e-7,1-1e-7)

class PairwiseClassifier:
    """Fresh sklearn/xgboost/lightgbm pair-difference implementations.
    They return p(i>j); no claimed Gaussian utility posterior.
    """
    def __init__(self,code,X):self.code=code;self.X=X;self.model=None
    def _make(self,seed):
        from sklearn.linear_model import LogisticRegression
        from sklearn.svm import SVC, LinearSVC
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier,GradientBoostingClassifier
        from sklearn.gaussian_process import GaussianProcessClassifier
        from sklearn.gaussian_process.kernels import RBF
        from sklearn.kernel_approximation import RBFSampler
        from sklearn.pipeline import make_pipeline
        c=self.code
        if c=='L01':return LogisticRegression(C=1.,solver='lbfgs',max_iter=200,random_state=seed)
        if c=='L02':return LogisticRegression(C=1.,solver='saga',penalty='elasticnet',l1_ratio=.5,max_iter=300,random_state=seed)
        if c=='L04':return LinearSVC(C=1.,max_iter=2000,random_state=seed)
        if c=='L05':return SVC(C=1.,kernel='rbf',gamma='scale',random_state=seed)
        if c=='L06':return make_pipeline(RBFSampler(gamma=.5,n_components=100,random_state=seed),LogisticRegression(C=1.,max_iter=200,random_state=seed))
        if c=='L07':return GaussianProcessClassifier(kernel=1.0*RBF(length_scale=1.0),random_state=seed,optimizer=None,max_iter_predict=50)
        if c=='T01':return KNeighborsClassifier(n_neighbors=3)
        if c=='T02':return DecisionTreeClassifier(max_depth=5,random_state=seed)
        if c=='T03':return RandomForestClassifier(n_estimators=40,max_depth=6,n_jobs=1,random_state=seed)
        if c=='T04':return ExtraTreesClassifier(n_estimators=40,max_depth=6,n_jobs=1,random_state=seed)
        if c=='G01':return GradientBoostingClassifier(n_estimators=40,learning_rate=.08,max_depth=2,random_state=seed)
        if c=='G02':
            from xgboost import XGBClassifier
            return XGBClassifier(n_estimators=40,max_depth=3,learning_rate=.08,n_jobs=1,tree_method='hist',objective='binary:logistic',random_state=seed)
        if c=='G03':
            from lightgbm import LGBMClassifier
            return LGBMClassifier(n_estimators=40,num_leaves=7,max_depth=3,learning_rate=.08,min_child_samples=2,n_jobs=1,verbosity=-1,random_state=seed)
        raise ValueError(c)
    def fit(self,pairs,labels,seed):
        st=time.perf_counter();X=self.X
        d,y=_positive_design(X,pairs,labels)
        if self.code=='L03':
            self.coeff,self.cov,ok,note=_laplace_fit(d,y,kind='probit')
            return {'fit_seconds':time.perf_counter()-st,'converged':ok,'fit_detail':note}
        self.model=self._make(seed)
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter('always');self.model.fit(d,y)
        return {'fit_seconds':time.perf_counter()-st,'converged':True,'warnings':[str(w.message) for w in ws][:10]}
    def _rawprob(self,d):
        if self.code=='L03':return ndtr(d@self.coeff)
        if hasattr(self.model,'predict_proba'):
            pro=self.model.predict_proba(d);classes=self.model.classes_ if hasattr(self.model,'classes_') else self.model[-1].classes_
            ix=np.where(classes==1)[0][0]
            return pro[:,ix]
        return expit(np.clip(self.model.decision_function(d),-20,20))
    def pair_prob(self,ids_i,ids_j):
        d=self.X[np.asarray(ids_i,int)]-self.X[np.asarray(ids_j,int)]
        p=self._rawprob(d);q=self._rawprob(-d)
        return np.clip((p+1-q)/2,1e-7,1-1e-7)

class NeuralUtility:
    """Pairwise RankNet scalar-utility nets: N01 single, N02 ensemble, N03 MC dropout."""
    def __init__(self,code,X):self.code=code;self.X=X;self.models=[]
    def fit(self,pairs,labels,seed):
        import torch
        from torch import nn
        st=time.perf_counter();torch.set_num_threads(1)
        x=torch.tensor(self.X,dtype=torch.float32)
        p=np.asarray(pairs,int);first=torch.tensor(p[:,0]);second=torch.tensor(p[:,1]);y=torch.tensor((np.asarray(labels)>0).astype(float),dtype=torch.float32)
        n=3 if self.code=='N02' else 1;self.models=[]
        with torch.random.fork_rng(devices=[]):
            for k in range(n):
                torch.manual_seed(int(seed)+k)
                net=nn.Sequential(nn.Linear(x.shape[1],24),nn.Tanh(),nn.Dropout(.15 if self.code=='N03' else 0),nn.Linear(24,1))
                opt=torch.optim.Adam(net.parameters(),lr=.02,weight_decay=.01)
                net.train()
                for _ in range(30):
                    pred=(net(x[first])-net(x[second])).flatten()
                    loss=nn.functional.binary_cross_entropy_with_logits(pred,y)
                    opt.zero_grad();loss.backward();opt.step()
                net.eval();self.models.append(net)
        return {'fit_seconds':time.perf_counter()-st,'converged':True,'model_count':n}
    def pair_prob(self,ids_i,ids_j):
        import torch
        x=torch.tensor(self.X,dtype=torch.float32)
        i=np.asarray(ids_i,int);j=np.asarray(ids_j,int);arr=[]
        with torch.no_grad():
            for net in self.models:
                if self.code=='N03':
                    net.train()
                    with torch.random.fork_rng(devices=[]):
                        torch.manual_seed(76219)
                        pp=[]
                        for _ in range(6):pp.append(torch.sigmoid(net(x[i])-net(x[j])).flatten().numpy())
                    net.eval();arr.extend(pp)
                else:arr.append(torch.sigmoid(net(x[i])-net(x[j])).flatten().numpy())
        return np.clip(np.mean(arr,axis=0),1e-7,1-1e-7)

def build_learner(code,X):
    if code in ('B01','B02','B03','B04'):return GaussianUtility(code,X)
    if code in ('N01','N02','N03'):return NeuralUtility(code,X)
    return PairwiseClassifier(code,X)
