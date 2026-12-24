"""Candidate-level EI and SplitLBI adapters.
PI and API use BoTorch PairwiseGP with a probit likelihood.
SL implements the SplitLBI path of Xu et al. with source and target groups.
"""
from __future__ import annotations
import hashlib, time, warnings
import numpy as np
from scipy.special import ndtr
from scipy.stats import rankdata
from scipy.linalg import cho_factor, cho_solve


def tie_argmax(ids, values, atol=1e-12):
    ids=np.asarray(ids,int);v=np.asarray(values,float)
    if len(ids)!=len(v) or not np.isfinite(v).all():raise ValueError('invalid candidate scores')
    return int(min(ids[np.where(v>=max(v)-atol)[0]]))

def source_prior(raw,tau=.20):
    if raw is None:return None
    raw=np.asarray(raw,float)
    if raw.ndim!=1 or len(raw)<2 or not np.isfinite(raw).all():raise ValueError('invalid raw source vector')
    q=(rankdata(raw,method='average')-.5)/len(raw)
    z=q/tau; z-=max(z);p=np.exp(z);p/=p.sum()
    assert p.shape==(len(raw),) and np.isfinite(p).all() and np.all(p>0)
    return p

def source_pairs(raw):
    """Fixed source pair design shared by native fusion adapters."""
    if raw is None:return []
    n=len(raw)
    if raw.ndim!=1 or n<2 or not np.isfinite(raw).all():raise ValueError('invalid source vector')
    rng=np.random.default_rng(8912);left=rng.permutation(n);right=rng.permutation(n)
    right=np.where(left==right,(right+1)%n,right)
    pairs=np.sort(np.stack((left,right),axis=1),axis=1);rng.shuffle(pairs)
    return [('external',int(i),int(j),int(i if raw[i]>raw[j] else j)) for i,j in pairs if raw[i]!=raw[j]]

class PairwiseEIGP:
    def __init__(self,X):
        # Load GP dependencies only when fitting a GP.
        import torch
        from botorch.models.pairwise_gp import PairwiseGP,PairwiseLaplaceMarginalLogLikelihood
        from botorch.fit import fit_gpytorch_mll
        from botorch.optim.fit import fit_gpytorch_mll_scipy
        self.X=np.asarray(X,float);self.torch=torch;self.PGP=PairwiseGP
        self.LML=PairwiseLaplaceMarginalLogLikelihood;self.fit_mll=fit_gpytorch_mll
        self.scipy_fit=fit_gpytorch_mll_scipy;self.model=None
    def fit(self,pairs,labels,seed):
        st=time.perf_counter();torch=self.torch; attempts=[]
        ids=np.unique(np.asarray(pairs,int).ravel()); m={int(i):k for k,i in enumerate(ids)}
        wins=[[m[int(i if lab==1 else j)],m[int(j if lab==1 else i)]] for (i,j),lab in zip(pairs,labels)]
        npstate=np.random.get_state()
        def obs(mll,**kw):
            r=self.scipy_fit(mll,**kw);attempts.append(str(r.status));return r
        try:
            np.random.seed(int(seed))
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(seed))
                self.model=self.PGP(torch.as_tensor(self.X[ids],dtype=torch.double),torch.tensor(wins,dtype=torch.long))
                mll=self.LML(self.model.likelihood,self.model)
                with warnings.catch_warnings(record=True) as ws:
                    warnings.simplefilter('always');self.fit_mll(mll,optimizer=obs)
                self.model.eval()
        finally:np.random.set_state(npstate)
        return dict(fit_seconds=time.perf_counter()-st,converged=bool(attempts and attempts[-1]=='OptimizationStatus.SUCCESS'),attempts=attempts,warnings=[str(w.message) for w in ws],items=int(len(ids)))
    def posterior(self,ids):
        with self.torch.no_grad():
            p=self.model.posterior(self.torch.tensor(self.X[np.asarray(ids,int)],dtype=self.torch.double))
            mu=p.mean.squeeze(-1).cpu().numpy();var=p.variance.squeeze(-1).cpu().numpy()
        return np.atleast_1d(mu),np.maximum(np.atleast_1d(var),0)
    def ei(self,known):
        # candidate-level latent utility EI, not EUBO; incumbent is best predicted target-queried item.
        best=float(max(self.posterior(sorted(set(known)))[0]));mean=[];var=[]
        for ids in np.array_split(np.arange(len(self.X)),4):
            m,v=self.posterior(ids);mean.extend(m);var.extend(v)
        m=np.asarray(mean);v=np.asarray(var)
        sd=np.sqrt(v);delta=m-best;z=delta/np.maximum(sd,1e-12)
        ei=np.where(sd<=1e-12,np.maximum(delta,0),delta*ndtr(z)+sd*np.exp(-.5*z*z)/np.sqrt(2*np.pi))
        if not np.isfinite(ei).all():raise FloatingPointError('EI nonfinite')
        return np.maximum(ei,0),m
    def scores(self,ids):
        ids=np.array(sorted(set(ids)),int)
        import scipy.special as ss
        with self.torch.no_grad():
            p=self.model.posterior(self.torch.tensor(self.X[ids],dtype=self.torch.double))
            mu=p.mean.squeeze(-1).cpu().numpy();cov=p.covariance_matrix.cpu().numpy()
        if len(ids)==1:return ids,np.ones(1),mu
        variance=np.diag(cov)[:,None]+np.diag(cov)[None,:]-2*cov
        mat=ss.ndtr((mu[:,None]-mu[None,:])/np.sqrt(np.maximum(2+variance,1e-12)))
        return ids,(mat.sum(axis=1)-.5)/(len(ids)-1),mu


def _split_design(X,records,has_external):
    d=X.shape[1];ng=3 if has_external else 2
    Z=np.zeros((len(records),ng*d));y=np.zeros(len(records));target_rows=[]
    for k,(worker,i,j,winner) in enumerate(records):
        diff=X[int(i)]-X[int(j)]
        Z[k,:d]=diff
        Z[k,d:2*d]=diff if worker=='target' else 0
        if worker=='external':
            if not has_external:raise ValueError('source in target-only model')
            Z[k,2*d:3*d]=diff
        else: target_rows.append(k)
        y[k]=1. if winner==i else -1.
    return Z,y,np.array(target_rows,int)

def split_path(Z,y,steps=120,nu=1.,kappa=10.,alpha=1.):
    """Eq7 / Algorithm1 of Xu et al. AAAI2020: H=(nu Z'Z + m I)^-1 Z';
    z += alpha H(y-Z gamma); gamma=kappa*shrink(z,1).
    Exact dense solve in parameter dimension; no LASSO/Ridge substitution.
    """
    m,d=Z.shape
    if m<1:raise ValueError('empty design')
    system=nu*(Z.T@Z)+m*np.eye(d)
    H=cho_solve(cho_factor(system,lower=True,check_finite=False),Z.T,check_finite=False)
    z=np.zeros(d);gamma=np.zeros(d);path=[gamma.copy()]
    for k in range(steps):
        z+=alpha*(H@(y-Z@gamma))
        gamma=kappa*np.sign(z)*np.maximum(np.abs(z)-1,0)
        if not np.isfinite(gamma).all():raise FloatingPointError('SplitLBI path diverged')
        path.append(gamma.copy())
    return np.stack(path)

class SplitLBI:
    def __init__(self,X,source):
        self.X=np.asarray(X,float);self.external=source_pairs(source) if source is not None else []
        self.has_external=source is not None;self.weights=np.zeros(self.X.shape[1]* (3 if self.has_external else 2))
        self.path_steps=120;self.cv_stride=6
    def fit(self,target_records):
        st=time.perf_counter();records=self.external+target_records
        Z,y,target_rows=_split_design(self.X,records,self.has_external)
        paths=split_path(Z,y,steps=self.path_steps)
        # Temporal-safe, target-only heldout CV. Stable 3 folds on available labels;
        # target index modulo3, never uses unobserved/future comparisons.
        candidates=np.arange(0,self.path_steps+1,self.cv_stride)
        errors=[];n=len(target_rows)
        if n<3:chosen=self.path_steps;err=np.full(len(candidates),np.nan)
        else:
            folds=np.arange(n)%min(3,n)
            err=np.zeros(len(candidates));den=0
            for fold in np.unique(folds):
                validate=target_rows[folds==fold]; keep=np.ones(len(y),bool);keep[validate]=False
                path=split_path(Z[keep],y[keep],steps=self.path_steps)
                pred=Z[validate]@path[candidates].T
                err+=np.sum((y[validate,None]-pred)**2,axis=0);den+=len(validate)
            err/=den
            chosen=int(candidates[np.argmin(err)])
        self.weights=paths[chosen]
        d=self.X.shape[1]
        self.target_coeff=self.weights[:d]+self.weights[d:2*d]
        self.source_coeff=(self.weights[:d]+self.weights[2*d:3*d]) if self.has_external else None
        self.dense_weight=cho_solve(cho_factor(1.*(Z.T@Z)+len(y)*np.eye(Z.shape[1]),lower=True,check_finite=False),Z.T@y+len(y)*self.weights,check_finite=False)
        return dict(fit_seconds=time.perf_counter()-st,converged=True,path_index=chosen,path_steps=self.path_steps,nonzero_coeff=int(np.count_nonzero(self.weights)),cv_mse=float(np.min(err)) if n>=3 else None,source_pairs=len(self.external),target_records=n,objective=float(np.mean((y-Z@self.dense_weight)**2)/2+np.sum((self.dense_weight-self.weights)**2)/2))
    def scores(self):return self.X@self.target_coeff
    def next_pair(self,pool):
        ids=np.asarray(sorted(map(int,pool)),int);s=self.scores()
        focal=tie_argmax(ids,s[ids]);other=ids[ids!=focal];opp=int(min(other,key=lambda i:(abs(s[i]-s[focal]),int(i))))
        return tuple(sorted((focal,opp))),dict(proposal=focal,counterproposal=opp,acquisition='Score-Nearest (declared, non-native)')
