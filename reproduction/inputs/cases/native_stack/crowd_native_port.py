"""Crowd-BT preference updates for source and target workers."""
import time,numpy as np
from scipy.special import expit

class CrowdBT:
    """Implementation of the updates in Chen et al., Eqs 11–18.
    Each latent utility starts at mean zero and variance one. Each worker
    starts with a Beta(8, 2) prior. Invalid Taylor moments fail.
    """
    def __init__(self,n=320):
        self.mu=np.zeros(n);self.var=np.ones(n);self.ab={'external':np.array([8.,2.]),'target':np.array([8.,2.])};self.records=0
    def update(self,worker,left,right,winner):
        i,j=(left,right) if winner==left else (right,left)
        a,b=self.ab[worker];d=self.mu[i]-self.mu[j];p=float(expit(d));q=float(expit(d+np.log(a)-np.log(b)))
        vi,vj=self.var[i],self.var[j]
        g=q-p;h=q*(1-q)-p*(1-p)
        # All parameters from the PRE-update state, including Eq18 prior C1.
        c1=p+.5*(vi+vj)*p*(1-p)*(1-2*p)
        if not 0<=c1<=1:raise FloatingPointError(f'CrowdBT Eq18 C1 outside [0,1]: {c1}')
        c2=1-c1;C=(c1*a+c2*b)/(a+b)
        e=(c1*(a+1)*a+c2*a*b)/(C*(a+b+1)*(a+b))
        e2=(c1*(a+2)*(a+1)*a+c2*(a+1)*a*b)/(C*(a+b+2)*(a+b+1)*(a+b))
        vv=e2-e*e;scale=(e-e2)/vv
        newab=np.array([scale*e,scale*(1-e)])
        if vv<=0 or not np.isfinite(newab).all() or np.min(newab)<=0:raise FloatingPointError('invalid native CrowdBT Beta moments')
        self.mu[i]+=vi*g;self.mu[j]-=vj*g
        self.var[i]=vi*max(1+vi*h,1e-4);self.var[j]=vj*max(1+vj*h,1e-4)
        self.ab[worker]=newab;self.records+=1
        if not np.isfinite(self.mu).all() or not np.isfinite(self.var).all() or self.var.min()<=0:raise FloatingPointError('CrowdBT nonfinite posterior')
    def fit(self,records):
        before=time.perf_counter()
        if len(records)<self.records:raise ValueError('non-prefix record history')
        for r in records[self.records:]:self.update(*r)
        self.last_fit=dict(fit_seconds=time.perf_counter()-before,converged=True,records=len(records),reliability={w:float(a/(a+b)) for w,(a,b) in self.ab.items()},beta={w:list(map(float,ab)) for w,ab in self.ab.items()})
        return self.last_fit
    def scores(self):return self.mu.copy()
