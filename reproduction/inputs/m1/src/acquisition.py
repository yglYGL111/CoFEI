"""Preference-model moments and final Borda scores."""
import numpy as np
from scipy.special import ndtr
SQ2PI=np.sqrt(2*np.pi)

def eubomoment(mu,cov,pairs,ids):
    im={int(x):q for q,x in enumerate(ids)}
    a=np.array([im[int(p[0])] for p in pairs]);b=np.array([im[int(p[1])] for p in pairs])
    sd=np.sqrt(np.maximum(cov[a,a]+cov[b,b]-2*cov[a,b],1e-10))
    d=(mu[a]-mu[b])/sd
    return mu[a]*ndtr(d)+mu[b]*ndtr(-d)+sd*np.exp(-.5*d*d)/SQ2PI

def surrogate_scores(model,pool,pairs):
    pool=np.asarray(sorted(map(int,pool)),int)
    if hasattr(model,'posterior'):
        mu,cov=model.posterior(pool)
        return eubomoment(mu,cov,pairs,pool),{'interface':'Gaussian moment E[max] proxy; not native BoTorch EUBO'}
    # Build Borda-calibrated score and fixed epistemic-scale approximation
    i,j=np.meshgrid(pool,pool,indexing='ij');p=model.pair_prob(i.ravel(),j.ravel()).reshape((len(pool),len(pool)))
    p=(p+1-p.T)/2
    np.fill_diagonal(p,.5)
    m=(p.sum(axis=1)-.5)/(len(pool)-1)
    entropy=-p*np.log2(np.maximum(p,1e-12))-(1-p)*np.log2(np.maximum(1-p,1e-12))
    u=entropy.sum(axis=1)/(len(pool)-1)
    sd=.20*np.sqrt(np.maximum(u,1e-8))
    cov=np.diag(sd*sd)
    return eubomoment(m,cov,pairs,pool),{'interface':'Borda moment E[max] surrogate; not calibrated latent EUBO','surrogate_sd_factor':0.20}

def final_borda(model,queried):
    ids=np.asarray(sorted(set(map(int,queried))),int)
    if hasattr(model,'posterior'):
        # Gaussian utility posterior, pairwise-probit observation scale sqrt(2).
        mu,cov=model.posterior(ids)
        v=np.diag(cov)[:,None]+np.diag(cov)[None,:]-2*cov
        p=ndtr((mu[:,None]-mu[None,:])/np.sqrt(np.maximum(2+v,1e-9)))
    else:
        a,b=np.meshgrid(ids,ids,indexing='ij');p=model.pair_prob(a.ravel(),b.ravel()).reshape((len(ids),len(ids)))
        p=(p+1-p.T)/2
    np.fill_diagonal(p,.5)
    s=(p.sum(axis=1)-.5)/(len(ids)-1)
    return int(ids[np.argmax(s)]),s
