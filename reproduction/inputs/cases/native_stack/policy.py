"""Fitting seed and native GP acquisition for engineering tasks."""
import hashlib
import numpy as np

def fit_seed(name,interaction,r):
    return int.from_bytes(hashlib.blake2b(f'{name}|{interaction}|native-fit|{r}'.encode(),digest_size=4).digest(),'little')


def gp_native_values(ei,prior,method,t):
    ei=np.asarray(ei,float)
    if prior is None:return ei.copy(),'target_only_candidate_EI'
    if t==1:return prior.copy(),'prior_mode_first'
    if method=='PI':
        logscore=np.log(np.maximum(ei,1e-300))+(2.4/t)*np.log(prior)
        return logscore,'piBO_candidate_EI_prior'
    if method=='API':
        lo,hi=float(ei.min()),float(ei.max())
        e_norm=np.ones_like(ei) if hi-lo<=1e-15 else (ei-lo)/(hi-lo)
        pnorm=np.ones_like(prior) if np.ptp(prior)<=1e-15 else (prior-prior.min())/np.ptp(prior)
        return e_norm*(.25+.75*pnorm),'alpha_piBO_candidate_EI_prior'
    raise KeyError(method)
