"""Immutable case adapters. The evaluator owns target ranks and feedback streams."""
from __future__ import annotations
import hashlib
from dataclasses import dataclass
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
CASES={'3dprinting':300,'cof_xekr':608,'hopv15_full343':343}

@dataclass
class Task:
    name:str
    X:np.ndarray
    source_order:np.ndarray # larger = more favored; no target labels used to build
    prior:np.ndarray
    target_raw:np.ndarray
    target_norm:np.ndarray
    raw_unit:str
    ids:list
    data_dir:Path
    init_pairs:object|None=None
    p_oracle:np.ndarray|None=None

    @property
    def n(self): return len(self.ids)
    @property
    def seed_range(self): return range(6100,6200) if self.name=='3dprinting' else range(5000,5100)


def _zscore_scale(X):
    X=np.asarray(X,float); mu=X.mean(axis=0); sd=X.std(axis=0); sd=np.where(sd>1e-12,sd,1)
    z=(X-mu)/sd;return z/max(1.,float(np.max(np.linalg.norm(z,axis=1))))


def load_task(case):
    assert case in CASES
    p=ROOT/'data'/case
    if case=='3dprinting':
        import pandas as pd
        df=pd.read_csv(p/'TARGET_ORACLE_V2_CANDIDATE_SCORES.csv').sort_values('history_index').reset_index(drop=True)
        r=pd.read_csv(p/'SOURCE_ADVICE_RANKING.csv').set_index('candidate_id')
        ids=df['candidate_id'].tolist()
        ranks=r.loc[ids,'advice_rank'].to_numpy(dtype=float)
        src=1.-(ranks-1.)/(len(ranks)-1.)
        # Rank only: the frozen 3D source manifest forbids using latent source scores.
        prior=(src+1e-12)/(src+1e-12).sum()
        z=np.load(p/'TARGET_ORACLE_V2_MODEL.npz',allow_pickle=False)
        feats=list(z['parameter_names']);X=_zscore_scale(df[feats].to_numpy(float))
        mat=np.full((len(ids),len(ids)),.5,float)
        tab=pd.read_csv(p/'TARGET_ORACLE_V2_ALL_PAIRS.csv')
        ii=tab.history_index_i.to_numpy(int);jj=tab.history_index_j.to_numpy(int)
        mat[ii,jj]=tab.p_i_preferred_over_j.to_numpy(float);mat[jj,ii]=1.-mat[ii,jj]
        return Task(case,X,src,prior,df.oracle_utility.to_numpy(float),df.oracle_utility_normalized.to_numpy(float),
            'oracle latent utility',ids,p,pd.read_csv(p/'INITIAL_PAIRS.csv'),mat)
    if case=='cof_xekr':
        with np.load(p/'COF_XeKr_common.npz',allow_pickle=False) as a: c={k:a[k] for k in a.files}
        ids=c['candidate_id'].tolist();s=c['source'].astype(float)
        # Kept as actual LF rather than constructing synthetic source labels.
        shifted=s-s.min()+1e-12; prior=shifted/shifted.sum()
        return Task(case,np.asarray(c['Xn'],float),s,prior,np.asarray(c['target'],float),
            np.asarray(c['utility'],float),'COF HF score',ids,p)
    with np.load(p/'FROZEN_COMMON.npz') as a:c={k:a[k] for k in a.files}
    ids=list(range(len(c['target'])));s=c['source'].astype(float)
    prior=(s+1e-12)/(s+1e-12).sum()
    return Task(case,np.asarray(c['Xn'],float),s,prior,np.asarray(c['target'],float),
        np.asarray(c['utility'],float),'PCE percentage points',ids,p)


def stable_uniform(*parts):
    b='|'.join(str(v) for v in parts).encode()
    return int.from_bytes(hashlib.sha256(b).digest()[:8],'big')/2**64


def legacy_init_stream(task,seed):
    # Legacy HOPV/COF preparation: the pool is *drawn and discarded*, preserving
    # the legacy six starting pairs and the subsequent 24 uniforms when full pool is used.
    h=int(hashlib.blake2b((('HOPV15-M06-2X' if task.name=='hopv15_full343' else 'COF-XeKr')+str(seed)).encode(),digest_size=8).hexdigest(),16)%(2**32-1)
    rng=np.random.default_rng(h);pool_size=min(30,task.n)
    for _ in range(18):rng.choice(task.n,pool_size,replace=False)
    init=[]
    for _ in range(6):
        i,j=rng.choice(task.n,2,replace=False);init.append((int(i),int(j)))
    return init,rng.random(24),rng.random(24)


def initial_pairs_and_stream(task,seed):
    if task.name=='3dprinting':
        g=task.init_pairs[task.init_pairs.seed==seed].sort_values('initial_round')
        assert len(g)==6
        pairs=list(zip(g.history_index_a.astype(int),g.history_index_b.astype(int)))
        return pairs,None,None
    return legacy_init_stream(task,seed)


def evaluate_feedback(task,seed,i,j,index,stream=None):
    if i==j:raise ValueError('self-comparison')
    a,b=sorted((int(i),int(j)))
    if task.name=='3dprinting':
        prob=float(task.p_oracle[a,b]);uniform=stable_uniform('CoFEI-ENG16-v1',task.name,seed,a,b)
    else:
        uniform=float(stream[index])
        diff=float(task.target_norm[a]-task.target_norm[b]);prob=1/(1+np.exp(-np.clip(8*diff,-45,45)))
    y=1 if uniform<prob else -1
    return (y if i==a else -y),uniform,prob
