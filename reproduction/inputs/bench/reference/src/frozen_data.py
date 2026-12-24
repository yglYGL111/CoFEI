"""Frozen input reader. No source generation; canonical never enters a learner."""
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import zipfile, io, hashlib, json, itertools
from scipy.stats import rankdata

CONDITIONS = [('structural',d) for d in [.1,.2,.3,.7,.8,.9]] + [('mismatch',0.),('harmful',.2)]
@dataclass(frozen=True)
class Features:
    name: str
    family: str
    category: str
    X: np.ndarray
@dataclass(frozen=True)
class Task:
    features: Features
    utility: np.ndarray
    objective: np.ndarray

def sha256(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def condition_name(kind,delta): return f'{kind}:{delta:.3f}'
def source_name(task,kind,delta,seed): return f'{task}__{kind}__{delta:.3f}__s{seed}.npz'
class Bank:
    def __init__(self,root):
        self.root=Path(root)
        self.cache=self.root/'task_bank.npz'
        z=np.load(self.cache,allow_pickle=False)
        self.tasks={}
        for i,n in enumerate(z['names']):
            X=z[f'X_{i}'].copy(); u=z[f'U_{i}'].copy(); o=z[f'O_{i}'].copy()
            for a in (X,u,o): a.flags.writeable=False
            f=Features(str(n),str(z['families'][i]),str(z['categories'][i]),X)
            self.tasks[str(n)]=Task(f,u,o)
        self.sources=zipfile.ZipFile(self.root/'sources.zip')
    def source(self,task,kind,delta,seed):
        n='sources/'+source_name(task,kind,delta,seed)
        with np.load(io.BytesIO(self.sources.read(n)),allow_pickle=False) as z:
            assert np.array_equal(z['candidate_id'],np.arange(320))
            a=z['raw_score'].copy(); a.flags.writeable=False; return a
    def audit(self):
        canonical=zipfile.ZipFile(self.root/'canonical.zip')
        assert len(self.tasks)==30 and len({t.features.family for t in self.tasks.values()})==15
        assert len([n for n in self.sources.namelist() if n.endswith('.npz')])==960
        assert len([n for n in canonical.namelist() if n.endswith('.npz')])==960
        task_rows=[]; source_rows=[]
        for name,t in self.tasks.items():
            X,u,o=t.features.X,t.utility,t.objective
            assert X.shape[0]==320 and u.shape==o.shape==(320,)
            assert np.isfinite(X).all() and np.isfinite(u).all() and np.isfinite(o).all()
            assert ((X>=0)&(X<=1)).all() and ((u>=0)&(u<=1)).all()
            assert np.allclose(u,(rankdata(-o,method='average')-1)/319)
            task_rows.append(dict(task=name,family=t.features.family,category=t.features.category,dim=X.shape[1],n=320,target_tie_groups=len(np.unique(u))))
            for (kind,d),seed in itertools.product(CONDITIONS,range(100,104)):
                key=source_name(name,kind,d,seed); sb=self.sources.read('sources/'+key); cb=canonical.read('canonical/'+key)
                s=np.load(io.BytesIO(sb),allow_pickle=False); c=np.load(io.BytesIO(cb),allow_pickle=False); score=s['raw_score']
                assert str(s['task'])==name and str(s['advice_type'])==kind
                assert float(s['delta'])==d and int(s['source_seed'])==seed
                assert score.shape==(320,) and np.isfinite(score).all()
                assert np.array_equal(s['candidate_id'],np.arange(320))
                g=c['group_id']; gs=c['group_score']; assert g.shape==(320,)
                assert np.allclose(gs[g],score,rtol=0,atol=1e-10)
                assert np.all(np.diff(gs)<0)
                assert np.allclose(c['weak_rank'],(len(gs)-1-g)/max(len(gs)-1,1))  # normalized weak-order groups, not candidate average ranks
                i,j,y=c['i'],c['j'],c['y']; assert i.shape==j.shape==y.shape
                assert ((i>=0)&(i<320)&(j>=0)&(j<320)&(i!=j)).all()
                assert np.array_equal(np.sign(score[i]-score[j]),y)
                # Validate exact tied group partition, not just saved edges.
                assert len(gs)==len(np.unique(score))
                source_rows.append(dict(object=key,source_sha256=hashlib.sha256(sb).hexdigest(),canonical_sha256=hashlib.sha256(cb).hexdigest(),groups=len(gs),edges=len(y)))
        return dict(status='PASS',tasks=task_rows,sources=source_rows,input_sha256={p.name:sha256(p) for p in self.root.iterdir() if p.is_file()},source_count=960,family_count=15,interaction_seeds=list(range(200,216,2)),source_seeds=list(range(100,104)),conditions=CONDITIONS)

def randomness(name,seed):
    """Exact original prepare_seed stream up to u2, without latent-source generation."""
    h=int(hashlib.blake2b((name+str(seed)).encode(),digest_size=8).hexdigest(),16)%(2**32-1)
    rng=np.random.default_rng(h)
    pools=np.stack([rng.choice(320,30,replace=False) for _ in range(18)])
    init=[tuple(map(int,rng.choice(320,2,replace=False))) for _ in range(6)]
    fu=rng.random(24); fu2=rng.random(24)
    return pools,init,fu,fu2
