"""Session primitives. No execution on import. Only the simulator sees hidden targets."""
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import math
import random
import sys
from time import perf_counter
import numpy as np

from .design import key
from .policy import counts, decide, edge, source_best


def digest_array(values):
    x = np.ascontiguousarray(values)
    if x.dtype.hasobject:
        raise ValueError("object array not allowed")
    return hashlib.sha256(str((x.shape,x.dtype.str)).encode()+x.tobytes()).hexdigest()


def fit_metadata(value):
    """Keep failed solver diagnostics JSON-safe. Never used for scores or metrics."""
    if isinstance(value,dict):
        return {str(k):fit_metadata(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [fit_metadata(v) for v in value]
    if isinstance(value,(np.generic,np.ndarray)):
        return fit_metadata(value.tolist())
    if isinstance(value,float) and not math.isfinite(value):
        return {'nonfinite_solver_value':repr(value)}
    return value


@contextmanager
def isolated(seed):
    """Each operation has its own stream. One process handles one session at a time."""
    py = random.getstate()
    np_state = np.random.get_state()
    torch = sys.modules.get('torch')
    if torch is not None:
        saved, dtype = torch.get_rng_state(), torch.get_default_dtype()
    try:
        random.seed(seed)
        np.random.seed(seed)
        if torch is not None:
            torch.random.default_generator.manual_seed(seed)
        yield
    finally:
        random.setstate(py)
        np.random.set_state(np_state)
        if torch is not None:
            torch.set_rng_state(saved)
            torch.set_default_dtype(dtype)


def validate_data(job, data):
    if len(data.initial)!=6 or len(data.pools)!=18 or len(data.sources)!=24:
        raise ValueError("unexpected horizon")
    if len(data.utility)!=data.n or not all(0<=u<=1 for u in data.utility):
        raise ValueError("invalid evaluation ranks")
    init = [edge(*e) for e in data.initial]
    if any(a<0 or b>=data.n for a,b in init):
        raise ValueError("invalid initialization")
    if data.forbidden_repeats and len(set(init))!=6:
        raise ValueError("repeated initial pair")
    for pool in data.pools:
        if len(pool)!=len(set(pool)) or min(pool)<0 or max(pool)>=data.n:
            raise ValueError("invalid pool")
    for raw in data.sources:
        if raw is None:
            if job.arm not in ('A','RP'):
                raise ValueError("missing source")
        elif job.arm in ('A','RP') or len(raw)!=data.n or not np.isfinite(raw).all():
            raise ValueError("invalid source")
    if job.module!='M5':
        if data.n!=320 or any(len(p)!=30 for p in data.pools) or len(data.coins)!=24:
            raise ValueError("benchmark contract violated")
    elif data.full_terminal!=(job.task=='HOPV15'):
        raise ValueError("incorrect engineering terminal domain")


def load(job):
    if job.module=='M5':
        from . import engineering as provider
    else:
        from . import bench as provider
    data = provider.load(job)
    validate_data(job,data)
    return data


def build(job,data):
    if job.module=='M1':
        from . import m1 as backend
    elif job.module=='M5':
        from . import engineering as backend
    else:
        from . import bench as backend
    return backend.build(job,data.public(job.arm))


class Decisions:
    """No simulator, future labels, hidden utilities or future source scores."""
    def __init__(self, job, adapter, public, progress=None):
        self.adapter = adapter
        self.arm = job.arm
        self.n = public.n
        self.full = public.full_terminal
        self.forbid = public.forbidden_repeats
        self.stream = (job.task,int(job.seed))
        self.trace = [] if progress is None else progress

    def _seed(self,n):
        return int(key((*self.stream,n))[:8],16)

    def fit(self,h):
        start = perf_counter()
        item = dict(n=len(h),history=key(h),last=h[-1],hypothetical=False,
                    stream=self._seed(len(h)),status='pending')
        self.trace.append(item)
        with isolated(item['stream']):
            state = self.adapter.fit(h)
            item['fit_info'] = fit_metadata(getattr(state,'fit_info',{}) or {})
            if not isinstance(item['fit_info'],dict):
                raise ValueError("invalid fit metadata")
            rec = int(state.rec())
        if not 0<=rec<self.n or (not self.full and not any(rec in (i,j) for i,j,_ in h)):
            raise ValueError("recommendation outside legal terminal domain")
        item.update(status='ok',seconds=perf_counter()-start,rec=rec)
        return state,rec

    def action(self,h,pool,past,current,state):
        if len(h)!=len(past) or len(h)<6 or len(h)>23:
            raise ValueError("not a decision epoch")
        blocked = frozenset((i,j) for i,j,_ in h) if self.forbid else frozenset()
        s,f = counts(h,past)
        with isolated(self._seed(len(h))):
            view = state.view(pool,blocked)
        decision = decide(self.arm,h,pool,blocked,view,current,s,f,
                          key(('random-pair',*self.stream,len(h))))
        decision.update(round=len(h)-5,pool=key(tuple(map(int,pool))),
                        history=key(h),forbidden=sorted(blocked),cache_hit=False)
        return decision


def extension(h,q,y):
    if y not in (-1,1) or q[0]>=q[1]:
        raise ValueError("target label or orientation")
    return h+((*q,int(y)),)


def session(job,progress):
    """Formal execution only. The preflight never calls this function."""
    start = perf_counter()
    data = load(job)
    model = Decisions(job,build(job,data),data.public(job.arm),progress['fits'])
    h = ()
    def observe(t,q):
        progress['pending'] = dict(n=t,q=q,history=key(h))
        return extension(h,q,data.feedback(t,*q))
    for t,pair in enumerate(data.initial):
        h = observe(t,edge(*pair))
    initial = h
    u = data.utility
    state,rec = model.fit(h)
    initial_rec = rec
    best = max(float(u[i]) for e in h for i in e[:2])
    rounds = progress['rounds']
    for t,pool in enumerate(data.pools,6):
        meta = model.action(h,pool,data.sources[:t],data.sources[t],state)
        q = meta['action']
        h = observe(t,q)
        state,rec = model.fit(h)
        pair_best = max(float(u[i]) for i in q)
        best = max(best,pair_best)
        meta.update(label=h[-1][2],rec=rec,regret=1-float(u[rec]),AIP=1-pair_best,
                    BQR=1-best,focal_regret=1-float(u[meta['x']]))
        rounds.append(meta)
    fits = progress['fits']
    trials = sum(i['hypothetical'] for i in fits)
    if len(h)!=24 or len(fits)!=19 or trials:
        raise RuntimeError("budget mismatch")
    return dict(**asdict(job),status='COMPLETE',initial=initial,initial_rec=initial_rec,
                n=data.n,domain='full' if data.full_terminal else 'queried',
                source_hashes=[None if v is None else digest_array(v) for v in data.sources],
                target_hash=digest_array(u),feature_hash=digest_array(data.x),
                feedback_scheme='round_uniform' if len(data.coins) else '3D_pair_seed',
                feedback_hash=digest_array(data.coins) if len(data.coins) else key(('3D',job.seed)),
                rounds=rounds,fits=fits,real_fits=19,hypothetical_fits=trials,
                final_id=rec,final_regret=rounds[-1]['regret'],BQR=1-best,
                AIP=math.fsum(row['AIP'] for row in rounds)/18,
                matrix_seconds=sum(row['matrix_seconds'] for row in rounds),
                seconds=perf_counter()-start)


def static_source(job):
    """Source-only, no learner, no label, never counted as a feedback session."""
    data = load(job)
    rec = source_best(range(data.n),data.sources[0])
    return dict(task=job.task,env=job.env,level=job.level,source_seed=job.source_seed,
                arm='SO',final_id=rec,final_regret=1-float(data.utility[rec]))
