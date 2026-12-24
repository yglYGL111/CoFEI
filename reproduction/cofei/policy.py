"""The policy sees only the current source, observed evidence and candidate view."""
from fractions import Fraction as F
from math import isfinite
from random import Random
ARMS = ('A','B','E1','E2','E3','E6','E7','SP','RP')


def ranks(values):
    """Zero-based average ranks divided by N-1, exactly, including ties."""
    n = len(values)
    if n < 2 or not all(isfinite(v) for v in values):
        raise ValueError("invalid source vector")
    idx = sorted(range(n), key=values.__getitem__)
    ans = [None] * n
    low = 0
    while low < n:
        high = low + 1
        while high < n and values[idx[high]] == values[idx[low]]:
            high += 1
        r = F(low + high - 1, 2 * (n - 1))
        for i in idx[low:high]:
            ans[i] = r
        low = high
    return tuple(ans)


def edge(i,j):
    i,j = int(i),int(j)
    if i == j:
        raise ValueError("self comparison")
    return (i,j) if i < j else (j,i)


def counts(h, past):
    if len(h) != len(past):
        raise ValueError("only as-of source scores may vote")
    s = f = 0
    for (i,j,y),raw in zip(h,past):
        if raw is None:
            continue
        d = y * (float(raw[i])-float(raw[j]))
        s += d > 0
        f += d < 0
    return s,f


def authority(s,f):
    if min(s,f) < 0:
        raise ValueError("negative count")
    return F(max(s-f,0),s+f+1)


def nearest_k(g,m):
    # Integer comparison, including exact half ties downward.
    v = F(g)*(m-1)
    z, r = divmod(v.numerator, v.denominator)
    return 1 + z + int(2*r > v.denominator)


def gate(arm,s,f,m):
    g = authority(s,f)
    if arm in ('A','B','RP'):
        return F(0),1
    if arm == 'E1':
        return F(1,2),m
    if arm == 'SP':
        return F(1),m
    if arm == 'DuelFixed':
        g = F(1,2)
    if arm == 'E3':
        from scipy.stats import beta
        import math
        g = max(0.,2*float(beta.ppf(.1,s+1,f+1))-1)
        return g,1+math.ceil(g*(m-1)-.5-1e-12)
    if g and arm in ('DuelOpen','E2'):
        return g,m
    return g,nearest_k(g,m)


def source_best(ids, raw):
    return int(min(ids, key=lambda i:(-float(raw[i]),i)))


def fusion(view,raw,g):
    ids = view.ranked
    native = ranks([view.scores[i] for i in ids])
    external = ranks([raw[i] for i in ids])
    score = {i:float((1-g)*a+g*b) for i,a,b in zip(ids,native,external)}
    mx = max(score.values())
    return min(i for i in ids if mx-score[i] <= 1e-12)


def validate_view(view,pool,blocked):
    ids = view.ranked
    if len(set(pool)) != len(pool):
        raise ValueError("duplicate active candidates")
    if blocked:
        eligible = {i for i in pool if any(i!=j and edge(i,j) not in blocked for j in pool)}
    else:
        eligible = set(pool)
    if len(ids)<2 or len(ids)!=len(eligible) or set(ids)!=eligible:
        raise ValueError("invalid legal focal domain")
    for i in ids:
        if not isfinite(view.scores[i]) or view.opponents[i] not in eligible:
            raise ValueError("invalid native ranking")
        if edge(i,view.opponents[i]) in blocked:
            raise ValueError("native pair forbidden")


def decide(arm,h,pool,blocked,view,raw,s,f,random_key):
    if arm not in ARMS:
        raise KeyError(arm)
    validate_view(view,pool,blocked)
    ids = view.ranked
    x0 = ids[0]
    q0 = edge(x0,view.opponents[x0])
    g,k = gate(arm,s,f,len(ids))
    q = q0
    x = x0
    meta = dict(S=int(s),F=int(f),gamma=float(g),k=k,q0=q0,qN=None,qE=None,
                same_edge=None,choice='base',matrix_seconds=0.)
    if arm == 'RP':
        legal = [edge(i,j) for i in sorted(pool) for j in sorted(pool)
                 if i<j and edge(i,j) not in blocked]
        q = Random(random_key).choice(legal)
        x = q[0]
        meta['choice']='random'
    elif g > 0:
        if raw is None:
            raise ValueError("source needed")
        x = fusion(view,raw,g) if arm in ('E1','E2') else source_best(ids[:k],raw)
        qn = edge(x, view.opponents[x])
        qe = edge(x,source_best((j for j in ids if j!=x and edge(x,j) not in blocked),raw))
        meta.update(qN=qn,qE=qe,same_edge=qn==qe)
        if qn == qe:
            q, meta['choice'] = qe, 'same'
        elif arm in ('E6','SP'):
            q, meta['choice'] = qe, 'external'
        else:
            q, meta['choice'] = qn, 'native'
    if q in blocked or not set(q).issubset(ids):
        raise ValueError("illegal action")
    meta.update(x=int(x),native_rank=ids.index(x)+1,action=q,changed=q!=q0,
                focal_loss=float(view.scores[x0]-view.scores[x]),
                min_eligible=float(min(view.scores[i] for i in ids[:k])))
    if view.acq is not None:
        meta.update(acquisition_loss=float(view.acq(*q0)-view.acq(*q)),
                    response_loss=float(view.scores[x]-view.acq(*q)))
    return meta
