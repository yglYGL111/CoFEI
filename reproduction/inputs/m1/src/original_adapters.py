"""Canonical pair ordering, tie rules and 320-item source edges."""
import itertools
import numpy as np
TIE = 1e-12

def pair_design(n=320,limit=320):
    rng=np.random.default_rng(8912);left=rng.permutation(n);right=rng.permutation(n)
    right=np.where(left==right,(right+1)%n,right)
    pairs=np.sort(np.stack((left,right),axis=1),axis=1)
    rng.shuffle(pairs)
    return pairs[:limit].copy()


def source_pairs(raw,limit=320):
    raw=np.asarray(raw,float)
    if raw.shape!=(320,) or not np.isfinite(raw).all():raise ValueError('invalid source')
    design=pair_design(limit=limit);out=[]
    for i,j in design:
        if raw[i]!=raw[j]:out.append(('external',int(i),int(j),int(i if raw[i]>raw[j] else j)))
    return out


def all_pairs(pool):return np.array(list(itertools.combinations(sorted(map(int,pool)),2)),dtype=int)


def argmax_tied(values,pairs):
    values=np.asarray(values,float)
    if not np.isfinite(values).all() or len(values)==0:raise ValueError('invalid acquisition')
    mx=values.max();indices=np.where(values>=mx-TIE)[0]
    return min(indices,key=lambda q:tuple(pairs[q]))


def ranked_ids(values,ids):
    """Repeated max within tolerance, with global ID tie order (no unstable sort)."""
    left=list(map(int,ids));out=[]
    while left:
        mx=max(values[x] for x in left);x=min(x for x in left if values[x]>=mx-TIE);out.append(x);left.remove(x)
    return out
