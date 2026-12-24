"""Cardinal point prior for HOPV15."""
import numpy as np
EPS = 1e-12

def cardinal_point_prior(source_raw):
    s=np.asarray(source_raw,dtype=float)
    if s.ndim!=1 or s.size!=343 or not np.isfinite(s).all():
        raise ValueError('HOPV FULL343 requires finite raw source M06-2X PCE for exactly 343 candidates')
    if np.any(s<0):raise ValueError('FULL343 cardinal PCE prior requires nonnegative frozen s')
    w=s+EPS
    p=w/w.sum()
    if not np.all(np.isfinite(p)) or np.any(p<=0) or not np.isclose(p.sum(),1.,rtol=0,atol=2e-15):
        raise RuntimeError('invalid cardinal prior')
    return p
