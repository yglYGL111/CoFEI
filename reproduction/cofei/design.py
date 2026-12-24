"""Formal session identity and model registry."""
from dataclasses import asdict
from hashlib import sha256
import json

from .api import Job

MAIN = ('PI','SL','CB')
FOUR = ('PI','API','SL','CB')
M1 = tuple(f'{prefix}{i:02d}' for prefix,n in zip('BLTGN',(6,7,4,3,3))
           for i in range(1,n+1))
def key(obj):
    if isinstance(obj,Job):
        obj = asdict(obj)
    return sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True,allow_nan=False,
                             separators=(',',':')).encode()).hexdigest()


def seeds(module):
    return ((101,103),(208,210,212,214)) if module=='M6' else ((100,102),(200,202,204,206))
