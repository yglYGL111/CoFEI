"""HOPV15 full-343 recommendation with method-native learned state only.

PairwiseGP: full-bank pairwise posterior average win probability (Borda).
SplitLBI and Crowd-BT select the largest learned score in the full bank.
Never pass unobserved true target scores to the recommender.
"""
from __future__ import annotations
import numpy as np

def recommend_full_bank(model,method,n=343):
    if int(n)!=343:raise ValueError('This adapter is locked to HOPV FULL343')
    ids=np.arange(343,dtype=int)
    if method in ('PI','API'):
        scored,probs,_=model.scores(ids)
        scored=np.asarray(scored,int)
        if not np.array_equal(scored,ids):raise RuntimeError('GP posterior missing full candidates')
        if not np.isfinite(probs).all():raise RuntimeError('nonfinite GP Borda')
        scores=np.asarray(probs,float)
        rule='PairwiseGP full-343 posterior Borda'
    elif method in ('SL','CB'):
        scores=np.asarray(model.scores(),float)
        if scores.shape!=(343,) or not np.isfinite(scores).all():raise RuntimeError('invalid learned full-bank scores')
        rule='full-343 native learned score argmax'
    else:raise ValueError('unknown native method')
    mx=float(np.max(scores));winner=int(np.flatnonzero(scores>=mx-1e-12)[0])
    return winner,rule
