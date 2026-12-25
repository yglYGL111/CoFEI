"""Exact and Monte Carlo two-sided sign-flip tests used by the paper."""

MC_SEED = 20261217
DRAWS = 99999

def _units(values):
    """Convert binary64 differences to integer units to preserve all tail ties."""
    ratios = [float(v).as_integer_ratio() for v in values]
    if not ratios:
        raise ValueError("No paired differences")
    scale = max(b for _, b in ratios)
    return [a * (scale // b) for a, b in ratios]

def _signed_sums(values):
    totals = [0]
    for v in values:
        totals = [s - v for s in totals] + [s + v for s in totals]
    return totals

def sign_flip(values, *, engineering=False):
    """Two-sided exact test (up to 15 families) or Monte Carlo test on case seeds."""
    differences = _units(values)
    observed = abs(sum(differences))
    if not observed:
        return 1.0
    if not engineering:
        if len(differences) > 15:
            raise ValueError("Benchmark test requires <= 15 families")
        totals = _signed_sums(differences)
        return sum(abs(z) >= observed for z in totals) / len(totals)
    # Each uniform 10-bit word selects an independent block of ten fair signs.
    # Small lookup tables preserve exact sums even when signs cancel to a tie.
    import numpy as np

    rng = np.random.default_rng(MC_SEED)
    dtype = np.int64 if sum(map(abs, differences)) < (1 << 63) else object
    totals = np.zeros(DRAWS, dtype=dtype)
    for i in range(0, len(differences), 10):
        sums = np.asarray(_signed_sums(differences[i:i+10]), dtype=dtype)
        totals += sums[rng.integers(len(sums), size=DRAWS)]
    return float((1 + np.count_nonzero(np.abs(totals) >= observed)) / (DRAWS + 1))

def holm(pvalues):
    """Return Holm-adjusted p-values in input order."""
    result = [None] * len(pvalues)
    last = 0.
    valid = sorted((p, i) for i, p in enumerate(pvalues) if p is not None)
    for rank, (p, i) in enumerate(valid):
        if not 0 <= p <= 1:
            raise ValueError("Invalid p-value")
        last = max(last, min(1., p * (len(pvalues) - rank)))
        result[i] = last
    return result
