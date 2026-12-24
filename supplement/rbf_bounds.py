"""Numerical constants for Appendix B.3, with no training or outcome inputs.

The terminal inequalities are conditional. This calculation does not estimate
the net forecast score, terminal error or mean predicted loss.
"""
from decimal import Decimal as D, localcontext, ROUND_CEILING, ROUND_FLOOR
from math import comb


N, INITIAL, POOL, T, SCALE = 320, 6, 30, 18, 8


def sigmoid(x):
    return 1 / (1 + (-D(x)).exp())


def missed_best():
    pair_count, pool_count = comb(N, 2), comb(N, POOL)
    return sum((D(comb(N - j, 2)) / pair_count) ** INITIAL
               * (D(comb(N - j, POOL)) / pool_count) ** T
               for j in range(1, N)) / (N - 1)


def initial_winners():
    # pi[j] is the strict-order probability of avoiding the bottom j ranks.
    # The dynamic program minimizes over contiguous tie groups.
    loss = [sigmoid(-D(SCALE) * d / (N - 1)) for d in range(N)]
    prefix = [D(0)]
    for p in loss[1:]:
        prefix.append(prefix[-1] + p)
    pi = []
    for j in range(N + 1):
        cross = sum(prefix[N - 1 - i] - prefix[j - 1 - i] for i in range(j))
        pi.append((1 - (D(comb(j, 2)) + cross) / comb(N, 2)) ** INITIAL)
    dp = [D(0)]
    for b in range(1, N + 1):
        dp.append(min(dp[a] + (pi[a] - pi[b]) * (a + b - 1) / (2 * (N - 1))
                      for a in range(b)))
    return dp[-1]


def penalty(x):
    return D(T) / SCALE * (1 + (x - 2) * sigmoid(min(x, 2)))


def allowance(bound, winner):
    lo, hi = D(0), D(1)
    for _ in range(128):
        mid = (lo + hi) / 2
        if penalty(SCALE * mid) + (mid if winner else 0) < bound:
            lo = mid
        else:
            hi = mid
    return hi


def constants():
    with localcontext() as ctx:
        ctx.prec = 50
        delta = missed_best()
        lower = initial_winners()
        up = lambda x: x.quantize(D("0.000001"), rounding=ROUND_CEILING)
        down = lambda x: x.quantize(D("0.00000001"), rounding=ROUND_FLOOR)
        bound = up(1 - delta - lower)
        r = allowance(bound, True)
        x = SCALE * r
        s = sigmoid(min(x, 2))
        slope = T * (s + (x - 2) * s * (1 - s) if x < 2 else s)
        gaps = [D(j) / (2 * (N - 1)) for j in range(2 * (N - 1) + 1)]
        risk, gap = max((d * sigmoid(-SCALE * d), d) for d in gaps)
        return {
            "Delta_T lower": down(delta), "L lower": down(lower),
            "baseline before subtracting nu": bound,
            "one-step risk upper": risk.quantize(D("0.000000001"), rounding=ROUND_CEILING),
            "maximizing gap in units of 1/319": gap * (N - 1),
            "conditional fitted allowance": up(allowance(bound, False)),
            "conditional winner intercept": up(r),
            "conditional winner slope": up(slope / (1 + slope)),
        }


if __name__ == "__main__":
    for name, value in constants().items():
        print(f"{name}: {value.normalize()}")
