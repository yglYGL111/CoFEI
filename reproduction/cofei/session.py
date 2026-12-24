"""CoFEI returns the observed winner. A pool controls challenger eligibility."""
from __future__ import annotations

from dataclasses import asdict, replace
from math import fsum
from time import perf_counter
import traceback
import warnings

from cofei import engine, policy
from cofei.design import key
from cofei.storage import encode


# Adapter role controls fitting only. Only native fusion passes source scores into the learner.
ADAPTER = {
    "Duel": "Duel", "DuelD": "B", "Native": "A", "NativeD": "B",
    "DuelFixed": "Duel", "DuelOpen": "Duel", "DuelAll": "Duel",
}
GATE = {
    "Native": "A", "NativeD": "A", "DuelD": "Duel", "DuelAll": "SP",
}
ARMS = tuple(ADAPTER)


def adapter_job(job):
    """Map only the backend assignment. Checkpoints retain the new arm ID."""
    mapped = replace(job, arm=ADAPTER[job.arm])
    if mapped.arm == "A" and job.module != "M5":
        mapped = replace(mapped, env="None", level=0.0, source_seed=None)
    return mapped


def choose(arm, h, pool, blocked, view, past, current, learner_rec, previous):
    """One online query. No feedback function or evaluation ranks are in scope."""
    if len(h) != len(past) or not 6 <= len(h) < 24:
        raise ValueError("invalid decision epoch")
    policy.validate_view(view, pool, blocked)
    ids = tuple(map(int, view.ranked))
    q0 = policy.edge(ids[0], view.opponents[ids[0]])
    if arm not in ADAPTER:
        raise KeyError(arm)
    rule = GATE.get(arm, arm)
    s, f = (0, 0) if rule == "A" else policy.counts(h, past)
    gamma, k = policy.gate(rule, s, f, len(ids))
    x = ids[0] if rule == "A" else policy.source_best(ids[:k], current)
    base = learner_rec if previous is None else previous
    collision = x == base
    blocked_proposal = not collision and policy.edge(base, x) in blocked
    challenger = x
    if collision or blocked_proposal:
        # 3D forbids repetition in either orientation. All other settings
        # reach this branch only if the proposal equals the incumbent.
        legal = (i for i in ids if i != base and policy.edge(base, i) not in blocked)
        challenger = policy.source_best(legal, current) if arm == "DuelAll" else next(legal)
    action = policy.edge(base, challenger)
    if action in blocked or challenger not in ids or base not in action:
        raise ValueError("invalid returning-incumbent comparison")
    if base not in ids and not any(base in row[:2] for row in h):
        raise ValueError("out-of-pool incumbent was never queried")
    return dict(
        round=len(h) - 5, pool=key(tuple(map(int, pool))), history=key(h),
        forbidden=sorted(blocked), cache_hit=False, S=s, F=f, gamma=float(gamma), k=k,
        q0=q0,
        matrix_seconds=0.0, choice="duel",
        x=x, action=action, changed=action != q0, native_rank=ids.index(x) + 1,
        focal_loss=float(view.scores[ids[0]] - view.scores[x]),
        min_eligible=float(min(view.scores[i] for i in ids[:k])),
        incumbent=base, challenger=challenger, collision=collision,
        blocked_proposal=blocked_proposal, outside=base not in ids,
        native_ranking=ids,
    )


def session(job, progress):
    if job.arm not in ADAPTER:
        if job.arm not in policy.ARMS:
            raise KeyError(job.arm)
        return engine.session(job, progress)
    start = perf_counter()
    mapped = adapter_job(job)
    data = engine.load(mapped)
    fits, rounds = progress["fits"], progress["rounds"]
    model = engine.Decisions(mapped, engine.build(mapped, data), data.public(mapped.arm), fits)
    h = ()

    def observe(t, q):
        progress["pending"] = dict(n=t, q=q, history=key(h))
        return engine.extension(h, q, data.feedback(t, *q))

    for t, pair in enumerate(data.initial):
        h = observe(t, policy.edge(*pair))
    initial = h
    state, rec = model.fit(h)
    initial_rec = rec
    previous = None
    u = data.utility
    best = max(float(u[i]) for row in h for i in row[:2])
    for t, pool in enumerate(data.pools, 6):
        blocked = frozenset(row[:2] for row in h) if model.forbid else frozenset()
        with engine.isolated(model._seed(t)):
            view = state.view(pool, blocked)
        meta = choose(job.arm, h, pool, blocked, view, data.sources[:t],
                      data.sources[t], rec, previous)
        q = meta["action"]
        h = observe(t, q)
        y = h[-1][2]
        winner = q[int(y < 0)]
        previous = winner
        state, rec = model.fit(h)
        delivered = winner
        pair_best = max(float(u[i]) for i in q)
        best = max(best, pair_best)
        meta.update(label=y, winner=winner, learner_rec=rec, rec=delivered,
                    regret=1 - float(u[delivered]), AIP=1 - pair_best,
                    BQR=1 - best, focal_regret=1 - float(u[meta["x"]]))
        rounds.append(meta)
    if (len(h) != 24 or len(rounds) != 18 or len(fits) != 19
            or any(row["hypothetical"] for row in fits)):
        raise RuntimeError("incorrect feedback or fitting budget")
    if model.forbid and len({row[:2] for row in h}) != 24:
        raise RuntimeError("repeated engineering pair")
    return dict(
        **asdict(job), status="COMPLETE", initial=initial, initial_rec=initial_rec,
        adapter_arm=mapped.arm, n=data.n, domain="full" if data.full_terminal else "queried",
        source_hashes=[None if v is None else engine.digest_array(v) for v in data.sources],
        target_hash=engine.digest_array(u), feature_hash=engine.digest_array(data.x),
        feedback_scheme="round_uniform" if data.coins else "3D_pair_seed",
        feedback_hash=engine.digest_array(data.coins) if data.coins else key(("3D", job.seed)),
        rounds=rounds, fits=fits, real_fits=19, hypothetical_fits=0,
        final_id=rounds[-1]["rec"], final_regret=rounds[-1]["regret"], learner_final_id=rec,
        learner_final_regret=1 - float(u[rec]), BQR=1 - best,
        AIP=fsum(row["AIP"] for row in rounds) / 18,
        matrix_seconds=0.0, seconds=perf_counter() - start,
    )


def attempt(job):
    """Apply the same retry, exception capture and strict JSON checks as run.attempt."""
    from cofei import run
    if job.arm not in ADAPTER:
        if job.arm not in policy.ARMS:
            raise KeyError(job.arm)
        return run.attempt(job)
    try:
        import resource
    except ImportError:  # local Windows checks
        resource = None
    errors = []
    start = perf_counter()
    for n in (1, 2):
        progress = dict(rounds=[], fits=[])
        t0 = perf_counter()
        with warnings.catch_warnings(record=True) as events:
            warnings.simplefilter("once")
            try:
                record = session(job, progress)
                encode(record)
            except Exception as exc:
                errors.append(dict(kind=type(exc).__name__, message=str(exc),
                                   detail=traceback.format_exc(), attempt=n,
                                   **run.error_context(progress), seconds=perf_counter() - t0,
                                   warnings=[str(w.message) for w in events]))
                if n == 1:
                    continue
                record = dict(**asdict(job), status="FAILED")
            record.update(attempts=n, errors=errors, elapsed=perf_counter() - start,
                          warnings=[str(w.message) for w in events],
                          peak_process_rss_kib=(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                                                if resource else None))
            return record
