"""Refit the full-pool runs for Table A.4 and the Native challenger controls.

The benchmark draws the original sub-pools before drawing initial edges and
feedback coins. Keep that random stream, then offer the entire library at
every active step. Only the design identifiers enter the refit.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import csv
from functools import lru_cache
import gzip
import heapq
from itertools import islice
import json
import math
import sys

import replay  # Set single-threaded solver defaults before importing NumPy.
from cofei import bench, engine, policy, session
from cofei.api import Job
from cofei.design import seeds
import numpy as np

DATA = replay.HERE.parent / "supplement" / "pool320"
ARMS = {"CoFEI": replay.ALIASES["C"], "Binary access": replay.ALIASES["Binary"],
        "Native challenger": "Native"}
BATCHES = {"M2-M3": "M2", "M6": "M6"}
SIZE = 320


def ranking(scores):
    """Repeated maximum with the benchmark's absolute tolerance and ID tie rule."""
    if len(scores) != SIZE or not np.isfinite(scores).all():
        raise ValueError("invalid native scores")
    ids = np.argsort(-scores, kind="stable")
    v = scores[ids]
    tol = bench._module("reference/src/original_adapters.py").TIE
    # Stable sorting suffices unless two different scores can tie.
    if not np.any((v[1:] < v[:-1]) & (v[1:] >= v[:-1] - tol)):
        return tuple(ids.tolist())
    # The maximum can shift after each removal. A fixed grouping of ties
    # does not implement the repeated-maximum rule for overlapping intervals.
    pending, used, order = [], set(), []
    i = j = 0
    while len(order) < SIZE:
        while ids[i] in used:
            i += 1
        while j < SIZE and v[j] >= v[i] - tol:
            heapq.heappush(pending, int(ids[j]))
            j += 1
        x = heapq.heappop(pending)
        order.append(x)
        used.add(x)
    return tuple(order)


@lru_cache(maxsize=640)
def gp_step(task, seed, history):
    """Reuse only source-independent fits with identical ordered observations."""
    module = "M6" if seed in seeds("M6")[1] else "M2"
    native = Job(module, task, "PI", "A", "None", 0., None, seed)
    data = engine.load(native)
    model = engine.Decisions(native, engine.build(native, data), data.public(native.arm))
    state, rec = model.fit(history)
    if len(history) == 24:
        return rec, ()
    with engine.isolated(model._seed(len(history))):
        ei, mu = state.native.ei(state.queried)
        if state.prior is not None or not np.isfinite(mu).all():
            raise ValueError("invalid GP view")
        return rec, ranking(bench._gp_scores(ei, state.prior, state.method, state.t))


def refit(job):
    data = engine.load(session.adapter_job(job))
    if data.n != SIZE or data.forbidden_repeats:
        raise ValueError("unexpected benchmark design")
    rule = session.GATE.get(job.arm, job.arm)
    native = rule == "A"
    if any((source is None) != native for source in data.sources):
        raise ValueError("unexpected source assignment")
    history = ()
    seen = set()
    crowd = (bench._module("reference/src/crowd_native.py").CrowdBT(n=SIZE)
             if job.model == "CB" else None)

    def observe(pair):
        nonlocal history
        y = data.feedback(len(history), *pair)
        history = engine.extension(history, pair, y)
        winner = pair[int(y < 0)]
        if crowd is not None:
            crowd.update("target", *pair, winner)
        seen.update(pair)
        return y, winner

    for pair in data.initial:
        observe(policy.edge(*pair))
    initial = history
    if crowd is None:
        base, ids = gp_step(job.task, job.seed, history)
    else:
        queried = sorted(seen)
        base = bench._functions().tie_argmax(queried, crowd.mu[queried])
    initial_rec = base
    u = data.utility
    best = max(u[i] for i in seen)
    rounds = []
    for t in range(6, 24):
        if crowd is not None:
            ids = ranking(crowd.mu)
        s, f = (0, 0) if native else policy.counts(history, data.sources[:t])
        _, k = policy.gate(rule, s, f, len(ids))
        nominee = ids[0] if native else policy.source_best(ids[:k], data.sources[t])
        challenger = next(i for i in ids if i != base) if nominee == base else nominee
        pair = policy.edge(base, challenger)
        y, winner = observe(pair)
        if crowd is None:
            _, ids_next = gp_step(job.task, job.seed, history)
        pair_best = max(u[i] for i in pair)
        best = max(best, pair_best)
        rounds.append(dict(comparison=t + 1, S=s, F=f, k=k, nominee=nominee,
                           native_rank=ids.index(nominee) + 1, incumbent=base,
                           challenger=challenger, collision=int(nominee == base),
                           left=pair[0], right=pair[1], label=y, winner=winner,
                           regret=1 - u[winner], AIP=1 - pair_best, BQR=1 - best))
        base = winner
        if crowd is None:
            ids = ids_next
    return dict(status="COMPLETE", initial=initial, initial_rec=initial_rec,
                feedback_hash=engine.digest_array(data.coins), final_id=base,
                final_regret=1 - u[base], AIP=math.fsum(r["AIP"] for r in rounds) / 18,
                BQR=1 - best, rounds=rounds)


def attempt(job):
    if job.model == "CB":
        return refit(job)
    from botorch.exceptions.errors import ModelFittingError
    for i in range(2):
        try:
            return refit(job)
        except ModelFittingError as exc:
            if i:
                return dict(status="FAILED", error_kind=type(exc).__name__)


def rows(name):
    with gzip.open(DATA / name, "rt", encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def designs(args):
    rounds = rows("rounds.csv.gz")
    groups = set()
    wanted = set(args.id or ())
    for row in rows("sessions.csv.gz"):
        path = list(islice(rounds, 18)) if row["status"] == "COMPLETE" else []
        if (row["pool"] != "320" or row["status"] not in ("COMPLETE", "FAILED")
                or (row["status"] == "COMPLETE" and len(path) != 18)
                or any(r["id"] != row["id"] for r in path)):
            raise ValueError(f"misaligned archive at {row['id']}")
        if args.model and row["model"] != args.model:
            continue
        if args.mode == "sample":
            group = row["model"], row["arm"], row["env"]
            if not path or group in groups:
                continue
            groups.add(group)
        elif any(getattr(args, f) is not None and str(getattr(args, f)) != row[f]
                 for f in ("arm", "task", "env", "seed", "source_seed")):
            continue
        if args.id:
            if int(row["id"]) not in wanted:
                continue
            wanted.remove(int(row["id"]))
        source_seed = int(row["source_seed"]) if row["source_seed"] else None
        j = Job(BATCHES[row["batch"]], row["task"], row["model"], ARMS[row["arm"]],
                row["env"], float(row["level"]), source_seed, int(row["seed"]))
        src, interact = seeds(j.module)
        if j.arm == "Native":
            valid_source = j.source_seed is None and j.env == "None" and j.level == 0
        else:
            valid_source = (j.source_seed in src and j.env in bench.LEVELS
                            and j.level in bench.LEVELS[j.env][1])
        if j.model not in ("CB", "PI") or not valid_source or j.seed not in interact:
            raise ValueError(f"invalid design at {row['id']}")
        yield j, row, path
    if next(rounds, None) is not None:
        raise ValueError("orphan round")
    if wanted:
        raise ValueError(f"No matching record for session IDs {sorted(wanted)}")
    if args.mode == "sample" and len(groups) != (9 if args.model else 18):
        raise ValueError("incomplete sample coverage")


def difference(result, row, path):
    if result["status"] != row["status"]:
        return "status"
    if row["status"] == "FAILED":
        if result["error_kind"] != row["error_kind"].split(".")[-1]:
            return "error_kind"
        return
    if not replay.same(result["initial"], json.loads(row["initial"])):
        return "initial"
    for key in ("initial_rec", "feedback_hash"):
        if str(result[key]) != row[key]:
            return key
    if len(path) != 18:
        return "round count"
    for t, (step, ref) in enumerate(zip(result["rounds"], path, strict=True), 7):
        for k, value in step.items():
            if not replay.same(value, float(ref[k])):
                return f"comparison {t} {k}: {value} vs {ref[k]}"
    for key in ("final_id", "final_regret", "AIP", "BQR"):
        if not replay.same(result[key], float(row[key])):
            return key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("sample", "run"))
    parser.add_argument("--model", choices=("PI", "CB"))
    parser.add_argument("--arm", choices=("CoFEI", "Binary", "Native"))
    parser.add_argument("--task", choices=sorted(bench.TASKS))
    parser.add_argument("--env", choices=(*bench.LEVELS, "None"))
    parser.add_argument("--id", type=replay.positive, nargs="+", help="One or more full-pool session IDs")
    for field in ("source-seed", "seed", "limit", "workers"):
        parser.add_argument("--" + field, type=replay.positive,
                            default=1 if field == "workers" else None)
    args = parser.parse_args()
    if args.id and args.limit:
        parser.error("use either --id or --limit")
    if args.mode == "sample" and any(getattr(args, f) is not None for f in
                                    ("arm", "task", "env", "source_seed", "seed", "id", "limit")):
        parser.error("sample accepts only --model and --workers")
    if args.arm == "Binary":
        args.arm = "Binary access"
    if args.arm == "Native":
        args.arm = "Native challenger"
    replay.inputs(False)
    init = replay.init_worker if args.model != "CB" else None
    if init and args.workers == 1:
        init()
    pool = (ProcessPoolExecutor(args.workers, initializer=init)
            if args.workers > 1 else nullcontext())
    selected = islice(designs(args), args.limit)
    totals = Counter()
    with pool as executor:
        mapper = executor.map if executor else map
        while batch := list(islice(selected, 8 * args.workers)):
            results = mapper(attempt, (job for job, _, _ in batch))
            for (_, row, path), result in zip(batch, results, strict=True):
                bad = difference(result, row, path)
                if bad:
                    print(f"Session {row['id']} mismatch in {bad}", file=sys.stderr)
                    totals["mismatch"] += 1
                else:
                    totals[result["status"]] += 1
    if not totals:
        parser.error("no matching design")
    print("320-candidate refits:", dict(totals))
    return int(bool(totals["mismatch"]))


if __name__ == "__main__":
    raise SystemExit(main())
