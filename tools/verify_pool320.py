"""Audit the full-library trajectories and source-free controls without refitting.

The frozen benchmark supplies the six initial comparisons, feedback stream,
utilities and source scores. Candidate availability is always the full library.
The recorded native ranks can be checked for eligibility, but reconstructing
the ranking and verifying the exact fallback choice require model replay.
"""
import csv
from functools import lru_cache
import gzip
from itertools import product
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "supplement" / "pool320"
sys.path.insert(0, str(ROOT / "reproduction"))
from cofei import bench, engine  # noqa: E402
from cofei.api import Job  # noqa: E402
from cofei.design import seeds  # noqa: E402


def records(name):
    with gzip.open(DATA / name, "rt", encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def planned():
    for batch, module in (("M2-M3", "M2"), ("M6", "M6")):
        sources, interactions = seeds(module)
        # The native control runs once per task, learner and interaction seed.
        yield from product((batch,), bench.TASKS, ("PI", "CB"), interactions,
                           ("None",), (0.,), (None,), ("Native challenger",))
        for env, (_, levels) in bench.LEVELS.items():
            yield from product((batch,), bench.TASKS, ("PI", "CB"), interactions,
                               (env,), levels, sources, ("CoFEI", "Binary access"))


@lru_cache(maxsize=960)
def source_positions(task, env, level, source_seed):
    """Zero-based global position, with source ties resolved by candidate ID."""
    scores = bench._source(task, bench.LEVELS[env][0], level, source_seed)
    order = sorted(range(320), key=lambda x: (-float(scores[x]), x))
    return {x: pos for pos, x in enumerate(order)}


def width(arm, s, f):
    if arm == "Native challenger":
        return 1
    if arm == "Binary access":
        return 320 if s > f else 1
    # Round 319 times the authority to the nearest integer, breaking ties down.
    q, rem = divmod(319 * max(0, s - f), s + f + 1)
    return 1 + q + int(2 * rem > s + f + 1)


def score(row, name, expected):
    if not math.isclose(float(row[name]), expected, rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"incorrect {name} at comparison {row.get('comparison', 24)}")


def check(session, key, rounds, initial_recs):
    batch, task, model, seed, env, level, source_seed, arm = key
    # All arms use the original random stream. Only the two guided arms read scores.
    # bench.load consumes the original pool draws before drawing pairs and coins.
    module = "M6" if batch == "M6" else "M2"
    native = arm == "Native challenger"
    data = bench.load(Job(module, task, model, "A" if native else "Duel",
                          env, level, source_seed, seed))
    if session["feedback_hash"] != engine.digest_array(data.coins):
        raise ValueError("incorrect feedback stream")
    pos = None if native else source_positions(task, env, level, source_seed)
    u = data.utility
    s = f = 0
    initial = json.loads(session["initial"])
    if len(initial) != 6:
        raise ValueError("incorrect initialization budget")
    seen = {x for pair in data.initial for x in pair}
    best = max(u[x] for x in seen)
    base = int(session["initial_rec"])
    if base not in seen or initial_recs.setdefault((task, model, seed), base) != base:
        raise ValueError("invalid or inconsistent initial recommendation")
    aip = []
    for t in range(24):
        if t < 6:
            i, j, y = initial[t]
            if (i, j) != data.initial[t]:
                raise ValueError(f"incorrect initial pair at comparison {t + 1}")
        else:
            row = next(rounds, None)
            if row is None or row["id"] != session["id"] or int(row["comparison"]) != t + 1:
                raise ValueError(f"missing or unexpected round at comparison {t + 1}")
            k = width(arm, s, f)
            if (int(row["S"]), int(row["F"]), int(row["k"])) != (s, f, k):
                raise ValueError(f"wrong authority at comparison {t + 1}")
            x, c = int(row["nominee"]), int(row["challenger"])
            # At most 320-k higher-priority candidates can be outside the region.
            # At k=320 this identifies the exact nominee from the source alone.
            if (not 0 <= x < 320 or not 1 <= int(row["native_rank"]) <= k
                    or (pos is not None and pos[x] > 320 - k)):
                raise ValueError(f"ineligible nominee at comparison {t + 1}")
            i, j, y = int(row["left"]), int(row["right"]), int(row["label"])
            if (int(row["incumbent"]) != base or int(row["collision"]) != int(x == base)
                    or (x != base and c != x) or not 0 <= i < j < 320
                    or [i, j] != sorted((base, c))
                    or (pos is not None and x == base and k > 1 and pos[c] < pos[x])):
                raise ValueError(f"invalid challenger at comparison {t + 1}")
            base = i if y == 1 else j
            if int(row["winner"]) != base:
                raise ValueError(f"incorrect winner at comparison {t + 1}")
            pair_best = max(u[i], u[j])
            best = max(best, pair_best)
            aip.append(1 - pair_best)
            score(row, "regret", 1 - u[base])
            score(row, "AIP", aip[-1])
            score(row, "BQR", 1 - best)
        if y != data.feedback(t, i, j):
            raise ValueError(f"incorrect feedback at comparison {t + 1}")
        source = data.sources[t]
        if native:
            if source is not None:
                raise ValueError("native control has external scores")
            continue
        vote = y * (float(source[i]) - float(source[j]))
        s += int(vote > 0)
        f += int(vote < 0)
    if int(session["final_id"]) != base:
        raise ValueError("incorrect final recommendation")
    score(session, "final_regret", 1 - u[base])
    score(session, "AIP", math.fsum(aip) / 18)
    score(session, "BQR", 1 - best)


def main():
    remaining = set(planned())
    rounds = records("rounds.csv.gz")
    ids = set()
    initial_recs = {}
    complete = controls = 0
    for row in records("sessions.csv.gz"):
        source_seed = int(row["source_seed"]) if row["source_seed"] else None
        key = (row["batch"], row["task"], row["model"], int(row["seed"]), row["env"],
               float(row["level"]), source_seed, row["arm"])
        sid = row["id"]
        if row["pool"] != "320" or not sid or sid in ids or key not in remaining:
            raise ValueError(f"Duplicate or unexpected session {sid}, {key}")
        remaining.remove(key)
        ids.add(sid)
        if row["status"] == "FAILED":
            fields = ("initial", "initial_rec", "feedback_hash", "final_id", "final_regret", "AIP", "BQR")
            if (row["model"] != "PI" or not row["error_kind"].endswith("ModelFittingError")
                    or any(row[field] for field in fields)):
                raise ValueError(f"Unexpected failure record {sid}")
            continue
        if row["status"] != "COMPLETE" or row["error_kind"]:
            raise ValueError(f"Unexpected status for session {sid}")
        try:
            check(row, key, rounds, initial_recs)
        except (IndexError, KeyError, ValueError) as exc:
            raise ValueError(f"Session {sid}, {key}: {exc}") from exc
        complete += 1
        controls += int(row["arm"] == "Native challenger")
    if (remaining or len(ids) != 15840 or complete != 15835 or controls != 480
            or next(rounds, None) is not None):
        raise ValueError("Unexpected session or round coverage")
    print(f"Verified {len(ids):,} full-pool records, including {complete:,} complete sessions "
          f"({controls:,} Native challenger controls), "
          f"{18 * complete:,} active comparisons and {len(ids) - complete} recorded failures.")


if __name__ == "__main__":
    main()
