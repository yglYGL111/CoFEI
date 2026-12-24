"""Regenerate Figure 6 from both pool sizes, matching before aggregation."""
from collections import defaultdict
from pathlib import Path
from math import fsum, isclose, prod
import argparse
import csv
import gzip
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reproduction"))
from cofei import bench  # noqa: E402


def read(name):
    with gzip.open(Path(__file__).with_name(name), "rt", encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def weights(keys):
    # Equal weight per family, then model, task, source seed and interaction seed.
    children = defaultdict(set)
    for key in keys:
        for i, value in enumerate(key):
            children[key[:i]].add(value)
    return {key: 1 / prod(len(children[key[:i]]) for i in range(len(key))) for key in keys}


def trajectories():
    utility = {name: task.utility for name, task in bench._bank().tasks.items()}
    designs = defaultdict(dict)
    rounds = defaultdict(list)
    for row in read("mismatch_sessions.csv.gz"):
        task = row["task"]
        key = (bench.TASKS[task], row["model"], task, row["source_seed"], row["seed"])
        cell = (int(row["pool"]), row["arm"])
        if cell in designs[key] or row["env"] != "Mismatch":
            raise ValueError("Unexpected session key")
        designs[key][cell] = row
    for row in read("mismatch_rounds.csv.gz"):
        rounds[row["id"]].append(row)
    keys = [k for k, group in designs.items() if len(group) == 4
            and all(s["status"] == "COMPLETE" for s in group.values())]
    w = weights(keys)
    if len(designs) != 960 or len(keys) != 958 or not isclose(fsum(w.values()), 1.0):
        raise ValueError("Unexpected complete-case coverage")
    for pool in (30, 320):
        for policy in ("Binary access", "CoFEI"):
            counts, gains = [0.0] * 18, [0.0] * 18
            for key in keys:
                session = designs[key][pool, policy]
                u = utility[session["task"]]
                base = int(session["initial_rec"])
                nominations = set()
                path = rounds[session["id"]]
                if len(path) != 18:
                    raise ValueError("Incomplete trajectory")
                for t, r in enumerate(path):
                    other, winner = int(r["challenger"]), int(r["winner"])
                    if (int(r["comparison"]) != t + 7 or int(r["incumbent"]) != base
                            or winner not in (base, other) or other == base
                            or not isclose(1 - u[winner], float(r["regret"]), abs_tol=1e-12)):
                        raise ValueError(f"Invalid round in session {session['id']}")
                    if int(r["S"]) > int(r["F"]) and not int(r["collision"]):
                        if other in nominations:
                            counts[t] += w[key]
                            gains[t] += w[key] * (u[winner] - u[base])
                        nominations.add(other)
                    base = winner
                if base != int(session["final_id"]):
                    raise ValueError("Invalid final recommendation")
            for t in range(1, 19):
                yield dict(source="Mismatch", paired_designs=len(keys), pool_size=pool,
                           policy=policy, active_round=t,
                           mean_cumulative_repeat_count=fsum(counts[:t]),
                           mean_cumulative_regret_reduction_on_repeats=fsum(gains[:t]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    path = parser.parse_args().out
    data = list(trajectories())
    reference = ROOT / "results" / "figures" / "figure6.csv"
    with reference.open(encoding="utf-8-sig", newline="") as stream:
        for got, expected in zip(data, csv.DictReader(stream), strict=True):
            for column, value in got.items():
                if isinstance(value, str):
                    matches = value == expected[column]
                else:
                    matches = isclose(value, float(expected[column]), rel_tol=1e-12, abs_tol=1e-14)
                if not matches:
                    raise ValueError(f"Figure 6 mismatch in {column} at {got['active_round']}")
    print(f"Verified {len(data)} points for each of the two Figure 6 metrics.")
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=data[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    for row in data[17::18]:
        print(row["pool_size"], row["policy"],
              f"repeats={row['mean_cumulative_repeat_count']:.4f}",
              f"regret reduction={row['mean_cumulative_regret_reduction_on_repeats']:+.4f}")
