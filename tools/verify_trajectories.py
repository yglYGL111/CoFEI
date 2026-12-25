"""Check CoFEI decisions and both Figure 2 controls against the frozen inputs.

This audit uses saved nominations. It does not refit the learner or infer an
unrecorded full ranking. Use reproduction/replay.py for the refitting check.
"""
from collections import Counter
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reproduction"))
from replay import archive, DEFAULT, source_job  # noqa: E402
from cofei import bench, engineering, session  # noqa: E402


def check(row):
    job = source_job(row)
    target_only = job.arm == "A"
    mapped = job if target_only else session.adapter_job(job)
    data = (engineering if job.module == "M5" else bench).load(mapped)
    history = json.loads(row["initial"])
    path = json.loads(row["rounds"])
    widths = json.loads(row["k"])
    if (len(history) != 6 or len(widths) != 18 or len(path["action"]) != 18
            or int(row["real_fits"]) != 19):
        raise ValueError("Incorrect budget")
    support = opposition = 0
    base = int(row["initial_rec"])
    aip = []
    queried = set()
    pairs = set()
    for step in range(24):
        if step < 6:
            i, j, label = history[step]
            if tuple(sorted(data.initial[step])) != (i, j):
                raise ValueError("Wrong initial pair")
        else:
            t = step - 6
            pool = data.pools[t]
            m = len(pool)
            # Evaluate the authority and nearest integer independently of the policy.
            num = max(0, support - opposition)
            den = 1 + support + opposition
            q, rem = divmod((m - 1) * num, den)
            k = 1 + q + int(2 * rem > den)
            if (path["S"][t] != support or path["F"][t] != opposition
                    or abs(path["gamma"][t] - num / den) > 1e-12
                    or widths[t] != k or not 1 <= path["native_rank"][t] <= k):
                raise ValueError(f"Incorrect authority or nominee rank at step {step + 1}")
            i, j = path["action"][t]
            label = path["label"][t]
            nominee = path["x"][t]
            if target_only:
                if i >= j or i not in pool or j not in pool or nominee not in (i, j):
                    raise ValueError(f"Invalid target-only query at step {step + 1}")
                base = path["rec"][t]
                if base not in queried and base not in (i, j):
                    raise ValueError(f"Unqueried fitted recommendation at step {step + 1}")
            else:
                challenger = path["challenger"][t]
                if (path["incumbent"][t] != base or challenger not in pool or nominee not in pool
                        or sorted((base, challenger)) != [i, j] or i >= j):
                    raise ValueError(f"Invalid pair at step {step + 1}")
                blocked = data.forbidden_repeats and tuple(sorted((nominee, base))) in pairs
                if (path["collision"][t] != (nominee == base)
                        or bool(path["blocked_proposal"][t]) != blocked
                        or (not blocked and nominee != base and challenger != nominee)):
                    raise ValueError(f"Invalid substitution at step {step + 1}")
                base = i if label == 1 else j
                if path["rec"][t] != base:
                    raise ValueError(f"Winner was not retained at step {step + 1}")
            if job.module == "M1":
                aip.append(1 - max(data.utility[i], data.utility[j]))
                if (abs(aip[-1] - path["AIP"][t]) > 1e-12
                        or abs(1 - data.utility[base] - path["regret"][t]) > 1e-12):
                    raise ValueError(f"Incorrect Figure 2 metric at step {step + 1}")
        if data.forbidden_repeats and (i, j) in pairs:
            raise ValueError("Forbidden repeated pair")
        if data.feedback(step, i, j) != label:
            raise ValueError(f"Feedback mismatch at step {step + 1}")
        source = data.sources[step]
        if job.arm in ("A", "Native"):
            if source is not None:
                raise ValueError("Unexpected source in a Figure 2 control")
        else:
            vote = label * (float(source[i]) - float(source[j]))
            support += int(vote > 0)
            opposition += int(vote < 0)
        pairs.add((i, j))
        queried.update((i, j))
        if step == 5 and not data.full_terminal and base not in queried:
            raise ValueError("Initial incumbent outside the queried set")
    if base != int(row["final_id"]) or not math.isclose(
            float(row["final_regret"]), 1 - data.utility[base], abs_tol=1e-12):
        raise ValueError("Wrong final recommendation or archived score")
    if aip and not math.isclose(math.fsum(aip) / 18, float(row["AIP"]), rel_tol=0, abs_tol=1e-12):
        raise ValueError("Incorrect Figure 2 session AIP")


def main():
    totals = Counter()
    figure2 = Counter()
    for row in archive(DEFAULT):
        control = row["module"] == "M1" and row["arm"] in ("A", "Native")
        if row["status"] != "COMPLETE" or (not control and row["arm"] not in ("Duel", "DuelD")):
            continue
        try:
            check(row)
        except (KeyError, IndexError, ValueError) as exc:
            raise ValueError(f"Session {row['key']}: {exc}") from exc
        if row["module"] == "M1":
            figure2[row["arm"]] += 1
        if not control:
            totals[row["module"]] += 1
    if figure2 != {"A": 2760, "Native": 2760, "Duel": 44154}:
        raise ValueError("Unexpected Figure 2 coverage")
    print(f"Verified all {sum(figure2.values()):,} completed Figure 2 sessions including both controls.")
    if set(totals) != {"M1", "M2", "M4", "M5", "M6"}:
        raise ValueError("Unexpected module coverage")
    print(f"Verified {sum(totals.values()):,} complete CoFEI trajectories.")
    print(dict(sorted(totals.items())))


if __name__ == "__main__":
    main()
