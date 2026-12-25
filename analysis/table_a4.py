"""Rebuild Table A.4 and the paired change in the Binary access–CoFEI gap."""
import argparse
from collections import defaultdict
import csv
from fractions import Fraction
import gzip
from itertools import product
import json
from math import lcm
from pathlib import Path
from statistics import fmean, stdev
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from analysis.paired import _signed_sums, holm
from analysis.reproduce import SUBSET, compare, rows

FULL_POOL = ROOT / "supplement" / "pool320" / "sessions.csv.gz"
MODELS = ("PI", "CB")
LEVELS = {"High": (.1, .2, .3), "Weak": (.7, .8, .9), "Mismatch": (0.,), "Harmful": (.2,)}
BATCHES = {"M2-M3": ((100, 102), (200, 202, 204, 206)),
           "M6": ((101, 103), (208, 210, 212, 214))}
CELLS = ("Binary_30", "CoFEI_30", "Binary_320", "CoFEI_320")
GAPS = ("Binary-CoFEI_30", "Binary-CoFEI_320", "gap_320_minus_30")


def observations():
    """Select the two policies from the original ablations and the full-pool study."""
    small = {"DuelOpen": "Binary_30", "Duel": "CoFEI_30"}
    for r in rows(SUBSET):
        if r["model"] in MODELS and r["arm"] in small:
            yield r, small[r["arm"]], "M6" if r["module"] == "M6" else "M2-M3"
    full = {"Binary access": "Binary_320", "CoFEI": "CoFEI_320"}
    with gzip.open(FULL_POOL, "rt", encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            # Appendix A.1 also counts the source-independent control once per
            # task, model and seed. It does not enter Table A.4's four-way match.
            if r["pool"] == "320" and r["arm"] == "Native challenger":
                continue
            if r["pool"] != "320" or r["arm"] not in full:
                raise ValueError(f"Unexpected full-pool session {r['id']}")
            yield r, full[r["arm"]], r["batch"]


def matched_designs():
    with (ROOT / "docs" / "tasks.csv").open(encoding="utf-8-sig", newline="") as stream:
        family = {r["task"]: r["family"] for r in csv.DictReader(stream)}
    # A source seed occurs in only one batch. Cross seeds within batches only.
    designs = {}
    for sources, seeds in BATCHES.values():
        for task, model, env in product(family, MODELS, LEVELS):
            for level, source, seed in product(LEVELS[env], sources, seeds):
                designs[family[task], model, task, env, level, source, seed] = {}
    initial = {}
    for r, cell, batch in observations():
        task, model = r["task"], r["model"]
        source, seed = int(r["source_seed"]), int(r["seed"])
        key = family[task], model, task, r["env"], float(r["level"]), source, seed
        if key not in designs or cell in designs[key] or source not in BATCHES[batch][0]:
            raise ValueError(f"Unexpected or duplicate {cell} session {key}")
        if r["status"] == "FAILED":
            designs[key][cell] = None
            continue
        if r["status"] != "COMPLETE":
            raise ValueError(f"Invalid status for {cell} session {key}")
        block = task, model, seed
        shared = json.loads(r["initial"]), int(r["initial_rec"]), r["feedback_hash"]
        if len(shared[0]) != 6 or not shared[2] or shared != initial.setdefault(block, shared):
            raise ValueError(f"Unmatched initial history, incumbent or random draws for {block}")
        # Tied ranks can be half-integers. Keep regrets exact through all nested means.
        regret = float(r["final_regret"])
        ticks = 2 * (320 - 1)
        exact = Fraction(round(regret * ticks), ticks)
        if not 0 <= regret <= 1 or abs(float(exact) - regret) > 1e-12:
            raise ValueError(f"Invalid midrank regret for {cell} session {key}")
        designs[key][cell] = exact
    if len(designs) != 7680 or any(len(v) != len(CELLS) for v in designs.values()):
        raise ValueError("Incomplete pool study. Expected four records per design, including failures.")

    paired = {}
    for key, cells in designs.items():
        if None in cells.values():
            continue
        b30, c30, b320, c320 = (cells[name] for name in CELLS)
        d30, d320 = b30 - c30, b320 - c320
        paired[key] = b30, c30, b320, c320, d30, d320, d320 - d30
    return paired


def family_means(records):
    """Average seeds, sources, levels, conditions, tasks and learners in that order."""
    for _ in range(6):
        groups = defaultdict(list)
        for key, values in records.items():
            groups[key[:-1]].append(values)
        records = {k: tuple(sum(col) / len(col) for col in zip(*v)) for k, v in groups.items()}
    if len(records) != 15:
        raise ValueError("Expected 15 paired task families")
    return records.values()


def exact_test(differences):
    """Enumerate all 2^15 assignments with integer arithmetic to retain exact ties."""
    scale = lcm(*(x.denominator for x in differences))
    units = [int(x * scale) for x in differences]
    cutoff = abs(sum(units))
    totals = _signed_sums(units)
    return sum(abs(t) >= cutoff for t in totals) / len(totals)


def summarize(paired):
    estimates, tests = [], []
    for condition in (*LEVELS, "Average"):
        cohort = {k: v for k, v in paired.items() if condition in ("Average", k[3])}
        families = family_means(cohort)
        counts = dict(condition=condition, matched=len(cohort), families=len(families))
        for name, values in zip(CELLS + GAPS, zip(*families), strict=True):
            if name in CELLS:
                estimates.append(dict(**counts, cell=name, mean=fmean(values), sd=stdev(values)))
            else:
                tests.append(dict(**counts, contrast=name, delta=fmean(values),
                                  sd=stdev(values), p_raw=exact_test(values)))
    # One family of 15 tests covers both within-pool gaps and their change.
    for row, p in zip(tests, holm([r["p_raw"] for r in tests]), strict=True):
        row.update(p_holm=p, holm_size=len(tests))
    return estimates, tests


def rebuild(destination, model=None):
    """Write the table and test results to a new pair of files."""
    paired = matched_designs()
    if model:
        paired = {k: v for k, v in paired.items() if k[1] == model}
    estimates, tests = summarize(paired)
    destination.mkdir(parents=True, exist_ok=True)
    stem = "table_a4" if model is None else f"table_a4_{model}"
    for name, data in ((stem, estimates), (stem + "_tests", tests)):
        with (destination / (name + ".csv")).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=tuple(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    print(f"Table A.4 ({model or 'both learners'}): {len(paired):,} matched designs, "
          f"{len(estimates)} estimates and {len(tests)} Holm-adjusted tests.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, metavar="DIR", help="Save new CSVs instead of checking published values.")
    cli.add_argument("--model", choices=MODELS, help="With --output, compute an exploratory single-learner table.")
    args = cli.parse_args()
    if args.model and not args.output:
        cli.error("--model requires --output")
    if args.output:
        rebuild(args.output, args.model)
        return
    with TemporaryDirectory() as work:
        rebuild(Path(work))
        for name in ("table_a4.csv", "table_a4_tests.csv"):
            compare(Path(work) / name, ROOT / "results" / "tables" / name)


if __name__ == "__main__":
    main()
