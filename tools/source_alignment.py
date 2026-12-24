"""Recompute the benchmark source diagnostics in Appendix A.1."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import fmean
import sys

import numpy as np
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reproduction"))
from cofei import bench  # noqa: E402


def rows():
    bank = bench._bank()
    for name, task in bank.tasks.items():
        for condition, (kind, levels) in bench.LEVELS.items():
            for level in levels:
                for seed in (100, 102):
                    source = bank.source(name, kind, level, seed)
                    if kind == "harmful":
                        base = bank.source(name, "structural", 0.2, seed)
                        if not np.allclose(source, -base, rtol=0, atol=1e-12):
                            raise ValueError(f"Incorrect reversed source for {name} / {seed}")
                    rho = float(spearmanr(source, task.utility).statistic)
                    if not np.isfinite(rho):
                        raise ValueError(f"Undefined rank correlation for {name}")
                    yield dict(family=task.features.family, task=name, condition=condition,
                               level=level, source_seed=seed, spearman_rho=rho)


def summary(records):
    # Levels and seeds are replicates within a task. Give each family one vote.
    tasks = defaultdict(list)
    for row in records:
        tasks[row["condition"], row["family"], row["task"]].append(row["spearman_rho"])
    families = defaultdict(list)
    for (condition, family, task), values in tasks.items():
        families[condition, family].append(fmean(values))
    grouped = defaultdict(list)
    for (condition, family), values in families.items():
        grouped[condition].append(fmean(values))
    if len(tasks) != 4 * 30 or len(families) != 4 * 15:
        raise ValueError("Incomplete coverage of the benchmark families")
    return {condition: fmean(values) for condition, values in grouped.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write all 480 vector-level estimates to a new CSV")
    args = parser.parse_args()
    records = list(rows())
    if len(records) != 480:
        raise ValueError("Expected 480 first-batch source vectors")
    estimates = summary(records)
    reference = {"High": 0.805, "Weak": 0.523, "Mismatch": 0.001, "Harmful": -0.793}
    for label, expected in reference.items():
        print(f"{label:10} {estimates[label]: .6f}")
        if round(estimates[label], 3) != expected:
            raise ValueError(f"{label} differs from Appendix A.1")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    main()
