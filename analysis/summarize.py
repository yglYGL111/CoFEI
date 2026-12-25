"""Recover the paper's reported summaries from archived histories, without model fitting."""
from collections import defaultdict
import csv
import hashlib
import io
import json
from math import fsum, sqrt
from statistics import fmean, stdev
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .paired import DRAWS, MC_SEED, holm, sign_flip
from .table_a4 import rebuild as rebuild_a4
from supplement.figure6 import trajectories


METHODS = {"PI": "πBO-Pair", "API": "α-πBO-Pair", "SL": "SplitLBI", "CB": "Crowd-BT"}
ENV = ("High", "Weak", "Mismatch", "Harmful")
CASES = ("COF", "3D", "HOPV15")
SWITCH = ("Random", "ForwardReverse", "ReverseForward")
METRICS = ("AIP", "final_regret")
ARMS = {"A": "A", "B": "B", "Duel": "C", "DuelD": "D"}
NAMES = {"A": "Target-only", "B": "Native", "C": "CoFEI-only", "D": "Native + CoFEI"}
ABLATIONS = ("SO", "SP", "RP", "A", "DuelFixed", "DuelAll", "E1", "E2", "E3",
             "Native", "DuelOpen", "E7", "E6", "DuelFit", "NativeFit", "Duel")
FIRST_BATCH = ("SP", "RP", "E1", "E2", "E3")
SOURCE_FREE = ("A", "Native", "NativeFit", "RP")
FUSION = ("E1", "E2", "E3", "Duel")
OPPONENTS = ("Duel", "E7", "E6")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, records):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def sequential_mean(values):
    # Preserve binary64 summation order in the ablation permutation tests.
    s = 0.0
    for x in values:
        s += x
    return s / len(values)


def reduce_units(records, mean=fmean):
    """Average from the last stratum to the first, retaining family or seed ID."""
    while len(next(iter(records))) > 1:
        groups = defaultdict(list)
        for key, vector in records.items():
            groups[key[:-1]].append(vector)
        records = {k: tuple(map(mean, zip(*v))) for k, v in groups.items()}
    return {k[0]: v for k, v in sorted(records.items())}


def adjust(rows, size):
    if len(rows) != size:
        raise ValueError("Incorrect multiplicity family")
    for r, p in zip(rows, holm([v["p_two_sided"] for v in rows])):
        r.update(holm_size=size, p_holm=p, stars="**" if p < .01 else "*" if p < .05 else "")
    return rows


def learner_overview(data, learners, cells):
    """Figure 2 uses one source-independent Native challenger baseline for all conditions."""
    native = {k: v for m in learners for k, v in data[2, m, "Native", "None"].items()}
    families = reduce_units(native)
    if len(native) != 2760 or len(families) != 15:
        raise ValueError("Incomplete Native challenger coverage for Figure 2")
    baseline = {metric: (fmean(values), stdev(values))
                for metric, values in zip(METRICS, zip(*families.values()), strict=True)}
    overview = []
    for r in cells:
        if r["model"] != "ALL":
            continue
        if r["arm"] == "A":
            overview.append(r)
            mean, sd = baseline[r["metric"]]
            overview.append(dict(r, arm="Native", setting="Native challenger", mean=mean,
                                 sd=sd, n_units=len(families), valid=len(native)))
        elif r["arm"] == "C":
            overview.append(dict(r, setting="CoFEI"))
    return overview


def studies(data, registry, tables, figures):
    cells = defaultdict(list)
    tests, dots, learner_tests = [], [], []
    learners = {r["id"]: r["name"] for r in registry}
    for table, names, conditions in (
            (2, {**learners, "ALL": "All 23 learners"}, ENV),
            (3, METHODS, ENV), (5, METHODS, CASES)):
        for i, metric in enumerate(METRICS):
            block = []
            for condition in conditions + (("Average",) if table == 2 else ()):
                for m, method in names.items():
                    groups = {}
                    for a in ("AC" if table == 2 else "ABCD"):
                        label = "None" if a == "A" and table != 5 else condition
                        source = "PI" if table == 3 and m == "API" and a in "AC" else m
                        observations = {
                            k: v for model in (learners if m == "ALL" else (source,))
                            for env in (ENV if label == "Average" else (label,))
                            for k, v in data[table, model, a, env].items()
                        }
                        groups[a] = observations
                        values = [v[i] for v in reduce_units(observations).values()]
                        cells[table].append(dict(model=m, method=method, arm=a, setting=NAMES[a],
                                                 condition=condition, metric=metric, mean=fmean(values),
                                                 sd=stdev(values), n_units=len(values), valid=len(observations)))
                    if condition == "Average" or m == "ALL":
                        continue
                    for left, right in (("C", "A"), ("D", "B")):
                        if left not in groups or (m == "API" and left == "C"):
                            continue
                        diffs = {}
                        for k, v in groups[left].items():
                            ref = k[:3] + ("None", 0., "", k[-1]) if table != 5 and right == "A" else k
                            if ref in groups[right]:
                                diffs[k] = (v[i] - groups[right][ref][i],)
                        units = reduce_units(diffs)
                        vals = [v[0] for v in units.values()]
                        if table == 3 and left == "D":
                            dots.extend(dict(model=m, method=method, condition=condition, family=f,
                                             metric=metric, D_minus_B=x[0]) for f, x in units.items())
                        block.append(dict(table=table, metric=metric, condition=condition, method=method,
                                          also_shown_for=METHODS["API"] if (m, left) == ("PI", "C") else "",
                                          model=m, comparison=left + "-" + right, n_matched=len(diffs),
                                          n_units=len(vals), paired_mean_difference=fmean(vals), paired_sd=stdev(vals),
                                          p_two_sided=sign_flip(vals, engineering=table == 5),
                                          sign_flips=DRAWS if table == 5 else 2**15,
                                          seed=MC_SEED if table == 5 else ""))
            if table == 2:
                learner_tests.extend(adjust(block, 92))
            else:
                tests.extend(adjust(block, 28 if table == 3 else 21))
    write(tables / "table2.csv", registry)
    write(tables / "learner_results.csv", cells[2])
    write(tables / "learner_tests.csv", learner_tests)
    write(tables / "table3.csv", cells[3])
    write(tables / "table5.csv", cells[5])
    write(tables / "paired_tests.csv", tests)
    write(figures / "figure2.csv", learner_overview(data, learners, cells[2]))
    write(figures / "figure3.csv", dots)


def ablations(physical, static, families, labels, tables):
    # Expand source-independent physical fits to the same comparison grid.
    data = defaultdict(dict)
    for k in sorted(physical["Duel"], key=lambda k: (k[-1] >= 208, ENV.index(k[3]),
                                                     ("PI", "CB").index(k[1]), k[2], k[4:])):
        family, m, task, env, level, source, seed = k
        for a in ABLATIONS:
            if a == "SO" or (seed >= 208 and a in FIRST_BATCH):
                continue
            key = (m, task, seed) if a in SOURCE_FREE else k
            value = physical[a][key]
            if value is not None:
                data[a][k] = value
    for v in static:
        k = (families[v["task"]], v["task"], v["env"], v["level"], v["source_seed"])
        data["SO"][k] = (None, float(v["final_regret"]))
    cells, tests = [], []
    for i, metric in enumerate(METRICS):
        block = []
        for e in ENV + ("Average",):
            for a in ABLATIONS:
                if a == "SO" and i == 0:
                    continue
                observations = {k: (v[i],) for k, v in data[a].items()
                                if e in ("Average", k[2 if a == "SO" else 3])}
                values = [v[0] for v in reduce_units(observations, sequential_mean).values()]
                cells.append(dict(configuration=labels[a], metric=metric, condition=e, valid=len(observations),
                                  mean=fmean(values), sd=stdev(values), batches=1 if a in FIRST_BATCH + ("SO",) else 2))
                if a in ("SO", "Duel"):
                    continue
                paired = {k: (v[i], observations[k][0], v[i] - observations[k][0])
                          for k, v in data["Duel"].items() if k in observations}
                left, right, delta = zip(*reduce_units(paired, sequential_mean).values())
                block.append(dict(left="CoFEI", right=labels[a], metric=metric, condition=e, n_matched=len(paired),
                                  n_units=len(delta), left_mean=fmean(left), right_mean=fmean(right),
                                  paired_mean_difference=fmean(delta), paired_sd=stdev(delta),
                                  p_two_sided=sign_flip(delta), sign_flips=2**15))
        tests.extend(adjust(block, 70))
    write(tables / "table4.csv", cells)
    write(tables / "ablation_tests.csv", tests)


def engineer(r, utility, records, paths):
    """Rescore fixed query histories on continuous engineering utilities."""
    case, model, arm, seed = r["task"], r["model"], ARMS[r["arm"]], int(r["seed"])
    target = utility[case]
    prior = np.asarray(json.loads(r["initial"]))[:, :2]
    rounds = json.loads(r["rounds"])
    pair_best = target[np.asarray(rounds["action"])].max(axis=1)
    optimum = target.max()
    losses = optimum - pair_best
    best = optimum - np.maximum.accumulate(np.r_[target[prior].max(), pair_best])[1:]
    final = optimum - target[int(r["final_id"])]
    records[5, model, arm, case][seed,] = (fsum(losses) / 18, final, best[-1])
    paths[case, arm][seed][model] = np.stack([losses.cumsum() / np.arange(1, 19), best])


def engineering_outputs(records, paths, tables, figures):
    scored, curves = [], []
    for case in CASES:
        for arm in "ABCD":
            if arm in "AC" and records[5, "PI", arm, case] != records[5, "API", arm, case]:
                raise ValueError("Inconsistent shared GP paths")
            for model, method in METHODS.items():
                for (seed,), (aip, final, bqr) in sorted(records[5, model, arm, case].items()):
                    scored.append(dict(task=case, model=model, method=method, arm=arm, seed=seed,
                                       AIP=aip, final_regret=final, BQR=bqr))
            complete = [np.mean(list(by_model.values()), axis=0) for by_model in paths[case, arm].values()
                        if len(by_model) == len(METHODS)]
            n = len(complete)
            mean, se = np.mean(complete, axis=0), np.std(complete, axis=0, ddof=1) / sqrt(n)
            for i, metric in enumerate(("AIP", "BQR")):
                for j in range(18):
                    curves.append(dict(case=case, arm=arm, metric=metric, round=j + 1,
                                       mean=mean[i, j], se=se[i, j], n=n))
    write(tables / "engineering_sessions.csv", scored)
    write(figures / "figure8.csv", curves)


def authority(k, r, trace, archive, cache):
    _, _, task, env, level, ss, _ = k
    kind = {"Harmful": "harmful", "Mismatch": "mismatch"}.get(env, "structural")
    key = task, env, level, ss
    if key not in cache:
        name = f"sources/{task}__{kind}__{level:.3f}__s{ss}.npz"
        with np.load(io.BytesIO(archive.read(name)), allow_pickle=False) as data:
            scores = data["raw_score"]
        if env == "Random":
            tag = f"cofei-v2/random-source/{task}/{ss}".encode()
            seed = int.from_bytes(hashlib.blake2b(tag, digest_size=16).digest(), "little")
            scores = np.random.default_rng(seed).permutation(scores)
        if env == "ReverseForward":
            scores = -scores
        cache[key] = (scores, -scores if env in SWITCH[1:] else scores)
    before, after = cache[key]
    history = json.loads(r["initial"]) + [(*p, z) for p, z in zip(trace["action"], trace["label"])]
    gamma = [0.]
    s = f = 0
    for i, (a, b, label) in enumerate(history):
        src = before if i < 15 else after
        margin = label * (float(src[a]) - float(src[b]))
        s += int(margin > 0)
        f += int(margin < 0)
        gamma.append(max(s - f, 0) / (s + f + 1))
    if gamma[6:24] != trace["gamma"]:
        raise ValueError(f"Authority mismatch at {k}")
    return gamma


def summarize_curves(group, condition, name, metric, first_round=1):
    records = dict(group)
    while len(next(iter(records))) > 1:
        grouped = defaultdict(list)
        for k, v in records.items():
            grouped[k[:-1]].append(v)
        records = {k: np.mean(v, axis=0) for k, v in grouped.items()}
    values = list(records.values())
    avg, sd = np.mean(values, axis=0), np.std(values, axis=0, ddof=1)
    if len(values) != 15:
        raise ValueError("Missing benchmark families")
    return [dict(condition=condition, configuration=name, metric=metric, round=i + first_round,
                 mean=m, sd=sd[i], n_designs=len(group), n_families=len(values)) for i, m in enumerate(avg)]


def interventions(labels, records, complete, traces, tables, figures):
    gamma, rank, quality, change = [], [], [], []
    for e in ENV + SWITCH:
        gamma.extend(summarize_curves(traces[4, e, "Duel"], e, "CoFEI", "gamma", first_round=0))
        if e in SWITCH:
            paired = {}
            for k, (first9, last9, final, closed) in complete[e].items():
                base = records[3, k[1], "A", "None"]
                ref = k[:3] + ("None", 0., "", k[-1])
                if ref in base:
                    paired[k] = (first9, last9, base[ref][1], final, closed)
            unit = reduce_units(paired)
            for name, v in zip(("gamma_1_9", "gamma_10_18", "Target-only", "CoFEI", "closed_10_18"),
                               zip(*unit.values())):
                change.append(dict(condition=e, metric=name, n_paired=len(paired), n_families=len(unit),
                                   mean=fmean(v), sd=stdev(v)))
            continue
        for fig, arms in ((5, FUSION), (7, OPPONENTS)):
            matched = sorted(set.intersection(*(set(traces[fig, e, a]) for a in arms)))
            for a in arms:
                group = {k: traces[fig, e, a][k] for k in matched}
                if fig == 5:
                    rank.extend(summarize_curves(group, e, labels[a], "native_rank"))
                else:
                    for i, name in enumerate(("absolute_gap", "p_better", "fraction_below_0.60")):
                        quality.extend(summarize_curves({k: v[i] for k, v in group.items()}, e, labels[a], name))
    write(tables / "appendix_a3.csv", change)
    for fig, values in ((4, gamma), (5, rank), (7, quality)):
        write(figures / f"figure{fig}.csv", values)


def rebuild(root, rows, dest):
    inputs = root / "reproduction" / "inputs"
    bench = inputs / "bench" / "data"
    cases = inputs / "cases" / "data"
    tables, figures = dest / "tables", dest / "figures"
    for folder in (tables, figures):
        folder.mkdir(exist_ok=True, parents=True)
    registry = read(inputs / "m1" / "MODEL_REGISTRY.csv")
    static = json.loads((inputs.parent / "static.json").read_bytes())
    labels = {r["archive_arm"]: r["paper_name"] for r in read(root / "results" / "arm_mapping.csv")}
    labels["Duel"] = "CoFEI"
    utility = {"3D": pd.read_csv(cases / "3dprinting/TARGET_ORACLE_V2_CANDIDATE_SCORES.csv")
               .sort_values("history_index").oracle_utility_normalized.to_numpy(float)}
    for code, filename in (("COF", "cof_xekr/COF_XeKr_common.npz"), ("HOPV15", "hopv15_full343/FROZEN_COMMON.npz")):
        with np.load(cases / filename, allow_pickle=False) as case:
            utility[code] = case["utility"]
    with np.load(bench / "task_bank.npz", allow_pickle=False) as bank:
        u = {str(t): bank[f"U_{i}"] for i, t in enumerate(bank["names"])}
    records, physical, traces, complete = (defaultdict(dict) for _ in range(4))
    paths = defaultdict(lambda: defaultdict(dict))
    families, cache = {}, {}
    with ZipFile(bench / "sources.zip") as sources:
        for r in rows:
            mod, m, a, e = (r[n] for n in ("module", "model", "arm", "env"))
            ok = r["status"] == "COMPLETE"
            if mod == "M5":
                if ok and a in ARMS:
                    engineer(r, utility, records, paths)
                continue
            task, family, seed = r["task"], r["task_family"], int(r["seed"])
            families[task] = family
            k = (family, m, task, e, float(r["level"]), r["source_seed"], seed)
            value = tuple(float(r[v]) for v in METRICS) if ok else None
            if mod in ("M1", "M2") and ok and a in ARMS:
                records[2 if mod == "M1" else 3, m, ARMS[a], e][k] = value
            if mod == "M1" and ok and a == "Native":
                records[2, m, a, e][k] = value
            if m not in ("PI", "CB") or mod == "M1":
                continue
            if mod == "M2" and a not in ("A", "Duel", "Native"):
                continue
            if mod != "M4":
                index = (m, task, seed) if a in SOURCE_FREE else k
                physical[a][index] = value
                if a in ("Duel", "Native"):
                    physical[a + "Fit"][index] = (value[0], float(r["learner_final_regret"])) if ok else None
            if not ok or a not in FUSION + OPPONENTS or (mod == "M4" and a != "Duel"):
                continue
            trace = json.loads(r["rounds"])
            if a == "Duel":
                g = authority(k, r, trace, sources, cache)
                traces[4, e, a][k] = g
                if mod == "M4":
                    closed = float(all(x == 1 for x in json.loads(r["k"])[9:]))
                    complete[e][k] = fmean(g[6:15]), fmean(g[15:24]), value[1], closed
                    continue
            if a in FUSION and seed < 208:
                traces[5, e, a][k] = trace["native_rank"]
            if a in OPPONENTS:
                values = u[task][np.asarray(trace["action"])]
                gap = np.abs(values[:, 0] - values[:, 1])
                p = 1 / (1 + np.exp(-8 * gap))
                traces[7, e, a][k] = np.stack([gap, p, p < .6])
    engineering_outputs(records, paths, tables, figures)
    studies(records, registry, tables, figures)
    ablations(physical, static, families, labels, tables)
    interventions(labels, records, complete, traces, tables, figures)
    write(figures / "figure6.csv", list(trajectories()))
    rebuild_a4(tables)
