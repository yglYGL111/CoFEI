"""Refit CoFEI sessions and compare the observed trajectory with its archive."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import csv
import gzip
import hashlib
from importlib import metadata
from itertools import islice
import json
import math
import os
from pathlib import Path
import sys

# These settings must be installed before importing NumPy or any solver.
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ.update(OPENBLAS_CORETYPE="Haswell",
                  NPY_DISABLE_CPU_FEATURES="X86_V4,AVX512_ICL,AVX512_SPR",
                  MKL_ENABLE_INSTRUCTIONS="AVX2", ATEN_CPU_CAPABILITY="avx2",
                  CUDA_VISIBLE_DEVICES="")
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from cofei import bench, engine, policy
from cofei.api import Job
from cofei.design import key
from cofei.storage import encode
from cofei import session

# Stable on-disk IDs are part of the session hash. CLI names follow the paper.
ALIASES = {"C": "Duel", "D": "DuelD", "Fixed": "DuelFixed",
           "Binary": "DuelOpen", "Always": "DuelAll"}
RAW_ARMS = set(session.ARMS) | set(policy.ARMS)
ARMS = sorted((RAW_ARMS - set(ALIASES.values())) | set(ALIASES))
DEFAULT = HERE.parent / "results" / "raw"


def init_worker():
    # Load the torch RNG before the first isolated fit, as on the experiment node.
    try:
        import torch
    except ImportError:
        return
    torch.set_num_threads(1)


def inputs(strict):
    from cofei import m1, engineering
    info = json.loads((HERE / "provenance.json").read_bytes())
    for module in (bench, m1, engineering):
        for name, expected in module.LOCK.items():
            if hashlib.sha256((module.ROOT / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"input changed: {module.ROOT / name}")
    print("Verified 25 input files.")
    if strict:
        if sys.version_info[:2] != (3, 12) or not sys.platform.startswith("linux"):
            raise RuntimeError("The formal environment requires Linux and Python 3.12.")
        for package, expected in info["packages"].items():
            actual = metadata.version(package)
            if actual != expected:
                raise RuntimeError(f"{package} requires {expected}, found {actual}")
        init_worker()
        for module in (bench, m1, engineering):
            print(module.__name__, json.dumps(module.audit(), ensure_ascii=False))


def source_job(r):
    j = Job(r["module"], r["task"], r["model"], r["arm"], r["env"],
            float(r["level"]), int(r["source_seed"]) if r["source_seed"] else None,
            int(r["seed"]))
    if j.arm not in RAW_ARMS or key(j) != r["key"]:
        raise ValueError(f"unknown method or corrupt identity: {j}")
    return j


def archive(source):
    manifest = json.loads((source / "manifest.json").read_bytes())
    for shard in manifest["shards"]:
        name = shard["file"]
        if Path(name).name != name or not name.endswith(".csv.gz"):
            raise ValueError("invalid shard name")
        path = source / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != shard["sha256"]:
            raise ValueError(f"session checksum mismatch for {name}")
        with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
            yield from csv.DictReader(stream)


def sample_group(row):
    """First complete session from each of 61 strata with lightweight CPU models."""
    if row["status"] != "COMPLETE":
        return None
    module, model, arm = (row[k] for k in ("module", "model", "arm"))
    group = (module, model, arm)
    if module == "M1" and model in ("B01", "B02", "B03", "B04", "L03"):
        return group
    if module in ("M2", "M3", "M4", "M6") and model == "CB":
        return group
    if arm in ("A", "B", ALIASES["C"], ALIASES["D"]):
        if module == "M5" and model == "CB":
            return group + (row["task"],)
        if module == "M2" and model == "SL":
            return group
    return None


def figure2_keys():
    """One common design per learner, with two controls and four source conditions."""
    from cofei.m1 import MODELS

    policies = (("A", "None", 0., None), ("Native", "None", 0., None),
                (ALIASES["C"], "High", .1, 100), (ALIASES["C"], "Weak", .7, 100),
                (ALIASES["C"], "Mismatch", 0., 100), (ALIASES["C"], "Harmful", .2, 100))
    return {key(Job("M1", "Sphere-2", model, arm, env, level, source, 200))
            for model in MODELS for arm, env, level, source in policies}


def selected(args):
    seen = set()
    groups = set()
    if args.mode == "figure2":
        targets = figure2_keys()
    if args.mode == "models":
        from cofei.m1 import MODELS
        targets = {("M1", model, ALIASES["C"]) for model in MODELS}
        targets.update(("M2", model, ALIASES["D"]) for model in ("PI", "API", "CB", "SL"))
    count = 0
    for r in archive(args.source):
        if args.mode == "figure2":
            if r["key"] not in targets:
                continue
            if r["status"] != "COMPLETE":
                raise ValueError(f"Expected a complete Figure 2 example: {r['key']}")
            targets.remove(r["key"])
        if args.mode == "models":
            group = (r["module"], r["model"], r["arm"])
            if r["status"] != "COMPLETE" or group not in targets:
                continue
            targets.remove(group)
        if args.mode == "sample":
            group = sample_group(r)
            if group is None or group in groups:
                continue
            groups.add(group)
        if any(getattr(args, f) is not None and r[f] != getattr(args, f)
               for f in ("module", "model", "task", "arm", "env", "key")):
            continue
        if args.seed is not None and int(r["seed"]) != args.seed:
            continue
        if r["key"] in seen:
            raise ValueError(f"duplicate run: {r['key']}")
        seen.add(r["key"])
        count += 1
        yield source_job(r), r
        if count == args.limit or (args.mode in ("models", "figure2") and not targets):
            break
    if args.mode in ("models", "figure2") and targets:
        raise ValueError(f"Missing model examples: {sorted(targets)}")
    if args.mode == "sample" and count != 61:
        raise ValueError(f"expected 61 sample sessions, found {count}")
    if not count:
        raise ValueError("no matching design")


def check_index(args):
    manifest = json.loads((HERE / "coverage.json").read_bytes())
    counts, groups = Counter(), Counter()
    for j, r in selected(args):
        counts[r["status"]] += 1
        groups[j.module, j.arm, j.env, r["status"]] += 1
    expected = Counter({(*g.split("/"), status): n
                        for g, rec in manifest["groups"].items() for status, n in rec.items()})
    if counts != manifest["counts"] or groups != expected or sum(counts.values()) != manifest["rows"]:
        raise ValueError("session totals or group coverage changed")
    print("Session keys and counts verified", dict(counts))


def same(a, b):
    if isinstance(b, list):
        return isinstance(a, (tuple, list)) and len(a) == len(b) and all(
            same(x, y) for x, y in zip(a, b))
    if isinstance(b, float):
        return math.isclose(a, b, abs_tol=1e-12, rel_tol=0.0)
    return a == b


def compare(result, ref):
    if result["status"] != ref["status"]:
        return ["status"]
    if ref["status"] == "FAILED":
        expected = ref.get("error_kind")
        return ["error_kind"] if expected and result["errors"][-1]["kind"] != expected else []
    bad = []
    for k in ("AIP", "BQR", "final_regret", "learner_final_regret"):
        if ref.get(k) and not same(result[k], float(ref[k])):
            bad.append(k)
    for k in ("final_id", "learner_final_id", "initial_rec", "real_fits", "hypothetical_fits",
              "target_hash", "feature_hash", "feedback_hash"):
        if ref.get(k) and str(result[k]) != ref[k]:
            bad.append(k)
    rounds = result["rounds"]
    series = json.loads(ref["rounds"])
    series["k"] = json.loads(ref["k"])
    if not same(result["initial"], json.loads(ref["initial"])):
        bad.append("initial")
    for field, expected in series.items():
        if field == "learner_regret":
            # The delivered recommendation and the fitted recommendation can differ.
            if result["module"] == "M5":
                from cofei import engineering
                u = engineering._bank(result["task"])[1]
            else:
                u = bench._bank().tasks[result["task"]].utility
            actual = [1.0 - float(u[x["learner_rec"]]) for x in rounds]
        else:
            actual = [x[field] for x in rounds]
        if not same(actual, expected):
            bad.append(field)
    return bad


def paper_metrics(record):
    """Evaluate the returned ID and queried pairs on the paper's target scale."""
    if record["module"] != "M5":
        return {field: record[field] for field in ("final_regret", "AIP", "BQR")}
    from cofei import engineering
    u = engineering._bank(record["task"])[0].target_norm
    initial = [edge[:2] for edge in record["initial"]]
    active = [step["action"] for step in record["rounds"]]
    best = max(float(u[i]) for edge in initial + active for i in edge)
    return {"final_regret": 1 - float(u[record["final_id"]]),
            "AIP": math.fsum(1 - max(float(u[i]) for i in edge) for edge in active) / len(active),
            "BQR": 1 - best}


def run(args):
    if args.workers == 1:
        init_worker()
    pool = (ProcessPoolExecutor(args.workers, initializer=init_worker)
            if args.workers > 1 else nullcontext())
    dest = gzip.open(args.out, "xb", compresslevel=3) if args.out else nullcontext()
    totals = Counter()
    rows = iter(selected(args))
    with dest as output, pool as executor:
        while batch := list(islice(rows, 4 * args.workers)):
            jobs = (j for j, r in batch)
            mapper = executor.map if executor else map
            for (j, ref), record in zip(batch, mapper(session.attempt, jobs)):
                mismatch = compare(record, ref)
                totals[record["status"]] += 1
                if mismatch:
                    totals["mismatch"] += 1
                    err = record.get("errors") or [{}]
                    print("mismatch", ref["key"], mismatch, err[-1].get("kind", ""), file=sys.stderr)
                if output:
                    # Per-fit solver logs, warnings and exception strings may contain local paths.
                    public_record = {k: v for k, v in record.items()
                                     if k not in {"warnings", "errors", "fits"}}
                    public_record["error_kinds"] = [e["kind"] for e in record.get("errors", ())]
                    metrics = paper_metrics(record) if record["status"] == "COMPLETE" else None
                    output.write(encode(dict(key=ref["key"], record=public_record,
                                             paper_metrics=metrics, mismatch=mismatch)) + b"\n")
                if sum(totals[k] for k in ("COMPLETE", "FAILED")) % 1000 == 0:
                    print(dict(totals), flush=True)
    print(dict(totals))
    return int(bool(totals["mismatch"]))


def static(root):
    rows = json.loads((root / "static.json").read_bytes())
    if len(rows) != 480:
        raise ValueError("expected 480 static inputs")
    designs = set()
    for r in rows:
        j = Job("M2", r["task"], "PI", "SP", r["env"], r["level"], r["source_seed"], 200)
        result = engine.static_source(j)
        if result != r or j in designs:
            raise ValueError(f"static mismatch or duplicate: {j}")
        designs.add(j)
    print("All 480 source-only designs match.")


def positive(s):
    value = int(s)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def main():
    if not __debug__:
        raise RuntimeError("use normal Python without -O")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("check", "run", "sample", "models", "figure2", "static"))
    ap.add_argument("--source", type=Path, default=DEFAULT, help="directory of session shards and manifest.json")
    ap.add_argument("--strict", action="store_true", help="validate all formal solver versions and adapters")
    ap.add_argument("--workers", type=positive, default=1)
    ap.add_argument("--limit", type=positive)
    ap.add_argument("--out", type=Path, help="new .jsonl.gz for refitted checkpoints")
    ap.add_argument("--arm", choices=ARMS)
    for k in ("module", "model", "task", "env", "key"):
        ap.add_argument("--" + k)
    ap.add_argument("--seed", type=int)
    args = ap.parse_args()
    args.arm = ALIASES.get(args.arm, args.arm)
    if args.mode in ("check", "static") and (args.workers != 1 or any(
            getattr(args, k) is not None for k in ("module", "model", "task", "env",
                                                   "arm", "key", "out", "limit", "seed"))):
        ap.error("check and static operate on the complete release")
    if args.mode in ("sample", "models", "figure2") and any(getattr(args, k) is not None for k in
                                     ("module", "model", "task", "env", "arm", "key", "limit", "seed")):
        ap.error(f"{args.mode} uses a fixed design")
    inputs(args.strict)
    if args.mode == "check":
        if not args.strict:
            print("Benchmark", json.dumps(bench.audit()))
        check_index(args)
    elif args.mode == "static":
        static(HERE)
    else:
        return run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
