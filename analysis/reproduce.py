"""Verify, restore or reanalyse the published CoFEI records."""
import argparse
from contextlib import ExitStack
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RAW = RESULTS / "raw"
ALL = "sessions.csv.gz"
SUBSET = "ablation_sessions.csv.gz"


def manifest():
    return json.loads((RAW / "manifest.json").read_text(encoding="utf-8"))


def is_ablation(module, arm):
    return module in ("M3", "M6") or (
        module == "M2" and arm in ("A", "Native", "Duel")
    )


def rows(name=ALL):
    """Stream physical rows, preserving every original string and identifier."""
    if name not in (ALL, SUBSET):
        raise ValueError(f"Unknown archive {name}")
    for part in manifest()["shards"]:
        with gzip.open(RAW / part["file"], "rt", encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if name == ALL or is_ablation(row["module"], row["arm"]):
                    yield row


def verify(destination=None):
    """Check all shards and both decompressed CSV byte streams, optionally restoring them."""
    info = manifest()
    names = (ALL, SUBSET)
    hashes = {name: hashlib.sha256() for name in names}
    counts = dict.fromkeys(names, 0)
    header = None
    with ExitStack() as stack:
        files = {}
        if destination is not None:
            destination = Path(destination)
            destination.mkdir(parents=True, exist_ok=True)
            if any((destination / name).exists() for name in names):
                raise FileExistsError("Choose an empty destination for the restored archives.")
            for name in names:
                files[name] = stack.enter_context(gzip.open(destination / name, "xb", compresslevel=5))

        def append(name, data):
            hashes[name].update(data)
            if files:
                files[name].write(data)

        for part in info["shards"]:
            file = RAW / part["file"]
            if (file.stat().st_size != part["bytes"] or
                    hashlib.sha256(file.read_bytes()).hexdigest() != part["sha256"]):
                raise ValueError(f"Invalid shard {file.name}")
            with gzip.open(file, "rb") as stream:
                first = stream.readline()
                if header is None:
                    header = first
                    for name in names:
                        append(name, header)
                if first != header:
                    raise ValueError(f"Header differs in {file.name}")
                count = 0
                for line in stream:
                    # The first five fields are simple identifiers with no embedded commas.
                    fields = line.split(b",", 5)
                    append(ALL, line)
                    if is_ablation(fields[0].decode(), fields[4].decode()):
                        append(SUBSET, line)
                        counts[SUBSET] += 1
                    count += 1
                if count != part["rows"]:
                    raise ValueError(f"Wrong record count in {file.name}")
                counts[ALL] += count
    for name in names:
        if (hashes[name].hexdigest() != info[name]["csv_sha256"] or
                counts[name] != info[name]["rows"]):
            raise ValueError(f"Invalid reconstructed CSV for {name}")
        print(f"{name} verified ({counts[name]:,} rows)")


def compare(actual, expected):
    with actual.open(encoding="utf-8", newline="") as a, expected.open(encoding="utf-8", newline="") as b:
        for i, (left, right) in enumerate(zip(csv.reader(a), csv.reader(b), strict=True), 1):
            for j, (x, y) in enumerate(zip(left, right, strict=True), 1):
                if x == y:
                    continue
                try:
                    if math.isclose(float(x), float(y), rel_tol=1e-12, abs_tol=1e-14):
                        continue
                except ValueError:
                    pass
                raise ValueError(f"{actual.name}, row {i}, column {j}: {x!r} differs from {y!r}")
    print(f"{actual.name} verified")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify session records without running statistics.")
    mode.add_argument("--extract", type=Path, metavar="DIR", help="Restore both gzip files to a new location.")
    mode.add_argument("--output", type=Path, metavar="DIR", help="Write a fresh set of statistical outputs.")
    args = cli.parse_args()
    verify(args.extract)
    if args.check or args.extract:
        return
    sys.path.insert(0, str(ROOT))
    from analysis.summarize import rebuild
    if args.output:
        rebuild(ROOT, rows(), args.output)
        return
    with tempfile.TemporaryDirectory() as work:
        dest = Path(work)
        rebuild(ROOT, rows(), dest)
        for reference in sorted(RESULTS.glob("*/*.csv")):
            compare(dest / reference.relative_to(RESULTS), reference)


if __name__ == "__main__":
    main()
