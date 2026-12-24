"""Verify the release manifest with Python's standard library."""
import hashlib
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "SHA256SUMS"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    count = 0
    total = 0
    failures = []
    seen = set()
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        path = ROOT / name
        if (name in seen or path.is_symlink() or not path.resolve().is_relative_to(ROOT)
                or path.resolve() == MANIFEST or Path(name).is_absolute()):
            raise ValueError(f"Invalid entry in manifest: {name}")
        seen.add(name)
        if not path.is_file():
            failures.append(f"Missing: {name}")
        elif sha256(path) != expected:
            failures.append(f"Modified: {name}")
        else:
            count += 1
            total += path.stat().st_size
    for message in failures:
        print(message, file=sys.stderr)
    print(f"Verified {count} files ({total:,} bytes), {len(failures)} errors.")
    return 1 if failures or not count else 0


if __name__ == "__main__":
    sys.exit(main())
