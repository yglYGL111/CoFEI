"""Read-only adapters for the three M5 engineering cases.

The data and model primitives come from a hash-verified formal release. No
historical session runner, checkpoint reader, policy gate or dispatcher is used.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import heapq
from importlib import metadata
import json
from pathlib import Path
import sys
from types import ModuleType

import numpy as np

from .api import Data, Edge, History, Job, ModelInput, View


ROOT = Path(__file__).resolve().parents[1] / "inputs/cases"
LOCK = {
    "data/3dprinting/INITIAL_PAIRS.csv": "9da40a80303090449c8e0237f9143769829dbd7ec49da301b3525da62e345e07",
    "data/3dprinting/SOURCE_ADVICE_RANKING.csv": "da0826d3fc4fb568b5c23c872c5f930a78f83b5df10ac3b1a5fa87b2f01931fc",
    "data/3dprinting/TARGET_ORACLE_V2_ALL_PAIRS.csv": "ec9883543a7bdb86b789ef068b48236b9e5a2c0a70a55a2884da3bd0dbe5bca0",
    "data/3dprinting/TARGET_ORACLE_V2_CANDIDATE_SCORES.csv": "8da4c79e5a21bc2efddbd8ed60e739373d6eac04e3d621dd47c323372b3c19ef",
    "data/3dprinting/TARGET_ORACLE_V2_MODEL.npz": "6a4cd26f99527b7a3931f2032f2ac481880b0912f7dd7f13d42bd1a036bad055",
    "data/cof_xekr/COF_XeKr_common.npz": "8ff5d42d6d12b0ea31986ab76e62210e605414d20ccb8944a265fbe85bbf9528",
    "data/hopv15_full343/FROZEN_COMMON.npz": "24cf2ac74aced045f30ce0ffc2606745e34ff6a73be3422c8365ac14ca4cebab",
    "full343_lock/protocol.py": "607d931988bcb680118103fb1e607bb536b7c8ad4105c613df9f469e48035699",
    "full343_lock/recommend.py": "fbae095cee0b60200c6e323c130a7f375721d12f12d8d1b90b47fb48dccd7d72",
    "native_stack/crowd_native_port.py": "23b91ddea60348c38da75530832d1238e1cf58ef2c422732ff59ff99361148e2",
    "native_stack/policy.py": "4dfea13d907590c6ddbee52b74ada3ee10a141f7177b78df4d7a790a4471e4e2",
    "native_stack/port_baselines.py": "81fb94d59108adb2be42a75fcd7982e2f5fd5ee79c534b5e1691574ff5aced6f",
    "src/task_data.py": "47e34dd963b1641adf8941e44422add88e1c9a87dae7ac4da47186259c075366"
}
PACKAGES = {
    "botorch": "0.18.1",
    "gpytorch": "1.15.2",
    "numpy": "2.5.3",
    "scikit-learn": "1.9.1",
    "scipy": "1.18.1",
    "torch": "2.14.1"
}
CASES = {
    "COF": ("cof_xekr", 608, 5000),
    "3D": ("3dprinting", 300, 6100),
    "HOPV15": ("hopv15_full343", 343, 5000),
}
GP = ("PI", "API")
METHODS = (*GP, "SL", "CB")
# The policy module uses a sibling import of .port_baselines.
MODULES = {
    "port_baselines": "native_stack/port_baselines.py",
    "policy": "native_stack/policy.py",
    "cb": "native_stack/crowd_native_port.py",
    "cardinal": "full343_lock/protocol.py",
    "terminal": "full343_lock/recommend.py",
    "tasks": "src/task_data.py",
}


def _verify_inputs():
    for name, expected in LOCK.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Engineering input mismatch: {name}")
    return LOCK


@lru_cache(maxsize=1)
def _native():
    """Load six verified modules under private names without .pyc writes."""
    lock = _verify_inputs()
    package = "_cofei_engineering"
    group = ModuleType(package)
    group.__path__ = []
    sys.modules[package] = group
    for key, filename in MODULES.items():
        path = ROOT / filename
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != lock[filename]:
            raise RuntimeError(f"M5 changed source: {filename}")
        module = ModuleType(f"{package}.{key}")
        module.__file__ = str(path)
        module.__package__ = package
        sys.modules[module.__name__] = module
        setattr(group, key, module)
        exec(compile(source, str(path), "exec", dont_inherit=True), module.__dict__)
    return group


@lru_cache(maxsize=3)
def _bank(case):
    from scipy.stats import rankdata

    name, size, _ = CASES[case]
    t = _native().tasks.load_task(name)
    if t.name != name or t.n != size or t.X.ndim != 2 or t.X.shape[0] != size:
        raise ValueError(f"invalid M5 bank for {case}")
    for vec in (t.source_order, t.target_raw, t.target_norm):
        if vec.shape != (size,) or not np.isfinite(vec).all():
            raise ValueError(f"invalid M5 score for {case}")
        vec.setflags(write=False)
    if not np.isfinite(t.X).all():
        raise ValueError("invalid M5 features")
    t.X.setflags(write=False)
    if case == "3D":
        p = t.p_oracle
        if (p.shape != (size, size) or not np.isfinite(p).all()
                or not np.allclose(p + p.T, 1, rtol=0, atol=1e-14)
                or p.min() < 0 or p.max() > 1):
            raise ValueError("invalid frozen 3D probability matrix")
        p.setflags(write=False)
    # The engineering release reported continuous regrets. The benchmark protocol
    # instead standardizes evaluation to ranks, preserving the feedback kernel.
    utility = (rankdata(t.target_raw, method="average") - 1) / (size - 1)
    utility.setflags(write=False)
    return t, utility


def _initial(pairs, n, no_repeat):
    canonical = tuple(tuple(sorted((int(a), int(b)))) for a, b in pairs)
    if len(canonical) != 6 or any(not 0 <= i < j < n for i, j in canonical):
        raise ValueError("invalid engineering initialization")
    if no_repeat and len({i for edge in canonical for i in edge}) != 12:
        raise ValueError("3D initialization needs 12 distinct objects")
    return canonical


def audit():
    """Verify assets, dimensions and dependency versions. No labels or fits."""
    lock = _verify_inputs()
    expected = PACKAGES
    versions = {k: metadata.version(k) for k in (*expected, "pandas")}
    if (sys.version_info[:2] != (3, 12) or
            any(versions[k] != v for k, v in expected.items())):
        raise RuntimeError(f"M5 frozen environment mismatch: {versions}")
    checks = {}
    for case, (_, n, start) in CASES.items():
        task, _ = _bank(case)
        if task.seed_range != range(start, start + 100):
            raise ValueError("M5 invalid seed range")
        if case == "3D":
            if len(task.init_pairs) != 600:
                raise ValueError("M5 invalid 3D initialization table")
            for seed in task.seed_range:
                pairs, _, _ = _native().tasks.initial_pairs_and_stream(task, seed)
                _initial(pairs, n, True)
        checks[case] = {"n": n, "features": task.X.shape[1],
                        "terminal": "full" if case == "HOPV15" else "queried"}
    return {"input_hashes": len(lock), "packages": versions, "banks": checks}


def _check(job):
    if (job.module != "M5" or job.task not in CASES or job.model not in METHODS
            or job.arm not in ("A", "B", "Duel")):
        raise ValueError("invalid M5 adapter request")
    _, _, start = CASES[job.task]
    if not start <= job.seed < start + 100:
        raise ValueError("invalid M5 interaction seed")


def load(job: Job) -> Data:
    _check(job)
    t, utility = _bank(job.task)
    native = _native().tasks
    pairs, stream, _ = native.initial_pairs_and_stream(t, job.seed)
    is_3d = job.task == "3D"
    initial = _initial(pairs, t.n, is_3d)
    # 3D coins depend on the unordered object pair and seed, never the round.
    coins = () if is_3d else tuple(map(float, stream))
    if not is_3d and len(coins) != 24:
        raise ValueError("engineering feedback stream length")

    def feedback(step, i, j):
        if not 0 <= step < 24 or not (0 <= i < t.n and 0 <= j < t.n):
            raise ValueError("invalid M5 feedback request")
        return int(native.evaluate_feedback(t, job.seed, i, j, step, stream)[0])

    def probability(i, j):
        if i == j or not (0 <= i < t.n and 0 <= j < t.n):
            raise ValueError("invalid M5 probability request")
        if is_3d:
            return float(t.p_oracle[i, j])
        a, b = sorted((i, j))
        diff = float(t.target_norm[a] - t.target_norm[b])
        p = float(1 / (1 + np.exp(-np.clip(8 * diff, -45, 45))))
        return p if i == a else 1 - p

    return Data(n=t.n, x=t.X, initial=initial, pools=(tuple(range(t.n)),) * 18,
                sources=(None if job.arm == "A" else t.source_order,) * 24,
                utility=utility, feedback=feedback, coins=coins, probability=probability,
                forbidden_repeats=is_3d, full_terminal=job.task == "HOPV15")


def _ranked(scores, ids, focal):
    """Exact descending successive maxima with native 1e-12 tie handling.

    Each pass emits the smallest ID within tolerance of the remaining
    maximum. Apply the exact SL/CB native-first override after ranking.
    """
    pending = sorted(ids, key=lambda i: -scores[i])
    seen, active, order = set(), [], []
    cursor = 0
    for lead in pending:
        if lead in seen:
            continue
        cutoff = scores[lead] - 1e-12
        while cursor < len(pending) and scores[pending[cursor]] >= cutoff:
            heapq.heappush(active, pending[cursor])
            cursor += 1
        # If the smallest ID isn't lead, lead remains the maximum.
        while lead not in seen:
            winner = heapq.heappop(active)
            seen.add(winner)
            order.append(winner)
    return (focal, *(i for i in order if i != focal))


def _view(scores, mu, blocked: frozenset[Edge]) -> View:
    """Vectorized N-bank opponent lookup with exact native tie conventions."""
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    if scores.shape != (n,) or not np.isfinite(scores).all():
        raise ValueError("invalid M5 scores")
    legal = ~np.eye(n, dtype=bool)
    for a, b in blocked:
        if not 0 <= a < b < n:
            raise ValueError("invalid M5 blocked edge")
        legal[a, b] = legal[b, a] = False
    ids = tuple(map(int, np.flatnonzero(legal.any(axis=1))))
    if not ids:
        raise ValueError("no legal engineering pair")
    if mu is not None:
        mu = np.asarray(mu, dtype=float)
        if mu.shape != (n,) or not np.isfinite(mu).all():
            raise ValueError("invalid M5 GP posterior means")
        tol = 1e-12
        best = max(scores[i] for i in ids)
        native = min(i for i in ids if scores[i] >= best - tol)
        peaks = np.max(np.broadcast_to(mu, legal.shape), axis=1, where=legal, initial=-np.inf)
        opponents = np.argmax(legal & (mu[None, :] >= peaks[:, None] - tol), axis=1)
    else:
        native = min(ids, key=lambda i: (-scores[i], i))
        distances = np.abs(scores[:, None] - scores[None, :])
        distances[~legal] = np.inf
        opponents = np.argmin(distances, axis=1)
    return View(ranked=_ranked(scores, ids, native),
                opponents={i: int(opponents[i]) for i in ids},
                scores={i: float(scores[i]) for i in ids})


@dataclass
class _State:
    case: str
    method: str
    model: object
    n: int
    prior: np.ndarray | None
    h: History
    fit_info: dict

    @property
    def queried(self):
        return tuple(sorted({i for a, b, _ in self.h for i in (a, b)}))

    def rec(self):
        api = _native()
        if self.case == "HOPV15":
            return int(api.terminal.recommend_full_bank(self.model, self.method, self.n)[0])
        ids = np.asarray(self.queried, int)
        if self.method in GP:
            scored, values, _ = self.model.scores(ids)
            if not np.array_equal(scored, ids):
                raise ValueError("incomplete queried GP domain")
        else:
            values = self.model.scores()[ids]
        return api.port_baselines.tie_argmax(ids, values)

    def view(self, pool, blocked):
        if len(pool) != self.n or set(pool) != set(range(self.n)):
            raise ValueError("M5 requires the complete candidate pool")
        expected = frozenset((a, b) for a, b, _ in self.h) if self.case == "3D" else frozenset()
        if expected != blocked:
            raise ValueError("M5 forbidden-edge mask mismatch")
        if self.method in GP:
            ei, mu = self.model.ei(self.queried)
            scores, _ = _native().policy.gp_native_values(
                ei, self.prior, self.method, len(self.h) - 5)
        else:
            scores, mu = self.model.scores(), None
        return _view(scores, mu, blocked)


@dataclass(frozen=True)
class _Adapter:
    case: str
    method: str
    seed: int
    x: np.ndarray
    raw: np.ndarray | None
    prior: np.ndarray | None

    def fit(self, h: History):
        n = len(self.x)
        if not 6 <= len(h) <= 24 or any(
                not 0 <= a < b < n or y not in (-1, 1) for a, b, y in h):
            raise ValueError("invalid M5 target history")
        if self.case == "3D" and len({(a, b) for a, b, _ in h}) != len(h):
            raise ValueError("repeated 3D comparison")
        api = _native()
        base = api.port_baselines
        # Recreate every model so siblings never share a mutable GP or worker.
        if self.method in GP:
            model = base.PairwiseEIGP(self.x)
            seed = api.policy.fit_seed(CASES[self.case][0], self.seed, len(h) - 6)
            info = model.fit([(a, b) for a, b, _ in h], [y for _, _, y in h], seed)
            info = {**info, "fit_seed": seed}
        else:
            targets = [("target", a, b, a if y == 1 else b) for a, b, y in h]
            if self.method == "SL":
                model = base.SplitLBI(self.x, self.raw)
                info = model.fit(targets)
            else:
                model = api.cb.CrowdBT(n=n)
                info = model.fit(base.source_pairs(self.raw) + targets)
        return _State(self.case, self.method, model, n, self.prior, h, info)


def build(job: Job, data: ModelInput):
    _check(job)
    if (data.n != CASES[job.task][1] or data.x.shape[0] != data.n
            or data.full_terminal != (job.task == "HOPV15")
            or data.forbidden_repeats != (job.task == "3D")):
        raise ValueError("M5 candidate or terminal domain mismatch")
    raw = prior = None
    if job.arm == "B":
        raw = data.sources[0]
        if raw is None or np.shape(raw) != (data.n,) or not np.isfinite(raw).all():
            raise ValueError("M5 native fusion requires frozen source")
        if job.model in GP:
            api = _native()
            prior = (api.cardinal.cardinal_point_prior(raw) if job.task == "HOPV15"
                     else api.port_baselines.source_prior(raw))
    return _Adapter(job.task, job.model, job.seed, data.x, raw, prior)
