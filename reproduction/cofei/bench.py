"""Frozen 30-task design and native score adapters.

The models receive only feature rows, the native source path (native fusion only)
and observed comparisons. Simulation randomness is confined to load().
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import blake2b, sha256
from pathlib import Path
from types import ModuleType
from typing import Any

from .api import Data, Edge, History, Job, ModelInput, View

ROOT = Path(__file__).resolve().parents[1] / "inputs/bench"
LOCK = {
    "data/canonical.zip": "eb1f11e3bf3d3aa286d3ae67e7724eb5b0d84bb05dab1b4c63e752f11f35e3eb",
    "data/sources.zip": "b49a74bde8e6af133ac3f5b1a1d35fb535236a69805a5894705c04876552b208",
    "data/task_bank.npz": "d46a52d502c67f4c554de4893ae4f8cf780f49fbaca07353744713f5c67f8233",
    "reference/src/crowd_native.py": "23b91ddea60348c38da75530832d1238e1cf58ef2c422732ff59ff99361148e2",
    "reference/src/frozen_data.py": "0c62de95331370e3096ce0da0bf7de65e506a7722f27aea9748f4888f025e441",
    "reference/src/original_adapters.py": "e5f26df76438c3ecc82d4cb60902b4e6af6bd8dd8ac94f626a85ea3f6eb38a1e",
    "reference/stack_src/stack_baselines.py": "b445a4081d43a6edb24e33c5c84dde019830088b8fa87fa5a9dc8ba74deaf33c"
}
_FAMILIES = {
    "Sphere": ("Sphere-2", "Sphere-10", "Sphere-20"),
    "Rosenbrock": ("Rosenbrock-2", "Rosenbrock-10"),
    "Rastrigin": ("Rastrigin-2", "Rastrigin-20"),
    "Ackley": ("Ackley-2", "Ackley-20"),
    "Griewank": ("Griewank-2", "Griewank-20"),
    "Levy": ("Levy-2", "Levy-20"),
    "Schwefel": ("Schwefel-2", "Schwefel-20"),
    "Styblinski": ("Styblinski-10",),
    "Hartmann": ("Hartmann-6",),
    "Classical2D": ("Branin-2", "Easom-2"),
    "Michalewicz": ("Michalewicz-2", "Michalewicz-10"),
    "Weierstrass": ("Weierstrass-10",),
    "Discrete": ("Knapsack-30", "NK-20", "PermutationRoute-20"),
    "MixedEngineering": ("PressureVessel-4", "WeldedBeam-4"),
    "RealData": ("Wine-SVC", "Cancer-LogReg", "Digits-KNN"),
}
TASKS = {t: family for family, names in _FAMILIES.items() for t in names}
LEVELS = {
    "High": ("structural", (.1, .2, .3)),
    "Weak": ("structural", (.7, .8, .9)),
    "Mismatch": ("mismatch", (0.,)),
    "Harmful": ("harmful", (.2,)),
}
_DYNAMIC = ("Random", "ForwardReverse", "ReverseForward")
_GP = ("PI", "API")


def _verified(rel: str) -> bytes:
    raw = (ROOT / rel).read_bytes()
    if sha256(raw).hexdigest() != LOCK[rel]:
        raise RuntimeError(f"frozen input hash mismatch: {rel}")
    return raw


@lru_cache(None)
def _module(rel: str) -> ModuleType:
    """Load a pinned self-contained module without writing to a legacy tree.

    The archives reuse generic top-level names. Isolate these four modules
    to avoid shadowing other experiments and avoid stale bytecode imports.
    """
    path = ROOT / rel
    mod = ModuleType(f"_cofei_bench_{path.stem}")
    mod.__file__ = str(path)
    exec(compile(_verified(rel), str(path), "exec", dont_inherit=True), vars(mod))
    return mod


def _functions():
    return _module("reference/stack_src/stack_baselines.py")


def _frozen():
    return _module("reference/src/frozen_data.py")


@lru_cache(None)
def _bank():
    # Verify all arrays and comparison tables before use.
    for path in LOCK:
        if path.startswith("data/"):
            _verified(path)
    bank = _frozen().Bank(ROOT / "data")
    if {t: obj.features.family for t, obj in bank.tasks.items()} != TASKS:
        raise ValueError("the frozen task registry changed")
    return bank


@lru_cache(maxsize=960)
def _source(task, kind, level, seed):
    import numpy as np

    raw = _bank().source(task, kind, level, seed)
    if raw.shape != (320,) or not np.isfinite(raw).all():
        raise ValueError("invalid frozen source")
    raw.flags.writeable = False
    return raw


def _sequence(job: Job) -> tuple:
    import numpy as np

    if job.env == "None":
        if job.source_seed is not None or job.arm not in ("A", "RP"):
            raise ValueError("missing source for source-dependent arm")
        return (None,) * 24
    if job.arm in ("A", "RP") or job.source_seed not in (100, 101, 102, 103):
        raise ValueError("invalid benchmark source binding")
    if job.env in LEVELS:
        kind, allowed = LEVELS[job.env]
        if job.level not in allowed:
            raise ValueError("invalid benchmark level")
        return (_source(job.task, kind, job.level, job.source_seed),) * 24
    if job.env not in _DYNAMIC or job.module != "M4" or job.level not in (.2, 0.):
        raise ValueError("unknown benchmark environment")
    base = _source(job.task, "structural", .2, job.source_seed)
    if job.env == "Random":
        # One permutation per (task, source seed), independent of the model,
        # interaction seed, policy and target values.
        key = f"cofei-v2/random-source/{job.task}/{job.source_seed}".encode()
        stream = int.from_bytes(blake2b(key, digest_size=16).digest(), "little")
        permuted = np.random.default_rng(stream).permutation(base)
        permuted.flags.writeable = False
        return (permuted,) * 24
    reverse = -base
    reverse.flags.writeable = False
    left, right = (base, reverse) if job.env == "ForwardReverse" else (reverse, base)
    # 6 initialization comparisons + 9 active queries, then 9 active queries.
    return (left,) * 15 + (right,) * 9


@lru_cache(maxsize=256)
def _design(task: str, seed: int):
    # The exact legacy draw order is pools, initial edges, coins, unused coins.
    pools, edges, coins, unused = _frozen().randomness(task, int(seed))
    if (pools.shape != (18, 30) or len(edges) != 6
            or coins.shape != (24,) or unused.shape != (24,)):
        raise ValueError("invalid interaction design")
    return (tuple(tuple(sorted((int(i), int(j)))) for i, j in edges),
            tuple(tuple(map(int, row)) for row in pools), tuple(map(float, coins)))


def load(job: Job) -> Data:
    """Materialize immutable arrays for one design, never query or fit."""
    from scipy.special import expit

    task = _bank().tasks[job.task]
    initial, pools, coins = _design(job.task, job.seed)
    u = tuple(map(float, task.utility))

    def probability(i, j):
        if not (0 <= i < 320 and 0 <= j < 320 and i != j):
            raise ValueError("invalid feedback edge")
        return float(expit(8. * (u[i] - u[j])))

    def feedback(step, i, j):
        if not 0 <= step < 24:
            raise ValueError("feedback step outside budget")
        if i > j:
            return -feedback(step, j, i)
        return 1 if coins[step] < probability(i, j) else -1

    return Data(n=320, x=task.features.X, initial=initial, pools=pools,
                sources=_sequence(job), utility=u, feedback=feedback, coins=coins,
                probability=probability)


def _fit_seed(task: str, seed: int, round_index: int) -> int:
    key = f"{task}|{seed}|native-fit|{round_index}".encode()
    return int.from_bytes(blake2b(key, digest_size=4).digest(), "little")


def _gp_scores(ei, prior, method, t):
    """Native GP score rule, evaluated over all 320."""
    import numpy as np

    if prior is None:
        return ei.copy()
    if t == 1:
        return prior.copy()
    if method == "PI":
        return np.log(np.maximum(ei, 1e-300)) + (2.4 / t) * np.log(prior)
    if method == "API":
        lo, hi = float(ei.min()), float(ei.max())
        e = np.ones_like(ei) if hi - lo <= 1e-15 else (ei - lo) / (hi - lo)
        p = np.ones_like(prior) if np.ptp(prior) <= 1e-15 else (prior - prior.min()) / np.ptp(prior)
        return e * (.25 + .75 * p)
    raise ValueError(method)


@dataclass(frozen=True)
class _State:
    method: str
    native: Any
    queried: tuple[int, ...]
    t: int
    prior: Any
    fit_info: dict

    def rec(self) -> int:
        import numpy as np

        ids = np.asarray(self.queried, int)
        if self.method in _GP:
            ids, scores, _ = self.native.scores(ids)
        else:
            scores = self.native.scores()[ids]
        return _functions().tie_argmax(ids, scores)

    def view(self, pool: tuple[int, ...], blocked: frozenset[Edge]) -> View:
        import numpy as np

        if blocked:
            raise ValueError("benchmark permits repeated cross-round edges")
        ids = sorted(map(int, pool))
        if len(set(ids)) != len(ids) or not (2 <= len(ids) <= 320 and 0 <= ids[0] <= ids[-1] < 320):
            raise ValueError("invalid benchmark pool")
        if self.method in _GP:
            ei, mu = self.native.ei(self.queried)
            scores = _gp_scores(ei, self.prior, self.method, self.t)
            if not np.isfinite(mu[ids]).all():
                raise FloatingPointError("nonfinite GP mean")
        else:
            scores = self.native.scores()
        if not np.isfinite(scores[ids]).all():
            raise FloatingPointError("nonfinite native scores")
        original = _module("reference/src/original_adapters.py")
        # Match full-grid E0/E6/E7 first-item tie handling in every arm.
        ranked = tuple(original.ranked_ids(scores, ids))
        opponents = {}
        for x in ids:
            others = [j for j in ids if j != x]
            if self.method in _GP:
                opponents[x] = _functions().tie_argmax(others, mu[others])
            else:
                opponents[x] = min(others, key=lambda j: (abs(float(scores[j]) - float(scores[x])), j))
        return View(ranked, opponents, {i: float(scores[i]) for i in ids})


@dataclass(frozen=True)
class _Adapter:
    task: str
    method: str
    seed: int
    x: Any
    raw: Any
    prior: Any
    external: tuple

    def _new(self):
        if self.method in _GP:
            return _functions().PairwiseEIGP(self.x)
        if self.method == "SL":
            return _functions().SplitLBI(self.x, self.raw)
        if self.method == "CB":
            return _module("reference/src/crowd_native.py").CrowdBT(n=320)
        raise ValueError(self.method)

    def fit(self, h: History) -> _State:
        # Fresh model per history is important for CrowdBT, whose incremental
        # fitting skips all entries up to its previous prefix length.
        if not 6 <= len(h) <= 24 or any(
                not (0 <= i < j < 320 and y in (-1, 1)) for i, j, y in h):
            raise ValueError("history must contain 6..24 canonical target comparisons")
        model = self._new()
        if self.method in _GP:
            seed = _fit_seed(self.task, self.seed, len(h) - 6)
            info = model.fit([(i, j) for i, j, _ in h], [y for _, _, y in h],seed)
            info = {**info, 'fit_seed':seed}
        else:
            records = [("target", i, j, i if y == 1 else j) for i, j, y in h]
            # SplitLBI already includes its source records internally.
            info = model.fit(list(self.external) + records)
        queried = tuple(sorted({x for i, j, _ in h for x in (i, j)}))
        return _State(self.method, model, queried, len(h) - 5, self.prior, info)


def build(job: Job, data: ModelInput) -> _Adapter:
    import numpy as np

    if not isinstance(data, ModelInput) or data.n != 320 or data.full_terminal or data.forbidden_repeats:
        raise ValueError("expected a public 320-item benchmark view")
    if job.model not in ("PI", "API", "SL", "CB") or len(data.sources) != 24:
        raise ValueError("invalid benchmark adapter")
    raw = None
    if job.arm == "B":
        raw = np.asarray(data.sources[0], dtype=float)
        if raw.shape != (320,) or not np.isfinite(raw).all() or any(
                not np.array_equal(src, raw) for src in data.sources[1:]):
            raise ValueError("native source path requires a single static ranking")
    elif any(s is not None for s in data.sources):
        raise ValueError("source leakage into target-only model")
    if data.x.shape[0] != 320 or not np.isfinite(data.x).all():
        raise ValueError("invalid features")
    prior = _functions().source_prior(raw) if job.model in _GP else None
    external = ()
    if job.model == "CB" and raw is not None:
        external = tuple(_module("reference/src/original_adapters.py").source_pairs(raw))
    return _Adapter(job.task, job.model, job.seed, data.x, raw, prior, external)


def audit() -> dict:
    """Read-only input checks. No model fits, labels, decisions or traces."""
    import numpy as np

    if not __debug__:
        raise RuntimeError("the original bank audit requires Python assertions enabled")
    for rel in LOCK:
        _verified(rel)
    bank = _bank()
    report = bank.audit()
    if report["source_count"] != 960 or len(report["tasks"]) != 30:
        raise RuntimeError("incomplete archive")
    order = sha256()
    raw_scores = sha256()
    designs = sha256()
    pool_count = source_count = rank_overlap = 0
    for task in sorted(TASKS):
        for kind, levels in LEVELS.values():
            for level in levels:
                raw_seen, ranks_seen = set(), set()
                for seed in (100, 102, 101, 103):
                    raw = _source(task, kind, level, seed)
                    if kind == "harmful" and not np.array_equal(
                            raw, -_source(task, "structural", .2, seed)):
                        raise RuntimeError(f"not inverted: {task} seed {seed}")
                    vec = np.asarray(raw, "<f8").tobytes()
                    ranks = np.asarray(np.unique(raw, return_inverse=True)[1], "<i8").tobytes()
                    if vec in raw_seen:
                        raise RuntimeError(f"duplicate source vector: {task} {kind} {level}")
                    rank_overlap += int(ranks in ranks_seen)
                    ranks_seen.add(ranks)
                    raw_seen.add(vec)
                    raw_scores.update(vec)
                    order.update(ranks)
                    source_count += 1
        pools_seen = set()
        for seed in (200, 202, 204, 206, 208, 210, 212, 214):
            initial, pools, coins = _design(task, seed)
            if not all(0 <= i < j < 320 for i, j in initial):
                raise ValueError("invalid initial edge")
            if any(len(set(p)) != 30 or not 0 <= min(p) <= max(p) < 320 for p in pools):
                raise ValueError("invalid active pools")
            if not all(0 <= c < 1 for c in coins):
                raise ValueError("invalid uniform")
            unordered = np.asarray([sorted(p) for p in pools], "<i8").tobytes()
            if unordered in pools_seen:
                raise RuntimeError(f"duplicated pool sequence: {task} {seed}")
            pools_seen.add(unordered)
            pool_count += 1
            designs.update(np.asarray(initial, "<i8").tobytes())
            designs.update(np.asarray(pools, "<i8").tobytes())
            designs.update(np.asarray(coins, "<f8").tobytes())
    return dict(files=len(LOCK), tasks=len(TASKS), families=len(_FAMILIES),
                sources=source_count, source_sha256=raw_scores.hexdigest(),
                weak_order_sha256=order.hexdigest(), weak_order_repeats=rank_overlap,
                pool_sequences=pool_count, design_sha256=designs.hexdigest())
