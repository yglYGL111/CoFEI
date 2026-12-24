"""Cross-learner benchmark. Only fixed features and ordered target labels reach a learner.

The reference adapters are loaded on demand. Importing this module alone
does not open a dataset, instantiate a model or register a job.
"""
from __future__ import annotations

import csv
import hashlib
import io
import operator
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from types import ModuleType

import numpy as np

from .api import Job, ModelInput, View

ROOT = Path(__file__).resolve().parents[1] / "inputs/m1"
MODELS = {
    "B01": "BayesLinear",
    "B02": "RFF-Bayes",
    "B03": "Bayesian Bradley-Terry logistic (Laplace)",
    "B04": "Bayesian Thurstone-Mosteller probit (Laplace)",
    "B05": "GP preference learning, RBF kernel",
    "B06": "GP preference learning, Matérn kernel",
    "L01": "Bradley-Terry logistic L2",
    "L02": "Bradley-Terry elastic-net",
    "L03": "Thurstone-Mosteller probit GLM",
    "L04": "Linear RankSVM",
    "L05": "RBF RankSVM",
    "L06": "RBF kernel logistic",
    "L07": "Pairwise Gaussian-process classifier",
    "T01": "kNN pairwise",
    "T02": "DecisionTree pairwise",
    "T03": "RandomForest pairwise",
    "T04": "ExtraTrees pairwise",
    "G01": "GradientBoosting pairwise classifier",
    "G02": "XGBoost pairwise",
    "G03": "LightGBM pairwise",
    "N01": "Pairwise MLP, RankNet-style loss",
    "N02": "Deep ensemble of pairwise MLPs",
    "N03": "MC-dropout pairwise MLP"
}
GP_KERNELS = {"B05": "rbf", "B06": "matern"}
LOCK = {
    "MODEL_REGISTRY.csv": "0ff099079321f4f166011fb366ce2233325f389bd50d2c595549fc46171b4192",
    "src/acquisition.py": "606c9a940294402b640a22efb864d850576373798ffd71f74aac8fa9a39677f6",
    "src/gp_crowd_native.py": "fb8c8a58813e1711cd8e123c745086588efb0c6015d23a77dd149704fea556d1",
    "src/learners.py": "645718a356464718a214f1680958609dfa0635b0deeb80bdf29d7a38d9d303cd",
    "src/original_adapters.py": "e5f26df76438c3ecc82d4cb60902b4e6af6bd8dd8ac94f626a85ea3f6eb38a1e"
}


def fit_seed(task, interaction, round_index):
    data = f"{task}|{interaction}|native-fit|{round_index}".encode()
    return int.from_bytes(hashlib.blake2b(data, digest_size=4).digest(), "little")


def _sources():
    payloads = {}
    for name, digest in LOCK.items():
        payload = (ROOT / name).read_bytes()
        if hashlib.sha256(payload).hexdigest() != digest:
            raise RuntimeError(f"M1 source hash mismatch: {name}")
        payloads[name] = payload
    rows = csv.DictReader(io.StringIO(payloads["MODEL_REGISTRY.csv"].decode("utf-8-sig")))
    selected = list(rows)
    if [(r["id"], r["name"]) for r in selected] != list(MODELS.items()):
        raise RuntimeError("M1 learner registry mismatch")
    for r in selected:
        expected = "botorch_native_EUBO" if r["id"] in GP_KERNELS else "EUBO_moment_proxy"
        if r["acquisition"] != expected:
            raise RuntimeError(f"M1 acquisition mismatch for {r['id']}")
    return payloads


@lru_cache(maxsize=2)
def _library(gp=False):
    payloads = _sources()
    modules = {}

    names = ("original_adapters", "acquisition", "learners")
    if gp:
        names += ("gp_crowd_native",)
    for name in names:
        source = f"src/{name}.py"
        module = ModuleType(f"cofei._m1_{name}")
        module.__file__ = str(ROOT / source)
        code = compile(payloads[source], module.__file__, "exec", dont_inherit=True)
        exec(code, module.__dict__)
        modules[name] = module
    return modules


def _new_model(lib, code, x):
    if code not in MODELS:
        raise ValueError(f"Unknown M1 learner {code}")
    if code in GP_KERNELS:
        return lib["gp_crowd_native"].KernelPairwiseGP(x, GP_KERNELS[code])
    return lib["learners"].build_learner(code, x)


def audit():
    """Validate the registered dispatch and dependency constructors without fitting."""
    from .design import M1
    if tuple(MODELS) != tuple(M1):
        raise RuntimeError("M1 design differs from the 23 registered learners")
    _sources()
    lib = _library(gp=True)
    x = np.zeros((4, 2), dtype=float)
    classes = {}
    for code in MODELS:
        model = _new_model(lib, code, x)
        if code in GP_KERNELS:
            if (model.kernel != GP_KERNELS[code] or not callable(model.borda_scores)
                    or not callable(model.pair_scores)):
                raise RuntimeError(f"M1 GP dispatch mismatch: {code}")
        elif model.code != code or not callable(model.pair_prob):
            raise RuntimeError(f"M1 dispatch mismatch: {code}")
        tag = type(model).__name__
        if isinstance(model, lib["learners"].PairwiseClassifier) and code != "L03":
            estimator = model._make(0)  # construction only, including XGBoost/LightGBM
            tag += "/" + type(estimator).__name__
        classes[code] = tag
    deps = ("numpy", "scipy", "scikit-learn", "torch", "botorch", "gpytorch",
            "xgboost", "lightgbm")
    return {"models": classes, "native": list(GP_KERNELS), "proxy_count": len(MODELS) - 2,
            "versions": {name: version(name) for name in deps},
            "sha256": LOCK.copy(), "fit_calls": 0}


def _make_view(pairs, values, legacy):
    """Canonical lexicographic tie policy, retaining the global A0 edge exactly."""
    edges = [tuple(map(int, p)) for p in pairs]
    score = np.asarray(values, dtype=float).reshape(-1)
    if len(score) != len(edges) or not edges or not np.isfinite(score).all():
        raise ValueError("M1 invalid or empty pair acquisition")
    base = edges[legacy.argmax_tied(score, edges)]
    incident = {}
    for q, (i, j) in enumerate(edges):
        incident.setdefault(i, []).append(q)
        incident.setdefault(j, []).append(q)
    maxima = {i: float(score[indices].max()) for i, indices in incident.items()}
    ranked = tuple(legacy.ranked_ids(maxima, incident))
    if ranked[0] != base[0]:
        raise RuntimeError("M1 pair and row ranking disagree")
    opponents = {}
    for i, indices in incident.items():
        rows = [edges[q] for q in indices]
        a, b = rows[legacy.argmax_tied(score[indices], rows)]
        opponents[i] = b if i == a else a
    # Chained 1e-12 ties may put a second, locally tied edge outside the
    # global tie class. Retain A0's global partner for the canonical first ID.
    opponents[base[0]] = base[1]
    edge_scores = dict(zip(edges, map(float, score)))

    def acq(i, j):
        return edge_scores[(min(i, j), max(i, j))]

    return View(ranked=ranked, opponents=opponents, scores=maxima, acq=acq)


@dataclass(frozen=True)
class _State:
    model: object
    code: str
    queried: tuple
    fit_info: dict

    def rec(self):
        ids = np.asarray(self.queried, dtype=int)
        if self.code in GP_KERNELS:
            scores = self.model.borda_scores(ids)
        else:
            _, scores = _library()["acquisition"].final_borda(self.model, ids)
        if np.shape(scores) != ids.shape or not np.isfinite(scores).all():
            raise FloatingPointError("Nonfinite or malformed M1 Borda scores")
        return int(ids[np.argmax(scores)])

    def view(self, pool, blocked):
        lib = _library()
        legacy = lib["original_adapters"]
        ids = tuple(sorted(map(operator.index, pool)))
        if (len(ids) < 2 or len(set(ids)) != len(ids) or ids[0] < 0
                or ids[-1] >= len(self.model.X)):
            raise ValueError("Invalid M1 candidate pool")
        edges = legacy.all_pairs(ids)
        if blocked:
            edges = np.asarray([p for p in edges if tuple(p) not in blocked], dtype=int)
        if len(edges) == 0:
            raise ValueError("No legal M1 pair")
        if self.code in GP_KERNELS:
            values = self.model.pair_scores(edges)
        else:
            eligible_ids = np.unique(edges)
            values, _ = lib["acquisition"].surrogate_scores(self.model, eligible_ids, edges)
        return _make_view(edges, values, legacy)


@dataclass(frozen=True)
class _Adapter:
    code: str
    task: str
    interaction: int
    x: np.ndarray

    def fit(self, h):
        if not 6 <= len(h) <= 24:
            raise ValueError("M1 history must contain 6 to 24 target comparisons")
        records = [tuple(map(operator.index, row)) for row in h]
        if not all(0 <= i < j < len(self.x) and y in (-1, 1) for i, j, y in records):
            raise ValueError("M1 requires canonical target pairs and binary signs")
        pairs = [(i, j) for i, j, _ in records]
        labels = [y for _, _, y in records]
        ids = tuple(sorted({i for edge in pairs for i in edge}))
        seed = fit_seed(self.task, self.interaction, len(h) - 6)
        model = _new_model(_library(self.code in GP_KERNELS), self.code, self.x)
        info = model.fit(pairs, labels, seed)
        return _State(model, self.code, ids, {**info, "fit_seed": seed})


def build(job: Job, data: ModelInput):
    """Only immutable features, task key, learner ID and interaction seed are retained."""
    if job.module != "M1" or job.arm not in ("A", "Duel") or job.model not in MODELS:
        raise ValueError("Invalid M1 assignment")
    if data.full_terminal or any(s is not None for s in data.sources):
        raise ValueError("M1 fitting requires a source-free, queried-only interface")
    x = np.array(data.x, copy=True)
    if x.ndim != 2 or x.shape[0] != data.n or not np.isfinite(x).all():
        raise ValueError("Invalid M1 feature matrix")
    x.flags.writeable = False
    _library()  # load torch before engine.isolated snapshots the RNG
    return _Adapter(job.model, job.task, int(job.seed), x)
