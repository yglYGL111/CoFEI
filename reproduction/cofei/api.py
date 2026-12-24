"""Contracts shared between simulators, adapters, and the decision layer."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Callable, Sequence, Protocol

Edge = tuple[int, int]
History = tuple[tuple[int, int, int], ...]


@dataclass(frozen=True)
class Job:
    module: str
    task: str
    model: str
    arm: str
    env: str
    level: float
    source_seed: int | None
    seed: int


@dataclass(frozen=True)
class ModelInput:
    n: int
    x: Any
    sources: tuple
    forbidden_repeats: bool = False
    full_terminal: bool = False


@dataclass(frozen=True)
class Data:
    n: int
    x: Any
    initial: tuple[Edge, ...]
    pools: tuple[tuple[int, ...], ...]
    sources: tuple
    utility: Sequence[float]
    feedback: Callable[[int, int, int], int]
    coins: tuple
    probability: Callable[[int, int], float]
    forbidden_repeats: bool = False
    full_terminal: bool = False

    def public(self, arm: str) -> ModelInput:
        """Only the pre-existing native source routes see source values during fitting."""
        sources = self.sources if arm == 'B' else (None,) * 24
        return ModelInput(self.n, self.x, sources, self.forbidden_repeats, self.full_terminal)


@dataclass(frozen=True)
class View:
    ranked: tuple[int, ...]
    opponents: dict[int, int]
    scores: dict[int, float]
    acq: Callable[[int, int], float] | None = None


class State(Protocol):
    def rec(self) -> int: ...
    def view(self, pool: tuple[int, ...], blocked: frozenset[Edge]) -> View: ...


class Adapter(Protocol):
    def fit(self, h: History) -> State: ...
