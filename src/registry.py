"""Фабрика політик за іменем."""

from __future__ import annotations

from typing import Callable

from .extractive import ExtractiveImportancePolicy
from .interface import MemoryPolicy
from .sliding_window import SlidingWindowPolicy
from .sparse_latest import SparseLatestPolicy
from .sparse_retrieval import SparseRetrievalPolicy
from .versioned_greedy import VersionedGreedyPolicy

POLICY_FACTORIES: dict[str, Callable[[], MemoryPolicy]] = {
    "sliding_window": SlidingWindowPolicy,
    "sparse_retrieval": SparseRetrievalPolicy,
    "sparse_latest": SparseLatestPolicy,
    "extractive_importance": ExtractiveImportancePolicy,
    "versioned_greedy": VersionedGreedyPolicy,
}


def available_policies() -> list[str]:
    return sorted(POLICY_FACTORIES)


def create_policy(name: str) -> MemoryPolicy:
    try:
        return POLICY_FACTORIES[name]()
    except KeyError as exc:
        known = ", ".join(available_policies())
        raise ValueError(f"Unknown policy {name!r}. Known: {known}") from exc
