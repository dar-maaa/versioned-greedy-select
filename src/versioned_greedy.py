"""Versioned Greedy Select (VGS).

Версійний фільтр залишає останню змістовну версію кожного fact_key
(операції set/update). Підтвердження confirm і згадки mention не замінюють
повідомлення зі значенням факту.
"""

from __future__ import annotations

from .interface import MemoryPolicy
from .models import Message, SelectResult
from .tfidf import rank_documents
from .tokenize import message_size
from .versioning import partition_history


class VersionedGreedyPolicy(MemoryPolicy):
    """Жадібний відбір з однією актуальною змістовною версією кожного fact_key."""

    name = "versioned_greedy"

    def __init__(self, epsilon: float = 0.05) -> None:
        super().__init__()
        if epsilon < 0:
            raise ValueError("epsilon must be >= 0")
        self.epsilon = epsilon

    def select(self, query: str, budget: int) -> SelectResult:
        self._validate_budget(budget)

        if budget == 0 or not self._history:
            return SelectResult(
                selected=[],
                budget=budget,
                used=0,
                policy_name=self.name,
                diagnostics={"reason": "empty_or_zero_budget"},
            )

        latest, unkeyed, _non_contentful = partition_history(self._history)
        candidates: list[Message] = list(latest.values())

        # Релевантність — один прохід по змістовних версіях + повідомленнях без ключа.
        # Нерелевантні повідомлення без ключів відсіюються (rel == 0).
        pool = candidates + unkeyed
        docs = [m.text for m in pool]
        ranked = rank_documents(docs, query)
        rel_by_id = {pool[idx].msg_id: score for idx, score in ranked}

        for message in unkeyed:
            if rel_by_id.get(message.msg_id, 0.0) > 0.0:
                candidates.append(message)

        n = len(self._history)
        denom = max(1, n - 1)

        def score_of(message: Message) -> tuple[float, int]:
            rel = rel_by_id.get(message.msg_id, 0.0)
            # Припущення: turn_index ∈ {0, ..., n-1} ⇒ Recency ∈ [0; 1].
            recency = message.turn_index / denom
            return (rel + self.epsilon * recency, message.turn_index)

        ordered = sorted(candidates, key=score_of, reverse=True)

        selected_set: list[Message] = []
        used = 0
        scores: dict[str, float] = {}
        for message in ordered:
            sc, _ = score_of(message)
            scores[message.msg_id] = sc
            size = message_size(message)
            if size > budget:
                continue
            if used + size <= budget:
                selected_set.append(message)
                used += size
            if used >= budget:
                break

        selected = sorted(selected_set, key=lambda m: m.turn_index)
        keyed_in_result = [m.fact_key for m in selected if m.fact_key]
        return SelectResult(
            selected=selected,
            budget=budget,
            used=used,
            policy_name=self.name,
            diagnostics={
                "n_history": n,
                "n_keys": len(latest),
                "epsilon": self.epsilon,
                "scores": scores,
                "keys_in_result": keyed_in_result,
                "version_invariant_ok": len(keyed_in_result) == len(set(keyed_in_result)),
                "versioning": "latest_contentful",
            },
        )
