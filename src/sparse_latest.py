"""Контрольний варіант: TF-IDF + змістовні актуальні версії ключів.

Використовує той самий механізм latest_contentful, що й VGS, щоб справедливо
порівняти внесок додаткових компонентів VGS (новизна, відсів безключових).
"""

from __future__ import annotations

from .interface import MemoryPolicy
from .models import Message, SelectResult
from .tfidf import rank_documents
from .tokenize import message_size
from .versioning import partition_history


class SparseLatestPolicy(MemoryPolicy):
    """Пошукове відновлення TF-IDF серед latest contentful[+ повідомлення без ключа]."""

    name = "sparse_latest"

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
        pool: list[Message] = list(latest.values()) + unkeyed
        docs = [m.text for m in pool]
        ranked = rank_documents(docs, query)

        selected_set: list[Message] = []
        used = 0
        scores: dict[str, float] = {}
        skipped_oversized = 0

        for idx, score in ranked:
            message = pool[idx]
            size = message_size(message)
            scores[message.msg_id] = score
            if size > budget:
                skipped_oversized += 1
                continue
            if used + size <= budget:
                selected_set.append(message)
                used += size
            if used >= budget:
                break

        selected = sorted(selected_set, key=lambda m: m.turn_index)
        keyed = [m.fact_key for m in selected if m.fact_key]
        return SelectResult(
            selected=selected,
            budget=budget,
            used=used,
            policy_name=self.name,
            diagnostics={
                "n_history": len(self._history),
                "n_keys": len(latest),
                "scores": scores,
                "skipped_oversized": skipped_oversized,
                "keys_in_result": keyed,
                "version_invariant_ok": len(keyed) == len(set(keyed)),
                "ablation": "tfidf_plus_latest_contentful",
                "versioning": "latest_contentful",
            },
        )
