"""Пошукове відновлення реплік (TF-IDF + жадібне пакування в бюджет)."""

from __future__ import annotations

from .interface import MemoryPolicy
from .models import Message, SelectResult
from .tfidf import rank_documents
from .tokenize import message_size


class SparseRetrievalPolicy(MemoryPolicy):
    """Відбирає повідомлення за релевантністю до запиту в межах бюджету."""

    name = "sparse_retrieval"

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

        docs = [m.text for m in self._history]
        ranked = rank_documents(docs, query)

        selected_set: list[Message] = []
        used = 0
        scores: dict[str, float] = {}
        skipped_oversized = 0

        for idx, score in ranked:
            message = self._history[idx]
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

        # Для читабельності контексту повертаємо в хронологічному порядку
        selected = sorted(selected_set, key=lambda m: m.turn_index)
        return SelectResult(
            selected=selected,
            budget=budget,
            used=used,
            policy_name=self.name,
            diagnostics={
                "n_history": len(self._history),
                "scores": scores,
                "skipped_oversized": skipped_oversized,
                "selection_order_by_score": [self._history[i].msg_id for i, _ in ranked],
            },
        )
