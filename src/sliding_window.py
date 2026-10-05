"""Ковзне вікно останніх повідомлень (recency truncation)."""

from __future__ import annotations

from .interface import MemoryPolicy
from .models import SelectResult
from .tokenize import message_size


class SlidingWindowPolicy(MemoryPolicy):
    """Бере повідомлення з кінця історії, поки вистачає бюджету токенів."""

    name = "sliding_window"

    def select(self, query: str, budget: int) -> SelectResult:
        self._validate_budget(budget)
        # query не використовується: політика залежить лише від recency.
        _ = query

        if budget == 0 or not self._history:
            return SelectResult(
                selected=[],
                budget=budget,
                used=0,
                policy_name=self.name,
                diagnostics={"reason": "empty_or_zero_budget"},
            )

        selected_rev: list = []
        used = 0
        for message in reversed(self._history):
            size = message_size(message)
            if used + size <= budget:
                selected_rev.append(message)
                used += size
            else:
                # Повідомлення не ділиться: пропускаємо лише якщо воно саме > budget
                # і ще нічого не відібрано — тоді воно не ввійде (завеликий запис).
                if used == 0 and size > budget:
                    return SelectResult(
                        selected=[],
                        budget=budget,
                        used=0,
                        policy_name=self.name,
                        diagnostics={
                            "reason": "first_tail_message_exceeds_budget",
                            "oversized_msg_id": message.msg_id,
                            "oversized_size": size,
                        },
                    )
                break

        selected = list(reversed(selected_rev))
        return SelectResult(
            selected=selected,
            budget=budget,
            used=used,
            policy_name=self.name,
            diagnostics={"n_history": len(self._history)},
        )
