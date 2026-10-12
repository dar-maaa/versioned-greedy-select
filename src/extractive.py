"""Екстрактивний відбір за евристичною важливістю (без LLM).

Важливість = рідкість термів (середній IDF) з невеликим бонусом для ролі user.
Запит Q не використовується.
"""

from __future__ import annotations

import math
from collections import Counter

from .interface import MemoryPolicy
from .models import SelectResult
from .tokenize import message_size, tokenize


class ExtractiveImportancePolicy(MemoryPolicy):
    name = "extractive_importance"

    def select(self, query: str, budget: int) -> SelectResult:
        self._validate_budget(budget)
        _ = query

        if budget == 0 or not self._history:
            return SelectResult(
                selected=[],
                budget=budget,
                used=0,
                policy_name=self.name,
                diagnostics={"reason": "empty_or_zero_budget"},
            )

        tokenized = [tokenize(m.text) for m in self._history]
        n_docs = len(tokenized)
        df: Counter[str] = Counter()
        for tokens in tokenized:
            df.update(set(tokens))
        idf = {
            term: math.log((1 + n_docs) / (1 + freq)) + 1.0
            for term, freq in df.items()
        }

        scored: list[tuple[float, int]] = []
        for i, (message, tokens) in enumerate(zip(self._history, tokenized)):
            if tokens:
                avg_idf = sum(idf[t] for t in tokens) / len(tokens)
            else:
                avg_idf = 0.0
            role_bonus = 0.15 if message.role == "user" else 0.0
            scored.append((avg_idf + role_bonus, i))

        scored.sort(key=lambda x: (-x[0], x[1]))

        picked: list = []
        used = 0
        importance: dict[str, float] = {}
        for score, idx in scored:
            message = self._history[idx]
            importance[message.msg_id] = score
            size = message_size(message)
            if size > budget:
                continue
            if used + size <= budget:
                picked.append(message)
                used += size
            if used >= budget:
                break

        selected = sorted(picked, key=lambda m: m.turn_index)
        return SelectResult(
            selected=selected,
            budget=budget,
            used=used,
            policy_name=self.name,
            diagnostics={"importance": importance},
        )
