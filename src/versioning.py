"""Спільна логіка версійності фактів для VGS і контрольних варіантів.

Тип операції (fact_op) задається синтетичним генератором або розміткою.
Алгоритм не витягує факти з вільного тексту за допомогою LLM.
"""

from __future__ import annotations

from typing import Iterable

from .models import Message

# Операції, що встановлюють або змінюють значення факту.
CONTENTFUL_OPS = frozenset({"set", "update"})


def is_contentful(message: Message) -> bool:
    """Чи містить повідомлення значення факту (а не лише ключ).

    Змістовними вважаються лише операції set та update.
    Підтвердження (confirm) і згадки (mention) не є змістовними.
    Якщо fact_op відсутній, повідомлення НЕ вважається змістовним:
    інакше підтвердження без значення могло б витіснити актуальну версію.
    Формальний алгоритм VGS застосовується до даних із повною розміткою fact_op
    (синтетичний генератор завжди задає операцію).
    """
    if message.fact_key is None:
        return False
    return message.fact_op in CONTENTFUL_OPS


def latest_contentful_by_key(
    history: Iterable[Message],
) -> dict[str, Message]:
    """Для кожного fact_key — повідомлення з найбільшим turn_index серед змістовних.

    Підтвердження (confirm) і згадки (mention) не замінюють змістовну версію.
    """
    latest: dict[str, Message] = {}
    for message in history:
        if not is_contentful(message):
            continue
        key = message.fact_key
        assert key is not None
        prev = latest.get(key)
        if prev is None or message.turn_index > prev.turn_index:
            latest[key] = message
    return latest


def partition_history(
    history: Iterable[Message],
) -> tuple[dict[str, Message], list[Message], list[Message]]:
    """Повернути (latest_contentful, unkeyed, non_contentful_keyed)."""
    latest = latest_contentful_by_key(history)
    unkeyed: list[Message] = []
    non_contentful: list[Message] = []
    for message in history:
        if message.fact_key is None:
            unkeyed.append(message)
        elif not is_contentful(message):
            non_contentful.append(message)
    return latest, unkeyed, non_contentful
