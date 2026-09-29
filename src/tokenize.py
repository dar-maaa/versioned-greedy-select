"""Проста відтворювана токенізація для бюджету контексту.

Це НЕ токенізатор конкретної LLM. Одиниця бюджету — «слово-токен»:
послідовність символів, виділена регулярним виразом \\w+ (Unicode).
Усі політики та експерименти використовують одну й ту саму функцію.
"""

from __future__ import annotations

import re

from .models import Message

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Повернути список токенів тексту."""
    return _TOKEN_RE.findall(text.casefold())


def token_count(text: str) -> int:
    """Кількість токенів у тексті."""
    return len(tokenize(text))


def message_size(message: Message) -> int:
    """Розмір повідомлення в одиницях бюджету (токени тексту)."""
    return max(1, token_count(message.text))
