"""Спільний інтерфейс політик керування діалоговою пам'яттю."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable, Sequence

from .models import Message, SelectResult


class MemoryPolicy(ABC):
    """Абстрактна політика: накопичення історії та відбір контексту під бюджет."""

    name: str = "base"

    def __init__(self) -> None:
        self._history: list[Message] = []

    def reset(self) -> None:
        """Очистити внутрішній стан."""
        self._history.clear()

    def add_message(self, message: Message) -> None:
        """Додати одне повідомлення до історії / сховища."""
        self._history.append(message)
        self.on_add(message)

    def add_messages(self, messages: Iterable[Message]) -> None:
        for message in messages:
            self.add_message(message)

    @property
    def history(self) -> Sequence[Message]:
        return tuple(self._history)

    def on_add(self, message: Message) -> None:
        """Хук для індексації / оновлення структур. За замовчуванням — нічого."""

    @abstractmethod
    def select(self, query: str, budget: int) -> SelectResult:
        """Відібрати підмножину історії в межах budget (у токенах)."""

    def _validate_budget(self, budget: int) -> None:
        if budget < 0:
            raise ValueError(f"budget must be >= 0, got {budget}")
