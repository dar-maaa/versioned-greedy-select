"""Спільні структури даних для політик діалогової пам'яті."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass(frozen=True)
class Message:
    """Одне повідомлення діалогу.

    Attributes:
        msg_id: унікальний ідентифікатор у межах історії.
        turn_index: порядковий індекс у часі (0..n-1).
        role: роль мовця (user / assistant / system).
        text: текст повідомлення.
        fact_key: опційний ключ факту для синтетичних даних і версійних політик.
        fact_op: тип операції над фактом: set | update | confirm | mention.
            Задається синтетичним генератором або розміткою; не є «секретною»
            відповіддю для алгоритму, але потрібен для коректної версійності.
        fact_value: структуроване значення факту (для оцінювання; алгоритми
            відбору його не читають під час select).
        is_current: True, якщо це актуальна змістовна версія fact_key (еталон).
        meta: довільні метадані.
    """

    msg_id: str
    turn_index: int
    role: str
    text: str
    fact_key: Optional[str] = None
    fact_op: Optional[str] = None
    fact_value: Optional[str] = None
    is_current: Optional[bool] = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class SelectResult:
    """Результат відновлення контексту в межах бюджету."""

    selected: list[Message]
    budget: int
    used: int
    policy_name: str
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def message_ids(self) -> list[str]:
        return [m.msg_id for m in self.selected]
