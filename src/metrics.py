"""Метрики якості відбору контексту (не якості відповіді LLM)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Mapping, Optional, Sequence

from .models import Message, SelectResult
from .tokenize import message_size, tokenize
from .versioning import is_contentful


@dataclass(frozen=True)
class SelectionMetrics:
    """Показники одного акту відбору.

    Формули (порожні множини):
    - recall_current: |S ∩ GoldMsgs| / |GoldMsgs|; якщо GoldMsgs=∅ → 1.0.
    - recall_keys: частка needed keys, для яких у S є хоча б одне актуальне
      змістовне повідомлення цього ключа; якщо needed keys=∅ → 1.0.
    - recall_fact_values: частка потрібних ключів, для яких у сформованому
      контексті правильно відновлено еталонне актуальне значення
      (ключ + змістовна операція + значення в тексті повідомлення).
      Якщо множина еталонних значень порожня → 1.0.
      Обмеження: для синтетики використовується структурована розмітка
      (fact_key, fact_op) і зіставлення послідовності токенів у тексті;
      це не семантична оцінка і не оцінка якості відповіді LLM.
    - obsolete_rate: |S ∩ Obsolete| / |S|; якщо S=∅ → 0.0.
    - precision_relevant: |S ∩ Relevant| / |S|; якщо S=∅ → 0.0.
    - filler_rate: 1 - precision_relevant (для S=∅ → 0.0).
    """

    recall_current: float
    recall_keys: float
    recall_fact_values: float
    obsolete_rate: float
    precision_relevant: float
    filler_rate: float
    context_tokens: int
    context_messages: int
    budget: int
    budget_utilization: float
    n_gold: int
    n_obsolete_selected: int

    def to_dict(self) -> dict:
        return asdict(self)


def _ids(messages: Iterable[Message]) -> set[str]:
    return {m.msg_id for m in messages}


def _token_sequence_in_text(value: str, text: str) -> bool:
    """Чи містить текст повну послідовність токенів значення (не підрядок)."""
    needle = tokenize(value)
    if not needle:
        return False
    haystack = tokenize(text)
    n = len(needle)
    if n > len(haystack):
        return False
    for i in range(len(haystack) - n + 1):
        if haystack[i : i + n] == needle:
            return True
    return False


def value_recovered_for_key(
    key: str,
    value: str,
    selected: Sequence[Message],
) -> bool:
    """Чи правильно відновлено актуальне значення факту в контексті.

    Успіх лише якщо існує відібране повідомлення m, для якого одночасно:
    1) m.fact_key == key;
    2) операція змістовна (set/update; див. is_contentful);
    3) еталонне значення присутнє в тексті m.text як послідовність токенів.

    Не зараховується:
    - збіг підрядка всередині іншого слова («кава» ⊂ «цікава»);
    - значення лише в прихованому полі fact_value без появи в тексті;
    - те саме значення в повідомленні іншого ключа або без ключа;
    - confirm/mention без значення;
    - застаріле значення, що не збігається з еталоном.
    """
    if not key or not value or not str(value).strip():
        return False
    for message in selected:
        if message.fact_key != key:
            continue
        if not is_contentful(message):
            continue
        if _token_sequence_in_text(value, message.text):
            return True
    return False


def evaluate_selection(
    result: SelectResult,
    gold_current: Sequence[Message],
    obsolete: Sequence[Message],
    relevant: Optional[Sequence[Message]] = None,
    needed_keys: Optional[Sequence[str]] = None,
    gold_values: Optional[Mapping[str, str]] = None,
) -> SelectionMetrics:
    """Оцінити відбір відносно еталонних множин.

    Args:
        result: результат політики.
        gold_current: змістовні повідомлення з актуальними потрібними фактами.
        obsolete: змістовні повідомлення із застарілими версіями фактів.
        relevant: усі релевантні до запиту; за замовчуванням = gold_current.
        needed_keys: ключі фактів для recall_keys.
        gold_values: еталонні актуальні значення {key: value} для recall_fact_values.
            Формуються незалежно від алгоритму (наприклад, зі стану генератора).
    """
    selected = result.selected
    sel_ids = _ids(selected)
    gold_ids = _ids(gold_current)
    obs_ids = _ids(obsolete)
    rel_ids = _ids(relevant) if relevant is not None else set(gold_ids)

    if not gold_ids:
        recall = 1.0
    else:
        recall = len(sel_ids & gold_ids) / len(gold_ids)

    if needed_keys is None:
        needed = {m.fact_key for m in gold_current if m.fact_key}
    else:
        needed = set(needed_keys)
    if not needed:
        recall_keys = 1.0
    else:
        covered = {
            m.fact_key
            for m in selected
            if m.fact_key in needed and m.is_current is True and is_contentful(m)
        }
        if not covered:
            covered = {
                m.fact_key
                for m in selected
                if m.fact_key in needed and m.is_current is None and is_contentful(m)
            }
        recall_keys = len(covered) / len(needed)

    if gold_values is None:
        gold_values = {
            m.fact_key: m.fact_value
            for m in gold_current
            if m.fact_key and m.fact_value
        }
    if not gold_values:
        recall_fact_values = 1.0
    else:
        # Унікальні потрібні ключі з еталонними значеннями (дублікати ключів
        # у словнику вже зведені; кожен ключ враховується один раз).
        denom_keys = sorted({k for k in gold_values if (not needed) or k in needed})
        if not denom_keys:
            recall_fact_values = 1.0
        else:
            hit = sum(
                1
                for key in denom_keys
                if value_recovered_for_key(key, gold_values[key], selected)
            )
            recall_fact_values = hit / len(denom_keys)

    n_sel = len(selected)
    n_obs = len(sel_ids & obs_ids)
    obsolete_rate = (n_obs / n_sel) if n_sel else 0.0
    n_rel = len(sel_ids & rel_ids)
    precision = (n_rel / n_sel) if n_sel else 0.0

    tokens = sum(message_size(m) for m in selected)
    util = (tokens / result.budget) if result.budget > 0 else 0.0

    return SelectionMetrics(
        recall_current=recall,
        recall_keys=recall_keys,
        recall_fact_values=recall_fact_values,
        obsolete_rate=obsolete_rate,
        precision_relevant=precision,
        filler_rate=1.0 - precision if n_sel else 0.0,
        context_tokens=tokens,
        context_messages=n_sel,
        budget=result.budget,
        budget_utilization=util,
        n_gold=len(gold_ids),
        n_obsolete_selected=n_obs,
    )


def gold_from_history(
    history: Sequence[Message],
    needed_keys: Sequence[str],
) -> tuple[list[Message], list[Message]]:
    """Побудувати gold (актуальні змістовні) і obsolete за fact_key."""
    needed = set(needed_keys)
    gold = [
        m
        for m in history
        if m.fact_key in needed and m.is_current is True and is_contentful(m)
    ]
    obsolete = [
        m
        for m in history
        if m.fact_key in needed and m.is_current is False and is_contentful(m)
    ]
    return gold, obsolete
