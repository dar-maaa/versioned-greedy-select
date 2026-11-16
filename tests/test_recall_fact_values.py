"""Автоматизовані тести виправленої метрики recall_fact_values."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.metrics import evaluate_selection, value_recovered_for_key
from src.models import Message, SelectResult


def _eval(selected, gold_values, needed=None, gold=None, obsolete=None):
    result = SelectResult(
        selected=selected,
        budget=100,
        used=sum(1 for _ in selected),
        policy_name="test",
    )
    return evaluate_selection(
        result,
        gold_current=gold or [],
        obsolete=obsolete or [],
        needed_keys=needed or list(gold_values.keys()),
        gold_values=gold_values,
    )


def test_correct_key_and_current_value():
    m = Message(
        "m1", 1, "user", "Мій улюблений напій — кава.",
        fact_key="favorite_drink", fact_op="set", fact_value="кава", is_current=True,
    )
    metrics = _eval([m], {"favorite_drink": "кава"}, gold=[m])
    assert metrics.recall_fact_values == 1.0
    assert value_recovered_for_key("favorite_drink", "кава", [m]) is True


def test_correct_key_but_obsolete_value():
    old = Message(
        "m0", 0, "user", "Мій улюблений напій — чай.",
        fact_key="favorite_drink", fact_op="set", fact_value="чай", is_current=False,
    )
    metrics = _eval([old], {"favorite_drink": "кава"}, obsolete=[old])
    assert metrics.recall_fact_values == 0.0


def test_confirm_without_value():
    confirm = Message(
        "c", 1, "assistant", "Добре, я запам’ятав.",
        fact_key="favorite_drink", fact_op="confirm", is_current=None,
    )
    metrics = _eval([confirm], {"favorite_drink": "кава"})
    assert metrics.recall_fact_values == 0.0


def test_kava_substring_in_tsikava():
    """«кава» не повинна зараховуватися через підрядок у «цікава»."""
    noise = Message("n", 0, "user", "Це цікава історія.")
    assert value_recovered_for_key("favorite_drink", "кава", [noise]) is False
    metrics = _eval([noise], {"favorite_drink": "кава"})
    assert metrics.recall_fact_values == 0.0


def test_correct_word_but_other_fact_key():
    other = Message(
        "m", 0, "user", "Улюблений колір — кава.",
        fact_key="favorite_color", fact_op="set", fact_value="кава", is_current=True,
    )
    metrics = _eval([other], {"favorite_drink": "кава"})
    assert metrics.recall_fact_values == 0.0


def test_value_in_irrelevant_unkeyed_context():
    filler = Message("f", 0, "user", "Сьогодні я пив кава з друзями.")
    metrics = _eval([filler], {"favorite_drink": "кава"})
    assert metrics.recall_fact_values == 0.0


def test_several_independent_facts():
    name = Message(
        "m0", 0, "user", "Мене звати Оля.",
        fact_key="name", fact_op="set", fact_value="Оля", is_current=True,
    )
    drink = Message(
        "m1", 1, "user", "Мій улюблений напій — кава.",
        fact_key="favorite_drink", fact_op="set", fact_value="кава", is_current=True,
    )
    metrics = _eval(
        [name, drink],
        {"name": "Оля", "favorite_drink": "кава"},
        gold=[name, drink],
    )
    assert metrics.recall_fact_values == 1.0


def test_multiword_fact_value():
    m = Message(
        "m", 0, "user", "Мій улюблений напій — зелений чай.",
        fact_key="favorite_drink", fact_op="set", fact_value="зелений чай", is_current=True,
    )
    assert value_recovered_for_key("favorite_drink", "зелений чай", [m]) is True
    # Частковий збіг одного токена недостатній.
    partial = Message(
        "p", 0, "user", "Мій улюблений напій — чай.",
        fact_key="favorite_drink", fact_op="set", fact_value="чай", is_current=True,
    )
    assert value_recovered_for_key("favorite_drink", "зелений чай", [partial]) is False


def test_duplicate_current_value_counted_once():
    a = Message(
        "a", 0, "user", "Мій улюблений напій — кава.",
        fact_key="favorite_drink", fact_op="set", fact_value="кава", is_current=True,
    )
    b = Message(
        "b", 1, "user", "Так, улюблений напій — кава.",
        fact_key="favorite_drink", fact_op="update", fact_value="кава", is_current=True,
    )
    metrics = _eval([a, b], {"favorite_drink": "кава"}, gold=[a, b])
    assert metrics.recall_fact_values == 1.0


def test_empty_selected_context():
    metrics = _eval([], {"favorite_drink": "кава"})
    assert metrics.recall_fact_values == 0.0
    assert metrics.obsolete_rate == 0.0
    assert metrics.filler_rate == 0.0


def test_empty_gold_values():
    m = Message("m", 0, "user", "привіт")
    metrics = _eval([m], {})
    assert metrics.recall_fact_values == 1.0


def test_case_insensitive_match():
    m = Message(
        "m", 0, "user", "Мій улюблений напій — КАВА.",
        fact_key="favorite_drink", fact_op="set", fact_value="КАВА", is_current=True,
    )
    assert value_recovered_for_key("favorite_drink", "кава", [m]) is True


def test_value_next_to_punctuation():
    m = Message(
        "m", 0, "user", "Улюблений напій: кава!",
        fact_key="favorite_drink", fact_op="set", fact_value="кава", is_current=True,
    )
    assert value_recovered_for_key("favorite_drink", "кава", [m]) is True


def test_old_and_current_both_present():
    old = Message(
        "old", 0, "user", "Мій улюблений напій — чай.",
        fact_key="favorite_drink", fact_op="set", fact_value="чай", is_current=False,
    )
    cur = Message(
        "cur", 1, "user", "Тепер улюблений напій — кава.",
        fact_key="favorite_drink", fact_op="update", fact_value="кава", is_current=True,
    )
    metrics = _eval([old, cur], {"favorite_drink": "кава"}, gold=[cur], obsolete=[old])
    assert metrics.recall_fact_values == 1.0


def test_fact_value_metadata_without_text():
    """Значення лише в метаданих, але не в тексті — не зараховується."""
    m = Message(
        "m", 0, "user", "Я щось сказав про напій.",
        fact_key="favorite_drink", fact_op="set", fact_value="кава", is_current=True,
    )
    assert value_recovered_for_key("favorite_drink", "кава", [m]) is False
    metrics = _eval([m], {"favorite_drink": "кава"}, gold=[m])
    assert metrics.recall_fact_values == 0.0
