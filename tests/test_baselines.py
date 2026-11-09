"""Модульні тести політик sliding_window / sparse_retrieval / extractive / sparse_latest."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.extractive import ExtractiveImportancePolicy
from src.models import Message
from src.sample_dialogue import QUERY_FAVORITE_DRINK, toy_drink_dialogue
from src.sliding_window import SlidingWindowPolicy
from src.sparse_latest import SparseLatestPolicy
from src.sparse_retrieval import SparseRetrievalPolicy
from src.tokenize import message_size, token_count


def _msg(i: int, text: str, role: str = "user") -> Message:
    return Message(msg_id=f"m{i}", turn_index=i, role=role, text=text)


def test_token_count_basic():
    assert token_count("Hello, world!") == 2
    assert token_count("") == 0


def test_sliding_window_empty_history():
    p = SlidingWindowPolicy()
    r = p.select("q", 10)
    assert r.selected == []
    assert r.used == 0


def test_sliding_window_zero_budget():
    p = SlidingWindowPolicy()
    p.add_message(_msg(0, "привіт світе"))
    r = p.select("q", 0)
    assert r.selected == []


def test_sliding_window_takes_tail():
    p = SlidingWindowPolicy()
    p.add_messages([_msg(i, f"слово{i} ще") for i in range(5)])
    # Кожне повідомлення ≈ 2 токени
    r = p.select("q", budget=4)
    assert [m.turn_index for m in r.selected] == [3, 4]
    assert r.used <= 4


def test_sliding_window_oversized_only_message():
    p = SlidingWindowPolicy()
    p.add_message(_msg(0, "один два три чотири п'ять"))
    r = p.select("q", budget=2)
    assert r.selected == []
    assert r.diagnostics.get("reason") == "first_tail_message_exceeds_budget"


def test_sparse_retrieval_prefers_relevant():
    p = SparseRetrievalPolicy()
    p.add_messages(
        [
            _msg(0, "сьогодні гарна погода в місті"),
            _msg(1, "мій улюблений напій це кава"),
            _msg(2, "розмова про спорт і біг"),
        ]
    )
    r = p.select("улюблений напій", budget=20)
    ids = r.message_ids
    assert "m1" in ids
    assert r.used <= 20


def test_sparse_retrieval_deterministic():
    history = toy_drink_dialogue()[:-1]
    results = []
    for _ in range(3):
        p = SparseRetrievalPolicy()
        p.add_messages(history)
        results.append(p.select(QUERY_FAVORITE_DRINK, 30).message_ids)
    assert results[0] == results[1] == results[2]


def test_sparse_retrieval_budget_respected():
    p = SparseRetrievalPolicy()
    p.add_messages(toy_drink_dialogue()[:-1])
    budget = 15
    r = p.select(QUERY_FAVORITE_DRINK, budget)
    assert sum(message_size(m) for m in r.selected) == r.used
    assert r.used <= budget


def test_extractive_runs_and_respects_budget():
    p = ExtractiveImportancePolicy()
    p.add_messages(toy_drink_dialogue()[:-1])
    r = p.select(QUERY_FAVORITE_DRINK, 25)
    assert r.used <= 25
    assert r.policy_name == "extractive_importance"


def test_sparse_latest_keeps_only_current_drink_key():
    """Контроль: latest contentful не допускає дві версії одного ключа."""
    p = SparseLatestPolicy()
    p.add_messages(toy_drink_dialogue()[:-1])
    r = p.select(QUERY_FAVORITE_DRINK, 40)
    drink_keys = [m for m in r.selected if m.fact_key == "favorite_drink"]
    assert len(drink_keys) <= 1
    if drink_keys:
        assert drink_keys[0].is_current is True
        assert drink_keys[0].fact_op in {"set", "update"}
        assert drink_keys[0].fact_value == "кава"
    assert r.diagnostics.get("version_invariant_ok") is True
    assert r.used <= 40


def test_sparse_latest_confirm_does_not_win():
    history = [
        Message(
            "m0", 0, "user", "Мій улюблений напій — кава.",
            fact_key="favorite_drink", fact_op="set", fact_value="кава", is_current=True,
        ),
        Message(
            "m1", 1, "assistant", "Добре, я запам’ятав.",
            fact_key="favorite_drink", fact_op="confirm",
        ),
    ]
    p = SparseLatestPolicy()
    p.add_messages(history)
    r = p.select(QUERY_FAVORITE_DRINK, 30)
    drink = [m for m in r.selected if m.fact_key == "favorite_drink"]
    assert drink and drink[0].msg_id == "m0"


def test_negative_budget_raises():
    p = SlidingWindowPolicy()
    with pytest.raises(ValueError):
        p.select("q", -1)


def test_toy_dialogue_marks_obsolete_drink():
    msgs = toy_drink_dialogue()
    drinks = [m for m in msgs if m.fact_key == "favorite_drink"]
    obsolete = [m for m in drinks if m.is_current is False]
    current = [m for m in drinks if m.is_current is True]
    assert obsolete and current
    assert any("чай" in m.text.casefold() for m in obsolete)
    assert any("кава" in m.text.casefold() for m in current)
