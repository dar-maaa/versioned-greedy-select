"""Тести Versioned Greedy Select (VGS)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.metrics import evaluate_selection, gold_from_history
from src.models import Message
from src.sample_dialogue import (
    QUERY_FAVORITE_DRINK,
    QUERY_PAST_DRINK,
    toy_drink_dialogue,
)
from src.tokenize import message_size
from src.versioned_greedy import VersionedGreedyPolicy
from src.versioning import latest_contentful_by_key


def _run(history, query=QUERY_FAVORITE_DRINK, budget=40):
    p = VersionedGreedyPolicy()
    p.add_messages(history)
    return p.select(query, budget)


def test_empty_and_zero_budget():
    p = VersionedGreedyPolicy()
    assert p.select("q", 10).selected == []
    p.add_message(Message("m0", 0, "user", "тест"))
    assert p.select("q", 0).selected == []


def test_confirm_does_not_replace_fact_value():
    """Підтвердження асистента без значення не витісняє SET/UPDATE."""
    history = [
        Message("m0", 0, "user", "Мій улюблений напій — кава.", "favorite_drink", "set", "кава", True),
        Message("m1", 1, "assistant", "Добре, я запам’ятав.", "favorite_drink", "confirm", None, None),
    ]
    latest = latest_contentful_by_key(history)
    assert latest["favorite_drink"].msg_id == "m0"
    r = _run(history, budget=20)
    drink = [m for m in r.selected if m.fact_key == "favorite_drink"]
    assert drink and drink[0].msg_id == "m0"
    assert "кава" in drink[0].text.casefold()


def test_sequential_updates_keep_latest_value():
    history = [
        Message("m0", 0, "user", "Мій улюблений напій — чай.", "favorite_drink", "set", "чай", False),
        Message("m1", 1, "assistant", "Добре.", "favorite_drink", "confirm", None, None),
        Message("m2", 2, "user", "Тепер мій улюблений напій — кава.", "favorite_drink", "update", "кава", True),
        Message("m3", 3, "assistant", "Добре, я запам’ятав.", "favorite_drink", "confirm", None, None),
    ]
    r = _run(history, budget=30)
    drink = [m for m in r.selected if m.fact_key == "favorite_drink"]
    assert len(drink) == 1
    assert drink[0].fact_value == "кава"


def test_repeat_current_value():
    history = [
        Message("m0", 0, "user", "Мій улюблений напій — кава.", "favorite_drink", "set", "кава", True),
        Message("m1", 1, "user", "Так, улюблений напій — кава.", "favorite_drink", "update", "кава", True),
    ]
    r = _run(history, budget=20)
    drink = [m for m in r.selected if m.fact_key == "favorite_drink"]
    assert len(drink) == 1
    assert drink[0].msg_id == "m1"


def test_message_without_key():
    history = [
        Message("m0", 0, "user", "Сьогодні гарна погода."),
        Message("m1", 1, "user", "Мій улюблений напій — сік.", "favorite_drink", "set", "сік", True),
    ]
    r = _run(history, budget=30)
    assert any(m.msg_id == "m1" for m in r.selected)


def test_missing_or_wrong_key():
    history = [
        Message("m0", 0, "user", "Мене звати Оля.", "name", "set", "Оля", True),
        Message("m1", 1, "user", "Я живу в Києві.", "city", "set", "Київ", True),
    ]
    r = _run(history, QUERY_FAVORITE_DRINK, budget=40)
    # Немає favorite_drink — алгоритм не вигадує ключ
    assert all(m.fact_key != "favorite_drink" for m in r.selected)


def test_several_independent_facts():
    history = [
        Message("m0", 0, "user", "Мене звати Оля.", "name", "set", "Оля", True),
        Message("m1", 1, "user", "Мій улюблений напій — кава.", "favorite_drink", "set", "кава", True),
        Message("m2", 2, "user", "Я живу в Луцьку.", "city", "set", "Луцьк", True),
    ]
    r = _run(history, budget=50)
    keys = {m.fact_key for m in r.selected if m.fact_key}
    assert "favorite_drink" in keys
    assert len([m for m in r.selected if m.fact_key == "favorite_drink"]) == 1


def test_past_state_query_limitation():
    """Історичний запит: версійний фільтр лишає лише актуальне значення."""
    history = [
        Message("m0", 0, "user", "Мій улюблений напій — чай.", "favorite_drink", "set", "чай", False),
        Message("m1", 1, "user", "Тепер улюблений напій — кава.", "favorite_drink", "update", "кава", True),
    ]
    r = _run(history, QUERY_PAST_DRINK, budget=40)
    drink = [m for m in r.selected if m.fact_key == "favorite_drink"]
    assert drink and drink[0].fact_value == "кава"
    # Обмеження: минуле значення «чай» відфільтровано конструкцією алгоритму


def test_insufficient_budget_for_current():
    long_text = "Мій улюблений напій — " + "кава " * 30
    history = [
        Message("m0", 0, "user", "чай був раніше.", "favorite_drink", "set", "чай", False),
        Message("m1", 1, "user", long_text, "favorite_drink", "update", "кава", True),
    ]
    r = _run(history, budget=3)
    assert all(message_size(m) <= 3 for m in r.selected)
    assert r.used <= 3


def test_version_invariant_on_toy():
    r = _run(toy_drink_dialogue()[:-1], budget=20)
    keys = [m.fact_key for m in r.selected if m.fact_key]
    assert len(keys) == len(set(keys))
    assert r.diagnostics["version_invariant_ok"] is True
    drink_msgs = [m for m in r.selected if m.fact_key == "favorite_drink"]
    assert drink_msgs
    assert drink_msgs[0].fact_value == "кава"
    assert drink_msgs[0].fact_op in {"set", "update"}


def test_no_obsolete_drink_when_budget_allows_current():
    r = _run(toy_drink_dialogue()[:-1], budget=30)
    obsolete = [
        m
        for m in r.selected
        if m.fact_key == "favorite_drink" and m.is_current is False
    ]
    assert obsolete == []


def test_deterministic():
    history = toy_drink_dialogue()[:-1]
    ids = []
    for _ in range(3):
        ids.append(_run(history, budget=25).message_ids)
    assert ids[0] == ids[1] == ids[2]


def test_budget_respected():
    r = _run(toy_drink_dialogue()[:-1], budget=15)
    assert sum(message_size(m) for m in r.selected) == r.used
    assert r.used <= 15


def test_metrics_better_obsolete_than_sparse_on_toy():
    from src.sparse_retrieval import SparseRetrievalPolicy

    history = toy_drink_dialogue()[:-1]
    gold, obsolete = gold_from_history(history, ["favorite_drink"])
    gold_values = {"favorite_drink": "кава"}
    budget = 12

    sparse = SparseRetrievalPolicy()
    sparse.add_messages(history)
    rs = sparse.select(QUERY_FAVORITE_DRINK, budget)
    ms = evaluate_selection(rs, gold, obsolete, gold_values=gold_values)

    vgs = VersionedGreedyPolicy()
    vgs.add_messages(history)
    rv = vgs.select(QUERY_FAVORITE_DRINK, budget)
    mv = evaluate_selection(rv, gold, obsolete, gold_values=gold_values)

    assert mv.obsolete_rate <= ms.obsolete_rate
    assert mv.recall_fact_values >= ms.recall_fact_values


def test_selected_messages_belong_to_history():
    history = toy_drink_dialogue()[:-1]
    hist_ids = {m.msg_id for m in history}
    r = _run(history, budget=30)
    assert all(m.msg_id in hist_ids for m in r.selected)
