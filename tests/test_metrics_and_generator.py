"""Тести метрик і генератора синтетики."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.generate_synthetic import generate_dialogue
from src.metrics import evaluate_selection, gold_from_history
from src.models import Message, SelectResult
from src.sliding_window import SlidingWindowPolicy
from src.sparse_retrieval import SparseRetrievalPolicy
from src.versioned_greedy import VersionedGreedyPolicy


def test_recall_empty_gold_is_one():
    result = SelectResult(selected=[], budget=10, used=0, policy_name="x")
    m = evaluate_selection(result, gold_current=[], obsolete=[])
    assert m.recall_current == 1.0
    assert m.recall_fact_values == 1.0
    assert m.obsolete_rate == 0.0


def test_obsolete_rate():
    a = Message("a", 0, "user", "чай", fact_key="favorite_drink", fact_op="set", fact_value="чай", is_current=False)
    b = Message("b", 1, "user", "кава", fact_key="favorite_drink", fact_op="update", fact_value="кава", is_current=True)
    result = SelectResult(selected=[a, b], budget=20, used=10, policy_name="x")
    m = evaluate_selection(
        result, gold_current=[b], obsolete=[a], gold_values={"favorite_drink": "кава"}
    )
    assert m.obsolete_rate == 0.5
    assert m.recall_current == 1.0
    assert m.recall_fact_values == 1.0


def test_recall_fact_values_fails_on_confirm_only():
    """Ключ покрито confirm, але значення відсутнє → recall_keys може бути 0, values=0."""
    confirm = Message(
        "c", 1, "assistant", "Добре, я запам’ятав.",
        fact_key="favorite_drink", fact_op="confirm", is_current=None,
    )
    gold = Message(
        "g", 0, "user", "Мій улюблений напій — кава.",
        fact_key="favorite_drink", fact_op="set", fact_value="кава", is_current=True,
    )
    result = SelectResult(selected=[confirm], budget=20, used=5, policy_name="x")
    m = evaluate_selection(
        result,
        gold_current=[gold],
        obsolete=[],
        needed_keys=["favorite_drink"],
        gold_values={"favorite_drink": "кава"},
    )
    assert m.recall_fact_values == 0.0
    assert m.recall_keys == 0.0


def test_generator_update_has_obsolete_and_current():
    data = generate_dialogue(80, seed=7, scenario="update")
    assert data["gold_msg_ids"]
    assert data["obsolete_msg_ids"]
    assert data["gold_values"]["favorite_drink"] == data["state"]["favorite_drink"]
    msgs = [Message(**row) for row in data["messages"]]
    gold, obsolete = gold_from_history(msgs, data["needed_keys"])
    assert gold and obsolete
    assert all(m.fact_op in {"set", "update"} for m in gold)
    # Підтвердження асистента не в gold
    asserts_confirm = [
        m for m in msgs if m.fact_key == "favorite_drink" and m.fact_op == "confirm"
    ]
    assert asserts_confirm
    assert all(m.msg_id not in data["gold_msg_ids"] for m in asserts_confirm)


def test_generator_deterministic():
    a = generate_dialogue(60, seed=1, scenario="mixed")
    b = generate_dialogue(60, seed=1, scenario="mixed")
    assert a == b


def test_smoke_policies_on_update_scenario():
    data = generate_dialogue(100, seed=42, scenario="update")
    history = [Message(**row) for row in data["messages"]]
    gold, obsolete = gold_from_history(history, data["needed_keys"])
    for Policy in (SlidingWindowPolicy, SparseRetrievalPolicy, VersionedGreedyPolicy):
        p = Policy()
        p.add_messages(history)
        r = p.select(data["query"], 40)
        m = evaluate_selection(
            r, gold, obsolete, gold_values=data["gold_values"], needed_keys=data["needed_keys"]
        )
        assert 0.0 <= m.recall_current <= 1.0
        assert 0.0 <= m.recall_fact_values <= 1.0
        assert 0.0 <= m.obsolete_rate <= 1.0
        assert m.context_tokens <= 40
