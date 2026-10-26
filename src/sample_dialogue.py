"""Спільний toy-діалог для демонстрації та тестів."""

from __future__ import annotations

from .models import Message


def toy_drink_dialogue() -> list[Message]:
    """Діалог з оновленням факту «улюблений напій»: чай → кава.

    Асистентські підтвердження мають fact_op=confirm і не несуть значення
    для версійного фільтра (хоча текст може згадувати значення).
    """
    rows = [
        ("m1", 0, "user", "Мене звати Оля.", "name", "set", "Оля", True),
        ("m2", 1, "assistant", "Приємно познайомитись, Олю.", None, None, None, None),
        ("m3", 2, "user", "Мій улюблений напій — чай.", "favorite_drink", "set", "чай", False),
        ("m4", 3, "assistant", "Запам’ятала: чай.", "favorite_drink", "confirm", None, None),
        ("m5", 4, "user", "Сьогодні говоримо про погоду в Луцьку.", None, None, None, None),
        ("m6", 5, "assistant", "У Луцьку часто буває вітряно.", None, None, None, None),
        ("m7", 6, "user", "До речі, тепер улюблений напій — кава.", "favorite_drink", "update", "кава", True),
        ("m8", 7, "assistant", "Зрозуміла, тепер кава.", "favorite_drink", "confirm", None, None),
        ("m9", 8, "user", "Нагадай мій улюблений напій.", None, None, None, None),
    ]
    return [
        Message(
            msg_id=msg_id,
            turn_index=turn,
            role=role,
            text=text,
            fact_key=fact_key,
            fact_op=fact_op,
            fact_value=fact_value,
            is_current=is_current,
        )
        for msg_id, turn, role, text, fact_key, fact_op, fact_value, is_current in rows
    ]


QUERY_FAVORITE_DRINK = "Який зараз у мене улюблений напій?"
QUERY_PAST_DRINK = "Який у мене раніше був улюблений напій?"
