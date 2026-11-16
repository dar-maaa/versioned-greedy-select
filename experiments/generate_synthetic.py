#!/usr/bin/env python3
"""Генератор синтетичних діалогів із явними fact_key / fact_op для експериментів.

Дані синтетичні; seed фіксує вміст. Тип операції (set/update/confirm)
задається генератором: алгоритм отримує розмітку, а не витягує факти з LLM.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models import Message

FACT_TEMPLATES: dict[str, list[str]] = {
    "name": ["Мене звати {value}.", "Моє ім’я — {value}."],
    "favorite_drink": [
        "Мій улюблений напій — {value}.",
        "Тепер улюблений напій — {value}.",
        "Я п’ю переважно {value}.",
    ],
    "city": ["Я живу в місті {value}.", "Моє місто — {value}."],
    "pet": ["У мене є улюбленець: {value}.", "Мій улюбленець — {value}."],
    "job": ["Я працюю як {value}.", "Моя професія — {value}."],
}

VALUES: dict[str, list[str]] = {
    "name": ["Оля", "Андрій", "Марія", "Ігор", "Катерина"],
    "favorite_drink": ["чай", "кава", "какао", "сік", "вода"],
    "city": ["Луцьк", "Київ", "Львів", "Одеса", "Харків"],
    "pet": ["кіт Барсик", "собака Рекс", "папуга Кеша"],
    "job": ["студентка", "інженер", "вчитель", "дизайнер"],
}

NOISE_USER = [
    "Сьогодні цікава погода.",
    "Давай поговоримо про спорт.",
    "Я бачив новий фільм учора.",
    "Чи знаєш ти щось про історію України?",
    "Опиши алгоритм сортування коротко.",
    "Яка різниця між списком і чергою?",
    "Поясни, що таке хеш-таблиця.",
    "Розкажи коротко про графи.",
]

NOISE_ASSISTANT = [
    "Зрозуміло, продовжуймо.",
    "Можу розповісти детальніше.",
    "Це цікава тема для обговорення.",
    "Добре, зафіксувала ваше повідомлення.",
]

TARGET_KEY = "favorite_drink"
QUERY = "Який зараз у мене улюблений напій?"
QUERY_PAST = "Який у мене раніше був улюблений напій?"


def _utter(rng: random.Random, key: str, value: str) -> str:
    return rng.choice(FACT_TEMPLATES[key]).format(value=value)


def _noise_pair(rng: random.Random) -> list[tuple]:
    return [
        ("user", rng.choice(NOISE_USER), None, None, None, None),
        ("assistant", rng.choice(NOISE_ASSISTANT), None, None, None, None),
    ]


def _mark_key_obsolete(rows: list[tuple], key: str) -> list[tuple]:
    out = []
    for role, text, fact_key, fact_op, fact_value, is_current in rows:
        if fact_key == key and fact_op in {"set", "update"}:
            out.append((role, text, fact_key, fact_op, fact_value, False))
        else:
            out.append((role, text, fact_key, fact_op, fact_value, is_current))
    return out


def generate_dialogue(
    n_messages: int,
    seed: int,
    scenario: str = "mixed",
) -> dict:
    """Згенерувати діалог фіксованої довжини n_messages (парна, краще ≥ 20).

    Сценарії:
      old_fact     — актуальний напій на ПОЧАТКУ, далі лише шум
      recent_fact  — шум, актуальний напій в КІНЦІ
      update       — стара версія, потім оновлення
      duplicates   — актуальний факт повторено кілька разів
      mixed        — update + додаткові факти-ключі + шум
      noise        — аліас mixed
    """
    if n_messages < 20:
        raise ValueError("n_messages must be >= 20 for stable scenarios")
    if n_messages % 2 == 1:
        n_messages -= 1

    rng = random.Random(seed)
    keys = ["name", "city", "pet", "job", TARGET_KEY]
    state = {k: rng.choice(VALUES[k]) for k in keys}
    # Рядок: role, text, fact_key, fact_op, fact_value, is_current
    rows: list[tuple] = []

    def add_fact(key: str, value: str, *, op: str = "set", current: bool = True) -> None:
        rows.append(("user", _utter(rng, key, value), key, op, value, current))
        # Підтвердження асистента: той самий ключ, але без значення для версійності.
        rows.append(
            (
                "assistant",
                f"Добре, я запам’ятав інформацію про {key}.",
                key,
                "confirm",
                None,
                None,
            )
        )

    def add_noise_blocks(n_pairs: int) -> None:
        for _ in range(max(0, n_pairs)):
            rows.extend(_noise_pair(rng))

    def finalize() -> list[Message]:
        data = list(rows)
        while len(data) < n_messages:
            data.extend(_noise_pair(rng))
        data = data[:n_messages]
        return [
            Message(
                msg_id=f"m{i}",
                turn_index=i,
                role=role,
                text=text,
                fact_key=fact_key,
                fact_op=fact_op,
                fact_value=fact_value,
                is_current=is_current,
            )
            for i, (role, text, fact_key, fact_op, fact_value, is_current) in enumerate(data)
        ]

    if scenario == "noise":
        scenario = "mixed"

    if scenario == "old_fact":
        add_fact("name", state["name"], op="set")
        add_fact(TARGET_KEY, state[TARGET_KEY], op="set")
        add_noise_blocks(n_messages // 2)

    elif scenario == "recent_fact":
        add_fact("name", state["name"], op="set")
        add_noise_blocks(max(1, n_messages // 2 - 4))
        add_fact(TARGET_KEY, state[TARGET_KEY], op="set")

    elif scenario == "update":
        old_val = state[TARGET_KEY]
        new_val = rng.choice([v for v in VALUES[TARGET_KEY] if v != old_val])
        add_fact("name", state["name"], op="set")
        add_fact(TARGET_KEY, old_val, op="set")
        add_noise_blocks(max(2, n_messages // 6))
        rows[:] = _mark_key_obsolete(rows, TARGET_KEY)
        state[TARGET_KEY] = new_val
        add_fact(TARGET_KEY, new_val, op="update")
        add_noise_blocks(max(2, n_messages // 6))

    elif scenario == "duplicates":
        add_fact("name", state["name"], op="set")
        add_noise_blocks(2)
        for i in range(4):
            op = "set" if i == 0 else "update"
            # Повторення того самого актуального значення
            add_fact(TARGET_KEY, state[TARGET_KEY], op=op)
            add_noise_blocks(1)

    elif scenario == "mixed":
        old_val = state[TARGET_KEY]
        new_val = rng.choice([v for v in VALUES[TARGET_KEY] if v != old_val])
        for key in ["name", "city", "pet", "job"]:
            add_fact(key, state[key], op="set")
        add_fact(TARGET_KEY, old_val, op="set")
        add_noise_blocks(max(2, n_messages // 8))
        rows[:] = _mark_key_obsolete(rows, TARGET_KEY)
        repaired = []
        for role, text, fact_key, fact_op, fact_value, is_current in rows:
            if fact_key == TARGET_KEY and fact_op in {"set", "update"}:
                repaired.append((role, text, fact_key, fact_op, fact_value, False))
            elif fact_key in {"name", "city", "pet", "job"} and fact_op in {"set", "update"}:
                repaired.append((role, text, fact_key, fact_op, fact_value, True))
            else:
                repaired.append((role, text, fact_key, fact_op, fact_value, is_current))
        rows = repaired
        state[TARGET_KEY] = new_val
        add_fact(TARGET_KEY, new_val, op="update")
        add_noise_blocks(max(2, n_messages // 8))

    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    messages = finalize()
    gold_ids = [
        m.msg_id
        for m in messages
        if m.fact_key == TARGET_KEY and m.is_current is True and m.fact_op in {"set", "update"}
    ]
    obsolete_ids = [
        m.msg_id
        for m in messages
        if m.fact_key == TARGET_KEY and m.is_current is False and m.fact_op in {"set", "update"}
    ]
    gold_values = {TARGET_KEY: state[TARGET_KEY]}

    return {
        "seed": seed,
        "scenario": scenario,
        "n_messages": len(messages),
        "query": QUERY,
        "query_past": QUERY_PAST,
        "target_key": TARGET_KEY,
        "needed_keys": [TARGET_KEY],
        "state": state,
        "gold_values": gold_values,
        "gold_msg_ids": gold_ids,
        "obsolete_msg_ids": obsolete_ids,
        "messages": [asdict(m) for m in messages],
        "synthetic": True,
        "assumption": "fact_op and fact_value are provided by the synthetic generator",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--scenario",
        default="mixed",
        choices=["old_fact", "recent_fact", "update", "duplicates", "noise", "mixed"],
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    data = generate_dialogue(args.n, args.seed, args.scenario)
    text = json.dumps(data, ensure_ascii=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"Wrote {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
