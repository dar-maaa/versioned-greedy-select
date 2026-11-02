#!/usr/bin/env python3
"""Коротка демонстрація політик відбору на спільному toy-діалозі."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Дозволяє запуск як python src/cli_demo.py з кореня репозиторію
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.registry import available_policies, create_policy
from src.sample_dialogue import QUERY_FAVORITE_DRINK, toy_drink_dialogue
from src.tokenize import message_size


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Демо політик діалогової пам'яті")
    parser.add_argument(
        "--policy",
        default="all",
        help=f"Ім'я політики або 'all'. Доступні: {', '.join(available_policies())}",
    )
    parser.add_argument("--budget", type=int, default=40, help="Бюджет у слово-токенах")
    parser.add_argument(
        "--query",
        default=QUERY_FAVORITE_DRINK,
        help="Текст запиту для retrieval-політик",
    )
    args = parser.parse_args(argv)

    history = toy_drink_dialogue()
    # Історія без останнього запиту користувача — типовий setup «пам'ять до Q»
    memory_history = history[:-1]
    names = available_policies() if args.policy == "all" else [args.policy]

    print(f"Бюджет: {args.budget} токенів")
    print(f"Запит: {args.query}")
    print(f"Повідомлень у сховищі: {len(memory_history)}")
    print("-" * 60)

    for name in names:
        policy = create_policy(name)
        policy.add_messages(memory_history)
        result = policy.select(args.query, args.budget)
        print(f"\n[{result.policy_name}] used={result.used}/{result.budget}")
        for msg in result.selected:
            flag = ""
            if msg.fact_key == "favorite_drink":
                flag = " [CURRENT]" if msg.is_current else " [OBSOLETE]"
            print(
                f"  - {msg.msg_id} ({message_size(msg)} tok, {msg.role}): "
                f"{msg.text}{flag}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
