#!/usr/bin/env python3
"""Повний відтворюваний експеримент порівняння політик.

Результати: results/experiment/<tag>/raw.json, summary.csv, figures/
Час вимірюється окремо від tracemalloc (пам’ять — окремий прогін).
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics
import sys
import time
import tracemalloc
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.generate_synthetic import generate_dialogue
from src.metrics import evaluate_selection, gold_from_history
from src.models import Message
from src.registry import create_policy

DEFAULT_POLICIES = [
    "sliding_window",
    "sparse_retrieval",
    "extractive_importance",
    "versioned_greedy",
]
ABLATION_POLICIES = DEFAULT_POLICIES + ["sparse_latest"]
SCENARIOS = ["old_fact", "recent_fact", "update", "duplicates", "mixed"]

POLICY_UA = {
    "sliding_window": "Ковзне вікно",
    "sparse_retrieval": "TF-IDF",
    "extractive_importance": "Екстрактивний відбір",
    "versioned_greedy": "VGS",
    "sparse_latest": "TF-IDF + версії",
}

SCENARIO_UA = {
    "old_fact": "Старий факт",
    "recent_fact": "Недавній факт",
    "update": "Оновлення факту",
    "duplicates": "Дублікати",
    "mixed": "Змішаний сценарій",
}


def run_cell(policy_name: str, scenario: str, n: int, seed: int, budget: int) -> dict:
    payload = generate_dialogue(n, seed, scenario)
    history = [Message(**row) for row in payload["messages"]]
    gold, obsolete = gold_from_history(history, payload["needed_keys"])
    gold_values = payload["gold_values"]

    # --- час без tracemalloc ---
    policy = create_policy(policy_name)
    policy.add_messages(history)
    policy.select(payload["query"], budget)  # warmup
    t0 = time.perf_counter()
    result = policy.select(payload["query"], budget)
    elapsed = time.perf_counter() - t0

    # --- пам’ять окремим прогоном ---
    policy_mem = create_policy(policy_name)
    policy_mem.add_messages(history)
    tracemalloc.start()
    policy_mem.select(payload["query"], budget)
    _cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    metrics = evaluate_selection(
        result,
        gold,
        obsolete,
        needed_keys=payload["needed_keys"],
        gold_values=gold_values,
    )
    return {
        "policy": policy_name,
        "scenario": scenario,
        "n_messages": n,
        "seed": seed,
        "budget": budget,
        "select_s": elapsed,
        "peak_traced_bytes": peak,
        "selected_ids": result.message_ids,
        "diagnostics": {
            k: result.diagnostics.get(k)
            for k in ("version_invariant_ok", "n_keys", "epsilon", "versioning")
            if k in result.diagnostics
        },
        "metrics": metrics.to_dict(),
        "gold_values": gold_values,
        "synthetic": True,
        "note": "select_s measured without tracemalloc; peak_traced_bytes is separate run",
    }


def aggregate(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        key = (r["policy"], r["scenario"], r["n_messages"], r["budget"])
        groups[key].append(r)

    out = []
    for (policy, scenario, n, budget), items in sorted(groups.items()):
        def vals(path: str) -> list[float]:
            if path.startswith("metrics."):
                k = path.split(".", 1)[1]
                return [i["metrics"][k] for i in items]
            return [i[path] for i in items]

        def pack(name: str, path: str) -> dict:
            v = vals(path)
            return {
                f"{name}_mean": statistics.fmean(v),
                f"{name}_stdev": statistics.stdev(v) if len(v) > 1 else 0.0,
                f"{name}_n": len(v),
            }

        row = {
            "policy": policy,
            "scenario": scenario,
            "n_messages": n,
            "budget": budget,
        }
        row.update(pack("recall_current", "metrics.recall_current"))
        row.update(pack("recall_keys", "metrics.recall_keys"))
        row.update(pack("recall_fact_values", "metrics.recall_fact_values"))
        row.update(pack("obsolete_rate", "metrics.obsolete_rate"))
        row.update(pack("filler_rate", "metrics.filler_rate"))
        row.update(pack("context_tokens", "metrics.context_tokens"))
        row.update(pack("budget_utilization", "metrics.budget_utilization"))
        row.update(pack("select_s", "select_s"))
        row.update(pack("peak_traced_bytes", "peak_traced_bytes"))
        out.append(row)
    return out


def plot_summary(summary: list[dict], out_dir: Path, n_focus: int, budget: int) -> None:
    rows = [r for r in summary if r["n_messages"] == n_focus and r["budget"] == budget]
    if not rows:
        return
    scenarios = []
    for r in rows:
        if r["scenario"] not in scenarios:
            scenarios.append(r["scenario"])
    policies = sorted({r["policy"] for r in rows})
    by = {(r["scenario"], r["policy"]): r for r in rows}
    width = 0.15 if len(policies) > 4 else 0.18
    x = range(len(scenarios))
    colors = {
        "sliding_window": "#4C78A8",
        "sparse_retrieval": "#F58518",
        "extractive_importance": "#54A24B",
        "versioned_greedy": "#E45756",
        "sparse_latest": "#B279A2",
    }

    metric_specs = [
        (
            "recall_fact_values_mean",
            "Повнота відновлення актуальних значень",
            f"Повнота відновлення значень фактів, n={n_focus}, B={budget}",
            f"exp_recall_values_n{n_focus}_b{budget}.png",
        ),
        (
            "recall_keys_mean",
            "Повнота відновлення ключів",
            f"Повнота відновлення ключів, n={n_focus}, B={budget}",
            f"exp_recall_keys_n{n_focus}_b{budget}.png",
        ),
        (
            "obsolete_rate_mean",
            "Частка застарілих версій",
            f"Частка застарілих версій, n={n_focus}, B={budget}",
            f"exp_obsolete_n{n_focus}_b{budget}.png",
        ),
        (
            "budget_utilization_mean",
            "Використання контекстного бюджету",
            f"Використання бюджету, n={n_focus}, B={budget}",
            f"exp_budget_util_n{n_focus}_b{budget}.png",
        ),
    ]

    for metric, ylabel, title, fname in metric_specs:
        fig, ax = plt.subplots(figsize=(10, 4.2))
        for i, pol in enumerate(policies):
            xs = [xi + (i - (len(policies) - 1) / 2) * width for xi in x]
            ys = [by[(sc, pol)][metric] for sc in scenarios]
            ax.bar(
                xs,
                ys,
                width=width,
                label=POLICY_UA.get(pol, pol),
                color=colors.get(pol),
            )
        ax.set_xticks(list(x))
        ax.set_xticklabels([SCENARIO_UA.get(s, s) for s in scenarios], rotation=15)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 1.05)
        ax.set_title(title)
        ax.legend(fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=180)
        plt.close(fig)

    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 12,
            "legend.fontsize": 10,
        }
    )

    # Час vs n (мс); похибки — вибіркове σ за сценаріями × seeds.
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ns = sorted({r["n_messages"] for r in summary if r["budget"] == budget})
    for pol in policies:
        ys = []
        errs = []
        for n in ns:
            subset = [
                r
                for r in summary
                if r["policy"] == pol and r["n_messages"] == n and r["budget"] == budget
            ]
            counts = [int(r.get("select_s_n", 1)) for r in subset]
            total = sum(counts)
            mean = sum(r["select_s_mean"] * k for r, k in zip(subset, counts)) / total
            ss = sum(
                (k - 1) * r["select_s_stdev"] ** 2
                + k * (r["select_s_mean"] - mean) ** 2
                for r, k in zip(subset, counts)
            )
            ys.append(mean * 1000)
            errs.append(((ss / (total - 1)) ** 0.5 if total > 1 else 0.0) * 1000)
        ax.errorbar(
            ns,
            ys,
            yerr=errs,
            marker="o",
            capsize=3,
            linewidth=1.8,
            label=POLICY_UA.get(pol, pol),
            color=colors.get(pol),
        )
    ax.set_xlabel("Кількість повідомлень, n")
    ax.set_ylabel("Час відбору, мс")
    ax.set_title(f"Залежність часу від довжини історії (B = {budget})")
    ax.legend(loc="upper left", ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / f"exp_time_vs_n_b{budget}.png", dpi=220)
    plt.close(fig)

    # Пам’ять vs n
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for pol in policies:
        ys = []
        for n in ns:
            subset = [
                r
                for r in summary
                if r["policy"] == pol and r["n_messages"] == n and r["budget"] == budget
            ]
            ys.append(
                statistics.fmean(r["peak_traced_bytes_mean"] for r in subset) / 1024.0
            )
        ax.plot(ns, ys, marker="o", label=POLICY_UA.get(pol, pol), color=colors.get(pol))
    ax.set_xlabel("Кількість повідомлень, n")
    ax.set_ylabel("Пікова додаткова пам’ять, КіБ")
    ax.set_title(
        f"Залежність пікової додаткової пам’яті від довжини історії (B = {budget})"
    )
    ax.legend(loc="upper left", ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / f"exp_memory_vs_n_b{budget}.png", dpi=220)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ns", default="100,500,1000")
    parser.add_argument("--budgets", default="40,80")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--tag", default=None)
    parser.add_argument(
        "--policies",
        default="ablation",
        help="default | ablation | comma-separated policy names",
    )
    args = parser.parse_args(argv)

    ns = [int(x) for x in args.ns.split(",") if x]
    budgets = [int(x) for x in args.budgets.split(",") if x]
    seeds = [int(x) for x in args.seeds.split(",") if x]
    if args.policies == "default":
        policies = list(DEFAULT_POLICIES)
    elif args.policies == "ablation":
        policies = list(ABLATION_POLICIES)
    else:
        policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    tag = args.tag or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = ROOT / "results" / "experiment" / tag
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    raw: list[dict] = []
    total = len(policies) * len(SCENARIOS) * len(ns) * len(seeds) * len(budgets)
    done = 0
    for n in ns:
        for budget in budgets:
            for scenario in SCENARIOS:
                for seed in seeds:
                    for policy in policies:
                        raw.append(run_cell(policy, scenario, n, seed, budget))
                        done += 1
                        if done % 20 == 0 or done == total:
                            print(f"progress {done}/{total}", flush=True)

    raw_path = out_dir / "raw.json"
    raw_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = aggregate(raw)
    sum_path = out_dir / "summary.csv"
    with sum_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    meta = {
        "tag": tag,
        "ns": ns,
        "budgets": budgets,
        "seeds": seeds,
        "policies": policies,
        "scenarios": SCENARIOS,
        "n_raw_rows": len(raw),
        "python": sys.version,
        "platform": platform.platform(),
        "timing": "perf_counter without tracemalloc",
        "memory": "tracemalloc peak in separate run",
        "command": "PYTHONPATH=. python experiments/run_experiment.py",
        "versioning": "latest_contentful",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    for n in ns:
        for b in budgets:
            plot_summary(summary, fig_dir, n, b)

    print(f"Wrote {raw_path}")
    print(f"Wrote {sum_path}")
    print(f"Figures in {fig_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
