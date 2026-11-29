# Versioned Greedy Select (VGS)

Python library for comparing dialogue-memory selection policies under a fixed context budget. The main contribution is **Versioned Greedy Select (VGS)**: a greedy packer that keeps at most one current contentful version of each fact and ranks candidates by relevance plus a small recency term.

The project evaluates selection quality on synthetic dialogues with pre-annotated facts. Token counts are conditional word tokens (`\w+`), not tokenizer output from a specific LLM. There is no LLM integration: algorithms select messages; they do not generate answers.

## Overview

Long dialogues exceed a model’s input window. Common strategies keep recent turns, retrieve by text similarity, or score messages by heuristic importance. Those approaches can drop distant but still needed facts, or keep outdated values after a fact is updated.

This repository implements five selection policies behind one interface, measures how well they recover current fact values under a token budget, and provides a reproducible experiment harness.

## Versioned Greedy Select

VGS builds a candidate set from dialogue history, then packs it greedily into budget \(B\).

1. **Version filter.** For each `fact_key`, keep only the latest *contentful* message (`fact_op` in `{set, update}`). Confirmations and mentions do not replace a stored value. Messages without a key stay available as optional candidates.
2. **Ranking.** Score each candidate as

   \[
   \mathrm{Score}(m) = \mathrm{Rel}(Q, m) + \varepsilon \cdot \mathrm{Recency}(m)
   \]

   - \(\mathrm{Rel}(Q, m)\) — cosine similarity of TF–IDF vectors of the query and the message  
   - \(\mathrm{Recency}(m) = \mathrm{turn\_index}(m) / \max(1, n - 1)\) for history length \(n\)  
   - \(\varepsilon = 0.05\) by default  

   Unkeyed messages are kept only if \(\mathrm{Rel}(Q, m) > 0\).
3. **Greedy packing.** Sort candidates by score (tie-break: later turn), add messages while they fit in \(B\), then return the selected set in chronological order.

Invariant: the result contains at most one message per non-empty `fact_key`.

### Example

Toy history (favorite drink updated from tea to coffee; query asks for the current drink; budget 12 tokens):

| id | text | fact |
|----|------|------|
| m3 | My favorite drink is tea. | `favorite_drink` / set (obsolete) |
| m7 | By the way, my favorite drink is coffee now. | `favorite_drink` / update (current) |

VGS keeps `m7` as the only contentful version of `favorite_drink` and may also keep other high-scoring candidates that fit the budget. The obsolete tea statement is not a candidate. Actual CLI output for this demo (Ukrainian toy dialogue in the code):

```text
[versioned_greedy] used=9/12
  - m1 (3 tok, user): Мене звати Оля.
  - m7 (6 tok, user): До речі, тепер улюблений напій — кава. [CURRENT]
```

Plain TF–IDF retrieval on the same history can select both the obsolete and the current drink statements within the budget.

## Supported Algorithms

| Name | Module | Idea |
|------|--------|------|
| `sliding_window` | `src/sliding_window.py` | Take newest messages until the budget is full |
| `sparse_retrieval` | `src/sparse_retrieval.py` | TF–IDF cosine rank over all turns, then greedy pack |
| `extractive_importance` | `src/extractive.py` | Rank by mean IDF (plus a small user-role bonus), ignore the query |
| `versioned_greedy` | `src/versioned_greedy.py` | Latest contentful versions + Rel/recency score + Rel>0 filter for unkeyed messages |
| `sparse_latest` | `src/sparse_latest.py` | Same version filter as VGS, then plain TF–IDF over latest + all unkeyed messages (control) |

## Project Structure

```text
src/             Selection policies, TF–IDF, metrics, CLI demo
tests/           Automated tests (pytest)
experiments/     Synthetic dialogue generator and experiment runner
results/         Saved experiment outputs (raw JSON, summary.csv, figures)
requirements.txt Runtime and test dependencies
```

## Installation

Requires Python 3.10+ (verified on 3.14).

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Core algorithms use only the standard library. `pytest` and `matplotlib` are needed for tests and experiment plots.

## Usage

From the repository root:

```bash
PYTHONPATH=. python -m src.cli_demo --budget 12
```

Useful options: `--policy versioned_greedy` (or another name from the table), `--budget N`, `--query "..."`.

Example output (`--budget 12`, all policies):

```text
Бюджет: 12 токенів
Запит: Який зараз у мене улюблений напій?
Повідомлень у сховищі: 8
------------------------------------------------------------

[extractive_importance] used=12/12
  - m1 (3 tok, user): Мене звати Оля.
  - m2 (3 tok, assistant): Приємно познайомитись, Олю.
  - m5 (6 tok, user): Сьогодні говоримо про погоду в Луцьку.

[sliding_window] used=9/12
  - m7 (6 tok, user): До речі, тепер улюблений напій — кава. [CURRENT]
  - m8 (3 tok, assistant): Зрозуміла, тепер кава. [OBSOLETE]

[sparse_latest] used=12/12
  - m1 (3 tok, user): Мене звати Оля.
  - m2 (3 tok, assistant): Приємно познайомитись, Олю.
  - m7 (6 tok, user): До речі, тепер улюблений напій — кава. [CURRENT]

[sparse_retrieval] used=10/12
  - m3 (4 tok, user): Мій улюблений напій — чай. [OBSOLETE]
  - m7 (6 tok, user): До речі, тепер улюблений напій — кава. [CURRENT]

[versioned_greedy] used=9/12
  - m1 (3 tok, user): Мене звати Оля.
  - m7 (6 tok, user): До речі, тепер улюблений напій — кава. [CURRENT]
```

## Testing

```bash
PYTHONPATH=. pytest -q
```

Expected: `49 passed`.

## Experiments

Primary recorded run: `results/experiment/vgs_v3_metric_fix/` (450 combinations).

| Parameter | Values |
|-----------|--------|
| Policies | all five (ablation set) |
| History sizes `n` | 100, 500, 1000 |
| Budgets `B` | 40, 80 word-tokens |
| Seeds | 42, 43, 44 |
| Scenarios | `old_fact`, `recent_fact`, `update`, `duplicates`, `mixed` |

Reproduce:

```bash
PYTHONPATH=. python experiments/run_experiment.py --tag my_run \
  --ns 100,500,1000 --budgets 40,80 --seeds 42,43,44 --policies ablation
```

Outputs under `results/experiment/<tag>/`: `raw.json`, `summary.csv`, `meta.json`, `figures/`. Selection time uses `time.perf_counter` (without tracemalloc); peak memory is measured in a separate tracemalloc pass and is not process RSS.

## Results

Confirmed on `vgs_v3_metric_fix` (means over seeds; synthetic dialogues with annotated `fact_key` / `fact_op`):

- On **update** and **mixed** at \(n=1000\), \(B=40\): VGS reaches `recall_fact_values = 1.0` and `obsolete_rate = 0.0`. Plain `sparse_retrieval` averages about `0.67` recall and a non-zero obsolete rate (~0.09–0.11). `sliding_window` misses the needed fact when it falls outside the recent window (`recall_fact_values = 0`).
- `extractive_importance` also recovers current values (`recall_fact_values = 1.0`) but still admits obsolete versions on update/mixed (`obsolete_rate` ≈ 0.07–0.13 depending on budget).
- Control `sparse_latest` matches VGS on recall and obsolete rate under the same version filter. VGS additionally drops unkeyed messages with \(\mathrm{Rel}=0\), so its budget utilization is lower (shorter selected context) on these synthetic runs.
- On **recent_fact**, sliding window recovers the needed value; on **old_fact**, it does not, while VGS and the retrieval-based policies that keep the annotated fact do.

These metrics evaluate message selection only. Answer quality of an LLM was not measured.

## Complexity

Expected asymptotic cost of one `select` call (history of length \(n\); \(T\) / \(T_p\) — tokens in the ranked pool; \(V\) / \(V_p\) — vocabulary size; \(p\) — candidates after filtering; \(r\) — selected size):

| Algorithm | Time | Extra space |
|-----------|------|-------------|
| Sliding window | \(O(r + T_{\mathrm{scan}})\) | \(O(r)\) |
| Sparse retrieval | \(O(T + T_q + n \log n)\) | \(O(n + T + V)\) |
| Extractive importance | \(O(T + n \log n)\) | \(O(n + T + V)\) |
| VGS | \(O(n + T_p + T_q + p \log p)\) | \(O(n + T_p + T_q + V_p)\) |
| Sparse latest | \(O(n + T_p + T_q + p \log p)\) | \(O(n + T_p + T_q + V_p)\) |

Hash-table steps are treated as expected \(O(1)\). Full history storage is separate from the extra space of a single select.

## Limitations

- Depends on annotated `fact_key` / `fact_op` (synthetic generator or equivalent markup). There is no automatic fact extraction from free text.
- Queries about past values can fail because the version filter keeps only the latest contentful version.
- Token budget uses a simple Unicode word regex, not a production LLM tokenizer.
- No end-to-end LLM prompting or answer evaluation.
- VGS is a heuristic packer; it does not claim global optimality for arbitrary objectives.
- Peak memory figures are tracemalloc peaks, not full RSS.

## References

1. Zhang, Z., et al. (2025). A Survey on the Memory Mechanism of Large Language Model-based Agents. *ACM TOIS*. https://doi.org/10.1145/3748302  
2. Liu, N. F., et al. (2024). Lost in the Middle: How Language Models Use Long Contexts. *TACL*. https://doi.org/10.1162/tacl_a_00638  
3. Packer, C., et al. (2023). MemGPT: Towards LLMs as Operating Systems. https://arxiv.org/abs/2310.08560  
4. Zhong, W., et al. (2024). MemoryBank: Enhancing Large Language Models with Long-Term Memory. *AAAI*. https://doi.org/10.1609/aaai.v38i17.29946  
5. Park, J. S., et al. (2023). Generative Agents: Interactive Simulacra of Human Behavior. *UIST*. https://doi.org/10.1145/3586183.3606763  
6. Lewis, P., et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. *NeurIPS*. https://arxiv.org/abs/2005.11401  
7. Wang, Q., et al. (2025). Recursively Summarizing Enables Long-Term Dialogue Memory in Large Language Models. *Neurocomputing*. https://doi.org/10.1016/j.neucom.2025.130193  

## Author

Daria Matrunchyk (Матрунчик Дарія), Computer Science (specialty 122), group KNIT-53, Lesya Ukrainka Volyn National University.
