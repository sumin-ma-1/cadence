# CADENCE: Calibrated Anchored DENotation ConsEnsus

Code and data for the paper

> **CADENCE: Verifiable and Risk-Controlled LLM Scheduling Assistants via Anchored Logical Forms and Denotation Consensus**
> Sumin Ma, Eunbi Cho, Dongsik Yoon, Jeonghoon Kang. Submitted to IEEE ISIE 2027.

An LLM turns a work request ("PM work by the last Friday of next month") into a schedule entry.
Instead of letting the model write absolute dates, CADENCE

1. asks the LLM for an **anchored temporal logical form** (e.g. `NTH(1,-1,FR)`) that a deterministic interpreter evaluates against today's date,
2. samples K forms and votes over their **denotations** (canonical schedule frames), not their strings,
3. applies **veto-only lexical verifiers** (weekday, clock time, day of month), so contradictory requests become questions, and
4. turns the vote share into a **clarification policy** whose selective error rate is bounded with a finite-sample guarantee (fixed-sequence Clopper–Pearson).

The repository contains the KoSched benchmark (946 Korean requests = 245 utterances x up to 4 reference dates, including 16 contradictory utterances), the interpreter, all compared systems, the evaluation and, optionally, the raw model outputs used in the paper.
Python 3.10+, standard library only (matplotlib for figures).

## Quick start

```bash
python tests/test_consistency.py      # interpreter == independent search-based gold on 100% of requests
python run.py mock                    # whole pipeline with a synthetic model (numbers are meaningless, watermarked MOCK)
```

## Reproduce the tables from the released model outputs

If `results/raw/*.jsonl` is present, no GPU is needed:

```bash
python run.py evaluate --models gemma4:e4b gemma4:31b qwen3.8:27b   # -> results/tables/
python run.py du-evaluate --models gemma4:e4b gemma4:31b qwen3.8:27b  # downloads BIG-bench Date Understanding on first use
```

`evaluate` prints every metric of the paper and a list of claim checks.

## Run the models yourself

The paper uses local models served by [Ollama](https://ollama.com) (reasoning mode off, JSON output, context 4,096).

```bash
ollama pull gemma4:e4b
python run.py query --api ollama --base-url http://localhost:11434 --model gemma4:e4b --concurrency 4
python run.py query-extra --variant noanchor --api ollama --base-url http://localhost:11434 --model gemma4:e4b
python run.py query-extra --variant think    --api ollama --base-url http://localhost:11434 --model gemma4:e4b
python run.py du-query --api ollama --base-url http://localhost:11434 --model gemma4:e4b
```

- `query`: single prompt, self-consistency, logical form and CADENCE samples (946 x 12 calls with K = 5).
- `query-extra --variant think`: single prompt with the reasoning mode on (one call per request).
- `query-extra --variant noanchor`: logical form written without today's date (one call per utterance).

Any OpenAI-compatible endpoint also works (`--base-url .../v1`, key from `OPENAI_API_KEY`).
Runs are resumable: outputs are cached in `results/raw/<model>.jsonl`, and failed calls are retried when the same command is run again.

## The KoSched benchmark

`data/kosched.jsonl`, one request per line:

| Field | Meaning |
| --- | --- |
| `id`, `uid` | request id; utterance id (`u...` generated, `c...` contradictory) |
| `text` | Korean utterance |
| `anchor` | reference date ("today") |
| `category` | one of 12 categories |
| `gold` | canonical schedule frame, or `ASK` |

It is regenerated deterministically by `python run.py generate && python run.py extend`.
Gold frames come from a day-by-day search that does not use the interpreter.
Conventions: weeks start on Monday; a bare weekday or a month/day without a year means the nearest such date on or after today; requests whose reference date precedes the anchor are dropped; titles are not evaluated.

## BIG-bench Date Understanding

The task (Apache-2.0) is downloaded from the BIG-bench repository at run time and is not redistributed, because it carries the BIG-bench canary string.
`python tests/du_oracle.py` checks the hand-written oracle programs (92.4% agreement; all disagreements are four label errors).

## Layout

| Path | Content |
| --- | --- |
| `cadence/dsl.py` | temporal language and interpreter |
| `cadence/frame.py` | canonical schedule frames (denotation equivalence) |
| `cadence/bench.py` | KoSched generator with search-based gold |
| `cadence/verify.py` | lexical-evidence verifiers (veto only) |
| `cadence/prompts.py` | absolute-date and logical-form prompts (identical except the date format) |
| `cadence/llm.py` | resumable runner (Ollama native API or OpenAI-compatible) |
| `cadence/evaluate.py` | voting, metrics, certified threshold, cluster bootstrap |
| `cadence/clarify.py` | clarification questions from the vote distribution |
| `cadence/dateund.py` | BIG-bench Date Understanding |
| `cadence/report.py` | LaTeX tables, macros and figures |
| `results/raw/` | raw model outputs used in the paper (if released) |

## License

Code: MIT. KoSched data (`data/kosched.jsonl`): CC BY 4.0. See `LICENSE`.
