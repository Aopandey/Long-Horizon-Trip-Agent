# Long-Horizon Trip Agent

[![tests](https://github.com/Aopandey/Long-Horizon-Trip-Agent/actions/workflows/tests.yml/badge.svg)](https://github.com/Aopandey/Long-Horizon-Trip-Agent/actions/workflows/tests.yml)

A CS 5130 research project (Theme 6: planning horizon). An AI agent plans multi-day trips through tools, and one in five facts its search tools return can be wrong. We measure how often plans break as trips get longer, and whether **verifying facts** and **repairing only what a wrong fact breaks** help.

**Research question:** How does misinformation in tool responses affect itinerary validity as the planning horizon grows, and do targeted verification and dependency-aware recovery reduce cascading failures?

**Final report:** [docs/final-report.pdf](docs/final-report.pdf) · **Replay demo:** [demo/index.html](demo/index.html) · **Design and tuning log:** [docs/PLAN.md](docs/PLAN.md) · **Data format:** [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md)

## Results

Final run `dev-avinash-v5`: 30 dev trips (1, 2 and 4 days) × 2 conditions × 3 agents = 180 runs with Qwen3.5 9B, 16 GPU-hours. A plan counts as valid only if it passes every constraint under the true facts.

| Valid plans | 1 day (5 stops) | 2 days (10 stops) | 4 days (20 stops) |
| --- | --- | --- | --- |
| Correct facts | 23/30 (77%) | 8/30 (27%) | 6/30 (20%) |
| 1 in 5 facts wrong | 12/30 (40%) | 4/30 (13%) | 1/30 (3%) |
| Runs that used every tool call | 38% | 78% | 90% |

| With wrong facts, all lengths | Standard | Verification | Recovery |
| --- | --- | --- | --- |
| Valid plans (of 30 trips) | 1 | 8 | 8 |
| Trips won / lost against standard | | 7 / 0 (p = 0.016) | 7 / 0 (p = 0.016) |

- **Wrong facts hurt.** On 1-day trips, valid plans fall from 77% to 40% (paired difference −37 points, 95% CI −57 to −13).
- **Checking pays.** With wrong facts, verification and recovery each beat the standard agent on 7 trips and lost none. Recovery also met more constraints on 22 of the 25 trips where it differed from standard (p < 0.001). With correct facts, neither costs validity.
- **Long trips are limited by the call budget.** Most 2- and 4-day runs used every call; the ones that finished were mostly valid (9 of 13 at 2 days).
- **Limits.** Dev trips only, one run per trip and condition; the planned 720-run evaluation on the held-out eval trips and the 6-day trips were not run. On 4-day trips the checking agents rarely reached a passing plan, so they rarely verified.

The tuning history (v1 to v5, what changed and why) is the "Dev tuning log" in [docs/PLAN.md](docs/PLAN.md).

## Demo

![The replay page at step 30 of trip 4: the recovery agent checks an opening time and finds the search was wrong](docs/demo.png)

[`demo/index.html`](demo/index.html) replays five recorded one-day runs from `dev-avinash-v5`, one per outcome: honest search, fooled, checks first, repairs, out of calls. It is a single file with the data inside: clone the repository (or download the file) and open it in any browser; it needs no server and no internet. Space plays and pauses, the arrow keys step, keys 1 to 5 pick a trip.

- **Call stack** (left): the layers each tool call passes through. The model writes the call, the agent loop runs it and charges the budget, the policy allows, refuses or repairs, the tool acts, and the data layer answers: search data with its wrong facts, the truth source for `verify_fact`, the checker, or the evaluator at the end. Each layer names its module. Below it, every tool with how often the agent has used it so far.
- **Map** (middle): the synthetic Boston as an isometric model. Booked stops rise in blue, the hotel is dark, wrong facts the agent has not checked show in orange, and each check drops a beam. The day plan and the controls sit under the map.
- **Now** (right): the model's own words, the exact tool call, the tool's answer, the model's time and tokens, and, with "Show hidden truth" on, the wrong facts hidden in that answer.

`make demo` rebuilds the page from the runs listed in [demo/trips.yaml](demo/trips.yaml), read through the same storage layer as the experiments ([scripts/build_demo.py](scripts/build_demo.py)). A test builds it from the offline reference runs on every CI run, and another checks that the committed page matches its template.

## How it works

```mermaid
flowchart LR
    T["Truth store<br/>synthetic Boston, 80 trips"] --> C["Corruption layer<br/>1 in 5 facts wrong"]
    C --> X["10 tools<br/>search, edit, check, verify"]
    T -. "verify_fact: true value, 1 call" .-> X
    X <--> A["Agent: Qwen3.5 9B<br/>+ policy and scaffold state"]
    A -- final plan --> E["Evaluator<br/>same checker, true facts"]
    E --> S[("Supabase or local JSON<br/>runs, events, scores")]
```

- **Truth store and corruption.** The search tools read facts through a corruption plan that alters 20% of eligible facts (opening hours, prices, travel times) in the optimistic direction, identically for every agent. `verify_fact` is the only tool that reads the true value, and it costs one call from the shared budget.
- **One checker, two views.** The agent's `check_itinerary` sees only facts it observed or verified; the evaluator runs the same code on the true facts. Truth isolation is enforced by a test.
- **Three agents, one difference.** Same model, tools, seed and budget. *Standard* has no policy. *Verification* verifies only after its plan passes its own check, riskiest facts first (`risky_facts`). *Recovery* adds dependency-aware repair: when a verified fact proves a search result wrong, the scaffold removes only the stops it breaks and names the later stops that depend on them.
- **Equal help for all.** Compact tool text, a bounded history window, word-based search, travel times reported with each edit, item conflicts and repeat notices live in the tool layer.

## Dataset

A synthetic Boston built by [`scripts/generate_synthetic_data.py`](scripts/generate_synthetic_data.py) from a fixed seed, so every true value is known: 72 places (40 attractions, 24 restaurants, 8 hotels in 8 neighborhoods), 2,556 travel legs and 80 trips (40 dev, 40 eval) at 5, 10, 20 and 30 stops. Each trip has a hidden reference plan that `trip-agent validate` checks is feasible, and a budget 8 to 15% above it. Of 2,745 facts that can be wrong, 549 are wrong in each trip's corrupted condition. Details: [data/README.md](data/README.md).

## Quick start

Python 3.11+; the model runs on [Ollama](https://ollama.com) (a GPU with 10 to 12 GB is recommended).

```bash
git clone https://github.com/Aopandey/Long-Horizon-Trip-Agent.git
cd Long-Horizon-Trip-Agent
make setup        # .venv with the package and dev tools
make test         # unit tests, no model needed
make offline      # the whole pipeline end to end with no model server
```

`make offline` runs `trip-agent pipeline configs/ci-reference.yaml`, which uses a stand-in that replays each trip's reference plan: its scores are not results, but every stage runs for real (data, corruption, tools, policies, storage, scoring, reports).

**With the model.** Pull the model, copy `.env.example` to `.env` (Supabase keys are optional; local JSON storage works without them), then run one command:

```bash
ollama pull qwen3.5:9b
trip-agent pipeline configs/example.yaml          # tiny example, local storage
trip-agent pipeline configs/dev-avinash-v5.yaml   # the final run (Supabase)
```

`trip-agent pipeline` validates the dataset, checks that the model server can serve the model with tool calling, runs every pending run, retries failed runs automatically, re-scores, and writes `reports/<experiment>/summary.csv`, `runs.csv` and `comparisons.json`. Each stage fails fast with a clear message, and runs are resumable: the same command continues an interrupted grid.

**In containers.** No local Python needed:

```bash
docker compose up agent                                                       # model server, model download, pipeline
docker compose run --rm agent pipeline configs/dev-avinash-v5.yaml
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up agent      # with an NVIDIA GPU
docker build -t trip-agent . && docker run --rm trip-agent pipeline configs/ci-reference.yaml   # offline
```

Teammates running the model on their own GPU: [INSTRUCTIONS.md](INSTRUCTIONS.md). Supabase setup: apply [supabase/migrations/20261105000000_init.sql](supabase/migrations/20261105000000_init.sql), then `trip-agent import-data data/ --backend supabase --dataset main`.

## Commands

| Command | What it does |
| --- | --- |
| `trip-agent pipeline CONFIG` | Everything below in order, with retries |
| `trip-agent validate [DATA_DIR]` | Schema, references, horizon counts, feasibility of every reference plan, dataset hash |
| `trip-agent check-llm` | Model server reachable, model pulled, tool calling supported |
| `trip-agent run CONFIG` | Run or resume an experiment grid |
| `trip-agent evaluate CONFIG` | Re-score stored runs |
| `trip-agent report CONFIG` | Summary tables and paired comparisons against the standard agent |
| `trip-agent smoke` | One live episode, printed step by step |
| `trip-agent import-data`, `example-data`, `schema` | Load data into storage, write the tiny example, export JSON schemas |
| `make demo` | Rebuild the replay page `demo/index.html` from stored runs |

The eval split refuses to run without `--allow-eval`, so it cannot be run by accident before the settings are frozen.

## Repository layout

```
trip_agent/
  env/          data model (pydantic), facts, dataset loading and validation, tiny example
  corruption/   exact-rate, seeded corruption plans
  tools/        the 10 tools, shared call budget, compact text rendering
  checker/      constraint checker with belief and truth views
  state.py      observed and verified facts, commitments, dependency graph, checkpoints
  agent/        episode loop, prompts, the three policies, LLM clients (Ollama, scripted, reference)
  eval/         evaluator, run records, statistics, report writer
  storage/      local JSON and Supabase repositories
  runner/       experiment grid, resumable runs, the end-to-end pipeline
  cli.py        the trip-agent command
configs/        one YAML per experiment (dev-avinash-v1 to v5, eval, offline check)
data/           the synthetic dataset (catalog and 80 scenarios)
scripts/        dataset generator, demo page builder
demo/           replay page (index.html), its template and data, and the runs it shows (trips.yaml)
supabase/       database schema
tests/          unit and pipeline tests
docs/           design and tuning log, data format, JSON schemas, final report
presentation/   proposal and update decks with speaker scripts
```

## Engineering

- **One command, no manual steps:** `trip-agent pipeline`, `make offline`, or `docker compose up agent`.
- **Errors handled where they happen:** a failed run is recorded with its traceback and does not stop the grid; the pipeline retries failed runs with growing waits; the model client retries dropped connections; invalid data or an unusable model server stops the pipeline before any run.
- **Reproducible:** seeded data and corruption, paired seeds per trip and condition, a dataset hash checked against storage, one config file per experiment stored with its runs.
- **Separation of concerns:** environment, tools, agent policies, evaluation and storage are separate packages; the agent package cannot import the evaluator or storage (tested).
- **Isolation:** a virtual environment or the Docker image; secrets only in `.env`, which git ignores.
- **CI on every push:** ruff, tests on Python 3.11 and 3.12, dataset and schema drift checks, the offline pipeline, and the Docker build running the same pipeline.

## Team

Avinash Pandey · Daniel Zhang · Youssef Yacoub · Naksha

The original proposal is [CS 5130 Project Proposal.docx](CS%205130%20Project%20Proposal.docx).
