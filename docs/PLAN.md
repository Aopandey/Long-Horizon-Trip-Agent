# Implementation and tuning plan

**Status:** Done. Five dev tuning rounds ran; `dev-avinash-v5` (180 runs, horizons 5, 10 and 20) is the final run. The planned 720-run evaluation on the eval split was not run. Results and the final report: [README](../README.md), [final-report.pdf](final-report.pdf). Teammate setup is in [INSTRUCTIONS.md](../INSTRUCTIONS.md), the data format in [DATA_FORMAT.md](DATA_FORMAT.md). Open items are listed at the end.

## Context

Research question: how does misinformation in tool responses affect itinerary validity as the planning horizon grows, and do targeted verification and dependency-aware recovery reduce cascading failures?

Fixed by the proposal:
- Synthetic Boston catalog: attractions, restaurants, hotels, prices, hours, visit durations, travel times.
- 40 evaluation scenarios, 10 each at horizons 5, 10, 20, 30 dependent commitments.
- Clean and corrupted conditions. Corrupted means 20% of eligible opening-hour, price and travel-time facts are altered in search responses.
- 3 variants of the same agent: standard, verification, verification + recovery.
- 3 repeats. 40 x 2 x 3 x 3 = 720 runs.
- Hard separation: a trusted store, a corruption layer in front of search tools, a deterministic checker that sees only the agent's observed or verified facts, and an independent evaluator that uses the truth.

Decisions:
- **Model: Qwen3.5 9B (`qwen3.5:9b`) served by Ollama**, on a laptop or the school server. One model for all three variants and all 720 runs.
- **"Training" means tuning without weight updates.** Prompts, the verification policy, the recovery logic, the tool budget and the sampling settings are tuned on dev scenarios only.
- **Storage: Supabase (Postgres)** for the dataset, experiments, runs, event logs and scores. A local JSON backend does the same for offline work and tests.
- **Python with a custom agent loop**, no agent framework.
- **Synthetic data comes from the team**, validated by `trip-agent validate` before use.

## Architecture

```
trip_agent/
  env/         models.py (pydantic data model), facts.py (fact keys), loader.py (load + validate), example.py
  corruption/  corrupt.py: seeded, exact-rate, per-scenario misinformation
  checker/     consistency.py: one checker, BeliefView (agent) and TruthView (evaluator)
  tools/       environment.py: 10 tools, shared tool-call budget, corruption applied to search results
  state.py     observed/verified facts, itinerary, commitment history, checkpoints, dependency graph
  agent/       llm/ (ollama.py, scripted.py), prompts.py, policies.py (3 variants), loop.py (episode)
  eval/        records.py, evaluator.py (independent scoring), stats.py (bootstrap, McNemar)
  storage/     local.py, supabase_store.py (schema in supabase/migrations/)
  runner/      experiment.py: grid, paired seeds, resumable runs, concurrency
  cli.py       trip-agent validate | import-data | check-llm | smoke | run | evaluate | report
configs/       example.yaml, dev.yaml, eval.yaml
```

Design rules:
1. **One checker, two views.** The agent's `check_itinerary` tool checks with a `BeliefView` (only facts it observed or verified). The evaluator checks with a `TruthView`. Same code, so the two can never disagree about a constraint, and the belief view never reveals a hidden value.
2. **Truth isolation.** Only `verify_fact` and the evaluator read correct values. A test makes sure the agent package does not import storage or the evaluator.
3. **Reproducible corruption.** Exactly round(rate x N) eligible facts are altered, chosen by a stable hash of (scenario, seed, fact key). Each is perturbed the same way every time, in the "optimistic" direction of the proposal's examples: later closing, lower prices, shorter travel. Every variant sees identical lies, and a fact never changes mid-run.
4. **Feasible by construction.** Each scenario ships a hidden reference itinerary. `trip-agent validate` checks that it satisfies every constraint under the true facts.
5. **Verification shares the budget.** Every tool call counts, including `verify_fact` and `check_itinerary`. Calls a policy refuses before they run (rule 7) are free for the first 3 in a run; after that each uses one call. The limit is `base + per_commitment x horizon` (default 20 + 5H), tuned on dev.
6. **Dependencies are computed by the scaffold, not the model.** An item depends on its own hours and price and on the travel legs to its neighbors on that day. The hotel price belongs to the hotel choice. A 9B model cannot be trusted to list its own dependencies.
7. **Variants differ only in the system prompt and in what the scaffold adds after a tool call.**
   - Standard: base prompt, nothing added.
   - Verification: build first, verify last. `verify_fact` is refused until the plan has passed `check_itinerary` once, and for facts already verified. The first 3 refusals in a run use no tool call; later ones use one each, so a model that keeps asking spends its own budget. Once `check_itinerary` passes on the agent's beliefs, the scaffold lists the unverified facts the plan relies on with little margin, riskiest first (`risky_facts` in `agent/policies.py`): opening hours with less than `hours_slack_minutes` to spare, travel legs with less spare time than `max(travel_slack_minutes, travel_error_ratio x minutes)`, and the largest prices until the rest being `price_error_fraction` too low would still fit the budget. While the plan still passes, each verification shows the risky facts left, or says none are.
   - Recovery: the same, plus targeted repair. When `verify_fact` shows that a search result was wrong, it checkpoints, removes only the items the correct value breaks, names the later same-day items that depend on them, and caps repairs at 3 per corrected fact. Ordinary scheduling conflicts are left to the model, as in the verification variant. At the end it submits the best checked checkpoint if planning ended in a worse state.
8. **Bounded context.** Tool results reach the model as compact text, not JSON. Only the last 6 model turns are kept in full (`history_window` in the config); older turns keep the tool calls the model made, drop its narration, and shrink each result to one line. Turns are shortened in blocks so the model server can reuse its prompt cache. Without this, the prompt grew about 390 tokens per tool call and 4- and 6-day trips would overflow a 32K context. Repairs change the scaffold state and are reported in the tool result. All three variants use the same mechanism.
9. **Equal help for everyone.** Search matching by word, hints on empty results, notices on repeated identical lookups, the item's conflicts reported by `add_item` and `move_item` (believed facts only), the travel legs that `add_item`, `move_item`, `remove_item` and `set_hotel` create (looked up through the search service, so they can be wrong), the cost breakdown in `check_itinerary` (hotel, attractions, meals, transit), and a notice when an item is moved back to a time it already had all live in the tool layer, so every variant gets them.
10. **Everything is logged.** Each run stores every LLM turn (tokens, latency, thinking text), every tool call and result, the commitment history with the facts each commitment relied on, and the corruption plan.

## Metrics

Computed by `eval/evaluator.py` after a run, from the stored record:
- **valid**: every constraint passes under the true facts.
- **fraction_satisfied**: share of constraint checks that pass.
- **false_reliance_items**: final items that rely on a corrupted fact the agent saw but never verified. This counts harmless false facts too, for example a closing time that is wrong but still leaves enough margin.
- **false_facts_in_plan / harmful_false_facts**: unverified corrupted facts the submitted plan relies on, and how many of them break it. A fact is harmful when a violation under the true values goes away if only that fact takes the value the agent believed (`harmful_false_fact_keys` lists them). Several false prices that push the plan over budget together each count.
- **first_error_position**: index of the first commitment that relied on false information or broke a true constraint.
- **errors_after_first**: later commitments that were also errors (propagation).
- **conflicts_detected / resolved, recovery_success_rate**: corrupted facts the agent verified, and how many no longer cause a violation at the end.
- Cost: tool calls, verify calls, turns, prompt and completion tokens, latency.

`trip-agent report` writes per-run and summary CSVs. Each variant is compared with the standard agent on paired runs (same scenario, condition and repeat), with a bootstrap CI and an exact McNemar test on validity.

## Tuning protocol

1. Get the dataset: a **dev** split (about 40 scenarios, the same four horizons) and the **eval** split (40). Validate both, import them, and record the dataset hash.
2. On dev only (`configs/dev.yaml`), tune: system prompts, verification slack thresholds, the repair limit, the tool budget, temperature, `num_ctx`, and whether thinking is on. Give each attempt its own experiment name so results stay traceable.
3. Sanity targets on dev before freezing: the clean-condition standard agent solves most H=5 scenarios; the corrupted condition measurably hurts the standard agent at larger H; the recovery logic does not loop.
4. Freeze: copy the chosen settings into `configs/eval.yaml`, commit, and tag `eval-freeze`. Run `trip-agent run configs/eval.yaml --allow-eval` once. Report anything that changes afterward as a deviation.

## Model notes (Qwen3.5 9B on Ollama)

- `qwen3.5:9b` is a 7.6 GB download (9.7B parameters, NVFP4 weights, with a vision projector). On a Mac it used 9.0 GB of GPU memory at a 32K context. Pull it once with `ollama pull qwen3.5:9b`; `trip-agent check-llm` confirms it is available and supports tools.
- **Context:** Ollama's default context window is small; the config sets `num_ctx: 32768`. With the bounded context (design rule 8), replaying the first 26 dev runs cut the largest prompt from 28K to about 14K tokens, and a 6-day trip is projected at about 21K tokens with a budget of 20 + 5H, or 29K with 20 + 8H. If `context_near_limit` events appear, lower `history_window` or raise `num_ctx`.
- **Thinking:** off by default for speed. Try `think: true` on dev; it may improve planning at a large time cost.
- **Sampling:** temperature and per-run seeds are passed to Ollama. The seed depends on (scenario, condition, repeat) but not the variant, so variants are paired.
- **Throughput:** runs go through one Ollama server. To run several at once, set `OLLAMA_NUM_PARALLEL` on the server and raise `concurrency` in the config.
- **First live check:** with the tiny example and `qwen3:8b` standing in, the pipeline ran end to end: tool calls parsed, repairs fired, scores computed. The first two runs showed a small model wasting its budget on exact-match searches and repeated lookups, which led to rule 9.

## Server workflow

1. On the school server: install Ollama, `ollama pull qwen3.5:9b`, clone the repo, create the venv, and copy `.env` with `OLLAMA_HOST` and the Supabase keys.
2. Run inside `tmux` or a batch job: `trip-agent run configs/dev.yaml`. Runs are resumable, so an interrupted batch continues where it stopped. Errored runs are retried on the next start.
3. Results land in Supabase, so anyone on the team can look at them while the batch runs (`run_results` view), and `trip-agent report` works from any machine with the keys.

## Phases

0. **Setup (done).** Package, CLI, lint, tests, configs, Supabase schema.
1. **Core system (done).** Data model, corruption, checker, tools, agent loop, three variants, evaluator, stats, storage, runner.
2. **Dataset (done).** 80 scenarios (40 dev, 40 eval) in `data/`, rebuilt by `scripts/generate_synthetic_data.py`; `validate` passes, hash `f3270941decf0d9a`.
3. **Supabase (done).** Schema applied, dataset imported as `main`, round trip verified (same hash from files and from Supabase).
4. **Model (done).** `qwen3.5:9b` runs on a Mac (9 GB of memory, about 12 minutes per 1-day run) and on a teammate's RTX 3080 (about 2 minutes per 1-day run).
5. **Dev tuning (done).** Five named rounds against Supabase; see the tuning log below. v5 is the final run.
6. **Freeze and evaluate (not run).** The team ran out of GPU time; the eval split stays untouched and the 720-run evaluation remains future work.
7. **Analysis and report (done).** Paired comparisons by horizon, condition and variant on the v5 runs; final slides and [final-report.pdf](final-report.pdf).

## Dev tuning log

All H=5 dev runs: 10 scenarios x 2 conditions x 3 variants, one repeat, paired seeds.

| Experiment | Change | Valid | Notes |
| --- | --- | --- | --- |
| `dev-avinash-v1` | budget 20 + 5H (45 calls) | 6/26 | 19 runs ran out of calls; prompts grew about 390 tokens per call. Led to the bounded context (rule 8). |
| `dev-avinash-v2` | budget 20 + 8H (60 calls), bounded context | 21/60 | Of 39 invalid runs, 32 failed the agent's own check (plan never finished) and 7 were fooled by a false fact. Corrupted: standard 5 fooled + 3 unfinished, verification 1 + 7, recovery 1 + 8. Verification worked but spent 22-29 calls, mostly before the first check; 46% of its verifications were facts not in the final plan. Recovery removed items on ordinary conflicts (2 per clean run). The 4-day check (`dev-avinash-v2-long`, 180 calls) peaked at 20.4K prompt tokens but ended 24-36 violations short. |
| `dev-avinash-v3` | build first, verify last; recovery repairs only proven-false facts; item conflicts on add/move; back-and-forth notice | 28/60 | Paired with v2: 14 runs gained, 7 lost (sign test p = 0.19). Corrupted valid: standard 2, verification 3, recovery 3. Clean: all 19 runs that reached a passing plan ended valid; the 10 failures never reached one. Calls lost per run: 8-12 travel lookups (one per leg), 4-11 verifications before the plan passed in the verifying variants, and about half of all verifications after a pass were off the list. The standard agent verifies 10-22 facts per run on its own. A separate verification budget was rejected earlier: it would give the verifying variants more calls than standard. |
| `dev-avinash-v4` | edits report the travel legs they create; early and repeat verifications refused at no cost; remaining verify list after each verification | 40/60 | Paired with v3: 17 gained, 5 lost (sign test p = 0.017). Clean: standard 8, verification 8, recovery 9. Corrupted: standard 4, verification 5, recovery 6 (not significant at n = 10). 17 runs ran out of calls (v3: 31); runs that finished were 38/42 valid; 9.4 verifications per run (v3: 14.3). False-reliance items rose to 64 because more plans were complete and less was verified, but most of those facts were harmless: harmful false facts in final plans were standard 8 of 17, verification 5 of 37, recovery 4 of 25. One harmful opening time was missed (shifted 180 min, 150 min of margin), 5 of 16 unfinished runs ended over budget, and one run was stopped by the refused-turns rule with 25 calls left while re-verifying prices it could not reconcile with the hidden transit costs. |
| `dev-avinash-v5` | cost breakdown in the check; hours_slack 180; first 3 refusals free, then one call each (no refused_loop); harmful_false_facts metric; horizons 5, 10 and 20 (180 runs) | 54/180 | Final run. Valid: 1 day 35/60, 2 days 12/60, 4 days 7/60; runs that used every call 38%, 78%, 90%. With wrong facts (all lengths) standard 1/30, verification 8/30, recovery 8/30; each verifying variant beat standard on 7 trips and lost none (sign test p = 0.016), and recovery met more constraints on 22 of 25 differing trips (p < 0.001). With correct facts no significant difference. 1-day H=5 vs v4: 7 gained, 12 lost (p = 0.36, noise); the standard agent's corrupted 1-day drop to 0 came from its own erratic checking (fooled 6 times, verifying at most one fact in 5 of those runs; 36-40 verifications in 3 runs that ran out of calls), not from the refusal change, which never applies to it. The agent uses about 9 calls per stop at every length while the budget per stop falls from 12 to 10 and 9, which is why longer trips run out. |

## Open items

- School server: GPU and memory (plan for at least 10-12 GB of GPU memory, more for longer contexts), whether Ollama can be installed and runs this model's NVFP4 weights on that GPU (run `check-llm` and `smoke` there first), scheduler and time limits, outbound access to Supabase.
- Supabase project: who owns it, and who gets the secret key.
- Metric definitions in `eval/evaluator.py` are provisional; the team should confirm them before the freeze.
- The proposal gives no deadline, so the phases have no dates yet.
