# HLD: Jev as a Routing Signal

**Calibration vs. Discrimination in Cascade Routing on Hard Queries**

Owner: Prithvi Seshadri
Status: Design locked, ready to build
Companion file: `checklist.md` (phase-by-phase build tracker, maintained by the coding agent)

---

## 0. How to use this doc (for the coding agent)

- This is the source of truth for **what** to build and **why**. `checklist.md` is the source of truth for **progress**.
- If something here is ambiguous, pick the simplest option that keeps results reproducible, write the decision in `checklist.md` under "Decision log", and keep going.
- Never invent results. Every number in the paper, deck, README and demo must come from a file in `results/`.
- Never commit API keys. Never send `ground_truth` or `score` fields to any router.

---

## 1. TL;DR

Cascade routers send every query to a cheap model first and escalate to a pricier model only when a confidence score says the cheap answer is probably wrong. They currently fail, especially on hard queries. The field's diagnosis is "routers need better uncertainty," but nobody has separated the two properties that uncertainty is made of:

- **Calibration:** do the confidence numbers mean what they say?
- **Discrimination:** do correct answers get higher scores than wrong ones?

Jev (TypeSafe AI) is a model trained specifically for calibration. We use it as a natural experiment: if calibration is the bottleneck, Jev should fix routing; if discrimination is the bottleneck, it won't.

**Headline we expect to defend:** routers don't need more honest confidence, they need confidence that can tell which queries will fail, and that comes from seeing the model's answer, not from calibration training.

---

## 2. Problem statement

### 2.1 The setup in plain terms

We have a ladder of LLMs ordered from cheapest to most expensive. For each query, a router outputs `p = P(this model's answer is correct)`. If `p >= threshold`, we accept that model's answer. Otherwise we move up one rung. The last rung always accepts.

### 2.2 Why it matters

- LLMRouterBench (Li et al., 2026; Findings of ACL 2026) found that several recent routers, including commercial ones, fail to reliably beat a simple baseline (Best Single); the best methods gain up to about 4% average accuracy over it.
- It reports that binary routers such as HybridLLM and FrugalGPT struggle to trade cost for savings while preserving Best Single accuracy.
- On queries where at most three experts answer correctly (410 queries, 11.9% of their test set), the two routers they report on, Avengers and EmbedLLM, reach 24.6% and 23.2% accuracy. These are the cases where routing should pay off. (Our "hard" is stricter: 1 or 2 of 13 models correct.)
- Their embedding ablation (default gte-qwen2-7B-instruct versus the 22.7M-parameter all-MiniLM-L6-v2) found no significant difference among GraphRouter, EmbedLLM and Avengers. The authors conclude embedding quality may not be the primary bottleneck. Our reading, that the bottleneck is uncertainty estimation, is an inference, not their claim.

*Corrected 2026-11-18 against the paper text (arXiv 2601.07206, Sections 4.2.1 and 4.2.2). The earlier draft said "most routers" fail, that cascades "performed worst", and that routers score "about 24%" on hard queries; the paper does not say those things in those words.*

### 2.3 The gap

"Uncertainty estimation" is treated as one property. It is two, and they fail differently:

| Router | Scores for 2 right, 2 wrong answers | Calibrated? | Discriminates? | Outcome |
|---|---|---|---|---|
| A (flat) | 0.5, 0.5, 0.5, 0.5 | Yes | No (AUROC 0.5) | No threshold works. Dead end. |
| B (overconfident sorter) | 0.99, 0.98, 0.95, 0.94 | No | Yes (AUROC 1.0) | Works only at a tuned threshold (0.965). Fixable. |
| C (good) | 0.95, 0.90, 0.20, 0.30 | Yes | Yes | Works at the natural threshold. |

- No discrimination means no threshold can help.
- No calibration means a good threshold exists but must be tuned, and may not transfer from validation to test. Temperature scaling (one parameter) can often fix this cheaply.

Nobody has measured these separately for routers. That is the contribution.

---

## 3. Hypothesis and research questions

**H1.** Jev has lower calibration error than prompted-LLM routers (R2) and than OpenAI's decisions model (R7). (Jev's calibration training is a vendor claim; OpenAI does not describe how R7's probabilities are calibrated.)
**H2.** Jev does not have higher discrimination than prompted-LLM routers (R2) or R7 when it sees only the query.
**H3.** Across all router variants, discrimination (AUROC) predicts routing performance and calibration (ECE) does not.
**H4.** Seeing the model's answer (query+answer mode) raises discrimination far more than calibration training does.
**H5.** Temperature scaling recovers most of Jev's calibration advantage for an LLM router.

| RQ | Question | Primary evidence |
|---|---|---|
| RQ1 | Is Jev better calibrated? | ECE, Brier, reliability diagrams, threshold transfer |
| RQ2 | Does Jev discriminate better? | AUROC (pooled and per stage) |
| RQ3 | Which property predicts routing gain? | Money plot: ECE vs AUROC colored by routing gain, Spearman correlations |
| RQ4 | Does seeing the answer change discrimination? | Query-only vs query+answer AUROC, per router |
| RQ5 | Does a free fix match Jev? | Temperature-scaled LLM vs Jev on ECE and routing |

### 3.1 Every outcome is publishable

| Outcome | Contribution |
|---|---|
| Jev better calibrated, not more discriminative, routing barely improves | Calibration alone does not fix cascades. The field must say which property it means. |
| Jev better on both, routing improves | A calibration-trained model discriminates without task-specific training. |
| Temperature scaling matches Jev | One fitted parameter gives the same benefit as adopting a new model. |
| Neither property predicts routing | Confidence quality is not the bottleneck, which rules out the leading explanation. |
| Query+answer AUROC >> query-only AUROC | Discrimination comes from verification, not from better priors. Points future work at verifiers. |

---

## 4. Fixes applied to the original proposal

These are design decisions, not optional.

| # | Problem in original plan | Fix |
|---|---|---|
| F1 | Cost was charged the same way in both modes, which is wrong. | Two cost rules. **Query-only mode** is routing: you decide before running anything and pay only for the model you accept. **Query+answer mode** is a true cascade: you must run each model to see its answer, so cost is cumulative up the ladder. Router cost is added in both. |
| F2 | A 13-rung ladder with one threshold compounds errors and makes results hard to interpret. | **L3 (3-rung ladder) is the headline experiment.** L13 (all 13 models) is a robustness check. |
| F3 | Random sampling gives about 90 hard test queries, so confidence intervals are useless on the result in the title. | **Stratified oversampling:** 1,000 hard + 1,000 regular queries. Report each group separately. |
| F4 | Scope too large for the timeline. | Explicit **cut list** (Section 13), ordered. The core experiment is protected. |
| F5 | Router's own cost ignored, which flatters the LLM baseline. | Router cost (tokens × price) is added to every cost number. |
| F6 | OpenAI judge may be biased toward GPT-5 answers. | Listed as a limitation. Optional spot-check with a non-OpenAI judge on 200 pairs. |
| F7 | Jev and LLM outputs are sensitive to question phrasing. | Pilot 3 phrasings per router, select on validation **Brier score** (a proper scoring rule, so no cherry-picking on the target metrics), report all in the appendix. |
| F8 | Reproducibility not guaranteed. | Fixed seeds in config, every API response cached to disk, pinned model versions recorded, one command regenerates all results. |
| F9 | 0-correct queries are unsolvable, so routing cannot help and they distort "hard" metrics. | **Hard = 1 or 2 of 13 models correct.** 0-correct queries are excluded from the sample, and their count is reported. |

---

## 5. Data

### 5.1 Source

- **LLMRouterBench** (`https://github.com/ynulihao/LLMRouterBench`), released bundle on Hugging Face: `NPULH/LLMRouterBench`.
- Records live at `results/bench/<dataset>/<split>/<model>/<timestamp>.json`.
- Each record has: `index`, `origin_query`, `prompt`, `prediction`, `ground_truth`, `score`, `prompt_tokens`, `completion_tokens`, `cost`, `raw_output`.
- **No model inference is needed.** All 13 model answers are precomputed.

### 5.2 Models (performance-cost setting, 13 flagship)

Claude-sonnet-4, Gemini-2.5-flash, Gemini-2.5-pro, GPT-5-chat, GPT-5-medium, Qwen3-235b-a22b-2507, Qwen3-235b-a22b-thinking-2507, Deepseek-v3-0324, Deepseek-v3.1-terminus, Deepseek-r1-0528, GLM-4.6, Kimi-k2-0905, Intern-s1.

Use the exact model folder names from the bundle. Record them in `configs/default.yaml`.

### 5.3 Datasets (7 kept of 10)

**Keep:** AIME, LiveMathBench, LiveCodeBench, GPQA, HLE, MMLU-Pro, SimpleQA.

**Drop, with the reason stated in the paper:**
- SWE-Bench: patch outputs too long for routers to judge and not answerable from query text.
- τ²-Bench: multi-turn agentic, no single answer to judge.
- ArenaHard: judge-scored preference, not binary correctness.

> **Data warning (found 2026-11-18 in the pilot spot-check).** In SimpleQA the bundle's `prediction` field is the grader's verdict (`A` = correct, `B` = incorrect, `C` = not attempted; it matches `correct` in 100% of 7,358 records), not the model's answer. Showing it to a router in query+answer mode leaks the label. It is blanked at the data layer (`data.prediction_is_grader_verdict`), so routers see only the model's response text for SimpleQA. The build runs an audit (`audit_predictions`) and refuses to proceed if any other dataset's `prediction` almost perfectly determines `correct`.

### 5.4 Correctness label

- `correct[q, m] = 1 if score >= 1.0 else 0` by default. The agent must inspect the `score` distribution per dataset first. If any dataset uses fractional scores (for example code pass rates), document the binarization rule in the decision log.
- Drop any query missing a record for any of the 13 models. Log how many were dropped per dataset.

### 5.5 Difficulty tags (computed over all 13 models)

- `n_correct[q] = sum over m of correct[q, m]`
- `unsolvable`: n_correct = 0 (excluded from sample, count reported)
- `hard`: n_correct in {1, 2}
- `regular`: n_correct >= 3

### 5.6 Sampling

- Target: **1,000 hard + 1,000 regular = 2,000 queries.**
- Stratify by dataset within each group, as evenly as availability allows. Some datasets (HLE) are mostly hard and others (MMLU-Pro) mostly regular, so record actual counts per (dataset, group) in `results/tables/sample_counts.csv`.
- Because hard queries are oversampled, any "all queries" metric must be reported **both** on the raw sample and **reweighted** to the natural hard/regular ratio in the source data. State this in the paper.

### 5.7 Splits

- train / val / test = 50 / 20 / 30, stratified by (dataset, hard/regular).
- Seed: `42`, stored in config.
- **train:** only used to fit the trained baseline and to pick the ladder.
- **val:** used to pick prompt phrasing, fit temperature, and pick thresholds.
- **test:** touched only for final numbers.

---

## 6. Ladders

### 6.1 L3 (headline)

Chosen on **train** data only, with a deterministic rule:
- **Cheap rung:** lowest mean cost per query among models with train accuracy at least 40% of the best model's.
- **Strong rung:** Best Single, the highest mean train accuracy.
- **Mid rung:** among models with cost strictly between cheap and strong, the one whose mean cost is closest to the geometric mean of cheap and strong costs.

Record the chosen 3 models and the rule's intermediate numbers in `results/tables/ladders.csv`.

### 6.2 L13 (robustness)

All 13 models ordered by mean cost per query on train (global order, not per dataset).

### 6.3 Rules shared by both

- The last rung always accepts.
- One threshold τ applies at every rung (swept jointly, not tuned per rung), as in the proposal.

---

## 7. Routing modes and cost rules (fix F1)

### 7.1 Query-only mode (ex-ante, "routing")

- The router sees the **query only** plus the candidate model's name.
- Walk the ladder: accept the first model m with `p[q, m] >= τ`. If none, accept the last rung.
- **Cost = cost[q, accepted model] + router cost for all rungs scored.**
- Rationale: the decision is made before any model runs, so only the chosen model is paid for.

### 7.2 Query+answer mode (ex-post, "cascade")

- The router sees the **query plus model m's actual answer.**
- Run rung 1, score its answer. If `p >= τ` accept, else run rung 2, and so on.
- **Cost = sum of cost[q, m] for every model run up to and including the accepted one + router cost for every stage scored.**

### 7.3 Router cost

- `router_cost = input_tokens × input_price + output_tokens × output_price` per call.
- **Two providers, two keys** (amended 2026-11-18). Jev is called through OpenRouter's Decisions API (`OPENROUTER_API_KEY`); the prompted LLM and embeddings go directly to OpenAI (`OPENAI_API_KEY`), because the OpenRouter workspace guardrail blocks OpenAI models. Router cost is recorded per call and carried in `scores.parquet` as `cost_usd`. **Jev:** the cost OpenRouter reports in each response's `usage.cost` (credits, 1 credit = 1 USD; input tokens only, output free). **OpenAI:** the API reports tokens but no cost, so cost = reported tokens x list price in `configs/default.yaml` (price and date recorded; verify on OpenAI's pricing page). The spend log marks each row `reported` or `estimated`, and a call with neither a reported cost nor a price is refused. Reconcile Jev against `GET /v1/key` usage and OpenAI against its dashboard after every run.
- OpenAI: synchronous calls are charged at list price, which is what the main table reports so the comparison is deployment-realistic. The OpenAI Batch API (discounted) is not used; deferred, see the checklist decision log.
- Report routing results **with and without** router cost (appendix), main text uses with.

### 7.4 What the routers must never see

`ground_truth`, `score`, `n_correct`, difficulty tags, or any other model's correctness. Add an assertion in the prompt builders that fails if any of these strings or values appear.

---

## 8. Routers

Every router outputs `p[q, m]` in (0, 1) for every (query, model) pair in the ladder, for each mode it supports.

| ID | Router | Query-only | Query+answer | Priority |
|---|---|---|---|---|
| R1 | Jev | Yes | Yes | Core |
| R2 | OpenAI `gpt-6-luna` chat, stated probability (reasoning model; chosen by Prithvi over gpt-4o-mini, 2026-11-18) | Yes | Yes | Core (L3 only) |
| R3 | ~~OpenAI LLM, logprob of "Yes"~~ | n/a | n/a | DROPPED 2026-11-18: gpt-6-luna rejects logprobs and gpt-4o-mini was removed (Prithvi did not want an old model). It was piloted on gpt-4o-mini first; those numbers are archived and not used |
| R4 | Trained: embeddings + logistic regression | Yes | Yes (cut second) | Core (QO), optional (QA) |
| R5 | Flat signal (base rate per model from train) | Yes | n/a | Core |
| R6 | Temperature-scaled R1, R2, R7 (and R3 if run) | Derived | Derived | Core |
| R7 | OpenAI Decisions (`gpt-6-luna`), same interface as Jev | Yes | Yes | Core (added 2026-11-18) |
| Ref | Best Single, Oracle, Random | n/a | n/a | Core |

### 8.1 R1: Jev

- Called through OpenRouter's Decisions API (`POST https://openrouter.ai/api/alpha/decisions` with `model`, `state`, `questions`; alpha, so the shape may change). The call is wrapped in `src/scorers/jev.py`. **Pin the model slug** (`typesafe/jev-1.13`, never `~typesafe/jev-latest`) and record the dated build the API reports in each response. Each question is a `choice` with `yes`/`no` criteria and we take `probabilities["yes"]`.
- **Query-only:** one call per query. `state` = the query text. `questions` = one yes/no question per ladder model, for example: "Will {model_name} answer this question correctly?" Take P(yes) as `p`.
- **Query+answer:** one call per (query, model). `state` = query + model's answer. One yes/no question: "Is this answer correct?" Take P(yes).
- Input formatting for answers: include the parsed `prediction` plus the **tail** of `raw_output` (last 6,000 characters; reasoning models put the final answer at the end). Truncate queries to 8,000 characters. OpenRouter documents a 262,144-token context, but requests over about 32,000 bytes of text run in a slower, less accurate long-context mode; the scorer counts such requests (`n_long_context`). Our caps keep normal requests well under that.
- Pilot 3 question phrasings (fix F7).

### 8.2 R2: OpenAI LLM chat (amended 2026-11-18)

- Model `gpt-6-luna` on the Chat Completions API (reasoning model). It rejects `logprobs` and `temperature`, so there is no R3 and no temperature-0 determinism; the cache fixes one realisation per request and the repeat-noise measurement reports the run-to-run variation. `reasoning_effort: low`; `max_completion_tokens` 3000 (1000 was not enough for some hard queries: OpenAI returns HTTP 400 when reasoning exhausts the budget; those calls are cached as NaN and reported, the stricter retry gets twice the budget).
- **R2 stated:** structured output `{"p_correct": float}`; the prompt asks for the probability that the answer (or, in query-only mode, the named model) is correct. One call per (query, ladder model) in query-only mode.
- Cost: reported tokens (including hidden reasoning tokens, billed as output) x list price ($0.10 / $0.50 per 1M); logged `estimated`. About 8 seconds per call, run with 48 parallel workers.
- L3 only: the L13 run is limited to Jev and R7.
- Pilot 3 prompt phrasings; pick by validation Brier. (The first R2/R3 pilot used gpt-4o-mini and was discarded when that model was removed; its files are archived in `cache/_archive_gpt4omini/`.)

### 8.3 R4: Trained baseline

- Embeddings: OpenAI `text-embedding-3-small` called directly (cache to disk); cost estimated from reported tokens x list price and stored per text so R4's router cost is real.
- Query-only: one logistic regression per ladder model, input = query embedding, target = `correct[q, m]`. Fit on train, tune L2 strength C on val (grid: 0.01, 0.1, 1, 10).
- Query+answer (optional): input = embedding of (query + answer tail), one logistic regression per model.
- This is a reference for "what learning from labels adds," not a competitor to Jev. Jev cannot be fine-tuned.

### 8.4 R5: Flat signal

- `p[q, m] = mean train accuracy of model m`, the same value for every query.
- Expected: low ECE, **within-rung** AUROC exactly 0.5 (pooled AUROC is above 0.5 because the flat score still separates strong models from weak ones, so report it with that caveat), and a cost-accuracy curve whose AUC is below Random's. Its "always the mid rung" point may sit slightly above the Random curve, because Random mixes rungs linearly; that is not a bug. If its curve AUC is at or above Random's, or within-rung AUROC is not 0.5, the simulator has a bug.

### 8.5 R6: Temperature scaling

- `p' = sigmoid(logit(clip(p, 1e-4, 1 - 1e-4)) / T)`
- Fit one T per (router, mode, ladder) on **val** by minimizing negative log-likelihood (grid 0.05 to 20 in log space, then refine with scipy bounded minimize).
- Temperature preserves ranking, so AUROC must not change. Assert this in tests.

### 8.6 References

- **Best Single:** always use the strong rung (L3) or the highest-train-accuracy model (L13).
- **Oracle:** accept the cheapest ladder model that is correct. If none is correct, the last rung. In query+answer mode, oracle cost is still cumulative up to the accepted rung.
- **Random:** at each rung accept with probability π, swept over [0, 1]. Gives the chance-level curve.

---

### 8.7 R7: OpenAI Decisions (added 2026-11-18)

- `POST https://api.openai.com/v1/decisions`, model `gpt-6-luna` (the only supported model), direct with `OPENAI_API_KEY`. Docs: developers.openai.com/api/docs/guides/decisions. Typed answers: `predicate` (probability), `choice` (`choices` -> `probabilities`, `confidence`), `score`. 1-400 questions per request. Output tokens are not charged; input is $0.10 per 1M (cached $0.01).
- **Same questions as Jev** (`prompts.JEV_QUESTIONS`), as `choice` with yes/no options, so R1 and R7 differ only in the model. Query-only: one call per query, one question per ladder model (cost on rung 1). Query+answer: one call per (query, model), one question. `predicate` is OpenAI's native form and is run as a phrasing variant (the same question gave different numbers as `choice` and `predicate` in a smoke test).
- Deterministic in a smoke test (identical requests gave identical results), unlike Jev. OpenAI does not say how its probabilities are calibrated, so no claim is made either way.
- No cost field in responses: cost = (input - cached) x $0.10 + cached x $0.01 per 1M, logged `estimated`.
- Why: the cleanest control for "does Jev's calibration training matter", since the interface, question text and output type are the same.

## 9. Metrics

All metrics computed on **test**, reported for {all (raw), all (reweighted), hard, regular}, with 95% bootstrap CIs (1,000 resamples over test queries, seed fixed).

### 9.1 Confidence-quality metrics (per router, mode, ladder)

Computed over all (q, m) pairs in the ladder on test, pooled.

- **ECE:** 15 equal-width bins. `ECE = sum over bins of (n_b / N) × |mean(p in b) - mean(correct in b)|`. Also report adaptive (equal-mass) ECE in the appendix.
- **Brier:** `mean((p - correct)^2)`.
- **AUROC:** of `p` against `correct`, pooled. Also per rung (appendix) and the within-rung mean (`auroc_within_rung_mean`), which removes the between-model component that pooled AUROC includes.
- **Reliability diagram** data saved for plotting.

### 9.2 Routing metrics

For each τ in a sweep (0 to 1, step 0.005, plus all unique score values), simulate the ladder:

- **Accuracy:** fraction of queries where the accepted model is correct.
- **Cost:** mean cost per query (Section 7 rules).
- **Cost-accuracy curve** and its **AUC** over normalized cost (0 = cheapest rung only, 1 = Best Single cost in query-only, or full-ladder cost in query+answer).
- **Gain over Best Single:** max accuracy minus Best Single accuracy, at cost at most Best Single cost.
- **Gap to Oracle:** oracle curve AUC minus router curve AUC.
- **Cost savings at matched accuracy:** smallest cost at which the router reaches Best Single accuracy, as a % saved. "Never reached" is a valid result.
- **Pareto distance:** mean distance from the router's curve to the oracle frontier.

### 9.3 Threshold transfer

- Pick τ* on **val** as the threshold where the router first matches Best Single accuracy on val (if never, the τ that maximizes val accuracy minus λ × normalized cost with λ = 0.5).
- Apply τ* on **test**. Report `|acc_test - acc_val|` and `|cost_test - cost_val|`.
- Also report a "no tuning" variant: τ = 0.5 fixed. This directly tests whether calibrated routers work at the natural threshold.

### 9.4 Cross-router analysis (RQ3)

- One point per (router variant, mode, ladder): x = ECE, y = AUROC, color = routing AUC.
- Spearman correlation of routing AUC with AUROC, and with ECE, with bootstrap CIs.
- Partial correlation of routing AUC with AUROC controlling for ECE, and vice versa.

---

## 10. Experiments

| ID | Experiment | Ladder | Modes | Routers | Answers |
|---|---|---|---|---|---|
| E1 | Main result | L3 | QO, QA | R1, R2, R4, R5, R6, R7, refs | RQ1, RQ2, RQ3, RQ5 |
| E2 | Seeing the answer | L3 | QO vs QA | R1, R2, R4, R7 | RQ4 |
| E3 | Hard vs regular breakdown | L3 | QO, QA | all | Title claim |
| E4 | Flat-signal control | L3, L13 | QO | R5 | Metric validity |
| E5 | Robustness on long ladder | L13 | QO, QA | R1, R5, R6, R7 (R2 is L3-only: slow, and reasoning tokens are costly) | Generalization |
| E6 | Prompt sensitivity | L3 | QO, QA | R1, R2, R7 (3 phrasings each; R7 also `choice` vs `predicate`) | Appendix |
| E7 | Router cost on/off | L3 | QO, QA | all | Appendix |
| E8 | Self-preference spot check (optional) | L3 | QA | R2 vs a non-OpenAI judge, 200 pairs | Limitation |

### 10.1 API volume estimate (2,000 queries)

- L3 query-only: 2,000 calls per router (all 3 models in one call for Jev, one call per query for the LLM).
- L3 query+answer: 6,000 calls per router.
- L13 query-only: 2,000 calls. L13 query+answer: 26,000 calls per router.
- Average input around 2,000 tokens per QA call.
- **Jev total:** roughly 70M input tokens, about $3.
- **R7 (OpenAI Decisions):** L3 QO 2,000 calls, L3 QA 6,000, L13 QO 2,000, L13 QA 26,000; input tokens only, roughly 2x Jev's cost, about $3 in total.
- **OpenAI mini model total (R2 only):** roughly 70M input tokens, roughly $10 to $40 depending on model, less with Batch.
- Budget cap in config: stop and alert if projected spend exceeds $75.

---

## 11. Outputs

### 11.1 Tables (`results/tables/`)

- `sample_counts.csv`: per (dataset, group) counts, dropped counts, unsolvable counts
- `ladders.csv`: L3 and L13 composition with costs and accuracies
- `main_L3.csv`: every router × mode × group × all metrics with CIs
- `main_L13.csv`: same for L13
- `transfer.csv`: threshold transfer results
- `correlations.csv`: RQ3 correlations
- `temperatures.csv`: fitted T per router variant
- `prompt_sensitivity.csv`: E6 results
- `spend.csv`: actual API spend per router

### 11.2 Figures (`results/figures/`, PNG and PDF)

1. `fig1_money_plot`: ECE (x) vs AUROC (y), color = routing AUC, marker shape = mode
2. `fig2_cost_accuracy_L3`: curves for all routers + Best Single + Oracle + Random, panels for QO and QA
3. `fig3_reliability`: reliability diagrams for Jev, LLM, LLM+temperature (QO and QA)
4. `fig4_qo_vs_qa_auroc`: paired bars per router, hard and regular
5. `fig5_transfer`: val vs test accuracy at τ*
6. `fig6_hard_vs_regular`: routing gain by group
7. `fig7_cost_accuracy_L13`: robustness

Style: one consistent palette, Jev always the same color everywhere (paper, deck, demo), colorblind-safe, readable when printed in grayscale.

---

## 12. Deliverables

### 12.1 Paper (`paper/`)

LaTeX, template set in config (default NeurIPS style; switch if the course requires another). Target 8 pages + references + appendix.

| Section | Content | Depends on results? |
|---|---|---|
| Abstract | Problem, method, headline numbers, takeaway. Written last. | Yes |
| 1. Introduction | Cascades fail on hard queries. "Uncertainty" is underspecified. Contributions list. | No |
| 2. Background | Cascade routing, calibration vs discrimination (A/B/C example), Jev and RLCD. | No |
| 3. Related work | RouterBench, LLMRouterBench, FrugalGPT, HybridLLM, RouteLLM, LLM calibration and verbalized confidence, temperature scaling, LLM-as-judge self-preference. | No |
| 4. Setup | Data, sampling, ladders, modes and cost rules, routers, metrics, controls. | No |
| 5. Results | 5.1 to 5.5, one per RQ. Fig 1 leads. | Yes |
| 6. Discussion | What it means for router design. Verifiers over calibrators. | Yes |
| 7. Limitations | Precomputed answers only, OpenAI judge bias, Jev not fine-tunable, 7 of 10 datasets, oversampling, single threshold. | Partly |
| 8. Conclusion | One paragraph. | Yes |
| Appendix | Prompts and Jev questions, prompt sensitivity, per-rung AUROC, adaptive ECE, router cost on/off, L13 tables, sample counts. | Yes |

Rules: every number cites a file in `results/`. Figures are imported from `results/figures/`, never pasted in by hand.

### 12.2 Deck (`slides/`)

About 12 slides plus a backup. Export to PDF.

1. Title and one-line finding
2. The problem: cascades fail, especially on hard queries
3. Why it matters: the cost vs quality trade-off
4. Routers A / B / C (the core intuition, one visual)
5. Hypothesis: Jev fixes calibration, not discrimination
6. Setup: data, L3 ladder, two modes, routers
7. Money plot (Fig 1)
8. Cost-accuracy curves (Fig 2)
9. Seeing the answer changes everything (Fig 4)
10. Temperature scaling result
11. Demo (live or screenshot + QR to the GitHub Pages link)
12. Takeaways, limitations, next steps
Backup: L13 robustness, threshold transfer, prompt sensitivity

### 12.3 Demo: "Cascade Playground" (`demo/`)

- **Stack:** single static page, vanilla JS + Chart.js (from a CDN), reads `demo/data.json` produced by `scripts/05_export_demo.py`. No build step. Deployed on GitHub Pages.
- **Must work fully offline from cached data.** No API keys in the frontend.

Features, in priority order:
1. **Query explorer:** dropdown of 15 curated test queries (mostly hard, a few regular, at least 2 where the result is surprising). Shows the query, then each L3 rung as a card: model name, cost, Jev score, LLM score, whether the model was actually right. A highlight shows where each router stops at the current τ.
2. **Threshold slider:** moves τ, updates the query walkthrough and a cost-accuracy chart with a dot marking the current τ for each router, plus Best Single and Oracle.
3. **Mode toggle:** query-only vs query+answer. The visible change in score spread is the point of the demo.
4. **Calibration panel:** reliability diagram for the selected router.
5. *(Cut if short on time)* "Try your own query": tiny serverless function that calls Jev live. Never ship the key to the browser.

### 12.4 GitHub repo

```
jev-routing/
├── README.md
├── LICENSE                    # MIT
├── CITATION.cff
├── requirements.txt           # pinned versions
├── .env.example               # OPENROUTER_API_KEY=, OPENAI_API_KEY=
├── .gitignore                 # .env, data/, cache/
├── Makefile                   # make data | pilot | score | analyze | demo | paper | all
├── configs/
│   └── default.yaml           # seeds, models, datasets, sample sizes, splits, prices, model IDs, budget cap
├── src/
│   ├── data/
│   │   ├── download.py
│   │   └── build.py
│   ├── scorers/
│   │   ├── base.py            # common interface: score(queries, models, mode) -> DataFrame
│   │   ├── jev.py
│   │   ├── openai_llm.py
│   │   ├── trained.py
│   │   └── flat.py
│   ├── prompts.py             # all prompt/question templates + leak assertions
│   ├── cascade.py             # simulator with both cost rules
│   ├── metrics.py
│   ├── calibrate.py
│   ├── bootstrap.py
│   ├── plots.py
│   └── cache.py               # content-hash keyed JSONL cache
├── scripts/
│   ├── 01_build_data.py
│   ├── 02_pilot.py
│   ├── 03_score_all.py
│   ├── 04_analyze.py
│   └── 05_export_demo.py
├── tests/
│   ├── test_metrics.py
│   ├── test_cascade.py
│   ├── test_calibrate.py
│   └── test_no_leakage.py
├── results/                   # committed: tables/, figures/, scores/ (parquet)
├── demo/                      # index.html, app.js, style.css, data.json
├── paper/                     # main.tex, sections/, refs.bib, main.pdf
└── slides/                    # deck source + deck.pdf
```

**README must include:** one-line finding, the money plot, demo link, paper PDF link, a 5-command quickstart, how to reproduce from cache without API keys, how to rerun with keys, the expected spend, and a BibTeX block.

**Reproducibility rule:** commit the final score tables in `results/scores/`. Then `make analyze` regenerates every table and figure with **no API keys**. Only `make score` needs keys.

---

## 13. Scope cuts (in this order, only if needed)

1. "Try your own query" live demo box
2. R3 (logprob router): dropped (see section 8)
3. E8 (self-preference spot check)
4. R4 in query+answer mode
5. L13 query+answer (keep L13 query-only)
6. Prompt sensitivity reduced from 3 phrasings to 2

**Never cut:** L3 in both modes with R1, R2, R4 (QO), R5, R6, refs, the hard/regular breakdown, bootstrap CIs, the money plot, and the reproducible repo.

---

## 14. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Jev rate limits or outage | Cache everything, run Jev first, exponential backoff, resume from cache. |
| Jev API schema differs from what is described here | Agent reads current docs, isolates the call in `jev.py`, logs the decision. |
| Some datasets have too few hard queries | Take all available, report actual counts, rebalance from other datasets. |
| Raw outputs too long | Tail truncation (Section 8.1), record truncation rate. |
| LLM refuses or returns unparseable output | Retry once with a stricter prompt, then mark NaN and report the rate. Exclude NaN pairs consistently across all routers. |
| Results contradict the hypothesis | That's fine. Section 3.1 covers every outcome. Write it up honestly. |
| Time runs out | Follow Section 13 cut order. Draft paper sections 1 to 4 early. |
| Leakage of labels into prompts | `test_no_leakage.py` plus runtime assertions in `prompts.py`. |

---

## 15. Grading insurance (what makes this a full-marks project)

- **A sharp, falsifiable hypothesis** stated up front, with every outcome mapped to a contribution.
- **Controls that validate the metrics** (flat signal) and test the cheap alternative (temperature scaling).
- **Statistics done properly:** held-out test set, bootstrap CIs, val-only tuning, no cherry-picking (prompt choice by Brier on val).
- **Honest limitations** section.
- **One figure that tells the whole story** (money plot), reused in the paper, deck and README.
- **A demo that works offline** and makes the core idea obvious in 30 seconds.
- **A repo anyone can reproduce** with no keys from cached scores.
- **Consistency:** the same numbers, colors and terminology in the paper, deck, demo and README.

---

## 16. Conventions for the coding agent

- Python 3.11, pinned dependencies (pandas, numpy, scipy, scikit-learn, pyarrow, matplotlib, pyyaml, tqdm, openai, httpx, pytest).
- Every script is **idempotent** and **resumable**: rerunning skips cached work.
- Cache key = hash of (router, model version, prompt template version, input text). Store raw responses as JSONL in `cache/`.
- All randomness seeded from config.
- Log spend after every batch and halt at the budget cap.
- Keep functions small and pure in `src/`. Scripts only orchestrate.
- Update `checklist.md` after every completed item: tick the box, add a one-line note to the progress log with the date.
- Record every non-obvious choice in the checklist decision log.
