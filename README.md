# Jev as a Routing Signal

**Calibration vs. discrimination in cascade routing on hard queries.**

Cascade routers try a cheap model first and escalate when a confidence score says the answer is probably wrong. We separate two properties of that score, calibration and discrimination, using Jev (a model trained for calibration) as a natural experiment, on 2,000 queries from seven benchmarks with precomputed answers from 13 models.

## Main findings (test set, L3 ladder)
- Next to OpenAI's decisions model, which has the same interface, Jev was not better calibrated but discriminated better.
- One fitted temperature cuts every router's calibration error without changing any routing decision.
- No router, Jev included, beat the best single model or a random router on the cost-accuracy curve.
- On hard queries, within a rung, routers were near chance; only a classifier trained on labeled data (and the Luna chat model once it saw the answer) did better.

All numbers, intervals and caveats are in the paper (`paper/main.pdf`) and are generated from `results/tables/`.

![Cost-accuracy curves](results/figures/fig2_cost_accuracy_L3.png)

## Links
- Paper: [`paper/main.pdf`](paper/main.pdf)
- Design document: [`docs/hld.md`](docs/hld.md)

## Quickstart
```bash
make setup     # venv + deps (Python 3.11)
make data      # download LLMRouterBench, build splits and ladders
make analyze   # tables + figures from committed scores (no API keys)
make test
```

## Reproduce without API keys
`results/scores/` holds the committed score tables. `make analyze` regenerates every table and figure from them.

## Rerun with keys
Copy `.env.example` to `.env` and fill `OPENROUTER_API_KEY` (Jev, via OpenRouter's Decisions API) and `OPENAI_API_KEY` (prompted LLM and embeddings), run `make check-keys`, then `make pilot` and `make score`. Scoring is cached and resumable. Every call's cost is logged to `results/tables/spend.csv` (reported by the provider for Jev, estimated from tokens x list price for OpenAI) and the run halts at the cap in `configs/default.yaml`.

## Expected spend
_TBD (recorded in `results/tables/spend.csv`)._

## Citation
```bibtex
% TBD
```
