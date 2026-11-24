# Jev as a Routing Signal

**Calibration vs. discrimination in cascade routing on hard queries.**

Prithvi Seshadri and Keshav Balaji, University of Pennsylvania

**[Try the interactive demo](https://jev-routing-demo-dun.vercel.app)** · [Paper (PDF)](paper/main.pdf) · [Slides (PDF)](slides/deck.pdf)

Cascade routers try a cheap model first and escalate when a confidence score says the answer is probably wrong. We separate two properties of that score, calibration and discrimination, using Jev (a decision model its vendor describes as trained for calibration) as a natural experiment, on 2,000 queries from seven benchmarks with precomputed answers from 13 models.

## Main findings (test set, L3 ladder)
- On hard queries, general-purpose confidence is at chance, calibrated or not. Within a rung, Jev, OpenAI's decisions model and the Luna chat model do not rank right answers above wrong ones when they see only the query, including on the hard queries the ladder can solve.
- Only labeled in-domain data helps there, and most of that help is knowing the benchmark: a control that sees only the dataset name discriminates as well as the trained classifier.
- On regular queries the general routers do carry per-query signal, even within a dataset, especially once they see the answer.
- Next to OpenAI's decisions model (same interface), Jev was not better calibrated but discriminated better. One fitted temperature cuts every router's calibration error, and with one global threshold it cannot change a routing decision.
- No router beat the best single model on the overall cost-accuracy curve.

All numbers, intervals and caveats are in the paper (`paper/main.pdf`) and are generated from `results/tables/`.

![Within-rung AUROC on hard and regular queries](results/figures/fig4_qo_vs_qa_auroc.png)

On hard queries (left) the general-purpose routers sit near chance (0.5); only the trained router and the dataset-ID control are above it. Overall cost-accuracy curves: [`results/figures/fig2_cost_accuracy_L3.png`](results/figures/fig2_cost_accuracy_L3.png).

## Links
- **Live demo:** https://jev-routing-demo-dun.vercel.app (built from `demo/` with data from `scripts/05_export_demo.py`)
- Paper: [`paper/main.pdf`](paper/main.pdf)
- Slides: [`slides/deck.pdf`](slides/deck.pdf) and [`slides/deck.pptx`](slides/deck.pptx), built by `slides/build/`
- Design document: [`docs/hld.md`](docs/hld.md)

## Quickstart
```bash
make setup     # venv + deps (Python 3.11)
make data      # download LLMRouterBench, build splits and ladders
make analyze   # tables + figures from committed scores (no API keys)
make test
make paper    # rebuild paper/main.pdf (needs tectonic)
```

**Demo:** `python scripts/05_export_demo.py` writes `demo/public/data.json` (and checks it against the paper's numbers); then `cd demo && npm ci && npm run dev`.

## Reproduce without API keys
`results/scores/` holds the committed score tables. `make analyze` regenerates every table and figure from them.

## Rerun with keys
Copy `.env.example` to `.env` and fill `OPENROUTER_API_KEY` (Jev, via OpenRouter's Decisions API) and `OPENAI_API_KEY` (gpt-6-luna chat, gpt-6-luna Decisions API, and embeddings), run `make check-keys`, then `make pilot` and `make score` (which runs the API routers, the trained embedding router, and the two extra Luna chat draws in `scripts/03c_luna_repeats.py`). Scoring is cached and resumable. Every call's cost is logged to `results/tables/spend.csv` (reported by the provider for Jev, estimated from tokens x list price for OpenAI) and the run halts at the cap in `configs/default.yaml`.

## Expected spend
About $12.50 in total for the whole project, including the pilot and a discarded earlier pilot (every call is logged in `results/tables/spend.csv`).

## Citation
```bibtex
@misc{seshadri2026jevrouting,
  title  = {Jev as a Routing Signal: Calibration vs. Discrimination in Cascade Routing on Hard Queries},
  author = {Seshadri, Prithvi and Balaji, Keshav},
  year   = {2026},
  note   = {University of Pennsylvania},
  url    = {https://github.com/prith27/jev-routing}
}
```
