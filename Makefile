PY ?= .venv/bin/python
.PHONY: setup data pilot score analyze paper paper-tables check-keys all test

setup:            ## create .venv (Python 3.11) and install pinned deps
	uv venv --python 3.11 .venv
	uv pip install --python $(PY) -r requirements.txt

check-keys:       ## verify Jev and OpenAI keys with one tiny call each (reads .env, prints no secrets)
	$(PY) scripts/00_check_keys.py $(ARGS)

data:             ## download bundle, build outcomes/queries/ladders (no API keys)
	$(PY) -m src.data.download
	$(PY) scripts/01_build_data.py

pilot:            ## 100-query pilot, 3 phrasings per router (needs keys)
	$(PY) scripts/02_pilot.py

score:            ## full scoring run (needs keys; spends money, capped by config)
	$(PY) scripts/03_score_all.py
	$(PY) scripts/03b_score_trained.py
	$(PY) scripts/03c_luna_repeats.py

analyze:          ## regenerate every table and figure from results/scores (no keys)
	$(PY) scripts/04_analyze.py

paper-tables:     ## generate paper/tables/*.tex from results/tables/*.csv (no keys)
	$(PY) scripts/06_paper_tables.py
	$(PY) scripts/07_results_tables.py

paper: paper-tables  ## build paper/main.pdf (uses tectonic)
	cd paper && tectonic -X compile main.tex

all: data score analyze paper

test:
	$(PY) -m pytest -q
