PY := .venv/bin/python
export PYTHONPATH := src
export MPLCONFIGDIR := $(CURDIR)/.mplconfig
.PHONY: setup discover baseline test cpu model
setup:
	python3.13 -m venv .venv
	$(PY) -m pip install -r requirements.txt
discover:
	$(PY) scripts/discover.py
baseline:
	$(PY) scripts/baseline.py
test:
	$(PY) -m pytest -q
cpu:
	$(PY) -m pytest -q -m 'not gpu'
model:
	$(PY) examples/generate.py
