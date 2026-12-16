PYTHON ?= python3.12
VENV := .venv
PY := $(VENV)/bin/python

.PHONY: reproduce setup test rag demo clean-llm

reproduce: setup
	./reproduce.sh

setup: $(VENV)/.installed

$(VENV)/.installed: requirements.txt
	test -x $(PY) || $(PYTHON) -m venv $(VENV)
	$(PY) -m pip --version >/dev/null 2>&1 || $(PY) -m ensurepip --upgrade
	$(PY) -m pip install -r requirements.txt
	touch $@

test: setup
	$(PY) -m unittest discover -s tests -v

rag: setup
	$(PY) -m src.eval_rag

demo: setup
	$(PY) -m src.demo 3 7 13

clean-llm:
	rm -f data/llm_cache.jsonl
