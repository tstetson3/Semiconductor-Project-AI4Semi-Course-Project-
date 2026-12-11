PY ?= python

.PHONY: install data features models evaluate newsletter all test clean

install:
	$(PY) -m pip install -r requirements.txt

data:
	$(PY) ingest.py

features:
	$(PY) features.py

models evaluate:
	$(PY) evaluate.py

newsletter:
	$(PY) newsletter.py

all: data features evaluate newsletter

test:
	$(PY) -m pytest -q

clean:
	rm -rf data/processed/* reports/figures/* reports/results reports/newsletters
