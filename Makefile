PYTHON ?= python

all: install test reproduce

install:
	$(PYTHON) -m pip install -r requirements.txt

collect:
	$(PYTHON) data/collect_data.py

process:
	$(PYTHON) data/data_processing.py

reproduce:
	$(PYTHON) modeling/data_preparation.py
	$(PYTHON) modeling/baseline.py
	$(PYTHON) modeling/experiments.py
	$(PYTHON) modeling/evaluate.py
	$(PYTHON) visualization/visualization.py
	$(PYTHON) visualization/plot_results.py

test:
	$(PYTHON) -m unittest discover -s tests

full: collect process reproduce

