PYTHON ?= python

.PHONY: check chart
check:
	$(PYTHON) demo.py
	$(PYTHON) -m unittest discover -s shock_recall_v3 -v
	$(PYTHON) -m unittest discover -s checks -v
	$(PYTHON) checks/plot.py --check

chart:
	$(PYTHON) checks/plot.py
