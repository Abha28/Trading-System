.PHONY: install test all heuristic groq clean determinism graph

install:
	pip install -r requirements.txt

test:
	python -m pytest -q

all:
	python -m pipeline all

heuristic:
	python -m pipeline --provider heuristic all

groq:
	python -m pipeline --provider groq all

check:
	python -m pipeline check

clean:
	python -m pipeline clean

determinism:
	python scripts/check_determinism.py

graph:
	python -m pipeline show-graph
