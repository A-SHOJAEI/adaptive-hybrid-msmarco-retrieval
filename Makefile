CONFIG ?= configs/default.yaml

.PHONY: run clean

run:
	python scripts/run.py --config $(CONFIG)

clean:
	rm -rf artifacts data/processed __pycache__ src/adaptive_hybrid_msmarco/__pycache__
