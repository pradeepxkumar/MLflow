.PHONY: all preprocess train evaluate clean

CONFIG=config.yaml
PYTHON=python

preprocess:
	@echo ">>> Running preprocess"
	$(PYTHON) src/preprocess.py $(CONFIG)

train: preprocess
	@echo ">>> Running train"
	$(PYTHON) src/train.py $(CONFIG)

evaluate: train
	@echo ">>> Running evaluate"
	$(PYTHON) src/evaluate.py $(CONFIG)

all: clean preprocess train evaluate
	@echo ">>> Pipeline complete."

clean:
	@echo ">>> Cleaning generated files..."
	-rm -rf data/processed/* models/* reports/*
	@echo "clean done"
