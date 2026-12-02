.PHONY: setup data test lint
setup:
	python -m venv .venv
	. .venv/bin/activate && pip install -r requirements-dev.txt && pip install -e .
data:
	python scripts/download_data.py
test:
	pytest -q
lint:
	ruff check src tests
