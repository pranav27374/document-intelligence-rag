.PHONY: install test lint run

install:
	python -m pip install -e ".[dev]"

test:
	python -m pytest --cov=docintel --cov-report=term-missing

lint:
	ruff check src tests

run:
	uvicorn docintel.api:app --reload
