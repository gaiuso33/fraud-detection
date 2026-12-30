.PHONY: install lint format test cov security data-check train report serve release-model docker-build docker-run clean

install:
	pip install -e ".[api,dev,notebook]"

lint:
	ruff check src tests

format:
	ruff format src tests

test:
	pytest

cov:
	pytest --cov=fraud --cov-report=term-missing

security:
	bandit -r src
	pip-audit

data-check:
	python -m fraud.data

train:
	python -m fraud.train

report:
	python -m fraud.report

serve:
	python -m fraud.api

release-model:
	cp models/xgboost_no_balance.joblib released/model.joblib

docker-build:
	docker build -t fraud-api .

docker-run:
	docker run --rm --read-only -p 127.0.0.1:8000:8000 fraud-api

clean:
	rm -rf .pytest_cache .ruff_cache **/__pycache__ build *.egg-info
