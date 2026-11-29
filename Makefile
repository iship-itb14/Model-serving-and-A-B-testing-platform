.PHONY: install train lint test-unit test-component test-e2e test up down dev bench

install:
	pip install -e ".[dev]"

train:
	python scripts/train_models.py --data data/telco_churn.csv --out artifacts

lint:
	ruff check src tests scripts loadtest

test-unit:
	pytest tests/unit -q

test-component:
	pytest tests/component -q

test-e2e:
	pytest tests/e2e -q

test: lint test-unit test-component test-e2e

up:
	docker compose up -d --build

down:
	docker compose down

dev:
	python -m modelgate.tools.dev_stack

bench:
	python -m modelgate.tools.bench --router http://localhost:8000 --direct $$(redis-cli get endpoint:churn:v1)
