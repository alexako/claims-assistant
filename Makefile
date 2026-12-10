.DEFAULT_GOAL := help
.PHONY: help install install-cpu up down nuke db-init db-shell lint fmt typecheck test check gpu-check

help: ## Show targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-12s %s\n", $$1, $$2}'

install: ## Install deps with CUDA torch (local GPU)
	uv sync --extra gpu

install-cpu: ## Install deps with CPU-only torch (CI / no GPU)
	uv sync --extra cpu

up: ## Start Postgres+pgvector and apply schema
	docker compose up -d --wait
	$(MAKE) db-init

down: ## Stop Postgres (keeps data)
	docker compose down

nuke: ## Stop Postgres and DELETE the volume
	docker compose down -v

db-init: ## Apply sql/*.sql (idempotent)
	uv run python -m claims_assistant.db

db-shell: ## psql into the DB
	docker compose exec db psql -U claims -d claims

lint: ## ruff lint + format check
	uv run ruff check .
	uv run ruff format --check .

fmt: ## Auto-fix lint + format
	uv run ruff check --fix .
	uv run ruff format .

typecheck: ## mypy (strict)
	uv run mypy src

test: ## pytest
	uv run pytest -q

check: lint typecheck test ## Everything CI runs

gpu-check: ## Verify torch sees the GPU with sm_120 kernels
	uv run pytest -q -m gpu
