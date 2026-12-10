# Claims Document Assistant

A retrieval-augmented generation (RAG) assistant that answers questions about insurance claim files **with citations** — or says *"not found in the documents."* Built as a learning/portfolio project with an eval suite as a CI quality gate.

> **All data is synthetic.** No real insurance, customer, or employer data is used anywhere in this repo.

## Status

| Milestone | Status |
|---|---|
| 0. Scaffold (uv, pgvector, CI) | ✅ |
| 1. Synthetic claim files | ⏳ |
| 2. Ingestion (parse → chunk → embed → store) | ⏳ |
| 3. Retrieval + cited answers (CLI) | ⏳ |
| 4. Evals as a CI quality gate | ⏳ |
| 5. One measured improvement | ⏳ |
| 6. FastAPI + minimal UI | ⏳ |
| 7. AWS (Bedrock, RDS pgvector) | ⏳ |

## Quickstart

```bash
cp .env.example .env        # add ANTHROPIC_API_KEY when you reach M3
make install                # CUDA torch; use `make install-cpu` without an NVIDIA GPU
make up                     # Postgres 17 + pgvector on localhost:5433, schema applied
make check                  # ruff, mypy, pytest
```

Run `make` to list all targets.

## Stack

Python 3.12 · uv · Postgres + pgvector · sentence-transformers (local) → Bedrock Titan (later) · Anthropic API → Bedrock (later) · pytest · GitHub Actions

Design choices and their tradeoffs are logged in [DECISIONS.md](DECISIONS.md).

## Eval results

_Coming in Milestone 4._
