# Claims Document Assistant

A retrieval-augmented generation (RAG) assistant that answers questions about insurance claim files **with citations** — or says *"not found in the documents."* Built as a learning/portfolio project with an eval suite as a CI quality gate.

> **All data is synthetic.** No real insurance, customer, or employer data is used anywhere in this repo.

## Status

| Milestone | Scope | Status |
|---|---|---|
| 0. Scaffold | uv, Postgres + pgvector, provider interfaces, CI | ✅ |
| 1. Synthetic claim files | ~10 P&C / auto / workers' comp claims, ~40 docs, deliberately messy, with fake PII/PHI | ⏳ |
| 2. Ingestion | parse → chunk (fixed vs. section-aware) → embed → store with metadata | ⏳ |
| 3. Cited answers (CLI) | structured output (`answer`, `citations`, `status: answered / not_found / needs_review`), per-query trace log, PHI redacted in logs | ⏳ |
| 4. Evals as a CI gate | golden set, hit rate@k, MRR, faithfulness (RAGAS), runs tracked in MLflow, build fails on regression | ⏳ |
| 5. Agentic retrieval | PydanticAI tool-calling loop vs. single-shot retrieval, measured on the same golden set | ⏳ |
| 6. API + review UI | FastAPI + small React reviewer queue; rejected answers become new eval cases | ⏳ |
| 7. AWS | Terraform: Bedrock, ECS/Lambda, RDS pgvector | ⏳ |

### Design goals

- **Provenance:** every answer cites the chunks it came from, or says it couldn't find one.
- **Auditability:** every query is logged with retrieved chunks, scores, model, tokens, latency, and cost.
- **Human in the loop:** low-confidence answers go to a review queue instead of being presented as fact.
- **Measured, not vibes:** every change is judged against the eval suite, in CI.

## Quickstart

```bash
cp .env.example .env        # add ANTHROPIC_API_KEY when you reach M3
make install                # CUDA torch; use `make install-cpu` without an NVIDIA GPU
make up                     # Postgres 17 + pgvector on localhost:5433, schema applied
make check                  # ruff, mypy, pytest
```

Run `make` to list all targets.

## Stack

Python 3.12 · uv · Postgres + pgvector · sentence-transformers (local) → Bedrock Titan · Anthropic API → Bedrock · Pydantic / PydanticAI · RAGAS · MLflow · FastAPI · React · pytest · GitHub Actions · Terraform

Design choices and their tradeoffs are logged in [DECISIONS.md](DECISIONS.md).

## Eval results

_Coming in Milestone 4._
