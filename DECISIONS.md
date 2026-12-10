# Design Decisions

Each entry: what was decided, why, what it costs, and when to revisit. Interview prep lives here.

---

## M0 — Scaffold

### D-001: Postgres + pgvector instead of a dedicated vector DB
- **Decision:** Store chunks, metadata, and embeddings in one Postgres table via pgvector.
- **Why:** Metadata filtering is plain SQL (`WHERE claim_id = ...`). Postgres full-text search sits right next to it, so hybrid BM25+vector in M5 is one query, not two systems to keep in sync. Amazon RDS supports pgvector, which keeps the M7 path boring.
- **Cost:** Dedicated engines (Qdrant, Pinecone, Weaviate) scale better past tens of millions of vectors and give you managed ANN tuning. Irrelevant at ~40 docs.
- **Revisit when:** Corpus is large enough that ANN latency or index build time actually shows up in measurements.

### D-002: Fixed-dimension `vector(384)` column + `embedding_model` on every row
- **Decision:** The column dimension matches the embedding model (bge-small = 384). Every chunk records which model produced it.
- **Why:** pgvector columns are fixed-size. "Swappable embedder" is true for the code, but changing models always means re-embedding everything, and possibly a new column (Titan v2 = 1024/512/256). Provenance stops the silent bug of comparing vectors from two different models. A smoke test asserts the column dim equals `EMBEDDING_DIM`.
- **Cost:** A model swap is a migration + full re-ingest, not a config flip.
- **Revisit when:** Moving to Bedrock Titan (M7). Plan: Titan v2 at 512 or 1024 dims → new table or column, re-ingest, re-run evals.

### D-003: No ANN index (HNSW/IVFFlat) yet — exact scan
- **Decision:** Only a btree on `claim_id`. Vector search is a sequential scan.
- **Why:** At hundreds of rows an exact scan is faster than an index lookup and has 100% recall. ANN indexes trade recall for speed, and we don't need the speed. Adding one now would also blur eval results (is a miss from chunking or from the index?).
- **Cost:** O(n) per query. Fine until roughly 50k+ chunks.
- **Revisit when:** Query latency is measurable, or as an M7 discussion point (HNSW `m` / `ef_search` tradeoffs).

### D-004: Default embedding model `BAAI/bge-small-en-v1.5`
- **Decision:** Start with bge-small (384-dim, ~33M params) over all-MiniLM-L6-v2.
- **Why:** Same dimension and roughly the same speed as MiniLM, noticeably better on retrieval benchmarks (MTEB). Free and local on the GPU.
- **Cost:** bge expects a query instruction prefix. That's why `Embedder` has separate `embed_query` / `embed_documents`. Forgetting the prefix quietly lowers retrieval quality.
- **Revisit when:** M2/M5 evals say retrieval is the bottleneck (try bge-base 768 / bge-large 1024).

### D-005: Thin `Protocol` interfaces for Embedder and LLM
- **Decision:** Two structural-typing Protocols (`embed_documents`/`embed_query`, `generate`). No LangChain/LlamaIndex.
- **Why:** Swapping to Bedrock is a new class plus a config value. Protocols mean implementations don't inherit from anything (duck typing, checked by mypy). Skipping frameworks keeps every step of the RAG pipeline visible, which is the point of building this to learn.
- **Cost:** We hand-write things a framework gives for free (retries, batching, streaming).
- **Revisit when:** Never for this project. In an interview, be ready to say when a framework *would* be the right call.

### D-006: uv with mutually exclusive `cpu` / `gpu` torch extras
- **Decision:** `uv sync --extra gpu` locally (RTX 5070 Ti, Blackwell sm_120), `--extra cpu` in CI. Declared as a uv `conflicts` pair so one lockfile holds both.
- **Why:** GitHub-hosted runners have no GPU. Pulling ~3GB of CUDA wheels there is slow and pointless (the CPU venv is 1.3GB).
- **What I learned building it:** The old advice "use the cu128 index for sm_120" is outdated. That index stopped at torch 2.11, and plain PyPI torch 2.9+ (CUDA 13) already ships sm_120 kernels. Also, `uv run` re-syncs the env to the *default* resolution (no extras) before running. That silently swapped torch builds under me, and swapping builds in place left a broken venv (`libcudnn.so.9` missing). CI sets `UV_NO_SYNC=1` so `uv run` can't undo `--extra cpu`. If the local venv acts weird: `rm -rf .venv && make install`.
- **Cost:** Unusual pyproject config, and without the `conflicts` declaration uv silently resolves CPU torch for *everyone*. Local and CI torch are the same version (2.15.0) but different builds, so embedding outputs can differ in the last float bits. Evals must never assert exact similarity scores.
- **Revisit when:** Deploying to AWS: Bedrock embeddings mean no torch in the runtime image at all.

### D-007: Schema applied from Python, not `docker-entrypoint-initdb.d`
- **Decision:** `make db-init` / the test fixture run `sql/*.sql` through psycopg. Every statement is idempotent.
- **Why:** GitHub Actions service containers can't bind-mount repo files, so initdb scripts wouldn't run in CI. One code path for local and CI means a schema bug can't hide in only one of them.
- **Cost:** No real migrations tool (Alembic etc.). Fine while the schema is one table.
- **Revisit when:** The schema changes after data exists that we care about keeping (probably never; re-ingest is cheap).

### D-008: Commit the synthetic corpus to git
- **Decision:** `data/` is version-controlled, not regenerated in CI.
- **Why:** The M4 eval gate needs a fixed corpus. Regenerating it (randomness, LLM output) makes eval scores move for reasons unrelated to the code change, and a flaky quality gate gets ignored.
- **Cost:** Repo carries ~40 small text files. Trivial.
- **Revisit when:** Never.

### D-009: Postgres on host port 5433
- **Decision:** docker-compose maps 5432 → **5433**.
- **Why:** Avoids colliding with any locally installed Postgres. Small thing, but it saves a confusing "why is my table missing" moment.

---

## Scope revision (after M0)

### D-010: Retarget milestones toward production-AI operations, not just RAG quality
- **Decision:** Swap, don't add:
  - **M1:** synthetic files carry fake PII/PHI, so redaction protects something real.
  - **M3:** answers become a typed structured output (`answer`, `citations`, `status: answered | not_found | needs_review`), and every query writes a trace row (retrieved chunk ids + scores, model, tokens, latency, cost), with PHI redacted.
  - **M4:** adds MLflow run tracking.
  - **M5:** an agentic retrieval loop (PydanticAI tool calling) *replaces* the hybrid/rerank menu, measured against single-shot retrieval on the same golden set.
  - **M6:** the UI becomes a small React reviewer queue whose rejections feed the golden set.
  - **M7:** infrastructure as Terraform.
- **Why:** The roles this project targets (AI engineering on claims and other regulated workflows) ask less about retrieval tricks and more about operating LLM systems safely: evaluation, failure handling, a human review loop, provenance on outputs, auditability, PHI handling, and agent observability. A RAG demo with good recall shows the first part. The trace log, `needs_review` status, and the review queue feeding back into evals show the rest, and that's the part that's hard to fake.
- **Cost:** More surface area in M3 and M6. M5 loses the cheaper, more predictable hybrid-search upgrade. An agent loop costs more per query and is harder to evaluate. Measuring that tradeoff honestly is the deliverable, even if the agent loses.
- **Explicitly out of scope:** Graph databases, fine-tuning, FHIR/X12 integration. Nice-to-haves for some roles, gold-plating for this one. At most a README note on how claims data would map to FHIR `Claim` / `ExplanationOfBenefit`.
- **Revisit when:** M5 evals show the agent loop doesn't beat single-shot on any question category. Then the write-up is "why we didn't ship the agent", and that's still a good story.
