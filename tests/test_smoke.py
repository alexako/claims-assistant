"""M0 smoke tests: is the plumbing actually plumbed?"""

import pytest

from claims_assistant.config import get_settings
from claims_assistant.db import connect, init_schema


@pytest.fixture(scope="session", autouse=True)
def schema() -> None:
    init_schema()


def test_pgvector_extension_loaded() -> None:
    with connect() as conn:
        row = conn.execute(
            "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
        ).fetchone()
    assert row is not None, "pgvector extension not installed"


def test_embedding_column_matches_configured_dim() -> None:
    """Catches the classic swap bug: changed EMBEDDING_MODEL, forgot the column."""
    with connect() as conn:
        row = conn.execute(
            "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
            "WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'"
        ).fetchone()
    assert row is not None
    assert row[0] == f"vector({get_settings().embedding_dim})"


def test_vector_roundtrip_and_distance() -> None:
    with connect() as conn:
        row = conn.execute("SELECT '[1,0,0]'::vector <=> '[0,1,0]'::vector").fetchone()
    assert row is not None
    assert row[0] == pytest.approx(1.0)  # cosine distance of orthogonal vectors


@pytest.mark.gpu
def test_cuda_works_on_this_gpu() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    x = torch.randn(256, 256, device="cuda")
    assert (x @ x).shape == (256, 256)  # raises on sm_120 if torch lacks the kernels
