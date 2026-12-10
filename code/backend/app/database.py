"""PostgreSQL + pgvector storage for papers and their chunks."""

import json
import logging

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from app import config

logger = logging.getLogger(__name__)

SCHEMA_SQL = f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS papers (
    id            TEXT PRIMARY KEY,
    filename      TEXT NOT NULL,
    file_type     TEXT NOT NULL,
    file_hash     TEXT NOT NULL UNIQUE,
    stored_path   TEXT NOT NULL,
    title         TEXT,
    authors       TEXT,
    year          INTEGER,
    page_count    INTEGER,
    chunk_count   INTEGER NOT NULL DEFAULT 0,
    status        TEXT NOT NULL DEFAULT 'queued',
    error_message TEXT,
    paper_card    JSONB,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id          BIGSERIAL PRIMARY KEY,
    paper_id    TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    chunk_type  TEXT NOT NULL DEFAULT 'text',
    section     TEXT,
    page_start  INTEGER NOT NULL,
    page_end    INTEGER NOT NULL,
    content     TEXT NOT NULL,
    embedding   VECTOR({config.EMBEDDING_DIMENSIONS}) NOT NULL,
    content_tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    metadata    JSONB NOT NULL DEFAULT '{{}}'
);

CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (content_tsv);
CREATE INDEX IF NOT EXISTS chunks_paper_id_idx ON chunks (paper_id);
"""

PAPER_COLUMNS = "id, filename, file_type, page_count, chunk_count, status, error_message, created_at"


class DatabaseConfigError(Exception):
    """Raised when DATABASE_URL is not configured."""


def get_connection() -> psycopg.Connection:
    if not config.DATABASE_URL:
        raise DatabaseConfigError("DATABASE_URL is not set in backend/.env")
    connection = psycopg.connect(config.DATABASE_URL, row_factory=dict_row)
    register_vector(connection)
    return connection


def init_schema() -> None:
    """Create the pgvector extension, tables and indexes if they do not exist."""
    if not config.DATABASE_URL:
        raise DatabaseConfigError("DATABASE_URL is not set in backend/.env")
    # The extension must exist before register_vector() can find the vector type
    with psycopg.connect(config.DATABASE_URL) as connection:
        connection.execute(SCHEMA_SQL)


def find_paper_by_hash(file_hash: str) -> dict | None:
    with get_connection() as connection:
        return connection.execute(
            f"SELECT {PAPER_COLUMNS}, stored_path FROM papers WHERE file_hash = %s", (file_hash,)
        ).fetchone()


def mark_interrupted_papers_failed() -> None:
    """Papers left 'queued'/'processing' by a server restart will never finish; mark them failed."""
    with get_connection() as connection:
        connection.execute(
            """UPDATE papers SET status = 'failed',
                   error_message = 'Processing was interrupted. Upload the file again to retry.'
               WHERE status IN ('queued', 'processing')"""
        )


def create_paper(paper_id: str, filename: str, file_type: str, file_hash: str, stored_path: str) -> dict:
    with get_connection() as connection:
        return connection.execute(
            f"""INSERT INTO papers (id, filename, file_type, file_hash, stored_path)
                VALUES (%s, %s, %s, %s, %s) RETURNING {PAPER_COLUMNS}""",
            (paper_id, filename, file_type, file_hash, stored_path),
        ).fetchone()


def update_paper_status(paper_id: str, status: str, error_message: str | None = None) -> None:
    with get_connection() as connection:
        connection.execute(
            "UPDATE papers SET status = %s, error_message = %s WHERE id = %s",
            (status, error_message, paper_id),
        )


def save_chunks(paper_id: str, page_count: int, chunks: list, embeddings: list[list[float]]) -> None:
    """Replace the paper's chunks with the new ones and mark the paper ready, in one transaction."""
    rows = [
        (
            paper_id,
            index,
            chunk.section,
            chunk.page_start,
            chunk.page_end,
            chunk.content,
            Vector(embedding),
            json.dumps({"ocr": chunk.is_ocr}),
        )
        for index, (chunk, embedding) in enumerate(zip(chunks, embeddings))
    ]
    with get_connection() as connection:
        with connection.transaction():
            connection.execute("DELETE FROM chunks WHERE paper_id = %s", (paper_id,))
            with connection.cursor() as cursor:
                cursor.executemany(
                    """INSERT INTO chunks
                       (paper_id, chunk_index, section, page_start, page_end, content, embedding, metadata)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
                    rows,
                )
            connection.execute(
                """UPDATE papers SET status = 'ready', error_message = NULL,
                       page_count = %s, chunk_count = %s WHERE id = %s""",
                (page_count, len(rows), paper_id),
            )


def list_papers() -> list[dict]:
    with get_connection() as connection:
        return connection.execute(
            f"SELECT {PAPER_COLUMNS} FROM papers ORDER BY created_at DESC"
        ).fetchall()
