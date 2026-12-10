"""PostgreSQL + pgvector storage for papers and their chunks."""

import json
import logging

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from app import config

logger = logging.getLogger(__name__)

# Single source of truth for the schema; also pasted into the Supabase SQL Editor
SCHEMA_FILE = config.BACKEND_DIR / "schema.sql"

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
    """Run schema.sql: creates the pgvector extension, tables and indexes if they do not exist."""
    if not config.DATABASE_URL:
        raise DatabaseConfigError("DATABASE_URL is not set in backend/.env")
    schema_sql = SCHEMA_FILE.read_text(encoding="utf-8")
    # The extension must exist before register_vector() can find the vector type
    with psycopg.connect(config.DATABASE_URL) as connection:
        connection.execute(schema_sql)


def find_paper_by_hash(file_hash: str) -> dict | None:
    with get_connection() as connection:
        return connection.execute(
            f"SELECT {PAPER_COLUMNS}, stored_path FROM papers WHERE file_hash = %s", (file_hash,)
        ).fetchone()


def mark_interrupted_papers_failed() -> None:
    """Papers left 'queued'/'processing' by a server restart will never finish; mark them failed.

    Only papers older than 30 minutes are touched, because teammates share the database
    and a fresh 'processing' paper may belong to another developer's running server.
    """
    with get_connection() as connection:
        connection.execute(
            """UPDATE papers SET status = 'failed',
                   error_message = 'Processing was interrupted. Upload the file again to retry.'
               WHERE status IN ('queued', 'processing')
                 AND created_at < now() - interval '30 minutes'"""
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


def is_paper_processing(paper_id: str) -> bool:
    with get_connection() as connection:
        row = connection.execute(
            "SELECT EXISTS (SELECT 1 FROM papers WHERE id = %s AND status = 'processing') AS active",
            (paper_id,),
        ).fetchone()
    return row["active"]


def clear_pending_papers() -> list[dict]:
    """Atomically remove queued/processing papers and their vector rows."""
    with get_connection() as connection:
        with connection.transaction():
            pending = connection.execute(
                """SELECT id, stored_path, status FROM papers
                   WHERE status IN ('queued', 'processing')
                   ORDER BY created_at
                   FOR UPDATE"""
            ).fetchall()
            paper_ids = [paper["id"] for paper in pending]
            if paper_ids:
                connection.execute(
                    "DELETE FROM chunks WHERE metadata->>'paper_id' = ANY(%s)",
                    (paper_ids,),
                )
                connection.execute(
                    """DELETE FROM papers
                       WHERE id = ANY(%s) AND status IN ('queued', 'processing')""",
                    (paper_ids,),
                )
    return pending


def save_paper_content(paper_id: str, page_count: int, figures: list[dict],
                       chunks: list, embeddings: list[list[float]]) -> None:
    """Replace the paper's figures and chunks and mark it ready, all in one transaction.

    figures: dicts with page_number, label, kind, caption, description, image_path.
    chunks:  Chunk objects; figure chunks point into `figures` via chunk.figure_index.
    """
    if len(chunks) != len(embeddings):
        raise ValueError("Each chunk must have exactly one embedding")

    with get_connection() as connection:
        with connection.transaction():
            paper = connection.execute(
                "SELECT filename FROM papers WHERE id = %s", (paper_id,)
            ).fetchone()
            if paper is None:
                raise ValueError(f"Paper {paper_id} does not exist")

            # Chunk source fields live in metadata, so delete chunks explicitly.
            connection.execute("DELETE FROM chunks WHERE metadata->>'paper_id' = %s", (paper_id,))
            connection.execute("DELETE FROM figures WHERE paper_id = %s", (paper_id,))

            figure_ids = []
            for figure in figures:
                row = connection.execute(
                    """INSERT INTO figures (paper_id, page_number, label, kind, caption, description, image_path)
                       VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id""",
                    (paper_id, figure["page_number"], figure["label"], figure["kind"],
                     figure["caption"], figure["description"], figure["image_path"]),
                ).fetchone()
                figure_ids.append(row["id"])

            chunk_rows = []
            for index, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
                figure_id = (
                    figure_ids[chunk.figure_index]
                    if chunk.figure_index is not None
                    else None
                )
                metadata = {
                    "paper_id": paper_id,
                    "filename": paper["filename"],
                    "chunk_index": index,
                    "chunk_type": chunk.chunk_type,
                    "section": chunk.section,
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                    "figure_id": figure_id,
                    "content": chunk.content,
                    "ocr": chunk.is_ocr,
                }
                chunk_rows.append((Vector(embedding), json.dumps(metadata)))

            if chunk_rows:
                with connection.cursor() as cursor:
                    cursor.executemany(
                        "INSERT INTO chunks (embedding, metadata) VALUES (%s, %s)",
                        chunk_rows,
                    )
            connection.execute(
                """UPDATE papers SET status = 'ready', error_message = NULL,
                       page_count = %s, chunk_count = %s WHERE id = %s""",
                (page_count, len(chunk_rows), paper_id),
            )


def get_ready_paper_ids(paper_ids: list[str]) -> list[str]:
    if not paper_ids:
        return []
    with get_connection() as connection:
        rows = connection.execute(
            "SELECT id FROM papers WHERE id = ANY(%s) AND status = 'ready'",
            (paper_ids,),
        ).fetchall()
    return [row["id"] for row in rows]


def search_chunks(query_embedding: list[float], paper_ids: list[str], limit: int = 5) -> list[dict]:
    if not paper_ids:
        return []
    vector = Vector(query_embedding)
    with get_connection() as connection:
        return connection.execute(
            """SELECT id, metadata, 1 - (embedding <=> %s) AS similarity
               FROM chunks
               WHERE metadata->>'paper_id' = ANY(%s)
               ORDER BY embedding <=> %s
               LIMIT %s""",
            (vector, paper_ids, vector, limit),
        ).fetchall()


def get_paper_chunks(paper_ids: list[str]) -> list[dict]:
    """Return every stored chunk for the selected papers in insertion order."""
    if not paper_ids:
        return []
    with get_connection() as connection:
        return connection.execute(
            """SELECT id, metadata FROM chunks
               WHERE metadata->>'paper_id' = ANY(%s)
               ORDER BY metadata->>'paper_id', id""",
            (paper_ids,),
        ).fetchall()


def get_conversation(chat_id: str) -> dict | None:
    with get_connection() as connection:
        return connection.execute(
            """SELECT id, summary, recent_turns, selected_paper_ids
               FROM conversations WHERE id = %s""",
            (chat_id,),
        ).fetchone()


def save_conversation(
    chat_id: str,
    summary: str,
    summary_embedding: list[float],
    recent_turns: list[dict],
    selected_paper_ids: list[str],
) -> None:
    with get_connection() as connection:
        connection.execute(
            """INSERT INTO conversations
                   (id, summary, summary_embedding, recent_turns, selected_paper_ids, updated_at)
               VALUES (%s, %s, %s, %s, %s, now())
               ON CONFLICT (id) DO UPDATE SET
                   summary = EXCLUDED.summary,
                   summary_embedding = EXCLUDED.summary_embedding,
                   recent_turns = EXCLUDED.recent_turns,
                   selected_paper_ids = EXCLUDED.selected_paper_ids,
                   updated_at = now()""",
            (
                chat_id,
                summary,
                Vector(summary_embedding),
                json.dumps(recent_turns),
                selected_paper_ids,
            ),
        )


def list_papers() -> list[dict]:
    with get_connection() as connection:
        return connection.execute(
            f"SELECT {PAPER_COLUMNS} FROM papers ORDER BY created_at DESC"
        ).fetchall()
