"""Ingestion pipeline: extract pages -> chunk -> embed -> store.

Runs as a FastAPI background task, one file at a time, and records the
outcome on the paper row (status 'processing' -> 'ready' or 'failed').
"""

import logging
from pathlib import Path

from app import database, gemini_service
from app.chunking import chunk_pages
from app.extraction import ExtractionError, extract_pages

logger = logging.getLogger(__name__)


def ingest_file(paper_id: str, stored_path: str, file_type: str) -> None:
    """Process one stored file. Never raises: failures are saved as the paper's status."""
    try:
        database.update_paper_status(paper_id, "processing")

        extension = Path(stored_path).suffix.lower()
        pages = extract_pages(stored_path, file_type, extension)
        if not pages:
            raise ExtractionError("No readable text was found in this file.")

        chunks = chunk_pages(pages)
        embeddings = gemini_service.embed_documents([chunk.content for chunk in chunks])

        page_count = max(page.page_number for page in pages)
        database.save_chunks(paper_id, page_count, chunks, embeddings)
        logger.info("Ingested %s: %s pages, %s chunks", paper_id, page_count, len(chunks))

    except ExtractionError as error:
        _mark_failed(paper_id, str(error))
    except gemini_service.GeminiConfigError:
        logger.error("GEMINI_API_KEY is missing; cannot ingest %s", paper_id)
        _mark_failed(paper_id, "Server is missing its Gemini API key configuration.")
    except Exception:
        # Full details go to the server log only; the user sees a generic message
        logger.exception("Ingestion failed for %s", paper_id)
        _mark_failed(paper_id, "Processing failed. Please try again or use another file.")


def _mark_failed(paper_id: str, user_message: str) -> None:
    try:
        database.update_paper_status(paper_id, "failed", user_message)
    except Exception:
        logger.exception("Could not record failure for %s", paper_id)
