"""Ingestion pipeline: extract pages + figures -> describe figures -> chunk -> embed -> store.

Runs as a FastAPI background task, one file at a time, and records the
outcome on the paper row (status 'processing' -> 'ready' or 'failed').
"""

import logging
from pathlib import Path

from app import config, database, gemini_service
from app.chunking import (build_figure_chunk, chunk_pages, find_figure_references,
                          section_for_page)
from app.extraction import ExtractedFigure, ExtractedPage, ExtractionError, extract_file
from app.file_storage import remove_paper_files

logger = logging.getLogger(__name__)


class PaperCancelled(Exception):
    """Raised when a user removes a paper while it is being processed."""


def ingest_file(paper_id: str, stored_path: str, file_type: str) -> None:
    """Process one stored file. Never raises: failures are saved as the paper's status."""
    try:
        database.update_paper_status(paper_id, "processing")
        _stop_if_cancelled(paper_id, stored_path)

        extension = Path(stored_path).suffix.lower()
        result = extract_file(stored_path, file_type, extension, config.FIGURE_DIR / paper_id)
        _stop_if_cancelled(paper_id, stored_path)
        if not result.pages and not result.figures:
            raise ExtractionError("No readable text was found in this file.")

        text_chunks = chunk_pages(result.pages)
        figures, figure_chunks = _describe_figures(
            paper_id, stored_path, result.figures, result.pages, text_chunks
        )
        chunks = text_chunks + figure_chunks

        _stop_if_cancelled(paper_id, stored_path)
        embeddings = gemini_service.embed_documents([chunk.content for chunk in chunks])
        _stop_if_cancelled(paper_id, stored_path)
        database.save_paper_content(paper_id, result.page_count, figures, chunks, embeddings)
        logger.info("Ingested %s: %s pages, %s text chunks, %s figures",
                    paper_id, result.page_count, len(text_chunks), len(figures))

    except PaperCancelled:
        logger.info("Stopped ingestion for cancelled paper %s", paper_id)
    except ExtractionError as error:
        _mark_failed(paper_id, str(error))
    except gemini_service.GeminiConfigError:
        logger.error("GEMINI_API_KEY is missing; cannot ingest %s", paper_id)
        _mark_failed(paper_id, "Server is missing its Gemini API key configuration.")
    except Exception:
        # Full details go to the server log only; the user sees a generic message
        logger.exception("Ingestion failed for %s", paper_id)
        _mark_failed(paper_id, "Processing failed. Please try again or use another file.")


def _describe_figures(paper_id: str, stored_path: str, extracted: list[ExtractedFigure],
                      pages: list[ExtractedPage], text_chunks: list):
    """Describe each figure with Gemini vision and build its searchable chunk.

    A failed description does not fail the paper: the figure is kept with its caption only.
    Returns (figure rows for the database, figure chunks).
    """
    figures, chunks = [], []
    for index, figure in enumerate(extracted):
        _stop_if_cancelled(paper_id, stored_path)
        kind, description = "other", ""
        try:
            image_bytes = Path(figure.image_path).read_bytes()
            described = gemini_service.describe_figure(image_bytes, figure.caption)
            kind, description = described["kind"], described["description"]
        except gemini_service.GeminiConfigError:
            raise
        except Exception as error:
            logger.warning("Could not describe %s on page %s: %s", figure.label, figure.page_number, error)

        figures.append({
            "page_number": figure.page_number,
            "label": figure.label,
            "kind": kind,
            "caption": figure.caption,
            "description": description,
            "image_path": figure.image_path,
        })

        # A figure with neither caption nor description has nothing to search on
        if not (figure.caption or description):
            continue
        references = find_figure_references(pages, figure.label, figure.caption)
        section = section_for_page(text_chunks, figure.page_number)
        chunks.append(build_figure_chunk(index, figure.page_number, figure.label, figure.caption,
                                         kind, description, references, section))
    return figures, chunks


def _stop_if_cancelled(paper_id: str, stored_path: str) -> None:
    if database.is_paper_processing(paper_id):
        return
    failures = remove_paper_files(paper_id, stored_path)
    if failures:
        logger.error("File cleanup incomplete for cancelled paper %s: %s", paper_id, failures)
    raise PaperCancelled()


def _mark_failed(paper_id: str, user_message: str) -> None:
    try:
        database.update_paper_status(paper_id, "failed", user_message)
    except Exception:
        logger.exception("Could not record failure for %s", paper_id)
