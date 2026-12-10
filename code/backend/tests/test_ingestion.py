"""Tests for upload validation, PDF extraction and chunking.
They need no Gemini key or database. Run from code/backend:  python -m pytest
"""

import pymupdf
import pytest

from app import config
from app.chunking import chunk_pages
from app.extraction import ExtractedPage, ExtractionError, extract_pages
from app.file_validation import FileValidationError, validate_upload


# ---------- upload validation ----------

def test_accepts_supported_types():
    assert validate_upload("paper.pdf", b"%PDF-1.7 ...") == "pdf"
    assert validate_upload("fig.png", b"\x89PNG\r\n\x1a\n...") == "image"
    assert validate_upload("scan.JPG", b"\xff\xd8\xff...") == "image"
    assert validate_upload("notes.md", "# Notes".encode()) == "text"


def test_rejects_unsupported_extension():
    with pytest.raises(FileValidationError):
        validate_upload("script.exe", b"MZ...")


def test_rejects_renamed_file():
    # A text file renamed to .pdf must not pass as a PDF
    with pytest.raises(FileValidationError):
        validate_upload("fake.pdf", b"hello world")


def test_rejects_empty_and_oversized_files():
    with pytest.raises(FileValidationError):
        validate_upload("empty.pdf", b"")
    too_big = b"%PDF" + b"0" * (config.MAX_FILE_SIZE_MB * 1024 * 1024)
    with pytest.raises(FileValidationError):
        validate_upload("big.pdf", too_big)


# ---------- PDF extraction ----------

def _make_pdf(path, pages_text):
    document = pymupdf.open()
    for heading, body in pages_text:
        page = document.new_page()
        page.insert_text((72, 72), heading, fontsize=16)
        page.insert_textbox(pymupdf.Rect(72, 90, 530, 760), body, fontsize=10)
    document.save(path)


def test_extracts_pdf_pages_with_headings(tmp_path):
    pdf_path = tmp_path / "paper.pdf"
    _make_pdf(pdf_path, [("1 Introduction", "Transformers use attention. " * 30),
                         ("2 Method", "We propose a model. " * 30)])
    pages = extract_pages(str(pdf_path), "pdf", ".pdf")
    assert [page.page_number for page in pages] == [1, 2]
    assert "Introduction" in pages[0].text
    assert not pages[0].is_ocr


def test_malformed_pdf_gives_safe_error(tmp_path):
    bad_pdf = tmp_path / "broken.pdf"
    bad_pdf.write_bytes(b"%PDF-1.7 this is not really a pdf")
    with pytest.raises(ExtractionError) as error_info:
        extract_pages(str(bad_pdf), "pdf", ".pdf")
    assert str(tmp_path) not in str(error_info.value)  # no file paths in user-facing errors


# ---------- chunking ----------

def test_chunks_never_cross_sections():
    pages = [
        ExtractedPage(1, "# 1 Introduction\n\nShort intro paragraph."),
        ExtractedPage(2, "# 2 Method\n\nMethod paragraph."),
    ]
    chunks = chunk_pages(pages)
    assert [chunk.section for chunk in chunks] == ["1 Introduction", "2 Method"]
    assert (chunks[1].page_start, chunks[1].page_end) == (2, 2)


def test_long_section_is_split_with_overlap_and_page_range():
    paragraph = " ".join(f"word{i}" for i in range(400))
    pages = [ExtractedPage(1, f"# Results\n\n{paragraph}"), ExtractedPage(2, paragraph)]
    chunks = chunk_pages(pages)

    assert len(chunks) >= 2
    assert all(len(chunk.content.split()) <= config.CHUNK_SIZE_WORDS for chunk in chunks)
    assert chunks[0].page_start == 1 and chunks[-1].page_end == 2
    # The next chunk starts with the last words of the previous chunk
    last_words = chunks[0].content.split()[-config.CHUNK_OVERLAP_WORDS:]
    assert chunks[1].content.split()[:config.CHUNK_OVERLAP_WORDS] == last_words


def test_table_line_breaks_are_kept():
    table = "| Model | F1 |\n|---|---|\n| BERT | 88.5 |"
    chunks = chunk_pages([ExtractedPage(3, f"# Results\n\n{table}")])
    assert table in chunks[0].content


def test_ocr_flag_is_kept():
    chunks = chunk_pages([ExtractedPage(1, "Scanned text here.", is_ocr=True)])
    assert chunks[0].is_ocr


# ---------- pipeline wiring (Gemini and database replaced by fakes) ----------

def test_ingest_file_embeds_every_chunk_and_saves(tmp_path, monkeypatch):
    from app import database, gemini_service, ingestion

    text_file = tmp_path / "notes.txt"
    text_file.write_text("# Background\n\nLong-context transformers.\n\n# Results\n\nBigBird scales linearly.")

    saved = {}
    statuses = []
    monkeypatch.setattr(gemini_service, "embed_documents",
                        lambda texts: [[0.1] * config.EMBEDDING_DIMENSIONS for _ in texts])
    monkeypatch.setattr(database, "update_paper_status",
                        lambda paper_id, status, message=None: statuses.append((status, message)))
    monkeypatch.setattr(database, "save_chunks",
                        lambda paper_id, page_count, chunks, embeddings: saved.update(
                            chunks=chunks, embeddings=embeddings, page_count=page_count))

    ingestion.ingest_file("paper-1", str(text_file), "text")

    assert statuses == [("processing", None)]
    assert [chunk.section for chunk in saved["chunks"]] == ["Background", "Results"]
    assert len(saved["embeddings"]) == len(saved["chunks"])
    assert saved["page_count"] == 1


def test_ingest_failure_is_recorded_without_internal_details(tmp_path, monkeypatch):
    from app import database, gemini_service, ingestion

    text_file = tmp_path / "notes.txt"
    text_file.write_text("Some content.")
    statuses = []

    def failing_embed(texts):
        raise RuntimeError(f"secret internal detail at {tmp_path}")

    monkeypatch.setattr(gemini_service, "embed_documents", failing_embed)
    monkeypatch.setattr(database, "update_paper_status",
                        lambda paper_id, status, message=None: statuses.append((status, message)))

    ingestion.ingest_file("paper-2", str(text_file), "text")

    final_status, message = statuses[-1]
    assert final_status == "failed"
    assert "secret" not in message and str(tmp_path) not in message
