"""Tests for upload validation, PDF extraction, figure cropping and chunking.
They need no Gemini key or database. Run from code/backend:  python -m pytest
"""

import pymupdf
import pytest

from app import config
from app.chunking import build_figure_chunk, chunk_pages, find_figure_references
from app.extraction import ExtractedPage, ExtractionError, extract_file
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
        page.insert_text((72, 100), heading, fontsize=16)
        page.insert_textbox(pymupdf.Rect(72, 120, 530, 760), body, fontsize=10)
    document.save(path)


def _make_pdf_with_chart(path):
    """One page with body text, a vector bar chart and a 'Figure 1' caption below it."""
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 100), "3 Results", fontsize=16)
    page.insert_textbox(pymupdf.Rect(72, 115, 530, 200),
                        "Our model is accurate. As shown in Figure 1, accuracy improves with depth. " * 2,
                        fontsize=10)
    base_y = 450
    page.draw_line((110, base_y), (410, base_y), color=(0, 0, 0))
    page.draw_line((110, base_y), (110, base_y - 200), color=(0, 0, 0))
    for i, height in enumerate([80, 130, 180]):
        x = 140 + i * 90
        page.draw_rect(pymupdf.Rect(x, base_y - height, x + 50, base_y), color=(0, 0, 0), fill=(0.3, 0.5, 0.8))
        page.insert_text((x, base_y + 14), f"Model{i}", fontsize=8)
    page.insert_text((72, base_y + 40), "Figure 1: Accuracy of three models.", fontsize=9)
    document.save(path)


def test_extracts_pdf_pages_with_headings(tmp_path):
    pdf_path = tmp_path / "paper.pdf"
    _make_pdf(pdf_path, [("1 Introduction", "Transformers use attention. " * 30),
                         ("2 Method", "We propose a model. " * 30)])
    result = extract_file(str(pdf_path), "pdf", ".pdf", tmp_path / "figures")
    assert result.page_count == 2
    assert [page.page_number for page in result.pages] == [1, 2]
    assert "Introduction" in result.pages[0].text
    assert not result.pages[0].is_ocr


def test_crops_figure_with_caption_and_label(tmp_path):
    pdf_path = tmp_path / "chart.pdf"
    _make_pdf_with_chart(pdf_path)
    result = extract_file(str(pdf_path), "pdf", ".pdf", tmp_path / "figures")

    assert len(result.figures) == 1
    figure = result.figures[0]
    assert figure.label == "Figure 1"
    assert figure.caption.startswith("Figure 1: Accuracy")
    assert (tmp_path / "figures").exists() and figure.image_path.endswith(".png")
    # Loose labels inside the chart are not left in the body text
    assert "<!-- Start of picture text -->" not in result.pages[0].text


def test_malformed_pdf_gives_safe_error(tmp_path):
    bad_pdf = tmp_path / "broken.pdf"
    bad_pdf.write_bytes(b"%PDF-1.7 this is not really a pdf")
    with pytest.raises(ExtractionError) as error_info:
        extract_file(str(bad_pdf), "pdf", ".pdf", tmp_path / "figures")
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


def test_figure_references_found_but_caption_excluded():
    caption = "Figure 2: Encoder architecture."
    pages = [ExtractedPage(1, f"The encoder is shown in Fig. 2. Unrelated sentence.\n\n{caption}")]
    assert find_figure_references(pages, "Figure 2", caption) == ["The encoder is shown in Fig. 2."]


def test_figure_chunk_contains_caption_description_and_type():
    chunk = build_figure_chunk(0, 4, "Table 1", "Table 1: Results.", "table",
                               "Compares F1 across models.", [], "4 Experiments")
    assert chunk.chunk_type == "table" and chunk.figure_index == 0
    assert "Caption: Table 1: Results." in chunk.content
    assert "Model-generated description:" in chunk.content


# ---------- pipeline wiring (Gemini and database replaced by fakes) ----------

def _fake_status_recorder(statuses):
    return lambda paper_id, status, message=None: statuses.append((status, message))


def test_ingest_pdf_with_figure_saves_text_and_figure_chunks(tmp_path, monkeypatch):
    from app import database, gemini_service, ingestion

    pdf_path = tmp_path / "chart.pdf"
    _make_pdf_with_chart(pdf_path)
    monkeypatch.setattr(config, "FIGURE_DIR", tmp_path / "figures")

    saved, statuses = {}, []
    monkeypatch.setattr(gemini_service, "embed_documents",
                        lambda texts: [[0.1] * config.EMBEDDING_DIMENSIONS for _ in texts])
    monkeypatch.setattr(gemini_service, "describe_figure",
                        lambda image_bytes, caption: {"kind": "chart", "description": "Bar chart of accuracy."})
    monkeypatch.setattr(database, "update_paper_status", _fake_status_recorder(statuses))
    monkeypatch.setattr(database, "is_paper_processing", lambda _paper_id: True)
    monkeypatch.setattr(database, "save_paper_content",
                        lambda paper_id, page_count, figures, chunks, embeddings: saved.update(
                            figures=figures, chunks=chunks, embeddings=embeddings, page_count=page_count))

    ingestion.ingest_file("paper-1", str(pdf_path), "pdf")

    assert statuses == [("processing", None)]
    assert saved["page_count"] == 1
    assert len(saved["embeddings"]) == len(saved["chunks"])
    assert [figure["label"] for figure in saved["figures"]] == ["Figure 1"]

    figure_chunks = [chunk for chunk in saved["chunks"] if chunk.chunk_type == "figure"]
    assert len(figure_chunks) == 1
    assert "Bar chart of accuracy." in figure_chunks[0].content
    assert "As shown in Figure 1" in figure_chunks[0].content  # linked to the paper's own text
    assert figure_chunks[0].section == "3 Results"


def test_ingest_failure_is_recorded_without_internal_details(tmp_path, monkeypatch):
    from app import database, gemini_service, ingestion

    text_file = tmp_path / "notes.txt"
    text_file.write_text("Some content.")
    statuses = []

    def failing_embed(texts):
        raise RuntimeError(f"secret internal detail at {tmp_path}")

    monkeypatch.setattr(gemini_service, "embed_documents", failing_embed)
    monkeypatch.setattr(database, "update_paper_status", _fake_status_recorder(statuses))
    monkeypatch.setattr(database, "is_paper_processing", lambda _paper_id: True)

    ingestion.ingest_file("paper-2", str(text_file), "text")

    final_status, message = statuses[-1]
    assert final_status == "failed"
    assert "secret" not in message and str(tmp_path) not in message


def test_ingest_stops_and_cleans_files_when_paper_was_cancelled(tmp_path, monkeypatch):
    from app import database, ingestion

    statuses, cleaned = [], []
    monkeypatch.setattr(database, "update_paper_status", _fake_status_recorder(statuses))
    monkeypatch.setattr(database, "is_paper_processing", lambda _paper_id: False)
    monkeypatch.setattr(
        ingestion,
        "remove_paper_files",
        lambda paper_id, stored_path: cleaned.append((paper_id, stored_path)) or [],
    )
    monkeypatch.setattr(
        ingestion,
        "extract_file",
        lambda *_args: pytest.fail("Cancelled paper should not be extracted"),
    )

    ingestion.ingest_file("paper-3", str(tmp_path / "paper.pdf"), "pdf")

    assert statuses == [("processing", None)]
    assert cleaned == [("paper-3", str(tmp_path / "paper.pdf"))]
