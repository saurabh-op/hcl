"""Extract page-level text from PDFs, images and text files.

Every extractor returns a list of ExtractedPage objects so the chunker
can treat all file types the same way.
"""

import logging
import re
from dataclasses import dataclass

import pymupdf
import pymupdf4llm

from app import config, gemini_service
from app.file_validation import IMAGE_MIME_TYPES

logger = logging.getLogger(__name__)

# Placeholder lines pymupdf4llm writes where it skipped an image
IMAGE_PLACEHOLDER_PATTERN = re.compile(r"^\*\*==>.*<==\*\*\s*$", re.MULTILINE)


@dataclass
class ExtractedPage:
    page_number: int  # 1-based
    text: str         # markdown text (headings start with '#')
    is_ocr: bool = False


class ExtractionError(Exception):
    """Raised when a file cannot be read. The message is safe to show to users."""


def extract_pages(file_path: str, file_type: str, extension: str) -> list[ExtractedPage]:
    """Dispatch to the extractor for the given file type."""
    if file_type == "pdf":
        return _extract_pdf(file_path)
    if file_type == "image":
        return _extract_image(file_path, IMAGE_MIME_TYPES[extension])
    if file_type == "text":
        return _extract_text_file(file_path)
    raise ExtractionError("Unsupported file type.")


def _extract_pdf(file_path: str) -> list[ExtractedPage]:
    """Extract layout-aware markdown per page; send near-empty pages to OCR."""
    try:
        document = pymupdf.open(file_path)
    except Exception as error:
        logger.warning("Could not open PDF %s: %s", file_path, error)
        raise ExtractionError("The PDF is damaged or cannot be opened.") from error

    with document:
        if document.needs_pass:
            raise ExtractionError("Password-protected PDFs are not supported.")
        if document.page_count > config.MAX_PDF_PAGES:
            raise ExtractionError(f"PDF has more than {config.MAX_PDF_PAGES} pages.")

        # pymupdf4llm handles multi-column reading order, headings and tables.
        # Its own OCR is disabled because scanned pages are sent to Gemini below.
        markdown_pages = pymupdf4llm.to_markdown(
            document, page_chunks=True, use_ocr=False, header=False, footer=False
        )

        pages = []
        for page_index, markdown_page in enumerate(markdown_pages):
            page_number = page_index + 1
            text = IMAGE_PLACEHOLDER_PATTERN.sub("", markdown_page["text"]).strip()

            if len(text) >= config.OCR_MIN_CHARS_PER_PAGE:
                pages.append(ExtractedPage(page_number, text))
                continue

            ocr_text = _ocr_pdf_page(document[page_index], page_number)
            if ocr_text:
                pages.append(ExtractedPage(page_number, ocr_text, is_ocr=True))
            elif text:
                pages.append(ExtractedPage(page_number, text))
            # else: page has no readable text at all, so it is skipped

    return pages


def _ocr_pdf_page(page: pymupdf.Page, page_number: int) -> str:
    """Render a PDF page to PNG and transcribe it with Gemini. Returns '' if OCR fails."""
    try:
        pixmap = page.get_pixmap(dpi=150)
        return gemini_service.ocr_image(pixmap.tobytes("png"), "image/png")
    except gemini_service.GeminiConfigError:
        raise
    except Exception as error:
        # One unreadable page should not fail the whole paper
        logger.warning("OCR failed for page %s: %s", page_number, error)
        return ""


def _extract_image(file_path: str, mime_type: str) -> list[ExtractedPage]:
    """Treat an uploaded image as a single scanned page."""
    with open(file_path, "rb") as image_file:
        image_bytes = image_file.read()
    text = gemini_service.ocr_image(image_bytes, mime_type)
    if not text:
        raise ExtractionError("No readable text was found in the image.")
    return [ExtractedPage(page_number=1, text=text, is_ocr=True)]


def _extract_text_file(file_path: str) -> list[ExtractedPage]:
    """Plain text / markdown files are one logical page."""
    with open(file_path, "r", encoding="utf-8") as text_file:
        text = text_file.read().strip()
    if not text:
        raise ExtractionError("The text file is empty.")
    return [ExtractedPage(page_number=1, text=text)]
