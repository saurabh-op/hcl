"""Extract page-level text and figures from PDFs, images and text files.

Every extractor returns an ExtractionResult so the rest of the pipeline
can treat all file types the same way.
"""

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf
import pymupdf4llm

from app import config, gemini_service
from app.file_validation import IMAGE_MIME_TYPES

logger = logging.getLogger(__name__)

# Placeholder lines pymupdf4llm writes where it skipped an image
IMAGE_PLACEHOLDER_PATTERN = re.compile(r"^\*\*==>.*<==\*\*\s*$", re.MULTILINE)
# Loose labels pymupdf4llm extracts from inside a figure (e.g. axis ticks); figures get their own chunk instead
PICTURE_TEXT_PATTERN = re.compile(r"<!-- Start of picture text -->.*?<!-- End of picture text -->", re.DOTALL)
FIGURE_LABEL_PATTERN = re.compile(r"^\s*(Figure|Fig\.?|Table)\s*(\d+)", re.IGNORECASE)

# A caption further than this (in PDF points) from a figure is not considered its caption
MAX_CAPTION_DISTANCE_PT = 80


@dataclass
class ExtractedPage:
    page_number: int  # 1-based
    text: str         # markdown text (headings start with '#')
    is_ocr: bool = False


@dataclass
class ExtractedFigure:
    page_number: int
    label: str        # "Figure 1", "Table 2", or "Figure on page 3" when no caption number exists
    caption: str
    image_path: str   # cropped PNG on disk


@dataclass
class ExtractionResult:
    pages: list[ExtractedPage]
    page_count: int
    figures: list[ExtractedFigure] = field(default_factory=list)


class ExtractionError(Exception):
    """Raised when a file cannot be read. The message is safe to show to users."""


def extract_file(file_path: str, file_type: str, extension: str, figure_dir: Path) -> ExtractionResult:
    """Dispatch to the extractor for the given file type. Figures are saved into figure_dir."""
    if file_type == "pdf":
        return _extract_pdf(file_path, figure_dir)
    if file_type == "image":
        return _extract_image(file_path, IMAGE_MIME_TYPES[extension])
    if file_type == "text":
        return _extract_text_file(file_path)
    raise ExtractionError("Unsupported file type.")


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------

def _extract_pdf(file_path: str, figure_dir: Path) -> ExtractionResult:
    """Layout-aware markdown per page, OCR for scanned pages, and cropped figures."""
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

        # pymupdf4llm handles multi-column reading order, headings and tables, and
        # classifies page regions (text, table, picture, caption) with coordinates.
        # Its own OCR is disabled because scanned pages are sent to Gemini below.
        markdown_pages = pymupdf4llm.to_markdown(
            document, page_chunks=True, use_ocr=False, header=False, footer=False
        )

        pages: list[ExtractedPage] = []
        figures: list[ExtractedFigure] = []
        for page_index, markdown_page in enumerate(markdown_pages):
            page = document[page_index]
            page_number = page_index + 1

            page_text = _clean_page_text(markdown_page["text"])
            extracted = _page_text_or_ocr(page, page_number, page_text)
            if extracted:
                pages.append(extracted)

            if len(figures) < config.MAX_FIGURES_PER_PAPER:
                boxes = markdown_page.get("page_boxes", [])
                figures.extend(_crop_figures(page, page_number, boxes, figure_dir))

        return ExtractionResult(pages, document.page_count, figures[:config.MAX_FIGURES_PER_PAPER])


def _clean_page_text(markdown_text: str) -> str:
    text = IMAGE_PLACEHOLDER_PATTERN.sub("", markdown_text)
    text = PICTURE_TEXT_PATTERN.sub("", text)
    return text.strip()


def _page_text_or_ocr(page: pymupdf.Page, page_number: int, page_text: str) -> ExtractedPage | None:
    """Use extracted text when there is enough of it; otherwise OCR the rendered page."""
    if len(page_text) >= config.OCR_MIN_CHARS_PER_PAGE:
        return ExtractedPage(page_number, page_text)

    ocr_text = _ocr_pdf_page(page, page_number)
    if ocr_text:
        return ExtractedPage(page_number, ocr_text, is_ocr=True)
    if page_text:
        return ExtractedPage(page_number, page_text)
    return None  # no readable text at all; the page is skipped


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


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _crop_figures(page: pymupdf.Page, page_number: int, boxes: list[dict], figure_dir: Path) -> list[ExtractedFigure]:
    """Save each figure on the page as a PNG together with its caption.

    The layout engine often splits one figure into several 'picture' regions
    (sub-figures, separate bars of a chart). Regions that share a caption are
    merged into one figure; regions without a caption are merged when close together.
    """
    caption_rects = [pymupdf.Rect(box["bbox"]) for box in boxes if box.get("class") == "caption"]
    picture_rects = [pymupdf.Rect(box["bbox"]) for box in boxes if box.get("class") == "picture"]

    figures = []
    for figure_rect, caption_rect in _group_pictures(picture_rects, caption_rects):
        if figure_rect.width < config.MIN_FIGURE_SIZE_PT or figure_rect.height < config.MIN_FIGURE_SIZE_PT:
            continue  # icons, logos, decorations

        caption = ""
        if caption_rect is not None:
            caption = " ".join(page.get_text("text", clip=caption_rect).split())
        label = _figure_label(caption, page_number)

        figure_dir.mkdir(parents=True, exist_ok=True)
        image_path = figure_dir / f"page{page_number}_fig{len(figures) + 1}.png"
        try:
            # Small padding so axis labels on the edge are not cut off
            clip = (figure_rect + (-4, -4, 4, 4)) & page.rect
            page.get_pixmap(dpi=config.FIGURE_RENDER_DPI, clip=clip).save(str(image_path))
        except Exception as error:
            logger.warning("Could not crop figure on page %s: %s", page_number, error)
            continue

        figures.append(ExtractedFigure(page_number, label, caption, str(image_path)))
    return figures


def _group_pictures(picture_rects: list[pymupdf.Rect], caption_rects: list[pymupdf.Rect]):
    """Return (merged figure rect, caption rect or None) pairs."""
    by_caption: dict[int, pymupdf.Rect] = {}
    uncaptioned: list[pymupdf.Rect] = []

    for rect in picture_rects:
        caption_index = _nearest_caption_index(rect, caption_rects)
        if caption_index is None:
            uncaptioned.append(rect)
        elif caption_index in by_caption:
            by_caption[caption_index] |= rect   # union with the other parts of this figure
        else:
            by_caption[caption_index] = pymupdf.Rect(rect)

    groups = [(rect, caption_rects[index]) for index, rect in by_caption.items()]
    groups += [(rect, None) for rect in _merge_nearby(uncaptioned)]
    return groups


def _nearest_caption_index(figure_rect: pymupdf.Rect, caption_rects: list[pymupdf.Rect]) -> int | None:
    """Index of the caption closest above or below the figure (same column), or None."""
    best_index, best_distance = None, MAX_CAPTION_DISTANCE_PT
    for index, caption_rect in enumerate(caption_rects):
        # Must overlap horizontally, so a caption in the other column is not picked
        if caption_rect.x1 < figure_rect.x0 or caption_rect.x0 > figure_rect.x1:
            continue
        if caption_rect.y0 >= figure_rect.y1:      # caption below the figure
            distance = caption_rect.y0 - figure_rect.y1
        elif caption_rect.y1 <= figure_rect.y0:    # caption above the figure
            distance = figure_rect.y0 - caption_rect.y1
        else:
            distance = 0                            # overlapping
        if distance <= best_distance:
            best_index, best_distance = index, distance
    return best_index


def _merge_nearby(rects: list[pymupdf.Rect], gap: float = 30) -> list[pymupdf.Rect]:
    """Merge rectangles that are within `gap` points of each other."""
    merged: list[pymupdf.Rect] = []
    for rect in rects:
        rect = pymupdf.Rect(rect)
        changed = True
        while changed:  # absorbing one rect can bring another within reach
            changed = False
            for other in merged:
                if (rect + (-gap, -gap, gap, gap)).intersects(other):
                    rect |= other
                    merged.remove(other)
                    changed = True
                    break
        merged.append(rect)
    return merged


def _figure_label(caption: str, page_number: int) -> str:
    """'Figure 3' / 'Table 2' from the caption; falls back to the page number."""
    match = FIGURE_LABEL_PATTERN.match(caption)
    if not match:
        return f"Figure on page {page_number}"
    kind = "Table" if match.group(1).lower() == "table" else "Figure"
    return f"{kind} {match.group(2)}"


# ---------------------------------------------------------------------------
# Images and text files
# ---------------------------------------------------------------------------

def _extract_image(file_path: str, mime_type: str) -> ExtractionResult:
    """Treat an uploaded image as a single scanned page."""
    with open(file_path, "rb") as image_file:
        image_bytes = image_file.read()
    text = gemini_service.ocr_image(image_bytes, mime_type)
    if not text:
        raise ExtractionError("No readable text was found in the image.")
    return ExtractionResult([ExtractedPage(page_number=1, text=text, is_ocr=True)], page_count=1)


def _extract_text_file(file_path: str) -> ExtractionResult:
    """Plain text / markdown files are one logical page."""
    with open(file_path, "r", encoding="utf-8") as text_file:
        text = text_file.read().strip()
    if not text:
        raise ExtractionError("The text file is empty.")
    return ExtractionResult([ExtractedPage(page_number=1, text=text)], page_count=1)
