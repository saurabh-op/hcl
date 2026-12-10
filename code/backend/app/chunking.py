"""Section-aware chunking of extracted pages.

Rules:
- A chunk never crosses a section heading.
- Paragraphs are kept whole (so markdown tables keep their line breaks);
  only a paragraph longer than the chunk size is split by words.
- A chunk holds about CHUNK_SIZE_WORDS words. When a section continues into
  the next chunk, that chunk starts with the last CHUNK_OVERLAP_WORDS words
  of the previous one, so context is not lost at the boundary.
- Each chunk records its section and the pages it spans.
"""

import re
from dataclasses import dataclass

from app import config
from app.extraction import ExtractedPage

HEADING_PATTERN = re.compile(r"^#{1,6}\s+(.*)$")


@dataclass
class Chunk:
    content: str
    section: str
    page_start: int
    page_end: int
    is_ocr: bool = False
    chunk_type: str = "text"           # text | figure | table
    figure_index: int | None = None    # index into the paper's figure list (figure/table chunks)


@dataclass
class _Paragraph:
    text: str
    page_number: int
    section: str
    is_ocr: bool

    @property
    def word_count(self) -> int:
        return len(self.text.split())


def _clean_heading(raw_heading: str) -> str:
    """Remove markdown emphasis such as **bold** from a heading."""
    return raw_heading.replace("**", "").strip()


def _split_into_paragraphs(pages: list[ExtractedPage]) -> list[_Paragraph]:
    """Split page text into paragraphs, tagging each with its page and current section."""
    paragraphs = []
    current_section = ""
    for page in pages:
        for block in re.split(r"\n\s*\n", page.text):
            lines = block.strip().splitlines()
            if not lines:
                continue
            heading_match = HEADING_PATTERN.match(lines[0])
            if heading_match:
                current_section = _clean_heading(heading_match.group(1))
                lines = lines[1:]  # text under the heading in the same block is still content
            text = "\n".join(lines).strip()
            if text:
                paragraphs.append(_Paragraph(text, page.page_number, current_section, page.is_ocr))
    return paragraphs


def _split_long_paragraph(paragraph: _Paragraph, max_words: int) -> list[_Paragraph]:
    """Split a paragraph longer than max_words into word windows."""
    words = paragraph.text.split()
    if len(words) <= max_words:
        return [paragraph]
    return [
        _Paragraph(" ".join(words[start:start + max_words]), paragraph.page_number,
                   paragraph.section, paragraph.is_ocr)
        for start in range(0, len(words), max_words)
    ]


def _build_chunk(parts: list[_Paragraph]) -> Chunk:
    return Chunk(
        content="\n\n".join(part.text for part in parts),
        section=parts[0].section,
        page_start=min(part.page_number for part in parts),
        page_end=max(part.page_number for part in parts),
        is_ocr=any(part.is_ocr for part in parts),
    )


def _overlap_tail(parts: list[_Paragraph], overlap_words: int) -> _Paragraph:
    """The last overlap_words words of a chunk, used to start the next chunk."""
    words = " ".join(part.text for part in parts).split()
    last = parts[-1]
    return _Paragraph(" ".join(words[-overlap_words:]), last.page_number, last.section, last.is_ocr)


def chunk_pages(pages: list[ExtractedPage]) -> list[Chunk]:
    """Turn extracted pages into section-aware, size-limited chunks."""
    size = config.CHUNK_SIZE_WORDS
    overlap = config.CHUNK_OVERLAP_WORDS

    chunks: list[Chunk] = []
    parts: list[_Paragraph] = []
    word_count = 0

    for paragraph in _split_into_paragraphs(pages):
        # Long paragraphs are split so that overlap + piece still fits in one chunk
        for piece in _split_long_paragraph(paragraph, size - overlap):
            section_changed = bool(parts) and piece.section != parts[0].section
            too_big = word_count + piece.word_count > size

            if parts and (section_changed or too_big):
                chunks.append(_build_chunk(parts))
                if section_changed:
                    parts, word_count = [], 0
                else:
                    tail = _overlap_tail(parts, overlap)
                    parts, word_count = [tail], tail.word_count

            parts.append(piece)
            word_count += piece.word_count

    if parts:
        chunks.append(_build_chunk(parts))
    return chunks


# ---------------------------------------------------------------------------
# Figure chunks
# ---------------------------------------------------------------------------

MAX_REFERENCE_SENTENCES = 3


def find_figure_references(pages: list[ExtractedPage], label: str, caption: str) -> list[str]:
    """Sentences in the paper body that mention the figure label (e.g. 'As shown in Figure 2 ...')."""
    match = re.match(r"(Figure|Table) (\d+)$", label)
    if not match:
        return []  # unnumbered figure: nothing reliable to search for
    kind, number = match.groups()
    # "Figure 2" may also be written "Fig. 2" / "Fig 2"
    name_pattern = r"(?:Figure|Fig\.?)" if kind == "Figure" else "Table"
    mention = re.compile(rf"\b{name_pattern}\s*{number}\b", re.IGNORECASE)

    references = []
    for page in pages:
        # Split into sentences, but not after "Fig." (as in "Fig. 2")
        for sentence in re.split(r"(?<!\bFig\.)(?<=[.!?])\s+", " ".join(page.text.split())):
            # The caption itself is not a reference
            if mention.search(sentence) and sentence[:60] not in caption:
                references.append(sentence.strip())
                if len(references) == MAX_REFERENCE_SENTENCES:
                    return references
    return references


def section_for_page(text_chunks: list[Chunk], page_number: int) -> str:
    """Section of the last text chunk that covers the page (used to place figures in a section)."""
    section = ""
    for chunk in text_chunks:
        if chunk.page_start <= page_number:
            section = chunk.section
    return section


def build_figure_chunk(figure_index: int, page_number: int, label: str, caption: str,
                       kind: str, description: str, references: list[str], section: str) -> Chunk:
    """One searchable chunk per figure: caption + model description + paper sentences about it."""
    lines = [f"{label} (page {page_number}, {kind})"]
    if caption:
        lines.append(f"Caption: {caption}")
    if description:
        lines.append(f"Model-generated description: {description}")
    if references:
        lines.append("Referenced in the paper: " + " ".join(references))
    return Chunk(
        content="\n".join(lines),
        section=section,
        page_start=page_number,
        page_end=page_number,
        chunk_type="table" if kind == "table" else "figure",
        figure_index=figure_index,
    )
