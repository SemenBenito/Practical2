"""Read PDF and DOCX files into chunks with source locations."""

from dataclasses import dataclass
from pathlib import Path
import re

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader


WINDOW_WORDS = 90
OVERLAP_WORDS = 15
PARSERS = {".pdf", ".docx"}


@dataclass(frozen=True)
class Fragment:
    source: str
    locator: str
    number: int
    text: str


def pdf_sections(path):
    for number, page in enumerate(PdfReader(path).pages, 1):
        yield f"с. {number}", page.extract_text() or ""


def docx_sections(path):
    title = "Начало документа"
    lines = []
    for block in Document(path).iter_inner_content():
        if isinstance(block, Paragraph):
            text = block.text.strip()
            if not text or block.style.name in {"Title", "Subtitle"}:
                continue
            if block.style.name.startswith("Heading"):
                if lines:
                    yield title, " ".join(lines)
                title = text
                lines = []
            else:
                lines.append(text)
        elif isinstance(block, Table):
            lines.extend(" | ".join(cell.text.strip() for cell in row.cells) for row in block.rows)
    if lines:
        yield title, " ".join(lines)


def split_section(text):
    words = re.findall(r"\S+", text)
    step = WINDOW_WORDS - OVERLAP_WORDS
    for start in range(0, len(words), step):
        end = start + WINDOW_WORDS
        yield " ".join(words[start:end])
        if end >= len(words):
            break


def read_fragments(directory: Path):
    files = [path for path in sorted(directory.rglob("*")) if path.is_file() and path.suffix.lower() in PARSERS]
    if not files:
        raise ValueError(f"В {directory} нет документов PDF или DOCX.")
    result = []
    for path in files:
        source = path.relative_to(directory).as_posix()
        extract = pdf_sections if path.suffix.lower() == ".pdf" else docx_sections
        fragments = []
        try:
            for locator, body in extract(path):
                if not body.strip():
                    continue
                # The PDF page title is already present in the extracted text.
                text = body if path.suffix.lower() == ".pdf" else f"{locator}. {body}"
                for number, chunk in enumerate(split_section(text), 1):
                    fragments.append(Fragment(source, locator, number, chunk))
        except Exception as error:
            raise ValueError(f"Ошибка чтения {source}: {error}") from error
        if not fragments:
            raise ValueError(f"Из {source} не извлечён текст. Проверь текстовый слой или распознай скан.")
        result.extend(fragments)
    return result
