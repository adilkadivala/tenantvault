"""Parse PDF / Markdown / HTML / text into plain text plus page and section maps."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

from bs4 import BeautifulSoup

ALLOWED_EXTENSIONS = {".pdf": "pdf", ".md": "markdown", ".markdown": "markdown", ".html": "html",
                      ".htm": "html", ".txt": "text"}


class ParseError(ValueError):
    pass


@dataclass
class ParsedDoc:
    text: str
    kind: str
    # (start_offset, page_number) sorted by offset; empty for non-PDF
    page_starts: list[tuple[int, int]] = field(default_factory=list)
    # (start_offset, heading text) sorted by offset
    section_starts: list[tuple[int, str]] = field(default_factory=list)

    def page_at(self, offset: int) -> int | None:
        page = None
        for start, p in self.page_starts:
            if start > offset:
                break
            page = p
        return page

    def section_at(self, offset: int) -> str | None:
        sec = None
        for start, s in self.section_starts:
            if start > offset:
                break
            sec = s
        return sec


def kind_for(filename: str) -> str:
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        raise ParseError(f"unsupported file type {ext or '(none)'}; allowed: {sorted(ALLOWED_EXTENSIONS)}")
    return ALLOWED_EXTENSIONS[ext]


def _clean(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _markdown_sections(text: str) -> list[tuple[int, str]]:
    return [(m.start(), m.group(2).strip()) for m in re.finditer(r"^(#{1,6})\s+(.+)$", text, re.M)]


def parse(data: bytes, filename: str, max_pdf_pages: int = 60) -> ParsedDoc:
    kind = kind_for(filename)
    if kind == "pdf":
        from pypdf import PdfReader

        try:
            reader = PdfReader(io.BytesIO(data))
        except Exception as e:  # pypdf raises many types
            raise ParseError(f"could not read PDF: {e}") from e
        if len(reader.pages) > max_pdf_pages:
            raise ParseError(f"PDF has {len(reader.pages)} pages; limit is {max_pdf_pages}")
        parts, page_starts, offset = [], [], 0
        for i, page in enumerate(reader.pages, start=1):
            t = _clean(page.extract_text() or "")
            if not t:
                continue
            page_starts.append((offset, i))
            parts.append(t)
            offset += len(t) + 2
        text = "\n\n".join(parts)
        if not text.strip():
            raise ParseError("PDF has no extractable text (scanned PDFs need OCR, not supported)")
        return ParsedDoc(text=text, kind=kind, page_starts=page_starts)

    raw = data.decode("utf-8", errors="replace")
    if kind == "html":
        soup = BeautifulSoup(raw, "html.parser")
        for tag in soup(["head", "script", "style", "nav", "footer", "header", "noscript"]):
            tag.decompose()
        # Turn headings into markdown headings so section tracking and chunking still work.
        for h in soup.find_all(re.compile(r"^h[1-6]$")):
            h.replace_with(f"\n\n{'#' * int(h.name[1])} {h.get_text(' ', strip=True)}\n\n")
        for li in soup.find_all("li"):
            li.insert_before("\n- ")
        text = _clean(soup.get_text("\n"))
        text = re.sub(r"(?<!\n)\n(?!\n|#|- )", " ", text)  # re-join wrapped lines inside paragraphs
        text = _clean(text)
    else:
        text = _clean(raw)
    if not text:
        raise ParseError("document is empty")
    return ParsedDoc(text=text, kind=kind, section_starts=_markdown_sections(text))
