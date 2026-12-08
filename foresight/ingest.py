"""Document extraction and chunking (inputs 5.2-5.5)."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import zipfile
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path

from .imagefeatures import IMAGE_EXTS

TEXT_EXTS = {".txt", ".md", ".markdown", ".rst", ".tex", ".py", ".log"}
DATA_EXTS = {".csv", ".tsv", ".json", ".jsonl", ".xlsx"}
DOC_EXTS = {".pdf", ".docx", ".html", ".htm", ".pptx"} | TEXT_EXTS
SUPPORTED = DOC_EXTS | DATA_EXTS | IMAGE_EXTS


@dataclass
class Document:
    path: str
    kind: str  # "document" | "data" | "image"
    text: str = ""
    pages: list[tuple[str, str]] = field(default_factory=list)  # (locator, text)
    meta: dict = field(default_factory=dict)

    @property
    def id(self) -> str:
        return hashlib.sha1(self.path.encode()).hexdigest()[:12]

    @property
    def name(self) -> str:
        return Path(self.path).name


@dataclass
class Chunk:
    doc_id: str
    source: str
    locator: str
    text: str

    @property
    def id(self) -> str:
        return hashlib.sha1(f"{self.doc_id}:{self.locator}:{self.text[:64]}".encode()).hexdigest()[:16]


def classify(path: Path) -> str | None:
    ext = path.suffix.lower()
    if ext in IMAGE_EXTS:
        return "image"
    if ext in DATA_EXTS:
        return "data"
    if ext in DOC_EXTS:
        return "document"
    return None


def discover(paths: list[str | Path]) -> list[Path]:
    """Expand files and research folders into a sorted list of supported files."""
    out: list[Path] = []
    for p in map(Path, paths):
        p = p.expanduser()
        if p.is_dir():
            out += sorted(f for f in p.rglob("*") if f.is_file() and classify(f)
                          and not any(part.startswith(".") for part in f.relative_to(p).parts))
        elif p.is_file():
            out.append(p)
        else:
            raise FileNotFoundError(p)
    seen, uniq = set(), []
    for f in out:
        r = f.resolve()
        if r not in seen:
            seen.add(r)
            uniq.append(r)
    return uniq


# --- extractors --------------------------------------------------------------

def _pdf(path: Path) -> list[tuple[str, str]]:
    from pypdf import PdfReader
    reader = PdfReader(str(path))
    return [(f"p.{i + 1}", page.extract_text() or "") for i, page in enumerate(reader.pages)]


def _docx(path: Path) -> list[tuple[str, str]]:
    import docx
    d = docx.Document(str(path))
    parts = [p.text for p in d.paragraphs if p.text.strip()]
    for ti, table in enumerate(d.tables):
        rows = [" | ".join(c.text.strip() for c in r.cells) for r in table.rows]
        parts.append(f"[Table {ti + 1}]\n" + "\n".join(rows))
    return [("body", "\n".join(parts))]


class _HTMLText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts, self._skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript"):
            self._skip += 1
        elif tag in ("p", "br", "div", "li", "h1", "h2", "h3", "h4", "tr"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript"):
            self._skip = max(0, self._skip - 1)

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    p = _HTMLText()
    p.feed(html)
    return re.sub(r"\n\s*\n+", "\n\n", re.sub(r"[ \t]+", " ", "".join(p.parts))).strip()


def _xml_text(xml: bytes) -> str:
    return " ".join(t.decode("utf8", "replace") for t in re.findall(rb"<a:t>([^<]*)</a:t>", xml))


def _pptx(path: Path) -> list[tuple[str, str]]:
    with zipfile.ZipFile(path) as z:
        slides = sorted((n for n in z.namelist() if re.match(r"ppt/slides/slide\d+\.xml$", n)),
                        key=lambda n: int(re.findall(r"\d+", n)[-1]))
        return [(f"slide {i + 1}", _xml_text(z.read(n))) for i, n in enumerate(slides)]


def read_table(path: Path, max_rows: int = 100_000) -> tuple[list[str], list[list[str]]]:
    """Return (header, rows) for CSV/TSV/JSON(L)/XLSX tabular files."""
    ext = path.suffix.lower()
    if ext in (".csv", ".tsv"):
        text = path.read_text(errors="replace")
        dialect = csv.excel_tab if ext == ".tsv" else csv.Sniffer().sniff(text[:4096], ",;\t|") \
            if text.strip() else csv.excel
        rows = list(csv.reader(io.StringIO(text), dialect))
        return (rows[0], rows[1:max_rows + 1]) if rows else ([], [])
    if ext in (".json", ".jsonl"):
        txt = path.read_text(errors="replace")
        data = [json.loads(l) for l in txt.splitlines() if l.strip()] if ext == ".jsonl" else json.loads(txt)
        if isinstance(data, dict):
            data = next((v for v in data.values() if isinstance(v, list)), [data])
        if data and all(isinstance(r, dict) for r in data):
            header = list(dict.fromkeys(k for r in data for k in r))
            return header, [[str(r.get(k, "")) for k in header] for r in data[:max_rows]]
        return ["value"], [[json.dumps(r)] for r in data[:max_rows]]
    if ext == ".xlsx":
        return _xlsx(path, max_rows)
    raise ValueError(f"not a table: {path}")


def _xlsx(path: Path, max_rows: int):
    with zipfile.ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            for si in re.findall(rb"<si>(.*?)</si>", z.read("xl/sharedStrings.xml"), re.S):
                shared.append("".join(t.decode() for t in re.findall(rb"<t[^>]*>([^<]*)</t>", si)))
        sheet = z.read("xl/worksheets/sheet1.xml")
    rows = []
    for row in re.findall(rb"<row[^>]*>(.*?)</row>", sheet, re.S)[: max_rows + 1]:
        vals = []
        for attrs, body in re.findall(rb"<c([^>]*)>(.*?)</c>", row, re.S):
            v = re.search(rb"<v>([^<]*)</v>", body)
            val = v.group(1).decode() if v else ""
            if b't="s"' in attrs and val:
                val = shared[int(val)]
            vals.append(val)
        rows.append(vals)
    return (rows[0], rows[1:]) if rows else ([], [])


def table_preview(header: list[str], rows: list[list[str]], n: int = 15) -> str:
    lines = [" | ".join(header)] + [" | ".join(r) for r in rows[:n]]
    more = f"\n… ({len(rows)} rows total)" if len(rows) > n else ""
    return "\n".join(lines) + more


def extract(path: str | Path) -> Document:
    path = Path(path)
    kind = classify(path)
    ext = path.suffix.lower()
    if kind is None:
        raise ValueError(f"unsupported file type: {path}")
    if kind == "image":
        return Document(str(path), "image", meta={"bytes": path.stat().st_size})
    if kind == "data":
        header, rows = read_table(path)
        text = f"Table from {path.name} with columns: {', '.join(header)}\n" + table_preview(header, rows)
        return Document(str(path), "data", text=text, pages=[("table", text)],
                        meta={"columns": header, "rows": len(rows)})
    if ext == ".pdf":
        pages = _pdf(path)
    elif ext == ".docx":
        pages = _docx(path)
    elif ext == ".pptx":
        pages = _pptx(path)
    elif ext in (".html", ".htm"):
        pages = [("body", html_to_text(path.read_text(errors="replace")))]
    else:
        pages = [("body", path.read_text(errors="replace"))]
    text = "\n\n".join(t for _, t in pages)
    return Document(str(path), "document", text=text, pages=pages,
                    meta={"pages": len(pages), "chars": len(text)})


def chunk_document(doc: Document, size: int = 900, overlap: int = 150) -> list[Chunk]:
    """Paragraph-aware sliding-window chunking that keeps page locators."""
    chunks = []
    for locator, text in doc.pages:
        text = re.sub(r"[ \t]+", " ", text).strip()
        if not text:
            continue
        paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        buf = ""
        for para in paras:
            while len(para) > size:  # split very long paragraphs on sentence-ish boundaries
                cut = para.rfind(". ", 0, size)
                cut = cut + 1 if cut > size // 2 else size
                piece, para = para[:cut], para[max(0, cut - overlap):]
                if buf:
                    chunks.append(Chunk(doc.id, doc.path, locator, buf))
                    buf = ""
                chunks.append(Chunk(doc.id, doc.path, locator, piece.strip()))
            if len(buf) + len(para) + 2 > size and buf:
                chunks.append(Chunk(doc.id, doc.path, locator, buf))
                buf = buf[-overlap:] + "\n\n" + para if overlap else para
            else:
                buf = f"{buf}\n\n{para}" if buf else para
        if buf.strip():
            chunks.append(Chunk(doc.id, doc.path, locator, buf.strip()))
    return chunks
