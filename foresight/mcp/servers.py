"""Built-in MCP tool servers: research, filesystem, document, knowledge, vision, compute."""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

import httpx
import numpy as np

from .. import ingest
from .. import textutil as tu
from ..imagefeatures import describe_image, ocr as tesseract_ocr
from .registry import MCPManager

UA = {"User-Agent": "foresight/0.1 (local research assistant)"}


class ToolContext:
    """What tools are allowed to touch: the agent's models, knowledge and file roots."""

    def __init__(self, manager, kb, roots: list[Path], tools_cfg: dict):
        self.manager = manager
        self.kb = kb
        self.roots = [r.resolve() for r in roots]
        self.cfg = tools_cfg
        self.reports_dir = manager.cfg.data_dir / "reports"
        self.plots_dir = manager.cfg.data_dir / "plots"
        self.sandbox_dir = manager.cfg.data_dir / "sandbox"
        for d in (self.reports_dir, self.plots_dir, self.sandbox_dir):
            d.mkdir(parents=True, exist_ok=True)

    def add_root(self, p: Path):
        p = p.resolve()
        root = p if p.is_dir() else p.parent
        if root not in self.roots:
            self.roots.append(root)

    def safe_path(self, path: str) -> Path:
        p = Path(path).expanduser().resolve()
        if not any(p == r or r in p.parents for r in self.roots):
            raise PermissionError(f"{p} is outside the allowed roots")
        return p

    def require_network(self):
        if not self.cfg.get("allow_network", True):
            raise PermissionError("network tools are disabled ([tools] allow_network = false)")


def register_builtin_servers(mcp: MCPManager, ctx: ToolContext) -> None:
    # ------------------------------------------------------------------ research
    @mcp.tool("research")
    def search(query: str, max_results: int = 5) -> list:
        """Web search (DuckDuckGo HTML). Returns title, url and snippet for each result."""
        ctx.require_network()
        r = httpx.post("https://html.duckduckgo.com/html/", data={"q": query}, headers=UA,
                       timeout=20, follow_redirects=True)
        r.raise_for_status()
        out = []
        for m in re.finditer(r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>.*?'
                             r'class="result__snippet"[^>]*>(.*?)</a>', r.text, re.S):
            url = m.group(1)
            q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query).get("uddg")
            out.append({"title": ingest.html_to_text(m.group(2)), "url": q[0] if q else url,
                        "snippet": ingest.html_to_text(m.group(3))})
            if len(out) >= max_results:
                break
        return out

    @mcp.tool("research")
    def fetch(url: str, max_chars: int = 20000) -> str:
        """Fetch a web page or text URL and return its readable text."""
        ctx.require_network()
        r = httpx.get(url, headers=UA, timeout=30, follow_redirects=True)
        r.raise_for_status()
        ctype = r.headers.get("content-type", "")
        text = ingest.html_to_text(r.text) if "html" in ctype else r.text
        return text[:max_chars]

    @mcp.tool("research")
    def search_papers(query: str, max_results: int = 5) -> list:
        """Search arXiv for papers. Returns title, authors, year, summary and URL."""
        ctx.require_network()
        terms = [w for w in re.findall(r"[A-Za-z0-9\-]+", query)
                 if w.lower() not in tu.STOPWORDS and len(w) > 2][:6]
        sq = " AND ".join(f"all:{t}" for t in terms) or f"all:{query}"
        r = httpx.get("https://export.arxiv.org/api/query", headers=UA, timeout=30,
                      params={"search_query": sq, "max_results": max_results,
                              "sortBy": "relevance"})
        r.raise_for_status()
        ns = {"a": "http://www.w3.org/2005/Atom"}
        out = []
        for e in ET.fromstring(r.text).findall("a:entry", ns):
            g = lambda tag: (e.findtext(f"a:{tag}", "", ns) or "").strip()  # noqa: E731
            out.append({"title": re.sub(r"\s+", " ", g("title")),
                        "authors": [a.findtext("a:name", "", ns) for a in e.findall("a:author", ns)],
                        "year": g("published")[:4], "url": g("id"),
                        "summary": re.sub(r"\s+", " ", g("summary"))})
        return out

    # ---------------------------------------------------------------- filesystem
    @mcp.tool("filesystem")
    def read_file(path: str, max_chars: int = 20000) -> str:
        """Read a file inside the allowed roots (documents are converted to text)."""
        p = ctx.safe_path(path)
        if ingest.classify(p) in ("document", "data"):
            return ingest.extract(p).text[:max_chars]
        return p.read_text(errors="replace")[:max_chars]

    @mcp.tool("filesystem")
    def list_directory(path: str = ".") -> list:
        """List a directory inside the allowed roots with file kinds and sizes."""
        p = ctx.safe_path(path)
        return [{"name": f.name, "type": "dir" if f.is_dir() else (ingest.classify(f) or "other"),
                 "bytes": f.stat().st_size if f.is_file() else None}
                for f in sorted(p.iterdir()) if not f.name.startswith(".")]

    @mcp.tool("filesystem")
    def save_report(filename: str, content: str) -> str:
        """Save a report (markdown/JSON/text) into the agent's reports directory."""
        name = Path(filename).name
        if not name or name.startswith("."):
            raise ValueError("invalid filename")
        out = ctx.reports_dir / name
        out.write_text(content)
        return str(out)

    # ------------------------------------------------------------------ document
    @mcp.tool("document")
    def extract_pdf(path: str, first_page: int = 1, last_page: int = 0) -> list:
        """Extract text from a PDF, page by page."""
        doc = ingest.extract(ctx.safe_path(path))
        pages = doc.pages[first_page - 1: last_page or None]
        return [{"page": loc, "text": t} for loc, t in pages]

    @mcp.tool("document")
    def extract_table(path: str, max_rows: int = 50) -> dict:
        """Read a CSV/TSV/JSON/XLSX table: header, row count and the first rows."""
        header, rows = ingest.read_table(ctx.safe_path(path))
        return {"columns": header, "row_count": len(rows), "rows": rows[:max_rows]}

    @mcp.tool("document")
    def parse_document(path: str, max_chars: int = 20000) -> dict:
        """Parse any supported document (PDF, DOCX, PPTX, HTML, MD, TXT) into text + metadata."""
        doc = ingest.extract(ctx.safe_path(path))
        return {"path": doc.path, "kind": doc.kind, "meta": doc.meta, "text": doc.text[:max_chars]}

    # ----------------------------------------------------------------- knowledge
    @mcp.tool("knowledge")
    def vector_search(query: str, k: int = 5, source: str = "") -> list:
        """Semantic search over indexed documents. Returns matching chunks with sources."""
        hits = ctx.kb.search(query, k, source or None)
        return [{"source": Path(h["source"]).name, "locator": h["locator"],
                 "score": round(h["score"], 4), "text": h["text"]} for h in hits]

    @mcp.tool("knowledge")
    def add_document(path: str) -> dict:
        """Ingest a file or folder into the knowledge base (extract, chunk, embed, index)."""
        p = ctx.safe_path(path)
        docs = ctx.kb.add_paths([p])
        return {"added": [d.name for d in docs], **ctx.kb.stats()}

    # -------------------------------------------------------------------- vision
    @mcp.tool("vision")
    def analyze_image(path: str, question: str = "Describe this image in detail.") -> dict:
        """Interpret an image (chart, diagram, figure, photo, screenshot) with the VLM."""
        p = str(ctx.safe_path(path))
        with ctx.manager.for_task("vision") as vlm:
            res = vlm.chat([{"role": "system", "content":
                             "You are a precise scientific figure and image analyst. Describe "
                             "what is shown, read axes/labels/legends, and state trends or values "
                             "only when visible."},
                            {"role": "user", "content": question}],
                           images=[p], task="vision", max_tokens=600)
        return {"path": p, "interpretation": res.text, "features": describe_image(p)}

    @mcp.tool("vision")
    def ocr(path: str) -> str:
        """Extract text from an image (tesseract if installed, otherwise the VLM)."""
        p = str(ctx.safe_path(path))
        try:
            return tesseract_ocr(p)
        except RuntimeError:
            with ctx.manager.for_task("vision") as vlm:
                return vlm.chat([{"role": "user", "content":
                                  "Transcribe all text in this image exactly."}],
                                images=[p], task="vision", max_tokens=800).text

    @mcp.tool("vision")
    def image_similarity(path: str, k: int = 5) -> list:
        """Find indexed images most similar to the given one (vision encoder embeddings)."""
        p = str(ctx.safe_path(path))
        if ctx.kb.image_index is None or not len(ctx.kb.image_index):
            return []
        return [{"source": h["source"], "score": round(h["score"], 4)}
                for h in ctx.kb.similar_images(p, k)]

    # ------------------------------------------------------------------- compute
    @mcp.tool("compute")
    def python(code: str, timeout_s: int = 30) -> dict:
        """Run Python code in an isolated subprocess (disabled unless allow_code_execution)."""
        if not ctx.cfg.get("allow_code_execution", False):
            raise PermissionError("code execution disabled ([tools] allow_code_execution = false)")
        proc = subprocess.run([sys.executable, "-I", "-c", code], cwd=ctx.sandbox_dir,
                              capture_output=True, text=True, timeout=min(timeout_s, 120))
        return {"returncode": proc.returncode, "stdout": proc.stdout[-8000:],
                "stderr": proc.stderr[-4000:]}

    @mcp.tool("compute")
    def statistics(path: str, columns: list[str] | None = None) -> dict:
        """Descriptive statistics, correlations and linear trends for numeric table columns."""
        header, rows = ingest.read_table(ctx.safe_path(path))
        return table_statistics(header, rows, columns)

    @mcp.tool("compute")
    def plotting(path: str, x: str = "", y: list[str] | None = None, kind: str = "line") -> str:
        """Plot numeric columns of a table to a PNG (kind: line, scatter, bar, hist)."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        src = ctx.safe_path(path)
        header, rows = ingest.read_table(src)
        cols = numeric_columns(header, rows)
        ys = [c for c in (y or list(cols)) if c in cols and c != x][:6]
        if not ys:
            raise ValueError("no numeric columns to plot")
        xs = cols.get(x) if x in cols else np.arange(len(rows))
        fig, ax = plt.subplots(figsize=(7, 4.2), dpi=120)
        for c in ys:
            if kind == "scatter":
                ax.scatter(xs, cols[c], label=c, s=12)
            elif kind == "bar":
                ax.bar(np.arange(len(cols[c])), cols[c], label=c, alpha=0.7)
            elif kind == "hist":
                ax.hist(cols[c][~np.isnan(cols[c])], bins=20, alpha=0.6, label=c)
            else:
                ax.plot(xs, cols[c], label=c)
        ax.set_xlabel(x or "row")
        ax.legend()
        ax.set_title(src.name)
        fig.tight_layout()
        out = ctx.plots_dir / f"{src.stem}-{kind}.png"
        fig.savefig(out)
        plt.close(fig)
        return str(out)


def numeric_columns(header: list[str], rows: list[list[str]]) -> dict[str, np.ndarray]:
    cols = {}
    for j, name in enumerate(header):
        vals, ok = [], 0
        for r in rows:
            try:
                vals.append(float(r[j]))
                ok += 1
            except (ValueError, IndexError):
                vals.append(math.nan)
        if rows and ok / len(rows) >= 0.8:
            cols[name] = np.asarray(vals, dtype=float)
    return cols


def table_statistics(header, rows, columns=None) -> dict:
    cols = numeric_columns(header, rows)
    if columns:
        cols = {k: v for k, v in cols.items() if k in columns}
    desc = {}
    for name, v in cols.items():
        v2 = v[~np.isnan(v)]
        if not len(v2):
            continue
        slope = None
        if len(v2) > 2 and np.std(v2) > 0:
            slope = float(np.polyfit(np.arange(len(v2)), v2, 1)[0])
        desc[name] = {"count": int(len(v2)), "mean": float(v2.mean()), "std": float(v2.std(ddof=1))
                      if len(v2) > 1 else 0.0, "min": float(v2.min()),
                      "median": float(np.median(v2)), "max": float(v2.max()),
                      "trend_per_row": slope}
    corr = []
    names = list(cols)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = cols[names[i]], cols[names[j]]
            mask = ~(np.isnan(a) | np.isnan(b))
            if mask.sum() > 2 and np.std(a[mask]) > 0 and np.std(b[mask]) > 0:
                r = float(np.corrcoef(a[mask], b[mask])[0, 1])
                corr.append({"a": names[i], "b": names[j], "pearson_r": round(r, 4)})
    corr.sort(key=lambda c: -abs(c["pearson_r"]))
    categorical = [h for h in header if h not in cols]
    return {"rows": len(rows), "numeric": desc, "correlations": corr[:15],
            "categorical_columns": categorical}


def format_statistics(name: str, stats: dict) -> str:
    lines = [f"{name}: {stats['rows']} rows."]
    for col, d in stats["numeric"].items():
        trend = f", trend {d['trend_per_row']:+.4g}/row" if d.get("trend_per_row") is not None else ""
        lines.append(f"- {col}: mean {d['mean']:.4g}, sd {d['std']:.4g}, range "
                     f"[{d['min']:.4g}, {d['max']:.4g}]{trend}")
    for c in stats["correlations"][:5]:
        lines.append(f"- correlation {c['a']} vs {c['b']}: r = {c['pearson_r']:+.3f}")
    return "\n".join(lines)


def tool_specs_json(mcp: MCPManager) -> str:
    return json.dumps(mcp.list_tools(), indent=2)
