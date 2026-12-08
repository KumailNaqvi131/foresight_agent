import json
import zipfile

import numpy as np
import pytest

from foresight import ingest
from foresight.mcp.registry import MCPManager
from foresight.mcp.servers import table_statistics
from foresight.vectordb import VectorStore


def test_extract_all_sample_types(sample_project):
    files = ingest.discover([sample_project])
    kinds = {f.name: ingest.classify(f) for f in files}
    assert kinds["paper1.pdf"] == "document" and kinds["experiment.csv"] == "data"
    assert kinds["diagram.png"] == "image"
    pdf = ingest.extract(sample_project / "paper1.pdf")
    assert "quantization" in pdf.text.lower() and pdf.pages[0][0] == "p.1"
    docx = ingest.extract(sample_project / "paper3.docx")
    assert "swapping" in docx.text.lower()
    csv = ingest.extract(sample_project / "experiment.csv")
    assert csv.meta["rows"] == 12 and "memory_gb" in csv.meta["columns"]


def test_pptx_and_xlsx_and_html(tmp_path):
    pptx = tmp_path / "deck.pptx"
    with zipfile.ZipFile(pptx, "w") as z:
        z.writestr("ppt/slides/slide1.xml", "<p:sld><a:t>Hello</a:t><a:t>slides</a:t></p:sld>")
        z.writestr("ppt/slides/slide2.xml", "<p:sld><a:t>Second</a:t></p:sld>")
    d = ingest.extract(pptx)
    assert d.pages == [("slide 1", "Hello slides"), ("slide 2", "Second")]

    xlsx = tmp_path / "t.xlsx"
    with zipfile.ZipFile(xlsx, "w") as z:
        z.writestr("xl/sharedStrings.xml", "<sst><si><t>a</t></si><si><t>b</t></si></sst>")
        z.writestr("xl/worksheets/sheet1.xml",
                   '<ws><row><c t="s"><v>0</v></c><c t="s"><v>1</v></c></row>'
                   '<row><c><v>1</v></c><c><v>2</v></c></row></ws>')
    assert ingest.read_table(xlsx) == (["a", "b"], [["1", "2"]])

    html = tmp_path / "p.html"
    html.write_text("<html><script>x()</script><p>Visible text</p></html>")
    assert ingest.extract(html).text == "Visible text"

    j = tmp_path / "d.json"
    j.write_text(json.dumps({"rows": [{"x": 1, "y": 2}, {"x": 3, "y": 4}]}))
    assert ingest.read_table(j) == (["x", "y"], [["1", "2"], ["3", "4"]])


def test_chunking_keeps_locators_and_overlap():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(10))
    doc = ingest.Document("/x/a.txt", "document", text=text, pages=[("p.7", text)])
    chunks = ingest.chunk_document(doc, size=500, overlap=80)
    assert len(chunks) > 3 and all(c.locator == "p.7" for c in chunks)
    assert all(len(c.text) <= 700 for c in chunks)


def test_vector_store_persistence_and_filter(tmp_path):
    vs = VectorStore(tmp_path, "t")
    vecs = np.eye(3, dtype=np.float32)
    vs.add(vecs, [{"id": str(i), "source": f"s{i % 2}", "text": str(i)} for i in range(3)])
    vs.add(vecs[:1], [{"id": "0", "source": "s0", "text": "dup"}])  # duplicate ignored
    vs2 = VectorStore(tmp_path, "t")
    assert len(vs2) == 3
    assert vs2.search(np.array([0, 1, 0]), 1)[0]["id"] == "1"
    assert all(h["source"] == "s0" for h in vs2.search(np.array([1, 1, 1]), 5, {"source": "s0"}))
    with pytest.raises(ValueError):
        vs2.add(np.ones((1, 4)), [{"id": "z"}])


def test_registry_schema_and_errors():
    mcp = MCPManager()

    @mcp.tool("compute")
    def add(a: int, b: int = 2, tags: list[str] | None = None) -> int:
        """Add numbers."""
        return a + b

    spec = mcp.list_tools()[0]
    assert spec["inputSchema"]["required"] == ["a"]
    assert spec["inputSchema"]["properties"]["tags"]["type"] == "array"
    assert mcp.call("add", {"a": 1, "junk": 5}).content == 3
    bad = mcp.call("add", {})
    assert not bad.ok and "TypeError" in bad.error
    assert not mcp.call("nope").ok


def test_statistics():
    header = ["x", "y", "label"]
    rows = [[str(i), str(2 * i + 1), "a"] for i in range(10)]
    s = table_statistics(header, rows)
    assert s["numeric"]["y"]["mean"] == pytest.approx(10.0)
    assert s["correlations"][0]["pearson_r"] == pytest.approx(1.0)
    assert s["numeric"]["y"]["trend_per_row"] == pytest.approx(2.0)
    assert s["categorical_columns"] == ["label"]
