"""Create the sample research corpus used by the demo and the tests.

    python scripts/make_sample_project.py examples/sample_project

Writes three short preprint-style papers (two PDFs, one DOCX), an experiment table
(CSV), a figure (PNG) and research notes (Markdown). The papers are formatted like real
preprints (title block, abstract, numbered sections, tables, figure, references), but
the authors, institutions and results are fictional. Every page says so in its footer.

The PDFs use reportlab if it is installed (`pip install reportlab`), otherwise a plain
matplotlib layout.
"""
from __future__ import annotations

import csv
import sys
import tempfile
import textwrap
from pathlib import Path

FOOTER = ("Synthetic example paper for the Foresight demo corpus. Authors, institutions "
          "and results are fictional.")

# A paper is a title block plus a list of blocks:
#   ("h", heading) ("p", paragraph) ("table", caption, rows) ("fig", caption, key) ("refs", [..])
PAPERS = {
    "paper1": {
        "title": "GQ4: Group-wise 4-bit Weight Quantization for 7B Language Models "
                 "on 8 GB Laptops",
        "authors": ["Aisha Rahman", "Lukas Weber", "Mei Lin"],
        "affil": [1, 2, 1],
        "institutions": ["Department of Computer Science, Northbridge University",
                         "Edge AI Lab, Valemont Institute"],
        "abstract": (
            "Running a 7B-parameter language model on a consumer laptop is limited mainly by "
            "memory: 16-bit weights alone need about 14 GB. We study GQ4, a group-wise 4-bit "
            "weight quantization scheme with a group size of 128 that keeps activations in "
            "16-bit. On question answering and summarization benchmarks, 4-bit quantization "
            "reduced model memory by 71 percent compared with 16-bit weights, while accuracy "
            "dropped by 1.8 points on average. With a 4096-token context the quantized model "
            "runs in under 5 GB, leaving room for the operating system and applications on "
            "an 8 GB machine."),
        "blocks": [
            ("h", "1 Introduction"),
            ("p", "Local inference keeps data on the device and works offline, but most "
                  "laptops have 8 GB of RAM or less. A 7B model stored in 16-bit precision "
                  "needs about 14 GB for its weights, so it cannot be loaded at all. Weight "
                  "quantization stores each weight in fewer bits and is the most direct way "
                  "to reduce this fixed cost."),
            ("p", "Our contributions are: (i) a simple round-to-nearest group-wise 4-bit "
                  "scheme that needs no calibration data; (ii) a fused dequantize-and-multiply "
                  "kernel for CPUs; and (iii) an evaluation of memory, speed and accuracy on "
                  "an 8 GB laptop."),
            ("h", "2 Related Work"),
            ("p", "LLM.int8() [1] keeps outlier features in 16-bit and quantizes the rest to "
                  "8 bits. GPTQ [2] uses second-order information to quantize weights to 3 or "
                  "4 bits, and AWQ [3] protects salient weight channels using activation "
                  "statistics. Both need a calibration set. Runtimes such as llama.cpp [4] "
                  "popularized group-wise formats for CPU inference. GQ4 follows this line "
                  "but focuses on the memory budget of a single laptop."),
            ("h", "3 Method"),
            ("p", "The weights of each linear layer are split into groups of 128 consecutive "
                  "values. Each group stores a 16-bit scale and zero point, and every weight "
                  "is rounded to one of 16 levels, giving 4.25 bits per weight including the "
                  "scales. Activations and the key-value (KV) cache stay in 16-bit. "
                  "Dequantization is fused into the matrix-multiply kernel, so a "
                  "full-precision copy of the weights is never materialized."),
            ("h", "4 Experimental Setup"),
            ("p", "We evaluate a 7B decoder-only model on two question answering benchmarks "
                  "and one summarization benchmark. All runs use a 4096-token context on a "
                  "laptop with 8 GB of RAM, a 4-core CPU and no discrete GPU. We report weight "
                  "memory, peak resident memory (RSS), generation speed and the average "
                  "accuracy over the three benchmarks. The 16-bit baseline does not fit in "
                  "8 GB and was measured on a 32 GB machine."),
            ("h", "5 Results"),
            ("table", "Table 1. Memory, speed and accuracy of a 7B model at a 4096-token "
                      "context. *Measured on a 32 GB machine.", [
                ["Precision", "Weights (GB)", "Peak RSS (GB)", "Tokens/s", "Avg. accuracy"],
                ["FP16", "14.00", "15.1*", "6.1*", "70.5"],
                ["INT8", "7.00", "7.9", "9.8", "70.1"],
                ["GQ4 (ours)", "4.06", "4.9", "14.2", "68.7"],
            ]),
            ("p", "Table 1 shows that 4-bit quantization reduced model memory by 71 percent "
                  "compared with 16-bit weights, and peak memory stayed below 5 GB. Accuracy "
                  "dropped by 1.8 points on average. The largest drop, 3.1 points, was on "
                  "multi-hop question answering; the summarization score dropped by only 0.9 "
                  "points. Generation was 2.3 times faster than the 16-bit baseline because "
                  "inference on CPUs is limited by memory bandwidth."),
            ("fig", "Figure 1. Weight memory by precision. The dashed line marks the 8 GB "
                    "RAM of the target laptop.", "precision_bars"),
            ("h", "6 Limitations"),
            ("p", "The method was only evaluated on English text. Quantization error grows "
                  "for models smaller than 1B parameters, where each weight carries more "
                  "information. We did not measure energy consumption, and all results come "
                  "from a single hardware configuration. GQ4 also leaves the KV cache in "
                  "16-bit, so memory still grows with context length."),
            ("h", "7 Conclusion"),
            ("p", "Group-wise 4-bit quantization makes 7B models practical on 8 GB laptops "
                  "with a small accuracy cost. Reducing KV-cache memory for long contexts is "
                  "the natural next step."),
            ("refs", [
                "T. Dettmers, M. Lewis, Y. Belkada, L. Zettlemoyer. LLM.int8(): 8-bit Matrix "
                "Multiplication for Transformers at Scale. NeurIPS, 2022.",
                "E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh. GPTQ: Accurate "
                "Post-Training Quantization for Generative Pre-trained Transformers. "
                "ICLR, 2023.",
                "J. Lin, J. Tang, H. Tang, et al. AWQ: Activation-aware Weight Quantization "
                "for LLM Compression and Acceleration. MLSys, 2024.",
                "G. Gerganov et al. llama.cpp: LLM inference in C/C++. "
                "https://github.com/ggml-org/llama.cpp.",
            ]),
        ],
    },
    "paper2": {
        "title": "AttnEvict: Attention-Guided Key-Value Cache Eviction for Long-Context "
                 "Inference",
        "authors": ["Daniel Okafor", "Sofia Marin", "Hiroshi Tanaka"],
        "affil": [1, 2, 1],
        "institutions": ["School of Computing, Lakeshore University",
                         "Systems Group, Arden Research"],
        "abstract": (
            "Long context windows make the key-value (KV) cache the dominant memory cost of "
            "inference once weights are quantized. We propose AttnEvict, which removes "
            "low-attention tokens from the KV cache during generation. Tokens whose "
            "cumulative attention falls below a threshold are evicted, while the first tokens "
            "and a recent window are always kept. At 8192 tokens, KV-cache memory was reduced "
            "by 45 percent and latency improved by 12 percent, while accuracy on retrieval "
            "tasks decreased by 4 points."),
        "blocks": [
            ("h", "1 Introduction"),
            ("p", "The KV cache stores keys and values for every past token, so its size grows "
                  "linearly with context length. For a 7B model in 16-bit precision the cache "
                  "needs about 1 GB per sequence at 8192 tokens. Weight quantization reduces "
                  "the fixed cost of the model but leaves this cache unchanged, so on "
                  "memory-constrained devices long contexts quickly become the bottleneck."),
            ("p", "We observe that a small fraction of tokens receives most of the attention. "
                  "AttnEvict keeps those tokens and evicts the rest, trading a small loss in "
                  "accuracy for a large memory saving."),
            ("h", "2 Related Work"),
            ("p", "H2O [1] keeps heavy-hitter tokens selected by accumulated attention. "
                  "StreamingLLM [2] shows that keeping the first few attention-sink tokens "
                  "plus a sliding window allows unbounded generation. PagedAttention [3] "
                  "removes memory fragmentation in the cache but does not reduce the number "
                  "of cached tokens. AttnEvict combines a cumulative-attention criterion with "
                  "protected sink and recent-window tokens."),
            ("h", "3 Method"),
            ("p", "For every cached token we maintain its cumulative attention score, summed "
                  "over heads and decoding steps. Every 64 decoding steps, tokens whose score "
                  "is below a threshold are removed from the cache. The first 4 tokens and "
                  "the most recent 256 tokens are never evicted. The threshold is tuned per "
                  "model on a small validation set."),
            ("h", "4 Experimental Setup"),
            ("p", "We test context lengths of 4096 and 8192 tokens with a 7B model whose "
                  "weights are quantized to 4 bits. Tasks are long-document question "
                  "answering (F1) and passage retrieval (accuracy). Latency is the average "
                  "time per generated token on an 8-core laptop CPU."),
            ("h", "5 Results"),
            ("table", "Table 1. KV-cache memory, latency and accuracy with and without "
                      "AttnEvict.", [
                ["Context", "Method", "KV cache (GB)", "Latency (ms/token)", "Retrieval acc.",
                 "QA F1"],
                ["4096", "Full cache", "0.50", "71", "82.0", "61.3"],
                ["4096", "AttnEvict", "0.31", "66", "79.5", "60.8"],
                ["8192", "Full cache", "1.00", "88", "80.4", "59.7"],
                ["8192", "AttnEvict", "0.55", "77", "76.4", "58.9"],
            ]),
            ("p", "KV-cache memory was reduced by 45 percent at 8192 tokens. Latency improved "
                  "by 12 percent because fewer keys are read at each step. Accuracy on "
                  "retrieval tasks decreased by 4 points, while question answering F1 "
                  "dropped by less than 1 point. Combined with 4-bit weights, a 7B model at "
                  "8192 tokens needs about 4.1 GB in total."),
            ("h", "6 Limitations"),
            ("p", "The eviction threshold must be tuned per model. The method does not reduce "
                  "weight memory, and it was not evaluated on multimodal inputs. Tasks that "
                  "depend on a single early detail, such as needle-in-a-haystack retrieval, "
                  "suffer the most because the relevant token may be evicted before it is "
                  "needed."),
            ("h", "7 Conclusion"),
            ("p", "Attention-guided eviction makes long contexts affordable on small devices "
                  "and is complementary to weight quantization."),
            ("refs", [
                "Z. Zhang, Y. Sheng, T. Zhou, et al. H2O: Heavy-Hitter Oracle for Efficient "
                "Generative Inference of Large Language Models. NeurIPS, 2023.",
                "G. Xiao, Y. Tian, B. Chen, S. Han, M. Lewis. Efficient Streaming Language "
                "Models with Attention Sinks. ICLR, 2024.",
                "W. Kwon, Z. Li, S. Zhuang, et al. Efficient Memory Management for Large "
                "Language Model Serving with PagedAttention. SOSP, 2023.",
            ]),
        ],
    },
    "paper3": {
        "title": "SwapServe: On-Demand Model Swapping for Multi-Model Pipelines on Edge "
                 "Devices",
        "authors": ["Priya Natarajan", "Tomás Alvarez"],
        "affil": [1, 2],
        "institutions": ["Embedded Systems Lab, Harlow Polytechnic", "Independent researcher"],
        "abstract": (
            "Assistants increasingly combine several specialized models, such as a router, a "
            "generalist, a coder and an embedding model, but an edge device cannot keep all "
            "of them in memory. Instead of keeping several specialized models resident, "
            "SwapServe loads each model on demand and unloads it after use, keeping only one "
            "model in memory. Peak memory stayed below 5 GB while serving four models. Each "
            "model switch added an average loading overhead of 2.3 seconds from SSD."),
        "blocks": [
            ("h", "1 Introduction"),
            ("p", "Specialized small models often beat one general model of the same total "
                  "size, but serving them together multiplies memory use. On an 8 GB device, "
                  "four quantized models of 1-3B parameters already exceed the available RAM. "
                  "SwapServe treats models like pages in virtual memory: they are loaded when "
                  "needed and evicted when memory runs out."),
            ("h", "2 Related Work"),
            ("p", "Cache replacement has been studied since Belady's optimal policy [1], which "
                  "evicts the item used furthest in the future. PagedAttention [2] applies "
                  "paging ideas to the KV cache inside one model. Local runtimes such as "
                  "llama.cpp [3] memory-map quantized model files, which makes loading from a "
                  "fast SSD practical."),
            ("h", "3 Method"),
            ("p", "A scheduler predicts the next required model and an LRU cache decides which "
                  "model to evict. Models are stored as quantized files on an SSD. The "
                  "predictor uses a frequency table of past request types; when the predicted "
                  "model is not resident, it is loaded in the background while the current "
                  "request finishes."),
            ("h", "4 Experimental Setup"),
            ("p", "We serve four models: a 1.5B router, a 3B generalist, a 3B coder and a "
                  "small embedding model, all quantized to 4 bits. The workload is 500 mixed "
                  "requests replayed from a log. The device is a laptop with 8 GB of RAM and "
                  "an NVMe SSD reading at 2 GB/s."),
            ("h", "5 Results"),
            ("table", "Table 1. Peak memory, switching cost and throughput. *All-resident "
                      "baseline measured on a 16 GB machine.", [
                ["Configuration", "Peak memory (GB)", "Avg. switch (s)", "Throughput (req/min)"],
                ["All models resident*", "9.6", "0.0", "21.4"],
                ["SwapServe, 1 resident", "4.7", "2.3", "9.8"],
                ["SwapServe, 2 resident", "6.9", "1.6", "13.5"],
            ]),
            ("p", "Peak memory stayed below 5 GB while serving four models with one model "
                  "resident. Each model switch added an average loading overhead of 2.3 "
                  "seconds from SSD. For requests shorter than 5 seconds, switching made up "
                  "41 percent of the end-to-end time. Keeping two models resident reduced "
                  "the switching cost but raised peak memory to 6.9 GB."),
            ("h", "6 Limitations"),
            ("p", "Switching overhead dominates for short tasks. The scheduler does not "
                  "consider GPU memory, and results were collected on a single laptop. The "
                  "predictor only sees past request frequencies; it does not know the "
                  "structure of multi-step pipelines, where the sequence of models is often "
                  "known in advance."),
            ("h", "7 Conclusion"),
            ("p", "On-demand swapping lets an 8 GB device serve several specialized models. "
                  "Smarter eviction that uses knowledge of upcoming steps could reduce the "
                  "switching overhead further."),
            ("refs", [
                "L. A. Belady. A Study of Replacement Algorithms for a Virtual-Storage "
                "Computer. IBM Systems Journal, 5(2), 1966.",
                "W. Kwon, Z. Li, S. Zhuang, et al. Efficient Memory Management for Large "
                "Language Model Serving with PagedAttention. SOSP, 2023.",
                "G. Gerganov et al. llama.cpp: LLM inference in C/C++. "
                "https://github.com/ggml-org/llama.cpp.",
            ]),
        ],
    },
}

NOTES = """# Research Notes: Running Multi-Model Agents on 8 GB Devices

*Working notes for the Foresight demo corpus (synthetic).*

## Reading list

| Paper | Problem | Key result |
|---|---|---|
| GQ4 (paper1.pdf) | Weight memory of 7B models | 71% less memory, -1.8 accuracy points |
| AttnEvict (paper2.pdf) | KV-cache growth at long context | 45% less KV memory at 8192 tokens, -4 retrieval points |
| SwapServe (paper3.docx) | Serving several models on one device | Peak < 5 GB for 4 models, 2.3 s per switch |

## Open questions

1. Does 4-bit quantization combined with KV-cache eviction keep a 7B model under 5 GB at
   8192 tokens?
2. The swapping paper reports 2.3 s per model switch, which matters for pipelines with many
   short stages. How much of this could be avoided if the scheduler knew the pipeline's plan?
3. How large is the accuracy cost when all three techniques are combined?

## Data

- `experiment.csv`: memory, speed and accuracy of a 7B model across context lengths and
  weight precisions.
- `diagram.png`: estimated memory footprint vs. context length (Figure 3 in the draft).
"""


# --------------------------------------------------------------------------- figures
def _bar_chart(path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.2), dpi=150)
    names, vals = ["FP16", "INT8", "GQ4 (ours)"], [14.0, 7.0, 4.06]
    bars = ax.bar(names, vals, color=["#9aa5b1", "#5b8def", "#1f4fbf"], width=0.55)
    ax.axhline(8, ls="--", color="#c0392b", lw=1)
    ax.text(2.35, 8.3, "8 GB RAM", color="#c0392b", fontsize=8, ha="right")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.2f} GB", ha="center", fontsize=8)
    ax.set_ylabel("Weight memory (GB)")
    ax.set_ylim(0, 16)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _context_chart(rows: list[dict], path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=130)
    colors = {4: "#1f4fbf", 8: "#5b8def", 16: "#9aa5b1"}
    for bits in (4, 8, 16):
        pts = [r for r in rows if r["bits"] == bits]
        ax.plot([r["context"] for r in pts], [r["memory_gb"] for r in pts], marker="o",
                color=colors[bits], lw=2, label=f"{bits}-bit weights")
    ax.axhline(8, ls="--", color="#c0392b", lw=1)
    ax.text(8192, 8.3, "8 GB RAM", color="#c0392b", fontsize=9, ha="right")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1024, 2048, 4096, 8192], ["1024", "2048", "4096", "8192"])
    ax.set_xlabel("Context length (tokens)")
    ax.set_ylabel("Estimated memory (GB)")
    ax.set_title("Figure 3: Memory footprint of a 7B model vs. context length", fontsize=11)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- PDF
def write_pdf(path: Path, paper: dict, figs: dict[str, Path]):
    try:
        import reportlab  # noqa: F401
    except ImportError:
        return _write_pdf_basic(path, paper)

    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer,
                                    Table, TableStyle)

    S = {
        "title": ParagraphStyle("t", fontName="Times-Bold", fontSize=16, leading=20,
                                alignment=TA_CENTER, spaceAfter=10),
        "authors": ParagraphStyle("a", fontName="Times-Roman", fontSize=11, leading=14,
                                  alignment=TA_CENTER),
        "affil": ParagraphStyle("f", fontName="Times-Italic", fontSize=9, leading=11,
                                alignment=TA_CENTER),
        "abs_h": ParagraphStyle("ah", fontName="Times-Bold", fontSize=10, alignment=TA_CENTER,
                                spaceBefore=14, spaceAfter=4),
        "abs": ParagraphStyle("ab", fontName="Times-Roman", fontSize=9.5, leading=12.5,
                              alignment=TA_JUSTIFY, leftIndent=1.2 * cm, rightIndent=1.2 * cm,
                              spaceAfter=8),
        "h": ParagraphStyle("h", fontName="Times-Bold", fontSize=11.5, leading=14,
                            spaceBefore=10, spaceAfter=4),
        "p": ParagraphStyle("p", fontName="Times-Roman", fontSize=10, leading=13.2,
                            alignment=TA_JUSTIFY, spaceAfter=6),
        "cap": ParagraphStyle("c", fontName="Times-Italic", fontSize=8.8, leading=11,
                              alignment=TA_CENTER, spaceBefore=3, spaceAfter=8),
        "ref": ParagraphStyle("r", fontName="Times-Roman", fontSize=8.8, leading=11,
                              leftIndent=0.6 * cm, firstLineIndent=-0.6 * cm, spaceAfter=3),
        "cell": ParagraphStyle("cl", fontName="Times-Roman", fontSize=8.8, leading=10.5,
                               alignment=TA_CENTER),
        "cellh": ParagraphStyle("ch", fontName="Times-Bold", fontSize=8.8, leading=10.5,
                                alignment=TA_CENTER),
    }

    def esc(s: str) -> str:
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    story = [Paragraph(esc(paper["title"]), S["title"])]
    authors = ", ".join(f"{esc(a)}<super>{i}</super>"
                        for a, i in zip(paper["authors"], paper["affil"]))
    story.append(Paragraph(authors, S["authors"]))
    story.append(Spacer(1, 3))
    for i, inst in enumerate(paper["institutions"], 1):
        story.append(Paragraph(f"<super>{i}</super>{esc(inst)}", S["affil"]))
    story.append(Paragraph("Abstract", S["abs_h"]))
    story.append(Paragraph(esc(paper["abstract"]), S["abs"]))

    width = A4[0] - 4.4 * cm
    for block in paper["blocks"]:
        kind = block[0]
        if kind == "h":
            story.append(Paragraph(esc(block[1]), S["h"]))
        elif kind == "p":
            story.append(Paragraph(esc(block[1]), S["p"]))
        elif kind == "table":
            _, caption, rows = block
            data = [[Paragraph(esc(c), S["cellh" if r == 0 else "cell"]) for c in row]
                    for r, row in enumerate(rows)]
            t = Table(data, colWidths=[width / len(rows[0])] * len(rows[0]), hAlign="CENTER")
            t.setStyle(TableStyle([
                ("LINEABOVE", (0, 0), (-1, 0), 1.0, colors.black),
                ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
                ("LINEBELOW", (0, -1), (-1, -1), 1.0, colors.black),
                ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#eef3fb")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]))
            story.append(KeepTogether([Spacer(1, 4), t, Paragraph(esc(caption), S["cap"])]))
        elif kind == "fig":
            _, caption, key = block
            img = Image(str(figs[key]), width=12 * cm, height=6.4 * cm)
            story.append(KeepTogether([Spacer(1, 4), img, Paragraph(esc(caption), S["cap"])]))
        elif kind == "refs":
            story.append(Paragraph("References", S["h"]))
            for i, ref in enumerate(block[1], 1):
                story.append(Paragraph(f"[{i}]&nbsp;&nbsp;{esc(ref)}", S["ref"]))

    def decorate(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#666666"))
        canvas.drawString(2.2 * cm, A4[1] - 1.3 * cm, "Preprint")
        canvas.setStrokeColor(colors.HexColor("#bbbbbb"))
        canvas.line(2.2 * cm, 1.55 * cm, A4[0] - 2.2 * cm, 1.55 * cm)
        canvas.drawString(2.2 * cm, 1.1 * cm, FOOTER)
        canvas.drawRightString(A4[0] - 2.2 * cm, 1.1 * cm, str(doc.page))
        canvas.restoreState()

    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm,
                            topMargin=2.0 * cm, bottomMargin=2.2 * cm, title=paper["title"],
                            author=", ".join(paper["authors"]), subject=FOOTER)
    doc.build(story, onFirstPage=decorate, onLaterPages=decorate)


def _write_pdf_basic(path: Path, paper: dict):
    """Fallback without reportlab: plain text pages rendered with matplotlib."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    lines: list[tuple[str, float, str]] = []  # (text, size, weight)
    for ln in textwrap.wrap(paper["title"], 70):
        lines.append((ln, 13, "bold"))
    lines.append((", ".join(paper["authors"]), 10, "normal"))
    lines.append(("", 6, "normal"))
    lines.append(("Abstract", 10, "bold"))
    lines += [(ln, 9.5, "normal") for ln in textwrap.wrap(paper["abstract"], 100)]
    for block in paper["blocks"]:
        lines.append(("", 6, "normal"))
        if block[0] == "h":
            lines.append((block[1], 10.5, "bold"))
        elif block[0] == "p":
            lines += [(ln, 9.5, "normal") for ln in textwrap.wrap(block[1], 100)]
        elif block[0] == "table":
            lines += [("   ".join(f"{c:<14}" for c in row), 8.5, "normal") for row in block[2]]
            lines += [(ln, 8.5, "normal") for ln in textwrap.wrap(block[1], 110)]
        elif block[0] == "refs":
            lines.append(("References", 10.5, "bold"))
            for i, r in enumerate(block[1], 1):
                lines += [(ln, 8.5, "normal") for ln in textwrap.wrap(f"[{i}] {r}", 110)]
    with PdfPages(path) as pdf:
        page, y = None, 0.0
        for text, size, weight in lines:
            if page is None or y < 0.07:
                if page is not None:
                    pdf.savefig(page)
                    plt.close(page)
                page, y = plt.figure(figsize=(8.27, 11.69)), 0.94
                page.text(0.08, 0.03, FOOTER, fontsize=7, color="#666666")
            page.text(0.08, y, text, fontsize=size, weight=weight)
            y -= size / 520 + 0.004
        pdf.savefig(page)
        plt.close(page)


# --------------------------------------------------------------------------- DOCX
def write_docx(path: Path, paper: dict):
    import docx
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Cm, Pt, RGBColor

    d = docx.Document()
    for s in d.sections:
        s.left_margin = s.right_margin = Cm(2.2)
        s.top_margin, s.bottom_margin = Cm(2.0), Cm(2.2)
        fp = s.footer.paragraphs[0]
        fp.text = FOOTER
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fp.runs[0].font.size = Pt(7.5)
        fp.runs[0].font.color.rgb = RGBColor(0x66, 0x66, 0x66)
    normal = d.styles["Normal"]
    normal.font.name = "Cambria"
    normal.font.size = Pt(10.5)
    for lvl in (1,):
        h = d.styles[f"Heading {lvl}"]
        h.font.name, h.font.size = "Cambria", Pt(12.5)
        h.font.color.rgb = RGBColor(0x1F, 0x3A, 0x68)
    d.core_properties.title = paper["title"]
    d.core_properties.author = ", ".join(paper["authors"])
    d.core_properties.comments = FOOTER

    def para(text="", align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=None, bold=False, italic=False,
             after=6):
        p = d.add_paragraph()
        p.alignment = align
        p.paragraph_format.space_after = Pt(after)
        if text:
            r = p.add_run(text)
            r.bold, r.italic = bold, italic
            if size:
                r.font.size = Pt(size)
        return p

    para(paper["title"], WD_ALIGN_PARAGRAPH.CENTER, 17, bold=True, after=10)
    p = para(align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
    for i, (a, n) in enumerate(zip(paper["authors"], paper["affil"])):
        p.add_run(("" if i == 0 else ", ") + a).font.size = Pt(11)
        sup = p.add_run(str(n))
        sup.font.superscript = True
    for i, inst in enumerate(paper["institutions"], 1):
        p = para(align=WD_ALIGN_PARAGRAPH.CENTER, after=0)
        sup = p.add_run(str(i))
        sup.font.superscript = True
        r = p.add_run(inst)
        r.italic, r.font.size = True, Pt(9)
    para("Abstract", WD_ALIGN_PARAGRAPH.CENTER, 10.5, bold=True, after=3).paragraph_format \
        .space_before = Pt(14)
    ab = para(paper["abstract"], size=9.5, after=10)
    ab.paragraph_format.left_indent = ab.paragraph_format.right_indent = Cm(1.2)

    for block in paper["blocks"]:
        kind = block[0]
        if kind == "h":
            d.add_heading(block[1], 1)
        elif kind == "p":
            para(block[1])
        elif kind == "table":
            _, caption, rows = block
            t = d.add_table(rows=len(rows), cols=len(rows[0]))
            try:
                t.style = d.styles["Light List Accent 1"]
            except KeyError:
                t.style = d.styles["Table Grid"]
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            for r, row in enumerate(rows):
                for c, val in enumerate(row):
                    cell = t.cell(r, c)
                    cell.text = val
                    cp = cell.paragraphs[0]
                    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    for run in cp.runs:
                        run.font.size = Pt(9)
                        run.bold = r == 0
            para(caption, WD_ALIGN_PARAGRAPH.CENTER, 8.8, italic=True, after=10) \
                .paragraph_format.space_before = Pt(4)
        elif kind == "refs":
            d.add_heading("References", 1)
            for i, ref in enumerate(block[1], 1):
                p = para(f"[{i}]  {ref}", WD_ALIGN_PARAGRAPH.LEFT, 9, after=3)
                p.paragraph_format.left_indent = Cm(0.6)
                p.paragraph_format.first_line_indent = Cm(-0.6)
    d.save(path)


# --------------------------------------------------------------------------- main
def experiment_rows() -> list[dict]:
    rows = []
    for ctx in (1024, 2048, 4096, 8192):
        for bits in (4, 8, 16):
            weights = 7 * bits / 8
            kv = 0.5 * ctx / 4096
            rows.append({"context": ctx, "bits": bits, "memory_gb": round(weights + kv, 2),
                         "tokens_per_s": round(15.0 * (4 / bits) ** 0.6 - 0.4 * ctx / 4096, 2),
                         "accuracy": round(70.5 - (1.8 if bits == 4 else 0.4 if bits == 8 else 0),
                                           2)})
    return rows


def main(out: str):
    root = Path(out)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        figs = {"precision_bars": Path(tmp) / "precision_bars.png"}
        _bar_chart(figs["precision_bars"])
        write_pdf(root / "paper1.pdf", PAPERS["paper1"], figs)
        write_pdf(root / "paper2.pdf", PAPERS["paper2"], figs)
    try:
        write_docx(root / "paper3.docx", PAPERS["paper3"])
    except ImportError:
        write_pdf(root / "paper3.pdf", PAPERS["paper3"], {})

    rows = experiment_rows()
    with open(root / "experiment.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    _context_chart(rows, root / "diagram.png")
    (root / "notes.md").write_text(NOTES)
    print(f"sample project written to {root}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "examples/sample_project")
