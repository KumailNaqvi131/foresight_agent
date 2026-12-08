"""Create a small synthetic research folder (section 5.5) for demos and tests.

    python scripts/make_sample_project.py examples/sample_project

All content is synthetic and written for testing the pipeline.
"""
from __future__ import annotations

import csv
import sys
import textwrap
from pathlib import Path

PAPERS = {
    "paper1": ("Quantization for Memory-Constrained Inference (synthetic)", [
        "Abstract. We study 4-bit weight quantization for running 7B language models on laptops "
        "with 8 GB of RAM. Our method uses group-wise quantization with a group size of 128.",
        "Method. Weights are quantized to 4 bits per group while activations stay in 16-bit. "
        "We evaluate on question answering and summarization benchmarks.",
        "Results. 4-bit quantization reduced model memory by 71 percent compared with 16-bit "
        "weights. Accuracy dropped by 1.8 points on average across benchmarks.",
        "Limitations. The method was only evaluated on English text. Quantization error grows "
        "for models smaller than 1B parameters, and we did not measure energy consumption.",
    ]),
    "paper2": ("KV-Cache Compression for Long Contexts (synthetic)", [
        "Abstract. Long context windows make the key-value cache the dominant memory cost. We "
        "propose evicting low-attention tokens from the KV cache during generation.",
        "Method. Tokens whose cumulative attention is below a threshold are removed from the "
        "cache. We test context lengths of 4096 and 8192 tokens.",
        "Results. KV-cache memory was reduced by 45 percent at 8192 tokens. Latency improved by "
        "12 percent. Accuracy on retrieval tasks decreased by 4 points.",
        "Limitations. The eviction threshold must be tuned per model. The method does not reduce "
        "weight memory, and it was not evaluated on multimodal inputs.",
    ]),
    "paper3": ("Dynamic Model Swapping on Edge Devices (synthetic)", [
        "Abstract. Instead of keeping several specialized models resident, we load each model "
        "on demand and unload it after use, keeping only one model in memory.",
        "Method. A scheduler predicts the next required model and an LRU cache decides which "
        "model to evict. Models are stored as quantized files on an SSD.",
        "Results. Peak memory stayed below 5 GB while serving four models. Each model switch "
        "added an average loading overhead of 2.3 seconds from SSD.",
        "Limitations. Switching overhead dominates for short tasks. The scheduler does not "
        "consider GPU memory, and results were collected on a single laptop.",
    ]),
}


def write_pdf(path: Path, title: str, paras: list[str]):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        y = 0.94
        fig.text(0.08, y, title, fontsize=14, weight="bold")
        y -= 0.05
        for para in paras:
            for line in textwrap.wrap(para, 95):
                fig.text(0.08, y, line, fontsize=9.5)
                y -= 0.018
            y -= 0.02
        pdf.savefig(fig)
        plt.close(fig)


def write_docx(path: Path, title: str, paras: list[str]):
    import docx
    d = docx.Document()
    d.add_heading(title, 1)
    for p in paras:
        d.add_paragraph(p)
    d.save(path)


def main(out: str):
    root = Path(out)
    root.mkdir(parents=True, exist_ok=True)
    write_pdf(root / "paper1.pdf", *PAPERS["paper1"])
    write_pdf(root / "paper2.pdf", *PAPERS["paper2"])
    try:
        write_docx(root / "paper3.docx", *PAPERS["paper3"])
    except ImportError:
        write_pdf(root / "paper3.pdf", *PAPERS["paper3"])

    rows = []
    for ctx in (1024, 2048, 4096, 8192):
        for bits in (4, 8, 16):
            weights = 7 * bits / 8
            kv = 0.5 * ctx / 4096
            rows.append({"context": ctx, "bits": bits, "memory_gb": round(weights + kv, 2),
                         "tokens_per_s": round(42 / (bits / 4) ** 0.6 - ctx / 2048, 2),
                         "accuracy": round(70.5 - (1.8 if bits == 4 else 0.4 if bits == 8 else 0), 2)})
    with open(root / "experiment.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    for bits in (4, 8, 16):
        pts = [r for r in rows if r["bits"] == bits]
        ax.plot([r["context"] for r in pts], [r["memory_gb"] for r in pts], marker="o",
                label=f"{bits}-bit")
    ax.set_xlabel("context length (tokens)")
    ax.set_ylabel("memory (GB)")
    ax.set_title("Figure 3: memory vs context length")
    ax.legend()
    fig.tight_layout()
    fig.savefig(root / "diagram.png")
    plt.close(fig)

    (root / "notes.md").write_text(
        "# Notes\n\nOpen question: does 4-bit quantization combined with KV-cache eviction keep "
        "a 7B model under 5 GB at 8192 tokens?\n\nThe swapping paper reports 2.3 s per model "
        "switch, which matters for pipelines with many short stages.\n")
    print(f"sample project written to {root}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "examples/sample_project")
