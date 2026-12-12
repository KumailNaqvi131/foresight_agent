# Foresight

**A resource-aware multimodal research agent that runs seven local models in ~8 GB of RAM.**

An implementation of *Doc B — Original System Design (single-process / monolithic)*.
Seven specialized local models act as one research system on a machine with ~8 GB of RAM.
Each model is loaded only when a stage needs it and unloaded under memory pressure.
Every capability goes through MCP tools.

```
question + files ─► Planner ─► ingest ─► retrieve ─► images (ViT→VLM) ─► data stats
                                  │                                          │
                     embedder → vector DB                              Researcher
                                                                            │
                                         report ◄─ Critic (verify, re-retrieve, revise)
```

## Quick start (no models needed)

```bash
conda env create -f environment.yml
```

```bash
conda activate foresight
```

```bash
python scripts/make_sample_project.py examples/sample_project
```

```bash
foresight research "Compare the methods used in these three research papers and identify their major limitations." -a examples/sample_project --budget 8 --max-resident 1
```

Run every command from the project folder, because `models/` and `.agent_data/` are resolved relative to it.

The report is written to `.agent_data/reports/<name>.md` (and a `.json` research record next to it).
If a model's weights or runtime are missing, that model runs on the **stub backend**.
The stub is deterministic, extractive and heuristic, so the whole pipeline still runs.
`foresight models` shows which models are real and which are stubs.

## Running real models

1. **Install llama.cpp**, so that `llama-server` is on `PATH`. Use a release build from
   https://github.com/ggml-org/llama.cpp/releases, or build it with CUDA
   (`cmake -B build -DGGML_CUDA=ON && cmake --build build -j`).
   RTX 50-series GPUs need CUDA 12.8 or newer.
2. **Download the models** (about 10 GB in total, into `./models`):
   ```bash
   python scripts/download_models.py
   ```
   Or download only some of them, e.g. `download_models.py planner researcher embedder`.
3. *(Optional)* For the CLIP vision encoder, run
   `pip install torch --index-url https://download.pytorch.org/whl/cpu` and `pip install transformers`.
   Without these, the ViT role uses pixel features instead.
4. Check the setup: `foresight hw` and `foresight models`.

| Role | Default model | Backend | ~Size |
|---|---|---|---|
| 1 Planner / router | Qwen2.5-1.5B-Instruct Q4_K_M | llama.cpp | 1.1 GB |
| 2 Researcher | Qwen2.5-3B-Instruct Q4_K_M (try 7B on bigger machines) | llama.cpp | 2.1 GB |
| 3 Coder | Qwen2.5-Coder-3B-Instruct Q4_K_M | llama.cpp | 2.1 GB |
| 4 Vision-language | Qwen2.5-VL-3B-Instruct Q4_K_M + mmproj | llama.cpp | 2.8 GB |
| 5 Vision encoder | CLIP ViT-B/32 | transformers | 0.6 GB |
| 6 Embedding | bge-small-en-v1.5 Q8_0 | llama.cpp | 0.05 GB |
| 7 Critic | Phi-3.5-mini-instruct Q4_K_M (a different family from the researcher) | llama.cpp | 2.4 GB |

You can change any model in `agent.toml`. Copy the sections you want to override from
[foresight/default_config.toml](foresight/default_config.toml).
To use vLLM for a model, set `backend = "vllm"` and either attach to a running
server (`[runtime.vllm] base_url`) or set `spawn = true`. Use `backend = "openai"` for
Ollama or LM Studio.

## Commands

| Command | What it does |
|---|---|
| `research "<q>" -a <file/folder> ...` | Full pipeline → markdown report + JSON record |
| `shell` | Interactive: `research "..."`, `attach ./papers/`, `attach graph.png`, `generate_report` |
| `hw` | Hardware detection, memory budget, and how each model would be placed (context, GPU layers) |
| `models` | Model files and backend status |
| `tools` | List MCP tools by server |
| `index <paths>` / `search "<q>"` | Use the knowledge base directly |
| `bench [--backends llamacpp,vllm]` | Load time, latency, tokens/s, RSS per model, and model-switching cost for each policy and residency limit |
| `experiment -a <folder> [--policies ...] [--resident 1,2,3]` | Run the same research task under each scheduling policy and residency limit → `results.csv` + `summary.md` |
| `mcp-serve [--root DIR]` | Expose all tools as a real MCP server (stdio) |

Common flags: `--budget 8` (emulate an 8 GB machine), `--max-resident N`,
`--policy lru|eager|plan`, `--no-gpu`, `--offline`, `--backend stub`, `--config agent.toml`.

## Plan-aware scheduling (the Foresight idea)

Ordinary model caches only look at the past. LRU evicts whichever model was used least recently.
But a research agent **knows its future**: the planner has already decided the steps
(ingest → retrieve → images → synthesize → verify), and each step maps to known models.

With `--policy plan`, the orchestrator turns the plan into the expected sequence of models
(e.g. `embedder → vit → vision → researcher → critic → embedder → critic`) and passes it to the
Model Manager ([manager.py](foresight/manager.py), `set_future`). The manager then:

1. **Evicts the model needed furthest in the future** under pressure (Belady's optimal MIN policy)
   instead of the least recently used one.
2. **Frees models the plan will never use again** as soon as it switches to a new model.
3. **Falls back to LRU** if the run leaves the predicted plan (e.g. an extra refinement round).

First result on the sample corpus (stub backend, 8 GB budget, rule-based plan):

| max resident | policy | model loads | peak model memory (GB) |
|---|---|---|---|
| 2 | eager | 30 | 3.75 |
| 2 | lru | 6 | 6.66 |
| 2 | **plan** | **5** | **3.82** |
| 3 | lru | 6 | 10.01 |
| 3 | **plan** | **5** | **3.82** |

Plan-aware scheduling loads fewer models than LRU (-17%) while keeping peak memory almost as low
as eager unloading. With one model resident, there is no choice to make, so all non-eager policies match.
These numbers count loads and estimated memory. Run the experiment with real models to measure time.

### Running the experiment

```bash
foresight experiment -a examples/sample_project --budget 8 --resident 1,2,3 --repeats 3
```

- Each run uses a fresh data folder with no result cache, so every configuration pays the full cost.
- Output goes to `.agent_data/experiments/<time>/`: `results.csv` (one row per run),
  `results.jsonl` and `summary.md` (mean ± sd per policy, change vs. LRU).
- Use `--no-planner-model` to give every run the same rule-based plan, and `--backend stub` for a quick dry run.
- For many tasks, pass `--questions tasks.jsonl` with lines like
  `{"id": "q1", "question": "...", "attachments": ["papers/"]}`.

## Where each part of the design lives

| Design section | Module |
|---|---|
| 8.1 User interface | [cli.py](foresight/cli.py) |
| 9 Orchestrator and planner | [orchestrator/core.py](foresight/orchestrator/core.py), [planner.py](foresight/orchestrator/planner.py) |
| 10 Seven models | [default_config.toml](foresight/default_config.toml) |
| 12 Multimodal pipeline | `Orchestrator._do_analyze_images` (ViT index, then VLM interpretation) |
| 13 MCP servers | [mcp/servers.py](foresight/mcp/servers.py) (research, filesystem, document, knowledge, vision, compute), [mcp/bridge.py](foresight/mcp/bridge.py) (real MCP server and client) |
| 14/15/17 Model Manager, dynamic loading, LRU + plan-aware eviction | [manager.py](foresight/manager.py) |
| 16/18 Memory-aware scheduling, context sizing, offloading | [scheduler.py](foresight/scheduler.py) |
| 19–21 Runtime layer (llama.cpp, vLLM, OpenAI-compatible) | [runtime/](foresight/runtime) |
| 22 Hardware-aware runtime, resource monitor | [hardware.py](foresight/hardware.py) |
| 7 (objective) Experimental evaluation | [metrics.py](foresight/metrics.py), [bench.py](foresight/bench.py) |
| Vector DB | [vectordb.py](foresight/vectordb.py), [knowledge.py](foresight/knowledge.py) |
| Verification (critic) | [orchestrator/verifier.py](foresight/orchestrator/verifier.py) |

### Key behaviours

- **Feasibility before performance.** The scheduler scores models as
  `suitability − w_mem·memory − w_load·load_cost − w_lat·latency`.
  It only considers models that fit the budget. Load cost is learned from measured load times.
- **One process per loaded model** (`llama-server`). Unloading a model stops its process, so the OS gets all of its RAM and VRAM back.
- **Context-size control.** The scheduler uses the smallest context from `[2048, 4096, 8192]` that fits the prompt.
  If the prompt is bigger than that, it uses the largest context that fits in memory.
  The evidence given to the researcher is trimmed to the chosen context.
- **GPU offload.** The number of layers on the GPU (`-ngl`) is set from the free VRAM.
- **Stages are batched by model** so they don't thrash on a 1-model machine.
  Example: the critic extracts all claims first, then the embedder retrieves evidence for all of them, then the critic judges all of them.
- **The critic loop.** If more than 40% of claims are unsupported or contradictory, the agent retrieves more evidence for those claims and rewrites the answer once.
- **Result caching.** Model outputs are cached on disk, so repeating a stage doesn't need the model again.
- **Safety.** File tools only work inside allowed folders. Running model-written Python is off by default (`[tools] allow_code_execution`). Network tools can be turned off with `--offline`.

## Tests

```bash
pytest -q
```

The 31 tests cover:
- LRU, memory-pressure, eager and plan-aware eviction, pinning, infeasible loads
- the experiment runner
- context selection and GPU offload
- ingestion of PDF, DOCX, PPTX, XLSX, HTML, JSON and CSV
- the vector store, the tool registry and the file sandbox
- planner plan repair and the critic's verdicts
- a full end-to-end run on a research folder
- the llama.cpp backend, run against a fake `llama-server` (process start/stop, chat, embeddings, images)
- a real MCP stdio server ↔ client round trip

## Not implemented / limitations

- The optional VAE / latent component (design section 11) is not included.
- OCR uses `pytesseract` if it is installed. Otherwise it asks the VLM to transcribe the text.
- Stub-backend answers come from extracting sentences and matching keywords. Use them to test the pipeline or as a baseline in experiments, not for actual research conclusions.
- The memory figures for each model are estimates (weights × 1.1 + KV cache). For real runtime processes, `bench` and the reports also show the measured RSS.

## License

The code is released under the [MIT License](LICENSE).

Model weights are **not** included in this repository. Each model downloaded by
`scripts/download_models.py` comes with its own license (see its Hugging Face model card),
and you must follow those terms when you use it.
