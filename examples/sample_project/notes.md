# Research Notes: Running Multi-Model Agents on 8 GB Devices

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
