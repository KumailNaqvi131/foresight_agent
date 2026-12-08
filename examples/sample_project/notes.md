# Notes

Open question: does 4-bit quantization combined with KV-cache eviction keep a 7B model under 5 GB at 8192 tokens?

The swapping paper reports 2.3 s per model switch, which matters for pipelines with many short stages.
