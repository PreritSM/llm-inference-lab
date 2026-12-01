# Inference Engineering Portfolio

LLM inference projects, each with a number measured against a named baseline, a committed script to
reproduce it, and a results JSONL that records the GPU, library versions and git SHA.
By Prerit ([@PreritSM](https://github.com/PreritSM)).

## Results

| # | Project | Headline result | Baseline | Hardware | Status |
|---|---|---|---|---|---|
| 4 | [Grammar-constrained decoding](p04-grammar-constrained-decoding/) | _TBD_ | unconstrained decoding | Colab L4 | In progress |
| 7a | [Speculative decoding 1B → 8B](p07-speculative-decoding/) | _TBD_ | target alone | Colab L4 | Not started |
| 1 | [Triton fused RMSNorm + residual](p01-triton-rmsnorm/) | _TBD_ | PyTorch eager | Colab L4 | Not started |
| 6a | [BF16 vs FP8 vs INT4](p06-quantization/) | _TBD_ | BF16 | Colab L4 | Not started |
| 6b | [NVFP4 on Blackwell](p06-quantization/) | _TBD_ | FP8 (same GPU) | Colab G4 | Not started |
| 7b | [Speculative decoding 1B → 70B 4-bit](p07-speculative-decoding/) | _TBD_ | target alone | Colab A100 80GB | Not started |
| 12 | [vLLM vs SGLang vs TensorRT-LLM](p12-serving-benchmark/) | _TBD_ | vLLM defaults | RTX 4090 | Not started |
| 9 | [Semantic cache gateway](p09-semantic-cache/) | _TBD_ | no cache | Colab T4 | Not started |
| 10 | [Complexity router](p10-complexity-router/) | _TBD_ | all-API | Colab L4 + API | Not started |
| 11 | [WebGPU edge fallback](p11-webgpu-fallback/) | _TBD_ | primary path, no fault | RTX 4070 Laptop (browser) | Not started |
| 3 | [Hierarchical KV-cache offload](p03-kv-cache-offload/) | _TBD_ | vLLM no offload; LMCache | Colab L4 | Not started |
| 2 | [Disaggregated prefill/decode](p02-disaggregated-prefill-decode/) | _TBD_ | combined serving | 2× RTX 3090 | Not started |
| 5a | [MoE expert parallelism](p05-moe-expert-parallel/) | _TBD_ | single-GPU MoE | 2× RTX 3090 | Not started |
| 5b | [MoE all-to-all: NVLink vs PCIe](p05-moe-expert-parallel/) | _TBD_ | P2P disabled | 2× A100 SXM4 | Not started |
| 8 | [Queue-based GPU autoscaler](p08-gpu-autoscaler/) | _TBD_ | static instances | kind + Vast 3090 | Not started |

## How the numbers are produced

- Developed and tested in Colab dev sessions on the cheapest GPU that works (usually a T4); final numbers come
  from measurement runs on each project's target GPU (Colab L4/A100/G4, or Vast for Docker, multi-GPU and NVLink).
- Cloud runs are committed scripts at a pinned commit (`colab/launcher_cell.py` or `scripts/vast_run.sh`).
- Timing: warmup, CUDA sync, median and p90. Fixed seeds. Every config knob is in the record.
- Results: `<project>/results/*.jsonl`, tagged `<project>-results-v<n>`.

## Layout

`common/` shared helpers · `colab/` dev-session notebook + measurement launcher · `pNN-*/` projects · `writeups/` posts · `sprint/` planning.
