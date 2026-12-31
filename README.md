# `spur-ai` — Spur LLM SDK & `spur::tensor` Compute

`spur-ai` is the official AI, LLM tooling, and tensor computation package for the [Spur](https://github.com/Spur-lang/spur) programming language.

## Modules

### `spur.ai` (`src/ai/`)

Pure-Spur LLM SDK and model-artifact tooling:

- [`src/ai/agent.spur`](src/ai/agent.spur) — Chat/tool-calling data model (`ChatRequest`, `ChatResponse`, `ToolDefinition`, `ToolCall`), structured JSON schema handling, and OpenAI-compatible wire encoders/decoders.
- [`src/ai/anthropic.spur`](src/ai/anthropic.spur) — Anthropic Messages API request encoding, response parsing, and tool-use content blocks.
- [`src/ai/mcp.spur`](src/ai/mcp.spur) — Model Context Protocol (MCP) JSON-RPC 2.0 request/response encoding and tool invocation helpers.
- [`src/ai/sse.spur`](src/ai/sse.spur) — Server-Sent Events (SSE) incremental stream parser.
- [`src/ai/bpe.spur`](src/ai/bpe.spur) — Byte-Pair Encoding (BPE) tokenizer.
- [`src/ai/gguf.spur`](src/ai/gguf.spur) — GGUF v2/v3 model file header, metadata, and tensor table reader.
- [`src/ai/quant.spur`](src/ai/quant.spur) — Q4_0 / Q8_0 / FP16 quantization & dequantization primitives.
- [`src/ai/weights.spur`](src/ai/weights.spur) — Safetensors & GGUF weight loading utilities.

### `spur.tensor` (`src/tensor/`)

Pure-Spur n-dimensional tensor math, autograd, and GPU-accelerated dispatch entrypoints:

- [`src/tensor/tensor.spur`](src/tensor/tensor.spur) — Strided `Tensor` layout, shapes, indexing, broadcasting, views, and contiguous materialization.
- [`src/tensor/ops.spur`](src/tensor/ops.spur) — Matrix multiplication (`matmul`), elementwise ops, reductions, softmax, layer norm, and `scaledDotProductAttention`.
- [`src/tensor/grad.spur`](src/tensor/grad.spur) — Reverse-mode automatic differentiation tape and backward passes.
- [`src/tensor/gpu_accel.spur`](src/tensor/gpu_accel.spur) — `tensorMatmulGpu` and `tensorFlashAttentionGpu` with honest CPU fallback reporting across SPIR-V, MSL, and WGSL backend tags.

## Local Development & Verification

```bash
spur3 fmt --check src/ai/*.spur src/tensor/*.spur
spur3 check --stdlib /path/to/spur/stdlib src/ai/*.spur
spur3 check --stdlib /path/to/spur/stdlib src/tensor/*.spur
spur3 test --native --stdlib /path/to/spur/stdlib src/ai/*.spur
spur3 test --native --stdlib /path/to/spur/stdlib src/tensor/*.spur
```

## License

MIT — see [LICENSE](LICENSE).
