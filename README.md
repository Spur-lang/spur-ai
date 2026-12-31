# Spur AI (`Spur-lang/spur-ai`)

[![License: MIT](https://img.shields.io/badge/license-MIT-green)](./LICENSE)

Official **pure-Spur LLM SDK (`spur::ai`)** and **n-dimensional tensor compute & autograd (`spur::tensor`)** library for the **[Spur](https://spur-lang.org)** programming language — zero `unsafe`, `effects [alloc]`, zero external C/Python runtime required.

> **Compute backend status (honest scope):** All `spur::tensor` operations — including `src/tensor/gpu_accel.spur` (`tensorMatmulGpu*` and `tensorFlashAttentionGpu*`) — currently execute on the **pure-Spur CPU backend** and explicitly report `backendName: "cpu-fallback"`, `spirvWordCount: 0`, and `shaderSource: ""`. Live SPIR-V / Metal 3 / WGSL GPU kernel execution is **on the roadmap** and has not shipped yet.

## What Ships Today

| Directory | Namespace | Status | What Actually Executes Today |
| --- | --- | --- | --- |
| [`src/ai/`](src/ai) | `spur::ai` | **Shipped & tested** | Pure-Spur (`effects [alloc]`, zero `unsafe`, transport-agnostic) LLM codecs and artifact readers: OpenAI-compatible chat & tool calling (`agent.spur`), Anthropic Messages API (`anthropic.spur`), MCP JSON-RPC 2.0 (`mcp.spur`), SSE stream parser (`sse.spur`), BPE tokenizer (`bpe.spur`), GGUF v2/v3 reader (`gguf.spur`), Q4_0/Q8_0/FP16 quantization (`quant.spur`), and Safetensors weight reader (`weights.spur`). Pair with `stdlib::http` / `spur::http2` for network I/O. |
| [`src/tensor/`](src/tensor) | `spur::tensor` | **Shipped & tested (CPU)** | Pure-Spur `Float64` CPU tensor compute: strided `Tensor` views, slicing, transposes, and broadcasting (`tensor.spur`); CPU `matmul`, `softmax`, `rmsNorm`, `layerNorm`, activations, and causal/unmasked `scaledDotProductAttention` (`ops.spur`); reverse-mode autograd `GradTape` for add/mul/matmul/ReLU/sum (`grad.spur`). |
| [`src/tensor/gpu_accel.spur`](src/tensor/gpu_accel.spur) | `spur::tensor` | **Shipped API (CPU fallback)** | Stable dispatch signatures (`TensorGpuSpirvCoopMat`, `TensorGpuMslSimdgroup`, `TensorGpuWgslTiled`), 2D shape validation, and execution reports (`TensorGpuMatmulReport`, `TensorGpuAttentionReport`) backed today by pure-Spur CPU `matmul` and `scaledDotProductAttention` with explicit `backendName: "cpu-fallback"` reporting (verified by [`src/tensor/gpu_accel_tests.spur`](src/tensor/gpu_accel_tests.spur)). |

## Roadmap (Not Yet Shipped)

Guided by Spur's [`TENETS.md`](https://github.com/Spur-lang/spur/blob/main/docs/TENETS.md) (explicit effects, zero hidden dispatch, verifiable boundaries) and [`AUDIT_GUIDE.md`](https://github.com/Spur-lang/spur/blob/main/docs/AUDIT_GUIDE.md) (honest capability tiers and clean pure-Spur vs FFI separation), the following capabilities are planned:

- [ ] **Live GPU Kernel Dispatch (`gpu_accel.spur`):** Emit and execute real SPIR-V cooperative-matrix (`TensorGpuSpirvCoopMat`), Metal 3 simdgroup-matrix (`TensorGpuMslSimdgroup`), and tiled WGSL (`TensorGpuWgslTiled`) compute shaders over [`Spur-lang/spur-gfx`](https://github.com/Spur-lang/spur-gfx) / native GPU backends, keeping `gpu_accel_tests.spur` as a CPU parity oracle.
- [ ] **Data-Center GPU & Low-Precision Compute:** Native `nvptx64` / `amdgcn` lowering, hardware matrix ops (PTX `mma`/`wgmma`, AMD `MFMA`), compact `Float16`/`BF16`/`Float32` storage, fused quantized matmul kernels, and end-to-end local model inference (tracked under `D2` in [`Spur-lang/spur/docs/ROADMAP.md`](https://github.com/Spur-lang/spur/blob/main/docs/ROADMAP.md)).
- [ ] **Expanded Autograd & Transport Clients:** Backward passes for softmax/norms/attention on `GradTape`, plus explicit `effects [alloc, net]` HTTP/SSE streaming client wrappers over `stdlib::http`.

## Quick Start (`package.spur` + `spur pkg`)

```spur
package my_agent "0.1.0"
  entry app::main
  sources ["src"]
  use spur::ai "0.1.0"
  use spur::tensor "0.1.0"
end
```

```bash
spur pkg update                    # resolve spur::ai & spur::tensor -> spur.lock
spur pkg install                   # frozen install into ~/.cache/spur/pkg/<sha256>/
spur pkg fork spur::ai             # optional: fork locally into ./forks/spur.ai + record override
```

## Quick Example (`spur::tensor` + `spur::ai`)

```spur
use spur::tensor
use spur::ai

function dotMatrix() returns Result<Tensor, TensorError> effects [alloc]
do
  let a = try tensorFromList([1, 2], [1.0, 2.0])
  let b = try tensorFromList([2, 1], [3.0, 4.0])
  return matmul(a, b)                                -- [[11.0]] on pure-Spur CPU
end

function chatPayload() returns Result<String, AgentError> effects [alloc]
do
  let req = ChatRequest(
    model: "claude-sonnet-4-5",
    systemPrompt: "Be concise.",
    messages: [chatMessage(ChatRole::User, "Summarize Spur value semantics.")],
    tools: listNew(),
    responseSchemaName: "",
    responseSchemaJson: "",
    tokenLimit: 256,
    stream: false,
  )
  return buildOpenAiChatRequest(req)
end
```

## Local Verification

```bash
spur fmt --check src/ai/*.spur src/tensor/*.spur
spur check --stdlib=/path/to/spur/stdlib src/ai/*.spur
spur check --stdlib=/path/to/spur/stdlib src/tensor/*.spur
spur test --native --stdlib=/path/to/spur/stdlib src/ai/*.spur
spur test --native --stdlib=/path/to/spur/stdlib src/tensor/*.spur
```

## 6-Repo Spur Ecosystem

| Repository | Scope |
| --- | --- |
| [**`Spur-lang/spur`**](https://github.com/Spur-lang/spur) | Self-hosted compiler (`spur` / `spur3`), `spur-pkg`, lean core stdlib, pure-Spur runtime, proofs |
| [**`Spur-lang/spur-packages`**](https://github.com/Spur-lang/spur-packages) | 10 official packages (`csv`, `sqlite`, `toml`, `compress`, `archive`, `http2`, `ws`, `dns`, `tls_pq`, `audio`) |
| [**`Spur-lang/spur-gfx`**](https://github.com/Spur-lang/spur-gfx) | 2D/3D GPU engine, live Metal 3 / Vulkan 1.3 / WebGPU bindings, zero-JSPI `spur-web` browser runtime |
| [**`Spur-lang/spur-ui`**](https://github.com/Spur-lang/spur-ui) | Cross-platform routing (`spur::ui::router`) and deterministic iOS/Android `spur-mobile` bundlers (UI widget framework in progress) |
| [**`Spur-lang/spur-ai`**](https://github.com/Spur-lang/spur-ai) | **This repo** — Pure-Spur LLM SDK (`spur::ai`) and tensor compute & autograd (`spur::tensor`; CPU fallback today, GPU kernels in progress) |
| [**`Spur-lang/spur-bootstrap`**](https://github.com/Spur-lang/spur-bootstrap) | Frozen Stage-0 Rust seed compiler for reproducible cold bootstrap (accepts `.spur` & `.sal`) |

## License

[MIT](./LICENSE)
