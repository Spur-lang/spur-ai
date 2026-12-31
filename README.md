# Spur AI (`Spur-lang/spur-ai`)

[![License: MIT](https://img.shields.io/badge/license-MIT-green)](./LICENSE)

Official **pure-Spur LLM SDK (`spur::ai`)** and **n-dimensional tensor compute & autograd (`spur::tensor`)** package for the **[Spur](https://spur-lang.org)** programming language — zero `unsafe`, `effects [alloc]`, zero external C/Python runtime required.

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
  return matmul(a, b)                                -- [[11.0]]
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

## Modules

| Directory | Namespace | Highlights |
| --- | --- | --- |
| [`src/ai/`](src/ai) | `spur::ai` | OpenAI-compatible chat & tool calling (`agent.spur`), Anthropic Messages API (`anthropic.spur`), MCP JSON-RPC 2.0 (`mcp.spur`), SSE stream parser (`sse.spur`), BPE tokenizer (`bpe.spur`), GGUF v2/v3 reader (`gguf.spur`), Q4_0/Q8_0/FP16 quant (`quant.spur`), safetensors/GGUF weights (`weights.spur`). |
| [`src/tensor/`](src/tensor) | `spur::tensor` | Strided `Tensor` views & broadcasting (`tensor.spur`), `matmul`/`softmax`/`rmsNorm`/`layerNorm`/`scaledDotProductAttention` (`ops.spur`), reverse-mode autograd tape (`grad.spur`), and GPU dispatch with honest CPU fallback (`gpu_accel.spur`). |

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
| [**`Spur-lang/spur-ui`**](https://github.com/Spur-lang/spur-ui) | Cross-platform Web / Desktop / Mobile UI router and deterministic iOS/Android `spur-mobile` bundlers |
| [**`Spur-lang/spur-ai`**](https://github.com/Spur-lang/spur-ai) | **This repo** — Pure-Spur LLM SDK (`spur::ai`) and n-dimensional tensor compute & autograd (`spur::tensor`) |
| [**`Spur-lang/spur-bootstrap`**](https://github.com/Spur-lang/spur-bootstrap) | Frozen Stage-0 Rust seed compiler for reproducible cold bootstrap (accepts `.spur` & `.sal`) |

## License

[MIT](./LICENSE)
