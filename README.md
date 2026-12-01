# llama.f1x

**LLaMA / Qwen2 inference runtime written in [F1ux](https://github.com/hecan3d/f1ux)** — compact, self-contained LLM inference engine (~1,800 lines in a single [`llama.f1x`](llama.f1x) source file) with cross-platform memory-mapped model loading, zero-allocation inference loop, AVX2/FMA CPU execution, and a resident CUDA GPU pipeline.

---

## Features

- **Dual Format Support**
  - **GGUF (v2 / v3):** Cross-platform zero-copy `mmap` (`CreateFileMappingA` on Windows, `mmap` on Linux/macOS) with support for `F32`, `Q4_K`, `Q8_0`, and `Q6_K` quantized weights, plus a built-in GGUF BPE tokenizer.
  - **HuggingFace `.safetensors`:** Loads `model.safetensors` alongside `config.json` and `tokenizer.json` using the `ml.*` tensor engine.
- **Zero-Allocation Execution**
  - Pre-allocated layer/scratch buffers with in-place and destination-passing ops (`_into` / `_inplace`: `rms_norm_into`, `matmul_q*_into`, `rope*_inplace`, `silu_mul_into`, `attention_step_into`, `add_inplace`) — zero heap allocations inside the token generation loop.
  - Zero-copy in-place tensor reshaping between attention heads and flat projections.
- **Model Architecture**
  - LLaMA & Qwen2 (`arch: llama` / `qwen2`, with ChatML formatting in interactive GGUF chat)
  - Grouped-Query Attention (GQA: `n_heads` / `n_kv_heads`)
  - Rotary Position Embeddings (RoPE, including NeoX-style with precomputed sin/cos tables)
  - KV-cache context management
  - Temperature & top-p (nucleus) sampling
- **Compute Backends**
  - **CPU:** Multi-threaded AVX2 / FMA vectorized kernels (`matmul_q*`, `attention_step` parallelized across heads with AVX2 AXPY accumulation)
  - **GPU:** Resident CUDA pipeline (`--gpu` flag or `/gpu` / `/cpu` live switching in chat) — keeps activations and KV-cache in VRAM across layers on a dedicated CUDA stream without per-layer `DtoH`/`HtoD` round-trips or synchronous barriers.
- **Interactive CLI Chat**
  - ANSI-colored terminal UI with live context tracking and runtime commands

---

## Quick Install

**Linux / macOS:**
```sh
curl -fsSL https://raw.githubusercontent.com/hecan3d/llama.f1x/main/install.sh | sh
```

**Windows (PowerShell):**
```powershell
irm https://raw.githubusercontent.com/hecan3d/llama.f1x/main/install.ps1 | iex
```

Prebuilt binaries are also available in [`dist/`](dist/):
- `dist/llama-windows-x64.exe` (Windows x64)
- `dist/llama-linux-x64` (Linux x64)
- `dist/llama-macos-x64` (macOS x64 / Rosetta 2)

---

## Usage

```text
llama <model.safetensors | model.gguf> [options]
```

### Options

| Flag | Description | Default |
| :--- | :--- | :--- |
| `-t <path>` | Path to `tokenizer.json` (for `.safetensors`) | `<dir>/tokenizer.json` |
| `-p <text>` | Single-turn prompt (omit for interactive CLI chat) | — |
| `-i` | Force interactive CLI chat after initial prompt | `false` |
| `-n <int>` | Max tokens to generate per turn | `64` |
| `--temp <f>` | Sampling temperature (`0.0` = greedy) | `0.8` |
| `--topp <f>` | Top-p nucleus sampling threshold | `0.9` |
| `--seed <int>` | RNG seed | `1337` |
| `--gpu` | Enable CUDA/ROCm GPU acceleration if available | `false` |

### Examples

**Interactive chat with a GGUF model:**
```powershell
.\llama.exe model-q4_k.gguf -i --gpu -n 256
```

**Single-turn generation with `.safetensors`:**
```powershell
.\llama.exe .\sf_test\model.safetensors -p "hello" -n 16 --temp 0.0
```

---

## Interactive Chat Commands

Inside the interactive CLI (`you > `), you can control the runtime on the fly:

| Command | Action |
| :--- | :--- |
| `/help` | Show available commands |
| `/info` | Show active device, sampling config, and KV-cache usage |
| `/reset` or `/clear` | Clear KV-cache context (`pos = 0`) |
| `/temp <f>` | Change sampling temperature (`0.0` = greedy) |
| `/steps <n>` | Change max tokens per reply |
| `/gpu` / `/cpu` | Switch between CUDA GPU and CPU AVX2 backends |
| `/exit` or `/quit` | Exit the runtime |

---

## Synthetic Test Model

You can generate a tiny 1-layer `.safetensors` test model (`dim=16`, `4` heads, `2` KV heads, `vocab=16`) using [`make_safetensors_test.py`](make_safetensors_test.py):

```powershell
python make_safetensors_test.py
.\llama.exe .\sf_test\model.safetensors -p "hello" -n 8
```

This outputs `model.safetensors`, `config.json`, and `tokenizer.json` into `sf_test/`.

---

## Project Structure

```text
llama.f1x/
├── llama.f1x                  # Complete runtime source (GGUF, Safetensors, BPE, CLI)
├── make_safetensors_test.py   # Generator for a minimal synthetic Safetensors test model
├── sf_test/                   # Generated test model (config.json, model.safetensors, tokenizer.json)
└── README.md
```
