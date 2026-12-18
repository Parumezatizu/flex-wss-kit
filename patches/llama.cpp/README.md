# `llama.cpp` Patch: Norm-Layer WSS × Batched FLEx

This patch (`norm-wss-batched-flex.patch`, 11 files, `+333 / -6` lines) adds **Norm-Layer Weight-Space Sampling (WSS)** and **2-slot Batched Failure Logit Extrapolation (FLEx)** to `llama.cpp` and `llama-server`.

- **Upstream base commit**: `0c93da0d76cbbb62489684e048407cfeff73bd31` (`ggml-org/llama.cpp`)
- **VRAM overhead**: `+0 MiB` (norm tensors are `< 2 MiB` total and modified in-place; FLEx shares the existing KV cache via a companion `flex_seq_id` slot)
- **Throughput**: `98.1%–98.3%` of greedy baseline (`46.86–46.95 tok/s` vs `47.78 tok/s` baseline on `Qwen3.5-9B-Q4_K_M`, 2.11× faster than naive serial FLEx)

---

## 1. Apply the Patch

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout 0c93da0d76cbbb62489684e048407cfeff73bd31
git apply /path/to/flex-wss-kit/patches/llama.cpp/norm-wss-batched-flex.patch
```

---

## 2. Build Instructions

### CUDA (NVIDIA)
```bash
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j --target llama-server llama-cli
```

### ROCm / HIP (AMD)
```bash
cmake -B build -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100 -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j --target llama-server llama-cli
```
*(Replace `gfx1100` with your GPU architecture, e.g. `gfx1200`, `gfx1101`, `gfx90a`.)*

### Vulkan (Cross-Platform GPU)
```bash
cmake -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j --target llama-server llama-cli
```

### CPU
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j --target llama-server llama-cli
```

---

## 3. Launch `llama-server`

```bash
./build/bin/llama-server \
  -m /path/to/model.gguf \
  -ngl 99 -c 8192 -np 2 \
  --host 127.0.0.1 --port 8080
```

> **Note on `-np` (parallel slots)**: Batched FLEx allocates a companion KV sequence (`flex_seq_id`) per active FLEx request. If you run `-np 1`, `llama-server` still supports single-request FLEx when `n_seq_max >= 2` or `-np 2` is configured.

### CLI Flags (for `llama-cli` / default `llama-server` sampling)
| Flag | Default | Description |
|---|---:|---|
| `--wss-scale <float>` | `0.0` | Norm-layer perturbation scale (`0.0` = disabled, recommended `0.05–0.10`) |
| `--wss-seed <uint32>` | `LLAMA_DEFAULT_SEED` | Deterministic PRNG seed for norm-layer perturbation |
| `--flex-lambda <float>` | `0.0` | FLEx extrapolation weight $\lambda$ (`0.0` = disabled, recommended `0.3–0.5`) |
| `--flex-alpha <float>` | `0.01` | FLEx plausibility threshold $\alpha \in (0, 1]$ |

---

## 4. `/v1/chat/completions` JSON API

All parameters can be overridden **per request** without restarting the server.

### Norm-Layer WSS Only
```json
{
  "model": "local-model",
  "messages": [
    {"role": "user", "content": "Write a Python function to find all words of length >= 4."}
  ],
  "temperature": 0.0,
  "cache_prompt": false,
  "wss_scale": 0.08,
  "wss_seed": 5001
}
```

### Norm-Layer WSS + Batched FLEx
```json
{
  "model": "local-model",
  "messages": [
    {"role": "user", "content": "Write a Python function to find all words of length >= 4."}
  ],
  "temperature": 0.0,
  "cache_prompt": false,
  "wss_scale": 0.08,
  "wss_seed": 5001,
  "flex_lambda": 0.4,
  "flex_alpha": 0.01,
  "flex_neg_messages": [
    {"role": "user", "content": "Write a Python function to find all words of length >= 4."},
    {"role": "assistant", "content": "import re\ndef find_char_long(text):\n    return re.findall(r'[A-Za-z]{4,}', text)"},
    {"role": "user", "content": "That solution failed on inputs containing digits and underscores."}
  ]
}
```

---

## 5. Implementation Summary

- **`src/llama-model.cpp` / `include/llama.h`**: Implements `llama_model_perturb_norms()` to lazily snapshot F32 normalization weights (`*norm*.weight`) on first use, apply $\widetilde{W} = W + s \cdot \mathrm{RMS}(W) \cdot \varepsilon$ deterministically from `wss_seed`, and restore exact original bytes when `wss_scale <= 0`.
- **`tools/server/server-context.cpp`**: Adds a companion `flex_seq_id` per slot, packs both the clean token and failure-context token into a **single `llama_batch` (`n_tokens = 2`, both `output = true`)** for a single `llama_decode()` call per step, and applies the FLEx plausibility mask & logit extrapolation before sampling.
