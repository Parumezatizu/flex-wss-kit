# flex-wss-kit

**Zero-retraining, <2% overhead inference-time search for local LLMs — across `llama.cpp`, `Strata`, and `vLLM`.**

`flex-wss-kit` combines two complementary test-time exploration techniques into a unified, OpenAI-compatible inference kit:

1. **Norm-Layer Weight-Space Sampling (WSS)** (*arXiv:2612.27227*) — Keeps decoding greedy (`temperature=0.0`) while applying tiny, deterministic Gaussian perturbations ($\widetilde{W} = W + s \cdot \mathrm{RMS}(W) \cdot \varepsilon$) exclusively to normalization layers (`< 0.01%` of weights, `< 2 MiB`, exact byte-level restore on `wss_scale=0`).
2. **Failure Logit Extrapolation (FLEx)** (*arXiv:2612.21487*) — Evaluates clean ($z_c$) and failure-history ($z_f$) contexts in lockstep, extrapolating away from failed attractors within a plausibility mask: $z(v) = (1+\lambda)z_c(v) - \lambda z_f(v)$ for $z_c(v) \ge \max_w z_c(w) + \ln \alpha$.

[日本語版 README はこちら (README.ja.md)](README.ja.md) · [Detailed Benchmark Report (Japanese)](docs/BENCHMARK_REPORT.ja.md)

---

## Headline Results

| Benchmark / Metric | Baseline | `flex-wss-kit` | Gain |
|---|---|---|---|
| **MBPP+ ($N=100$, `Qwen3.5-9B-Q4_K_M`)** | `65.0%` (Greedy) / `76.0%` (Self-Repair) | **`87.0%`** (`WSS + FLEx`) | **`+22.0 pt`** ($p < 0.001$) / **`+11.0 pt`** ($p = 0.0192$), **fastest** (`692.5s`) |
| **Batched FLEx Speed & VRAM (`llama.cpp`)** | `22.17 tok/s` (serial FLEx) | **`46.86 tok/s`** (**`98.1%`** of baseline) | **`2.11×` speedup**, **`+0 MiB` VRAM** (`5,577.77 MiB`) |
| **LiveCodeBench Med/Hard ($N=16$)** | `12.5%` (Greedy & `Temp=0.7`: `0/10` hard) | **`25.0%`** each (`WSS` / `FLEx`), **`31.3%`** union | **`2.0×`–`2.5×`** pass rate |
| **Strata + `Qwen4-35B-A3B` Prefix FLEx + MTP** | `7.5 tok/s` (early unoptimized) | `61.1` → **`87.95 tok/s`** | **`11.7×` speedup**, zero-swap on 16 GB VRAM |
| **DSH Autonomous Agent MoD CTF (5 tasks)** | `1 / 5` (`Temp=0.7`, real flags) | **`3 / 5`** (`Norm-Layer WSS`), `2 / 5` (`FLEx`, `WSS+FLEx`) | **`3×` real-flag solves** |

---

## Benchmark Charts

### 1. MBPP+ ($N=100$): Accuracy, Hard-Problem Recovery, and Wall Time
![MBPP+ N=100 Comparison](docs/charts/fig1_mbpp100_comparison.png)

### 2. Batched FLEx Optimization (`22.2 → 46.9 tok/s`, `+0 MiB` VRAM)
![Batched FLEx Speed Optimization](docs/charts/fig2_speed_optimization.png)

### 3. Cross-Benchmark Comparison: MBPP+ vs. LiveCodeBench Med/Hard
![Cross-Benchmark Comparison](docs/charts/fig3_cross_benchmark.png)

---

## Repository Layout

```
flex-wss-kit/
├── patches/
│   ├── llama.cpp/
│   │   ├── norm-wss-batched-flex.patch   # Unified diff vs ggml-org/llama.cpp@0c93da0d
│   │   └── README.md                     # Build & API guide (CUDA / ROCm HIP / Vulkan / CPU)
│   └── strata/
│       ├── norm-wss-prefix-flex-mtp.patch# Norm-Layer WSS + 2-slot FLEx + Prefix FLEx + MTP
│       └── README.md                     # Strata build & flex_max_tokens guide
├── vllm/
│   ├── vllm_flex_wss.py                  # Version-agnostic PyTorch/vLLM controller & --self-test
│   └── README.md                         # Usage without vllm==0.23.0 scheduler lock-in
├── proxy/
│   ├── flex_wss_proxy.py                 # Zero-dependency OpenAI HTTP/SSE proxy + /_control
│   └── README.md                         # Attach DSH, OpenCode, Codex, etc.
└── docs/
    ├── BENCHMARK_REPORT.ja.md            # Full experimental report (Japanese)
    └── charts/                           # 300-DPI PNG charts
```

---

## Unified OpenAI-Compatible API Specification

All three engines (and `proxy/flex_wss_proxy.py`) share the same per-request JSON fields on `POST /v1/chat/completions`:

| Field | Type | Default | `llama.cpp` | `Strata` | `vLLM` | Description |
|---|---|---:|:---:|:---:|:---:|---|
| `wss_scale` | `float` | `0.0` | ✅ | ✅ | ✅ | Norm-layer perturbation scale (`0.0` = exact restore) |
| `wss_seed` | `int` | `0` | ✅ | ✅ | ✅ | Deterministic PRNG seed (`<= 0` = random per request) |
| `flex_lambda` | `float` | `0.0` | ✅ | ✅ | ✅ | FLEx extrapolation weight $\lambda$ (`0.0` = disabled) |
| `flex_alpha` | `float` | `0.01` | ✅ | ✅ | ✅ | FLEx plausibility mask threshold $\alpha \in (0, 1]$ |
| `flex_neg_messages` | `array` | `[]` | ✅ | ✅ | ✅ | Failure conversation history for $z_f$ |
| `flex_max_tokens` | `int` | `0` | — | ✅ | ✅ | Prefix FLEx steps before resuming fast/MTP decoding (`0` = full) |

---

## Quick Verification (No GPU Required)

```bash
python3 vllm/vllm_flex_wss.py --self-test
python3 proxy/flex_wss_proxy.py --self-test
```

---

## Citations

If you use `flex-wss-kit` in your research or projects, please cite the underlying papers:

- **Norm-Layer Weight-Space Sampling (WSS)**: `arXiv:2612.27227`
- **Failure Logit Extrapolation (FLEx)**: `arXiv:2612.21487`

## License

Released under the [MIT License](LICENSE).
