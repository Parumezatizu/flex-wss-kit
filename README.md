# flex-wss-kit

**Zero-retraining, <2% overhead inference-time search for local LLMs — across `llama.cpp`, `Strata`, and `vLLM`.**

`flex-wss-kit` combines two complementary test-time exploration techniques into a unified, OpenAI-compatible inference kit:

1. **Norm-Layer Weight-Space Sampling (WSS)** (*arXiv:2612.27227*) — Keeps decoding greedy (`temperature=0.0`) while applying tiny, deterministic Gaussian perturbations ($\widetilde{W} = W + s \cdot \mathrm{RMS}(W) \cdot \varepsilon$) exclusively to normalization layers (`< 0.01%` of weights, `< 2 MiB`, exact byte-level restore on `wss_scale=0`).
2. **Failure Logit Extrapolation (FLEx)** (*arXiv:2612.21487*) — Evaluates clean ($z_c$) and failure-history ($z_f$) contexts in lockstep, extrapolating away from failed attractors within a plausibility mask: $z(v) = (1+\lambda)z_c(v) - \lambda z_f(v)$ for $z_c(v) \ge \max_w z_c(w) + \ln \alpha$.

[日本語版 README はこちら (README.ja.md)](README.ja.md) · [Detailed Benchmark Report (Japanese)](docs/BENCHMARK_REPORT.ja.md)

---

## Headline Results

### Large-Scale Statistical Proof (2-Model Pooled $N=1{,}356$, Exact Two-Sided McNemar Test)

Across **Full MBPP+ ($378$)**, **Full HumanEval+ ($164$)**, and **Full MATH-500 ($500$)** on `Qwen2.5-Coder-7B-Instruct` (BF16, $N=1{,}042$) combined with `Qwen3.5-9B-Q4_K_M` ($N=314$):

| Comparison (`WSS + FLEx` vs.) | Pooled $N$ | Wins / Losses | Exact $p$-value | Finding |
|---|---:|---:|---:|---|
| vs. `Greedy` (`Qwen2.5-Coder-7B`) | `1,042` | **`136 / 0`** | **`2.30e-41`** | Massive hard-task recovery |
| vs. `FLEx-Placebo` (irrelevant negative prompt) | `1,042` | **`70 / 8`** | **`1.75e-13`** | **Causal proof**: actual failure trajectory matters |
| vs. `Norm-Layer WSS` alone | `1,042` | **`61 / 17`** | **`5.66e-07`** | **Synergy proof #1**: FLEx is statistically necessary |
| vs. `FLEx` alone | `1,042` | **`35 / 17`** | **`0.0175`** | **Synergy proof #2**: WSS is statistically necessary |
| vs. `Temp=0.7` (single model, `Qwen2.5-Coder-7B`) | `1,042` | **`43 / 25`** | **`0.0385`** | Significant over standard temperature sampling |
| vs. `Temp=0.7` (**2-model grand pooled**) | `1,356` | **`58 / 29`** | **`0.00248`** | **$2:1$ win ratio ($p < 0.003$)** |
| vs. `Temp=1.0` (**2-model grand pooled**) | `1,306` | **`56 / 35`** | **`0.0355`** | **Significant even over high-temperature $T=1.0$ ($p < 0.05$)** |

> **Per-Benchmark (`Qwen2.5-Coder-7B-Instruct`, $k=4$, BF16)**:
> - **MBPP+ ($378$)**: `WSS+FLEx` **`82.5%`** (47/113 hard, **341 attempts — fewest**) vs. `Temp=0.7` `81.2%` / `Temp=1.0` `82.8%` / `Placebo` `76.5%`
> - **HumanEval+ ($164$)**: `WSS+FLEx` **`87.8%`** (18/38 hard, **105 attempts — fewest**) vs. `Temp=0.7` `85.4%` / `Temp=1.0` `87.8%` (111 att) / `Placebo` `83.5%`
> - **MATH-500 ($500$)**: `WSS+FLEx` **`60.6%`** (**71/268 hard, #1 overall, 913 attempts — fewest**) vs. `FLEx` `59.2%` / `Temp=0.7` `58.8%` / `Temp=1.0` `57.6%` ($p=0.0489$ on MATH-500 alone) / `Placebo` `54.2%`
> - **Honest Note**: `Temp=1.0` stays competitive on sharp code models (MBPP+/HumanEval+) but degrades on competition math (MATH-500), whereas `WSS+FLEx` achieves top accuracy **and fewest total attempts (`1,359` vs. `1,406`/`1,411`)** across both code and math. Optimal `wss_scale` also varies by architecture (e.g., models with QK-Norm vs. standard RMSNorm).

### Engine & Agent Benchmarks

| Benchmark / Metric | Baseline | `flex-wss-kit` | Gain |
|---|---|---|---|
| **MBPP+ ($N=100$, `Qwen3.5-9B-Q4_K_M`)** | `65.0%` (Greedy) / `76.0%` (Self-Repair) | **`87.0%`** (`WSS + FLEx`) | **`+22.0 pt`** ($p < 0.001$) / **`+11.0 pt`** ($p = 0.0192$), **fastest** (`692.5s`) |
| **MBPP+ Hard $k=1..8$ Scaling (`Qwen3.5-9B`)** | `Temp=0.7` `51.4%` / `Temp=1.0` `57.1%` at $k=8$ | **`62.9%` at $k=4$**, **`68.6%` at $k=8$** | **Beats $T=0.7/1.0$ $k=8$ in half the attempts ($k=4$)** |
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

### 4. Large-Scale Multi-Benchmark ($N=1{,}042$, `Qwen2.5-Coder-7B-Instruct` BF16)
![Large-Scale Multi-Benchmark N=1042](docs/charts/fig4_colab_multi_benchmark_n1042.png)

### 5. Full MBPP+ ($N=378$, 113 Hard Tasks): Causal Placebo & Synergy Scaling ($k=1..4$)
![MBPP+ 378 Scaling Curve](docs/charts/fig5_colab_mbpp378_scaling.png)

---

## When to Use (Scope & Honest Limitations)

`flex-wss-kit` is designed for **test-time retry / exploration**, not as a passive drop-in boost for single-turn casual chat:

- **Failure signal required for FLEx**: The inference engine itself does not judge whether an answer is right or wrong. By default (`wss_scale=0`, `flex_lambda=0`), the server behaves as a standard OpenAI-compatible server. `proxy/flex_wss_proxy.py` likewise does not evaluate correctness — it is a transparent adapter that injects WSS/FLEx parameters set via `/_control` into unmodified clients.
- **Best practical use cases**:
  1. **Verifier-guided agents & coding/math loops**: Automatically trigger `WSS + FLEx` whenever unit tests, compilers, linters, or math/CTF checkers fail, passing the failed attempt in `flex_neg_messages`.
  2. **Chat UI "Regenerate" buttons**: A user clicking *Regenerate* is itself a failure signal — passing the rejected response in `flex_neg_messages` with `wss_scale > 0` prevents repeating the same bad answer.
  3. **Best-of-N / Majority Voting (no verifier needed)**: Use `Norm-Layer WSS` alone across multiple seeds to diversify greedy candidates before reranking or voting.
- **Self-hosted only**: Because Norm-Layer WSS perturbs normalization weights and FLEx extrapolates full-vocabulary logits, it requires a self-hosted engine (`llama.cpp`, `Strata`, or `vLLM`) and cannot be applied on top of closed commercial APIs.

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
├── benchmarks/
│   └── colab/                            # Standalone Colab runner & notebook (no repo push required)
└── docs/
    ├── BENCHMARK_REPORT.ja.md            # Full experimental report (Japanese)
    └── charts/                           # Optimized PNG charts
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
python3 benchmarks/colab/flex_wss_colab_runner.py --self-test
```

### Large-Scale Google Colab Reproduction

Reproducible Colab benchmark assets (`flex_wss_colab_runner.py` and `flex_wss_large_scale_eval.ipynb`, integrated from `flex-wss-colab`) live in [`benchmarks/colab/`](benchmarks/colab/). Upload `flex_wss_large_scale_eval.ipynb` to Google Colab (L4 or A100 GPU) and run cells 1–6 to reproduce the large-scale WSS + FLEx evaluations with checkpointing to Google Drive.

---

## Citations

If you use `flex-wss-kit` in your research or projects, please cite the underlying papers:

- **Norm-Layer Weight-Space Sampling (WSS)**: `arXiv:2612.27227`
- **Failure Logit Extrapolation (FLEx)**: `arXiv:2612.21487`

## License

Released under the [MIT License](LICENSE).
