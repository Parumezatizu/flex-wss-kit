# vLLM Integration: Version-Agnostic Norm-Layer WSS + FLEx

`vllm_flex_wss.py` provides a clean, self-contained implementation of **Norm-Layer Weight-Space Sampling (WSS)** and **Failure Logit Extrapolation (FLEx)** for **vLLM** and PyTorch models.

## Why Version-Agnostic?

The original FLEx reference codebase (`arXiv:2612.21487`) monkey-patches internal vLLM scheduler and model-runner classes pinned to `vllm==0.23.0`, making it incompatible with newer vLLM v0/v1 releases.

`vllm_flex_wss.py` avoids internal scheduler lock-in by using only:
- Public PyTorch `model.named_parameters()` (`*norm*.weight`) via `llm.apply_model(...)`
- Vectorized PyTorch `flex_extrapolate_logits(logits_c, logits_f, lam, alpha)`
- Standard OpenAI-compatible request fields (`wss_scale`, `wss_seed`, `flex_lambda`, `flex_alpha`, `flex_max_tokens`)

---

## Quick Start

### 1. Run Self-Test (No GPU or vLLM Required)
```bash
python3 vllm_flex_wss.py --self-test
```
Verifies:
- Lazy snapshot of `*norm*.weight` tensors (leaving non-norm weights untouched)
- Deterministic perturbation by `wss_seed`
- Exact restoration when `wss_scale <= 0`
- FLEx plausibility mask (`z_c >= max(z_c) + log(alpha)`) and logit extrapolation math
- `VllmFlexWssEngine` prefix mode (`flex_max_tokens`) switching cleanly back to standard decoding

### 2. Python API Usage with `vllm.LLM`
```python
from vllm import LLM, SamplingParams
from vllm_flex_wss import NormWssController, flex_extrapolate_logits

llm = LLM(model="Qwen/Qwen3-8B")
wss = NormWssController()

# Attempt 1: Norm-Layer WSS (seed=5001, scale=0.08) with greedy decoding
llm.apply_model(lambda m: wss.apply(m, scale=0.08, seed=5001))
outputs = llm.chat(messages, sampling_params=SamplingParams(temperature=0.0, max_tokens=1024))

# Restore exact original weights
llm.apply_model(lambda m: wss.restore(m))
```

### 3. OpenAI-Compatible Server Skeleton
```bash
pip install vllm torch
python3 vllm_flex_wss.py --serve --model Qwen/Qwen3-8B --port 8000
```
