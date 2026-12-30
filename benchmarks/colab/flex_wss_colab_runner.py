#!/usr/bin/env python3
"""Large-Scale Colab Runner for Norm-Layer WSS + Batched/Prefix FLEx.

Designed for maximum statistical power (N) per Google Colab Compute Unit:
  - Auto-detects GPU VRAM (A100 80GB / A100 40GB / L4 24GB / T4 16GB)
    and selects optimal precision (BF16 vs 4-bit NF4) and batch sizes.
  - Zero vLLM wheel compilation pain: uses Colab's native PyTorch + Transformers.
  - True GPU-batched Norm-Layer WSS (*norm*.weight, works on BF16 and 4-bit NF4).
  - True GPU-batched 2B FLEx ([pos_batch; neg_batch] in one forward pass)
    with optional Prefix FLEx (`flex_max_tokens=256`) that slices KV cache
    back to B sequences after the prefix for ~2x speedup on long outputs.
  - Early-stop per task across k=1..K (saves 40-60% compute while keeping
    exact pass@1..K curves).
  - Incremental JSON checkpointing (Google Drive safe: resume anytime).
  - Benchmarks: mbpp_plus (378), humaneval_plus (164), math500 (500), gsm8k (1319).
  - Automatic exact two-sided McNemar tests + pooled meta-analysis + 300-DPI charts.

Self-test (no GPU required):
  python3 benchmarks/colab/flex_wss_colab_runner.py --self-test
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Callable, Iterable, Sequence

try:
    import torch
except ImportError:
    torch = None  # type: ignore

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore


# ---------------------------------------------------------------------------
# 1. Exact Statistics (Two-Sided McNemar + Wilson 95% CI)
# ---------------------------------------------------------------------------

def exact_mcnemar_two_sided(b: int, c: int) -> float:
    """Exact two-sided McNemar test p-value for discordant pairs (b wins, c losses)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Two-sided binomial tail P(X <= k) * 2 under p=0.5
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score confidence interval for proportion k/n."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def compute_mcnemar_pair(
    solved_a: dict[str, bool],
    solved_b: dict[str, bool],
) -> dict[str, Any]:
    common = sorted(set(solved_a.keys()) & set(solved_b.keys()))
    wins_a = [tid for tid in common if solved_a[tid] and not solved_b[tid]]
    losses_a = [tid for tid in common if (not solved_a[tid]) and solved_b[tid]]
    p_val = exact_mcnemar_two_sided(len(wins_a), len(losses_a))
    return {
        "n_common": len(common),
        "solved_a": sum(1 for tid in common if solved_a[tid]),
        "solved_b": sum(1 for tid in common if solved_b[tid]),
        "wins_a_only": len(wins_a),
        "losses_b_only": len(losses_a),
        "mcnemar_p_exact_two_sided": p_val,
    }


# ---------------------------------------------------------------------------
# 2. GPU VRAM Auto-Detection Profile
# ---------------------------------------------------------------------------

@dataclass
class HardwareProfile:
    gpu_name: str
    vram_gb: float
    load_in_4bit: bool
    dtype_str: str
    batch_size: int
    flex_batch_size: int
    estimated_cu_per_hr: str


def detect_hardware_profile(override_4bit: bool = False) -> HardwareProfile:
    if torch is None or not torch.cuda.is_available():
        return HardwareProfile(
            gpu_name="CPU",
            vram_gb=0.0,
            load_in_4bit=False,
            dtype_str="float32",
            batch_size=2,
            flex_batch_size=1,
            estimated_cu_per_hr="0",
        )
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024 ** 3)
    name = props.name

    if override_4bit or vram_gb < 19.0:
        return HardwareProfile(
            gpu_name=name,
            vram_gb=round(vram_gb, 1),
            load_in_4bit=True,
            dtype_str="float16" if vram_gb < 19.0 and "T4" in name.upper() else "bfloat16",
            batch_size=8,
            flex_batch_size=6,
            estimated_cu_per_hr="~1.1 CU/h (T4)",
        )
    if vram_gb < 34.0:
        return HardwareProfile(
            gpu_name=name,
            vram_gb=round(vram_gb, 1),
            load_in_4bit=False,
            dtype_str="bfloat16",
            batch_size=12,
            flex_batch_size=8,
            estimated_cu_per_hr="~1.8 CU/h (L4 — Best CU efficiency)",
        )
    if vram_gb < 70.0:
        return HardwareProfile(
            gpu_name=name,
            vram_gb=round(vram_gb, 1),
            load_in_4bit=False,
            dtype_str="bfloat16",
            batch_size=24,
            flex_batch_size=16,
            estimated_cu_per_hr="~6-8 CU/h (A100 40GB)",
        )
    return HardwareProfile(
        gpu_name=name,
        vram_gb=round(vram_gb, 1),
        load_in_4bit=False,
        dtype_str="bfloat16",
        batch_size=40,
        flex_batch_size=24,
        estimated_cu_per_hr="~11 CU/h (A100 80GB)",
    )


# ---------------------------------------------------------------------------
# 3. Norm-Layer Weight-Space Sampling (WSS) Controller
# ---------------------------------------------------------------------------

_NORM_RE = re.compile(
    r"(^|[._])(norm|ln|rmsnorm|layernorm)([._]|$).*weight$|^.*norm\.weight$",
    re.IGNORECASE,
)


def is_norm_weight_name(name: str) -> bool:
    low = name.lower()
    if not low.endswith(".weight"):
        return False
    return ("norm" in low) or bool(_NORM_RE.match(low))


def _stable_tensor_seed(base_seed: int, name: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{name}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFFFFFFFFFFFFFF


class NormWssController:
    """In-place Norm-Layer WSS controller for PyTorch / Transformers models.

    Works on both BF16/FP16 models and bitsandbytes 4-bit NF4 models because
    LayerNorm / RMSNorm weights remain floating-point in all quantization modes.
    """

    def __init__(self, name_filter: Callable[[str], bool] = is_norm_weight_name) -> None:
        self.name_filter = name_filter
        self._snapshots: dict[str, Any] = {}
        self._initialized = False
        self._perturbed = False
        self._last_scale = 0.0
        self._last_seed = -1

    @property
    def num_tensors(self) -> int:
        return len(self._snapshots)

    def _iter_norm_params(self, model: Any) -> Iterable[tuple[str, Any]]:
        if hasattr(model, "named_parameters"):
            for name, param in model.named_parameters():
                if self.name_filter(name):
                    yield name, param
        elif isinstance(model, dict):
            for name, param in model.items():
                if self.name_filter(name):
                    yield name, param
        else:
            raise TypeError(f"Unsupported model type: {type(model)}")

    def _ensure_snapshots(self, model: Any) -> None:
        if self._initialized:
            return
        for name, param in self._iter_norm_params(model):
            if torch is not None and isinstance(param, torch.Tensor):
                self._snapshots[name] = param.detach().clone()
            elif isinstance(param, list):
                self._snapshots[name] = list(param)
            else:
                self._snapshots[name] = param.copy()
        self._initialized = True

    def restore(self, model: Any) -> int:
        self._ensure_snapshots(model)
        if not self._perturbed:
            return self.num_tensors
        if torch is not None:
            with torch.no_grad():
                for name, param in self._iter_norm_params(model):
                    orig = self._snapshots.get(name)
                    if orig is not None:
                        param.data.copy_(orig)
        else:
            for name, param in self._iter_norm_params(model):
                orig = self._snapshots.get(name)
                if orig is not None:
                    param[:] = orig
        self._perturbed = False
        self._last_scale = 0.0
        self._last_seed = -1
        return self.num_tensors

    def apply(self, model: Any, scale: float, seed: int) -> int:
        self._ensure_snapshots(model)
        if scale <= 0.0:
            return self.restore(model)
        if self._perturbed and self._last_scale == scale and self._last_seed == seed:
            return self.num_tensors

        if torch is not None:
            with torch.no_grad():
                for name, param in self._iter_norm_params(model):
                    orig = self._snapshots.get(name)
                    if orig is None:
                        continue
                    orig_f32 = orig.float()
                    rms = float(torch.sqrt(torch.mean(orig_f32 * orig_f32)).item())
                    if rms == 0.0:
                        param.data.copy_(orig)
                        continue
                    gen = torch.Generator(device="cpu")
                    gen.manual_seed(_stable_tensor_seed(seed, name))
                    noise = torch.randn(orig.shape, generator=gen, dtype=torch.float32)
                    perturbed = (orig_f32 + (scale * rms) * noise.to(orig_f32.device)).to(orig.dtype)
                    param.data.copy_(perturbed)
        else:
            for name, param in self._iter_norm_params(model):
                orig = self._snapshots.get(name)
                if orig is None:
                    continue
                rms = math.sqrt(sum(x * x for x in orig) / max(1, len(orig)))
                rng = random.Random(_stable_tensor_seed(seed, name))
                param[:] = [x + scale * rms * rng.gauss(0.0, 1.0) for x in orig]

        self._perturbed = True
        self._last_scale = scale
        self._last_seed = seed
        return self.num_tensors


# ---------------------------------------------------------------------------
# 4. Vectorized FLEx Logit Extrapolation + Batched 2B Generator
# ---------------------------------------------------------------------------

def flex_extrapolate_logits_list(
    z_pos: Sequence[float],
    z_neg: Sequence[float],
    lam: float,
    alpha: float,
) -> list[float]:
    """Pure-Python reference FLEx extrapolation for self-test verification."""
    if lam <= 0.0:
        return list(z_pos)
    max_pos = max(z_pos)
    thresh = max_pos + math.log(max(alpha, 1e-12))
    out: list[float] = []
    for zp, zn in zip(z_pos, z_neg):
        if zp >= thresh:
            out.append((1.0 + lam) * zp - lam * zn)
        else:
            out.append(-1e9)
    return out


def flex_extrapolate_logits_torch(
    z_pos: Any,
    z_neg: Any,
    lam: float,
    alpha: float,
) -> Any:
    """Vectorized GPU FLEx extrapolation on [B, V] logits."""
    if lam <= 0.0:
        return z_pos
    log_alpha = math.log(max(alpha, 1e-12))
    thresh = z_pos.max(dim=-1, keepdim=True).values + log_alpha
    plausible = z_pos >= thresh
    extrap = (1.0 + lam) * z_pos - lam * z_neg
    return torch.where(plausible, extrap, torch.full_like(extrap, -1e9))


def _slice_past_key_values(past_key_values: Any, batch_size: int, device: Any) -> Any:
    """Slice HF DynamicCache or legacy tuple KV cache from 2B down to B."""
    if past_key_values is None:
        return None
    if hasattr(past_key_values, "batch_select_indices"):
        idx = torch.arange(batch_size, device=device)
        past_key_values.batch_select_indices(idx)
        return past_key_values
    if hasattr(past_key_values, "layers"):
        for layer in past_key_values.layers:
            if hasattr(layer, "keys") and layer.keys is not None:
                layer.keys = layer.keys[:batch_size].contiguous()
            if hasattr(layer, "values") and layer.values is not None:
                layer.values = layer.values[:batch_size].contiguous()
        return past_key_values
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        past_key_values.key_cache = [k[:batch_size].contiguous() for k in past_key_values.key_cache]
        past_key_values.value_cache = [v[:batch_size].contiguous() for v in past_key_values.value_cache]
        return past_key_values
    if isinstance(past_key_values, (tuple, list)):
        return tuple(
            tuple(t[:batch_size].contiguous() if hasattr(t, "__getitem__") else t for t in layer)
            for layer in past_key_values
        )
    return past_key_values


def _sample_next_token(logits: Any, temperature: float, top_p: float = 0.95) -> Any:
    """Sample [B, 1] next token IDs from [B, V] logits."""
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    scaled = logits.float() / max(temperature, 1e-5)
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        remove_mask = cum_probs > top_p
        remove_mask[..., 1:] = remove_mask[..., :-1].clone()
        remove_mask[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove_mask, -1e9)
        probs = torch.softmax(sorted_logits, dim=-1)
        next_sorted = torch.multinomial(probs, num_samples=1)
        return torch.gather(sorted_indices, -1, next_sorted)
    probs = torch.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1)


class BatchedFlexWssGenerator:
    """High-throughput batched generator supporting Greedy, Temp, WSS, FLEx, and Prefix FLEx."""

    def __init__(self, model: Any, tokenizer: Any) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.wss = NormWssController()
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        eos_ids = self.tokenizer.eos_token_id
        if isinstance(eos_ids, int):
            self.eos_ids = {eos_ids}
        elif isinstance(eos_ids, (list, tuple, set)):
            self.eos_ids = set(int(x) for x in eos_ids)
        else:
            self.eos_ids = set()
        if getattr(model.config, "eos_token_id", None) is not None:
            cfg_eos = model.config.eos_token_id
            if isinstance(cfg_eos, int):
                self.eos_ids.add(cfg_eos)
            elif isinstance(cfg_eos, (list, tuple)):
                self.eos_ids.update(int(x) for x in cfg_eos)

    def format_chat(self, messages: list[dict[str, str]]) -> str:
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    def generate_batch(
        self,
        pos_messages_list: list[list[dict[str, str]]],
        neg_messages_list: list[list[dict[str, str]]] | None = None,
        *,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 0.95,
        wss_scale: float = 0.0,
        wss_seed: int = 0,
        flex_lambda: float = 0.0,
        flex_alpha: float = 0.01,
        flex_max_tokens: int = 256,
    ) -> tuple[list[str], int, float]:
        """Generate responses for a batch of prompts. Returns (texts, total_tokens, elapsed_s)."""
        t0 = time.perf_counter()
        self.wss.apply(self.model, wss_scale, wss_seed)

        device = next(self.model.parameters()).device
        use_flex = (flex_lambda > 0.0) and (neg_messages_list is not None)
        pos_texts = [self.format_chat(m) for m in pos_messages_list]
        bsz = len(pos_texts)

        if not use_flex:
            enc = self.tokenizer(pos_texts, return_tensors="pt", padding=True).to(device)
            prompt_len = enc["input_ids"].shape[1]
            with torch.inference_mode():
                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": max_new_tokens,
                    "pad_token_id": self.tokenizer.pad_token_id,
                    "eos_token_id": list(self.eos_ids) if len(self.eos_ids) > 1 else next(iter(self.eos_ids)),
                    "use_cache": True,
                }
                if temperature > 0.0:
                    gen_kwargs["do_sample"] = True
                    gen_kwargs["temperature"] = temperature
                    gen_kwargs["top_p"] = top_p
                else:
                    gen_kwargs["do_sample"] = False
                out_ids = self.model.generate(**enc, **gen_kwargs)

            new_ids = out_ids[:, prompt_len:]
            pad_id = self.tokenizer.pad_token_id
            total_toks = int((new_ids != pad_id).sum().item())
            texts = self.tokenizer.batch_decode(new_ids, skip_special_tokens=True)
            return texts, total_toks, time.perf_counter() - t0

        # True GPU-Batched 2B FLEx decode loop with Prefix FLEx KV-slice!
        neg_texts = [self.format_chat(m) for m in neg_messages_list]  # type: ignore[union-attr]
        all_texts = pos_texts + neg_texts
        enc = self.tokenizer(all_texts, return_tensors="pt", padding=True).to(device)
        input_ids = enc["input_ids"]
        attn_mask = enc["attention_mask"]

        generated: list[list[int]] = [[] for _ in range(bsz)]
        finished = torch.zeros(bsz, dtype=torch.bool, device=device)
        flex_active = True
        past_key_values = None
        total_toks = 0
        eos_tensor = torch.tensor(sorted(self.eos_ids), device=device, dtype=torch.long)

        with torch.inference_mode():
            for step in range(max_new_tokens):
                if step == 0:
                    position_ids = attn_mask.long().cumsum(-1) - 1
                    position_ids.masked_fill_(attn_mask == 0, 1)
                else:
                    position_ids = (attn_mask.long().sum(-1, keepdim=True) - 1).clamp(min=0)

                out = self.model(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    use_cache=True,
                )
                past_key_values = out.past_key_values
                last_logits = out.logits[:, -1, :]

                if flex_active:
                    z_pos = last_logits[:bsz]
                    z_neg = last_logits[bsz:]
                    z_eff = flex_extrapolate_logits_torch(z_pos, z_neg, flex_lambda, flex_alpha)
                else:
                    z_eff = last_logits

                next_tok = _sample_next_token(z_eff, temperature=temperature, top_p=top_p)
                next_tok_flat = next_tok.squeeze(-1)

                # Record tokens for unfinished sequences
                for i in range(bsz):
                    if not finished[i].item():
                        tok_id = int(next_tok_flat[i].item())
                        if tok_id in self.eos_ids:
                            finished[i] = True
                        else:
                            generated[i].append(tok_id)
                            total_toks += 1

                if bool(finished.all().item()):
                    break

                # Replace finished tokens with pad to keep decode clean
                safe_next = torch.where(
                    finished.unsqueeze(-1),
                    torch.full_like(next_tok, self.tokenizer.pad_token_id),
                    next_tok,
                )

                # Prefix FLEx handoff: slice 2B -> B once prefix budget is reached
                if flex_active and flex_max_tokens > 0 and (step + 1) >= flex_max_tokens:
                    past_key_values = _slice_past_key_values(past_key_values, bsz, device)
                    attn_mask = attn_mask[:bsz]
                    flex_active = False

                if flex_active:
                    input_ids = torch.cat([safe_next, safe_next], dim=0)
                    ones = torch.ones((2 * bsz, 1), dtype=attn_mask.dtype, device=device)
                    attn_mask = torch.cat([attn_mask, ones], dim=1)
                else:
                    input_ids = safe_next
                    ones = torch.ones((bsz, 1), dtype=attn_mask.dtype, device=device)
                    attn_mask = torch.cat([attn_mask, ones], dim=1)

        texts = [self.tokenizer.decode(seq, skip_special_tokens=True) for seq in generated]
        return texts, total_toks, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# 5. Benchmark Loaders & Exact Graders (MBPP+, HumanEval+, MATH-500, GSM8K)
# ---------------------------------------------------------------------------

PLACEBO_NEG_ASSISTANT = (
    "Here is a brief note about weather patterns and ocean currents:\n"
    "Trade winds blow steadily from east to west across the tropical Pacific, "
    "influencing seasonal rainfall and coastal temperatures."
)


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def extract_boxed_answer(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        m = re.findall(r"####\s*([^\n]+)", text)
        return m[-1].strip() if m else None
    depth = 0
    start = idx + len("\\boxed{")
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            if depth == 0:
                return text[start:i].strip()
            depth -= 1
    return None


def normalize_math_answer(ans: str | None) -> str:
    if ans is None:
        return ""
    s = ans.strip()
    s = s.replace("$", "").replace("\\left", "").replace("\\right", "")
    s = s.replace("\\,", "").replace("\\!", "").replace(" ", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.rstrip(".")
    # Numeric normalization for clean equality (e.g. 42.0 == 42, 1,234 == 1234)
    s_no_comma = s.replace(",", "")
    try:
        val = float(s_no_comma)
        if math.isfinite(val):
            if abs(val - round(val)) < 1e-9:
                return str(int(round(val)))
            return f"{val:.6g}"
    except ValueError:
        pass
    return s


def grade_math_answer(pred_text: str, gold_answer: str) -> bool:
    pred = normalize_math_answer(extract_boxed_answer(pred_text))
    gold = normalize_math_answer(gold_answer)
    if not pred or not gold:
        return False
    return pred == gold


@dataclass
class BenchTask:
    task_id: str
    benchmark: str
    prompt_messages: list[dict[str, str]]
    meta: dict[str, Any] = field(default_factory=dict)


def load_benchmark_tasks(benchmark: str, limit: int = 0) -> list[BenchTask]:
    tasks: list[BenchTask] = []
    if benchmark == "mbpp_plus":
        from evalplus.data import get_mbpp_plus
        probs = get_mbpp_plus()
        for tid in sorted(probs.keys(), key=lambda x: int(x.split("/")[-1])):
            p = probs[tid]
            prompt = (
                "Write a correct, self-contained Python 3 solution for the following task.\n"
                "Return ONLY the Python code inside a ```python ... ``` block.\n\n"
                f"{p['prompt']}"
            )
            tasks.append(BenchTask(
                task_id=tid,
                benchmark=benchmark,
                prompt_messages=[
                    {"role": "system", "content": "You are an expert Python programmer. Output concise, bug-free Python code."},
                    {"role": "user", "content": prompt},
                ],
                meta={"problem": p},
            ))
    elif benchmark == "humaneval_plus":
        from evalplus.data import get_human_eval_plus
        probs = get_human_eval_plus()
        for tid in sorted(probs.keys(), key=lambda x: int(x.split("/")[-1])):
            p = probs[tid]
            prompt = (
                "Complete the following Python 3 function accurately, handling all edge cases.\n"
                "Return ONLY the complete Python code (including the function signature and any imports) inside a ```python ... ``` block.\n\n"
                f"```python\n{p['prompt']}\n```"
            )
            tasks.append(BenchTask(
                task_id=tid,
                benchmark=benchmark,
                prompt_messages=[
                    {"role": "system", "content": "You are an expert Python programmer. Output concise, bug-free Python code."},
                    {"role": "user", "content": prompt},
                ],
                meta={"problem": p},
            ))
    elif benchmark == "math500":
        from datasets import load_dataset
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        for idx, row in enumerate(ds):
            tid = row.get("unique_id") or f"MATH500/{idx}"
            prompt = (
                "Solve the following math problem step by step concisely. "
                "Put your final answer inside \\boxed{...}.\n\n"
                f"{row['problem']}"
            )
            tasks.append(BenchTask(
                task_id=str(tid),
                benchmark=benchmark,
                prompt_messages=[
                    {"role": "system", "content": "You are a competition math expert. Be concise and put the final answer in \\boxed{}."},
                    {"role": "user", "content": prompt},
                ],
                meta={"answer": str(row["answer"]), "level": int(row.get("level", 0))},
            ))
    elif benchmark == "gsm8k":
        from datasets import load_dataset
        ds = load_dataset("openai/gsm8k", "main", split="test")
        for idx, row in enumerate(ds):
            gold = row["answer"].split("####")[-1].strip()
            prompt = (
                "Solve the following math word problem concisely. "
                "Put your final numeric answer inside \\boxed{...}.\n\n"
                f"{row['question']}"
            )
            tasks.append(BenchTask(
                task_id=f"GSM8K/{idx}",
                benchmark=benchmark,
                prompt_messages=[
                    {"role": "system", "content": "You are a math problem solver. Be concise and put the final numeric answer in \\boxed{}."},
                    {"role": "user", "content": prompt},
                ],
                meta={"answer": gold},
            ))
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")

    if limit > 0:
        tasks = tasks[:limit]
    return tasks


_EVALPLUS_CACHE: dict[str, dict[str, Any]] = {}


def grade_task(task: BenchTask, completion_text: str) -> tuple[bool, str]:
    """Return (passed, normalized_solution_hash)."""
    if task.benchmark in ("mbpp_plus", "humaneval_plus"):
        from evalplus.evaluate import check_correctness, get_groundtruth
        from evalplus.data import (
            get_mbpp_plus,
            get_mbpp_plus_hash,
            get_human_eval_plus,
            get_human_eval_plus_hash,
        )

        code = extract_python_code(completion_text)
        entry_point = task.meta["problem"].get("entry_point", "")
        if task.benchmark == "humaneval_plus" and entry_point and f"def {entry_point}" not in code:
            code = task.meta["problem"]["prompt"] + "\n" + code
        sol_hash = hashlib.sha1(re.sub(r"\s+", " ", code).encode("utf-8")).hexdigest()[:12]
        if task.benchmark not in _EVALPLUS_CACHE:
            if task.benchmark == "mbpp_plus":
                from evalplus.evaluate import MBPP_OUTPUT_NOT_NONE_TASKS
                probs = get_mbpp_plus()
                hashcode = get_mbpp_plus_hash()
                dataset_name = "mbpp"
                not_none_tasks = MBPP_OUTPUT_NOT_NONE_TASKS
            else:
                probs = get_human_eval_plus()
                hashcode = get_human_eval_plus_hash()
                dataset_name = "humaneval"
                not_none_tasks = []
            gt = get_groundtruth(probs, hashcode, not_none_tasks)
            _EVALPLUS_CACHE[task.benchmark] = {"probs": probs, "gt": gt, "dataset": dataset_name}
        cache = _EVALPLUS_CACHE[task.benchmark]
        res = check_correctness(
            dataset=cache["dataset"],
            completion_id=0,
            problem=task.meta["problem"],
            solution=code,
            expected_output=cache["gt"][task.task_id],
            base_only=False,
            fast_check=True,
        )
        passed = (res["base"][0] == "pass") and (res["plus"][0] == "pass")
        return passed, sol_hash

    if task.benchmark in ("math500", "gsm8k"):
        boxed = normalize_math_answer(extract_boxed_answer(completion_text))
        sol_hash = hashlib.sha1((boxed or completion_text[-120:]).encode("utf-8")).hexdigest()[:12]
        return grade_math_answer(completion_text, task.meta["answer"]), sol_hash

    raise ValueError(f"Unsupported benchmark: {task.benchmark}")


# ---------------------------------------------------------------------------
# 6. Arm Specifications & Checkpoint-Safe Experiment Orchestrator
# ---------------------------------------------------------------------------

DEFAULT_ARMS: dict[str, dict[str, Any]] = {
    "temp07": {"temperature": 0.7, "wss_scale": 0.0, "flex_lambda": 0.0, "placebo": False},
    "temp10": {"temperature": 1.0, "wss_scale": 0.0, "flex_lambda": 0.0, "placebo": False},
    "flex_placebo": {"temperature": 0.0, "wss_scale": 0.0, "flex_lambda": 0.4, "flex_alpha": 0.01, "placebo": True},
    "norm_wss_s008": {"temperature": 0.0, "wss_scale": 0.08, "flex_lambda": 0.0, "placebo": False},
    "flex_l04_a001": {"temperature": 0.0, "wss_scale": 0.0, "flex_lambda": 0.4, "flex_alpha": 0.01, "placebo": False},
    "wss_s008_plus_flex_l04": {"temperature": 0.0, "wss_scale": 0.08, "flex_lambda": 0.4, "flex_alpha": 0.01, "placebo": False},
}


def build_neg_messages(
    pos_messages: list[dict[str, str]],
    failed_text: str,
    placebo: bool = False,
) -> list[dict[str, str]]:
    if placebo:
        return pos_messages + [
            {"role": "assistant", "content": PLACEBO_NEG_ASSISTANT},
            {"role": "user", "content": "Continue with your answer."},
        ]
    snippet = failed_text.strip()[:1200]
    return pos_messages + [
        {"role": "assistant", "content": snippet},
        {"role": "user", "content": "The previous attempt was incorrect. Try again."},
    ]


def save_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def summarize_benchmark_state(state: dict[str, Any], max_k: int) -> dict[str, Any]:
    greedy = state["stage1_greedy"]
    n_total = len(greedy)
    greedy_solved = {tid: bool(v["passed"]) for tid, v in greedy.items()}
    hard_ids = [tid for tid, ok in greedy_solved.items() if not ok]
    n_hard = len(hard_ids)

    arms_summary: dict[str, Any] = {
        "greedy": {
            "n_total": n_total,
            "solved": sum(greedy_solved.values()),
            "pass_at_k": {str(k): round(sum(greedy_solved.values()) / max(1, n_total), 4) for k in range(1, max_k + 1)},
            "hard_recovered": 0,
        }
    }
    solved_maps: dict[str, dict[str, bool]] = {"greedy": greedy_solved}

    for arm_name, arm_data in state.get("stage2", {}).items():
        solved_map = dict(greedy_solved)
        rec_by_k = {k: 0 for k in range(1, max_k + 1)}
        total_attempts = 0
        wrong_hashes: list[str] = []
        total_tokens = 0
        total_time = 0.0

        for tid in hard_ids:
            rec = arm_data.get(tid)
            if not rec:
                continue
            attempts = rec.get("attempts", [])
            total_attempts += len(attempts)
            total_tokens += int(rec.get("tokens", 0))
            total_time += float(rec.get("elapsed_s", 0.0))
            first_pass = rec.get("first_pass_k")
            if first_pass is not None:
                solved_map[tid] = True
                for k in range(int(first_pass), max_k + 1):
                    rec_by_k[k] += 1
            for a in attempts:
                if not a.get("passed") and a.get("hash"):
                    wrong_hashes.append(a["hash"])

        base_solved = sum(greedy_solved.values())
        solved_by_k = {str(k): base_solved + rec_by_k[k] for k in range(1, max_k + 1)}
        pass_at_k = {str(k): round((base_solved + rec_by_k[k]) / max(1, n_total), 4) for k in range(1, max_k + 1)}
        hard_pass_at_k = {str(k): round(rec_by_k[k] / max(1, n_hard), 4) for k in range(1, max_k + 1)}
        uniq_wrong = len(set(wrong_hashes)) / max(1, len(wrong_hashes))

        arms_summary[arm_name] = {
            "n_total": n_total,
            "n_hard": n_hard,
            "hard_recovered": rec_by_k[max_k],
            "solved_by_k": solved_by_k,
            "pass_at_k": pass_at_k,
            "hard_pass_at_k": hard_pass_at_k,
            "total_attempts": total_attempts,
            "unique_wrong_rate": round(uniq_wrong, 4),
            "total_tokens": total_tokens,
            "mean_tok_per_sec": round(total_tokens / max(1e-6, total_time), 2),
        }
        solved_maps[arm_name] = solved_map

    mcnemar: dict[str, Any] = {}
    if "wss_s008_plus_flex_l04" in solved_maps:
        for base in ("greedy", "temp07", "temp10", "flex_placebo", "norm_wss_s008", "flex_l04_a001"):
            if base in solved_maps:
                mcnemar[f"wss_flex_vs_{base}"] = compute_mcnemar_pair(
                    solved_maps["wss_s008_plus_flex_l04"], solved_maps[base]
                )
    if "norm_wss_s008" in solved_maps and "temp07" in solved_maps:
        mcnemar["wss_vs_temp07"] = compute_mcnemar_pair(solved_maps["norm_wss_s008"], solved_maps["temp07"])

    return {"arms": arms_summary, "mcnemar": mcnemar}


def run_benchmark(
    gen: BatchedFlexWssGenerator,
    hw: HardwareProfile,
    benchmark: str,
    arms: list[str],
    max_k: int,
    max_new_tokens: int,
    flex_max_tokens: int,
    out_dir: Path,
    limit: int = 0,
    seed_base: int = 4200,
) -> dict[str, Any]:
    ckpt_path = out_dir / f"{benchmark}_results.json"
    tasks = load_benchmark_tasks(benchmark, limit=limit)
    task_map = {t.task_id: t for t in tasks}

    if ckpt_path.exists():
        state = json.loads(ckpt_path.read_text(encoding="utf-8"))
        print(f"[{benchmark}] Resumed checkpoint: {ckpt_path}", flush=True)
    else:
        state = {
            "meta": {
                "benchmark": benchmark,
                "n_tasks": len(tasks),
                "max_k": max_k,
                "max_new_tokens": max_new_tokens,
                "flex_max_tokens": flex_max_tokens,
                "hardware": hw.__dict__,
            },
            "stage1_greedy": {},
            "stage2": {},
        }

    # Stage 1: Greedy baseline (batched)
    todo_s1 = [t for t in tasks if t.task_id not in state["stage1_greedy"]]
    if todo_s1:
        print(f"[{benchmark}][Stage 1 Greedy] Running {len(todo_s1)}/{len(tasks)} tasks (bs={hw.batch_size})...", flush=True)
        for i in range(0, len(todo_s1), hw.batch_size):
            chunk = todo_s1[i : i + hw.batch_size]
            texts, toks, dt = gen.generate_batch(
                [t.prompt_messages for t in chunk],
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                wss_scale=0.0,
                flex_lambda=0.0,
            )
            for t, txt in zip(chunk, texts):
                passed, h = grade_task(t, txt)
                state["stage1_greedy"][t.task_id] = {
                    "passed": passed,
                    "hash": h,
                    "text": txt[:2000],
                    "tokens_est": toks // max(1, len(chunk)),
                    "elapsed_s": round(dt / max(1, len(chunk)), 3),
                }
            done = len(state["stage1_greedy"])
            n_pass = sum(1 for v in state["stage1_greedy"].values() if v["passed"])
            print(f"  [Greedy] {done}/{len(tasks)} pass={n_pass} ({100*n_pass/done:.1f}%) {toks/max(dt,1e-3):.1f} tok/s", flush=True)
            save_json_atomic(ckpt_path, state)

    hard_ids = [t.task_id for t in tasks if not state["stage1_greedy"][t.task_id]["passed"]]
    print(f"[{benchmark}] Stage 1 complete: {len(tasks)-len(hard_ids)}/{len(tasks)} passed, {len(hard_ids)} hard tasks.", flush=True)

    # Stage 2: Retry arms with per-attempt batching & early stopping
    for arm_name in arms:
        cfg = DEFAULT_ARMS[arm_name]
        state["stage2"].setdefault(arm_name, {})
        arm_store = state["stage2"][arm_name]
        use_flex = cfg.get("flex_lambda", 0.0) > 0.0
        bsz = hw.flex_batch_size if use_flex else hw.batch_size

        for k in range(1, max_k + 1):
            active_ids = []
            for tid in hard_ids:
                rec = arm_store.get(tid)
                if rec is None:
                    active_ids.append(tid)
                elif rec.get("first_pass_k") is None and len(rec.get("attempts", [])) < k:
                    active_ids.append(tid)

            if not active_ids:
                continue

            print(f"[{benchmark}][{arm_name}] k={k}/{max_k}: {len(active_ids)} active hard tasks (bs={bsz})...", flush=True)
            for i in range(0, len(active_ids), bsz):
                chunk_ids = active_ids[i : i + bsz]
                pos_msgs = [task_map[tid].prompt_messages for tid in chunk_ids]
                neg_msgs = None
                if use_flex:
                    neg_msgs = []
                    for tid in chunk_ids:
                        rec = arm_store.get(tid)
                        if rec and rec.get("last_failed_text"):
                            prev_fail = rec["last_failed_text"]
                        else:
                            prev_fail = state["stage1_greedy"][tid]["text"]
                        neg_msgs.append(
                            build_neg_messages(
                                task_map[tid].prompt_messages,
                                prev_fail,
                                placebo=bool(cfg.get("placebo", False)),
                            )
                        )

                texts, toks, dt = gen.generate_batch(
                    pos_msgs,
                    neg_msgs,
                    max_new_tokens=max_new_tokens,
                    temperature=float(cfg["temperature"]),
                    wss_scale=float(cfg["wss_scale"]),
                    wss_seed=seed_base + k * 997 + (1 if use_flex else 0),
                    flex_lambda=float(cfg.get("flex_lambda", 0.0)),
                    flex_alpha=float(cfg.get("flex_alpha", 0.01)),
                    flex_max_tokens=flex_max_tokens,
                )
                for tid, txt in zip(chunk_ids, texts):
                    passed, h = grade_task(task_map[tid], txt)
                    rec = arm_store.setdefault(
                        tid,
                        {"attempts": [], "first_pass_k": None, "tokens": 0, "elapsed_s": 0.0, "last_failed_text": ""},
                    )
                    rec["attempts"].append({"k": k, "passed": passed, "hash": h})
                    rec["tokens"] += toks // max(1, len(chunk_ids))
                    rec["elapsed_s"] = round(rec["elapsed_s"] + dt / max(1, len(chunk_ids)), 3)
                    if passed and rec["first_pass_k"] is None:
                        rec["first_pass_k"] = k
                    elif not passed:
                        rec["last_failed_text"] = txt[:2000]

                save_json_atomic(ckpt_path, state)

            solved_now = sum(1 for tid in hard_ids if arm_store.get(tid, {}).get("first_pass_k") is not None)
            print(f"  [{arm_name}] after k={k}: recovered {solved_now}/{len(hard_ids)}", flush=True)

        gen.wss.restore(gen.model)

    state["summary"] = summarize_benchmark_state(state, max_k=max_k)
    save_json_atomic(ckpt_path, state)
    return state


# ---------------------------------------------------------------------------
# 7. Pooled Meta-Analysis + 300-DPI Publication Charts
# ---------------------------------------------------------------------------

def generate_pooled_report_and_charts(out_dir: Path, benchmarks: list[str], max_k: int) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pooled_solved: dict[str, dict[str, bool]] = {}
    per_bench: dict[str, dict[str, Any]] = {}

    for b in benchmarks:
        p = out_dir / f"{b}_results.json"
        if not p.exists():
            continue
        st = json.loads(p.read_text(encoding="utf-8"))
        summary = st.get("summary") or summarize_benchmark_state(st, max_k=max_k)
        per_bench[b] = summary

        greedy_map = {f"{b}:{tid}": bool(v["passed"]) for tid, v in st["stage1_greedy"].items()}
        pooled_solved.setdefault("greedy", {}).update(greedy_map)
        for arm_name, arm_data in st.get("stage2", {}).items():
            arm_map = dict(greedy_map)
            for tid, rec in arm_data.items():
                if rec.get("first_pass_k") is not None:
                    arm_map[f"{b}:{tid}"] = True
            pooled_solved.setdefault(arm_name, {}).update(arm_map)

    pooled_mcnemar: dict[str, Any] = {}
    if "wss_s008_plus_flex_l04" in pooled_solved:
        for base in ("greedy", "temp07", "temp10", "flex_placebo", "norm_wss_s008", "flex_l04_a001"):
            if base in pooled_solved:
                pooled_mcnemar[f"wss_flex_vs_{base}"] = compute_mcnemar_pair(
                    pooled_solved["wss_s008_plus_flex_l04"], pooled_solved[base]
                )

    charts_dir = out_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    # Chart 1: Benchmark-by-Benchmark Pass@K Comparison
    if per_bench:
        fig, ax = plt.subplots(figsize=(10, 5.2), dpi=300)
        bench_list = list(per_bench.keys())
        arm_order = [a for a in ["greedy", "flex_placebo", "temp07", "temp10", "norm_wss_s008", "flex_l04_a001", "wss_s008_plus_flex_l04"] if any(a in per_bench[b]["arms"] for b in bench_list)]
        colors = {
            "greedy": "#7f8c8d",
            "flex_placebo": "#bdc3c7",
            "temp07": "#3498db",
            "temp10": "#2980b9",
            "norm_wss_s008": "#f39c12",
            "flex_l04_a001": "#9b59b6",
            "wss_s008_plus_flex_l04": "#e74c3c",
        }
        x = list(range(len(bench_list)))
        w = 0.8 / max(1, len(arm_order))
        for idx, arm in enumerate(arm_order):
            vals = [100.0 * per_bench[b]["arms"].get(arm, {}).get("pass_at_k", {}).get(str(max_k), 0.0) for b in bench_list]
            offs = [xi - 0.4 + (idx + 0.5) * w for xi in x]
            bars = ax.bar(offs, vals, width=w * 0.92, label=arm, color=colors.get(arm, "#34495e"))
            for bar, v in zip(bars, vals):
                if v > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels([b.upper() for b in bench_list], fontsize=10)
        ax.set_ylabel(f"Pass@{max_k} (%)", fontsize=10)
        ax.set_title(f"Large-Scale Multi-Benchmark Evaluation (Pass@{max_k})", fontsize=12, fontweight="bold")
        ax.set_ylim(0, 105)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12))
        fig.tight_layout()
        fig.savefig(charts_dir / "multi_benchmark_pass_at_k.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # Chart 2: Hard-Task Scaling Curve (k=1..max_k) on first benchmark
    first_b = next(iter(per_bench.keys()), None)
    if first_b:
        fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=300)
        ks = list(range(1, max_k + 1))
        for arm in ["flex_placebo", "temp07", "temp10", "norm_wss_s008", "flex_l04_a001", "wss_s008_plus_flex_l04"]:
            info = per_bench[first_b]["arms"].get(arm)
            if not info or "hard_pass_at_k" not in info:
                continue
            ys = [100.0 * info["hard_pass_at_k"].get(str(k), 0.0) for k in ks]
            lw = 2.6 if arm == "wss_s008_plus_flex_l04" else 1.7
            ax.plot(ks, ys, marker="o", linewidth=lw, label=arm)
        ax.set_xlabel("Retry Attempt Budget k", fontsize=10)
        ax.set_ylabel("Hard-Task Recovery Rate (%)", fontsize=10)
        ax.set_title(f"{first_b.upper()} Hard-Task Scaling Curve (k=1..{max_k})", fontsize=12, fontweight="bold")
        ax.set_xticks(ks)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(charts_dir / f"{first_b}_scaling_curve.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # Write Markdown summary
    lines = [
        "# Large-Scale Colab Evaluation Summary (Norm-Layer WSS + Batched/Prefix FLEx)",
        "",
        "## 1. Per-Benchmark Pass@K",
        "",
    ]
    for b, summary in per_bench.items():
        lines.append(f"### {b.upper()}")
        lines.append(f"| Arm | Pass@1 | Pass@{max_k} | Hard Recovered | Attempts | Uniq Wrong | tok/s |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for arm, info in summary["arms"].items():
            p1 = 100.0 * info["pass_at_k"].get("1", 0.0)
            pk = 100.0 * info["pass_at_k"].get(str(max_k), 0.0)
            lines.append(
                f"| `{arm}` | {p1:.1f}% | **{pk:.1f}%** | {info.get('hard_recovered', 0)}/{info.get('n_hard', 0)} | "
                f"{info.get('total_attempts', '-')} | {info.get('unique_wrong_rate', '-')} | {info.get('mean_tok_per_sec', '-')} |"
            )
        lines.append("")

    lines.append("## 2. Pooled Meta-Analysis (Exact Two-Sided McNemar Test)")
    lines.append("")
    lines.append("| Comparison | Pooled N | A Solved | B Solved | Wins (A only) | Losses (B only) | Exact p-value |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for k_cmp, v in pooled_mcnemar.items():
        lines.append(
            f"| `{k_cmp}` | {v['n_common']} | {v['solved_a']} | {v['solved_b']} | "
            f"{v['wins_a_only']} | {v['losses_b_only']} | `{v['mcnemar_p_exact_two_sided']:.3e}` |"
        )

    report_path = out_dir / "COLAB_LARGE_SCALE_REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_json_atomic(out_dir / "pooled_summary.json", {"per_bench": per_bench, "pooled_mcnemar": pooled_mcnemar})
    return report_path


# ---------------------------------------------------------------------------
# 8. Self-Test (CPU / Zero-Dependency Verification)
# ---------------------------------------------------------------------------

def run_self_test() -> None:
    print("[self-test] 1. NormWssController deterministic perturb + exact restore...")
    mock_model = {
        "model.layers.0.input_layernorm.weight": [1.0, 1.0, 1.0, 1.0],
        "model.layers.0.self_attn.q_proj.weight": [0.5, -0.5, 0.25, -0.25],
        "model.norm.weight": [2.0, 2.0, 2.0, 2.0],
    }
    orig_norm0 = list(mock_model["model.layers.0.input_layernorm.weight"])
    orig_qproj = list(mock_model["model.layers.0.self_attn.q_proj.weight"])

    ctrl = NormWssController()
    n_t = ctrl.apply(mock_model, scale=0.08, seed=1234)
    assert n_t == 2, f"Expected 2 norm tensors, got {n_t}"
    assert mock_model["model.layers.0.input_layernorm.weight"] != orig_norm0
    assert mock_model["model.layers.0.self_attn.q_proj.weight"] == orig_qproj

    snap_1234 = list(mock_model["model.layers.0.input_layernorm.weight"])
    ctrl.restore(mock_model)
    assert mock_model["model.layers.0.input_layernorm.weight"] == orig_norm0

    ctrl.apply(mock_model, scale=0.08, seed=1234)
    assert mock_model["model.layers.0.input_layernorm.weight"] == snap_1234, "Non-deterministic WSS!"

    print("[self-test] 2. FLEx plausibility mask + extrapolation math...")
    z_pos = [10.0, 8.0, 1.0]
    z_neg = [9.0, 12.0, 0.0]
    # alpha=0.1 -> log(0.1) = -2.3025 -> thresh = 7.697 -> idx 2 masked out
    z_out = flex_extrapolate_logits_list(z_pos, z_neg, lam=0.4, alpha=0.1)
    assert abs(z_out[0] - (1.4 * 10.0 - 0.4 * 9.0)) < 1e-6
    assert abs(z_out[1] - (1.4 * 8.0 - 0.4 * 12.0)) < 1e-6
    assert z_out[2] < -1e8

    print("[self-test] 3. Exact two-sided McNemar test + math grader...")
    p_exact = exact_mcnemar_two_sided(8, 2)
    assert abs(p_exact - 0.109375) < 1e-9, f"Unexpected McNemar p={p_exact}"
    assert exact_mcnemar_two_sided(22, 0) < 1e-6
    assert grade_math_answer("Therefore the answer is \\boxed{42.0}.", "42")
    assert grade_math_answer("Final: \\boxed{\\dfrac{3}{4}}", "\\frac{3}{4}")
    assert not grade_math_answer("Final: \\boxed{41}", "42")

    print("[self-test] 4. Summary & McNemar aggregation...")
    fake_state = {
        "stage1_greedy": {
            "t1": {"passed": True, "hash": "a", "text": "ok"},
            "t2": {"passed": False, "hash": "b", "text": "bad"},
            "t3": {"passed": False, "hash": "c", "text": "bad"},
        },
        "stage2": {
            "temp07": {
                "t2": {"attempts": [{"k": 1, "passed": False, "hash": "x"}, {"k": 2, "passed": False, "hash": "y"}], "first_pass_k": None, "tokens": 200, "elapsed_s": 2.0},
                "t3": {"attempts": [{"k": 1, "passed": False, "hash": "z"}, {"k": 2, "passed": False, "hash": "w"}], "first_pass_k": None, "tokens": 200, "elapsed_s": 2.0},
            },
            "wss_s008_plus_flex_l04": {
                "t2": {"attempts": [{"k": 1, "passed": True, "hash": "ok1"}], "first_pass_k": 1, "tokens": 100, "elapsed_s": 1.0},
                "t3": {"attempts": [{"k": 1, "passed": False, "hash": "m"}, {"k": 2, "passed": True, "hash": "ok2"}], "first_pass_k": 2, "tokens": 180, "elapsed_s": 1.8},
            },
        },
    }
    summ = summarize_benchmark_state(fake_state, max_k=2)
    assert summ["arms"]["wss_s008_plus_flex_l04"]["hard_recovered"] == 2
    assert summ["mcnemar"]["wss_flex_vs_temp07"]["wins_a_only"] == 2

    print("[self-test] ALL CHECKS PASSED.")


# ---------------------------------------------------------------------------
# 9. CLI Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Colab Large-Scale WSS + FLEx Benchmark Runner")
    ap.add_argument("--self-test", action="store_true", help="Run CPU self-test without GPU/model")
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct", help="HuggingFace model ID")
    ap.add_argument("--benchmarks", default="mbpp_plus,humaneval_plus,math500", help="Comma-separated benchmarks")
    ap.add_argument("--arms", default="temp07,temp10,flex_placebo,norm_wss_s008,flex_l04_a001,wss_s008_plus_flex_l04")
    ap.add_argument("--max-k", type=int, default=4, help="Max retry attempts per hard task (4 or 8)")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--flex-max-tokens", type=int, default=256, help="Prefix FLEx budget (0=full FLEx)")
    ap.add_argument("--limit", type=int, default=0, help="Optional task cap per benchmark (0=full)")
    ap.add_argument("--out-dir", default="./colab_results")
    ap.add_argument("--force-4bit", action="store_true")
    ap.add_argument("--batch-size", type=int, default=0, help="Override auto batch size")
    ap.add_argument("--flex-batch-size", type=int, default=0, help="Override auto FLEx batch size")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    hw = detect_hardware_profile(override_4bit=args.force_4bit)
    if args.batch_size > 0:
        hw.batch_size = args.batch_size
    if args.flex_batch_size > 0:
        hw.flex_batch_size = args.flex_batch_size

    print(f"[Hardware] {hw.gpu_name} ({hw.vram_gb} GB) | 4bit={hw.load_in_4bit} | dtype={hw.dtype_str} | "
          f"bs={hw.batch_size} | flex_bs={hw.flex_batch_size} | {hw.estimated_cu_per_hr}", flush=True)

    dtype = torch.bfloat16 if hw.dtype_str == "bfloat16" else torch.float16
    load_kwargs: dict[str, Any] = {
        "device_map": "auto",
        "attn_implementation": "sdpa",
    }
    if hw.load_in_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
    else:
        load_kwargs["torch_dtype"] = dtype

    print(f"[Model] Loading {args.model}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True, **load_kwargs)
    model.eval()

    gen = BatchedFlexWssGenerator(model, tokenizer)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bench_list = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    arm_list = [a.strip() for a in args.arms.split(",") if a.strip()]

    for b in bench_list:
        run_benchmark(
            gen=gen,
            hw=hw,
            benchmark=b,
            arms=arm_list,
            max_k=args.max_k,
            max_new_tokens=args.max_new_tokens,
            flex_max_tokens=args.flex_max_tokens,
            out_dir=out_dir,
            limit=args.limit,
        )

    report_path = generate_pooled_report_and_charts(out_dir, bench_list, max_k=args.max_k)
    print(f"\n[DONE] Report saved to: {report_path}", flush=True)


if __name__ == "__main__":
    main()
