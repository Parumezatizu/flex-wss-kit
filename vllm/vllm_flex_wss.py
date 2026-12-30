#!/usr/bin/env python3
"""Version-agnostic Norm-Layer WSS + Batched/Prefix FLEx for vLLM & PyTorch.

Unlike research prototypes pinned to specific vLLM internal scheduler APIs
(e.g. vllm==0.23.0), this module uses only public PyTorch module hooks
(`named_parameters()`) and vLLM's standard `apply_model()` / logits interfaces.

Features:
  - NormWssController: lazily snapshots *norm*.weight tensors, applies
    deterministic Gaussian perturbation w_tilde = w + scale * rms(w) * N(0, 1),
    and restores exact original weights when scale <= 0.
  - flex_extrapolate_logits: vectorized FLEx plausibility mask + extrapolation
    z(v) = (1 + lam) * z_c(v) - lam * z_f(v) for z_c(v) >= max(z_c) + log(alpha).
  - VllmFlexWssEngine: unified Norm-Layer WSS + 2-sequence FLEx (with optional
    `flex_max_tokens` prefix mode) + OpenAI-compatible HTTP server skeleton.

Run self-test without GPU or vLLM installed:
  python3 vllm_flex_wss.py --self-test
"""

from __future__ import annotations

import argparse
import functools
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import random
import re
import sys
import threading
import time
from typing import Any, Callable, Iterable, Sequence
import urllib.error
import urllib.request

try:
    import torch  # type: ignore
except ImportError:  # pragma: no cover - optional for CPU/mock self-test
    torch = None  # type: ignore

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None  # type: ignore


_NORM_SEGMENT_PATTERN = re.compile(
    r"^(?:[a-z0-9_]*_)?(?:norm|layernorm|rmsnorm)(?:_f)?$|^ln(?:_?\d+|_f|_in|_out)?$",
    re.IGNORECASE,
)


def _is_norm_weight_name(name: str) -> bool:
    """Return True if a parameter name belongs to a normalization layer weight."""
    low = name.lower()
    if low == "weight" or not low.endswith(".weight"):
        return False
    parts = low.split(".")
    parent = parts[-2] if len(parts) >= 2 else ""
    return bool(_NORM_SEGMENT_PATTERN.match(parent))


class _ModelWssState:
    """Per-model worker-local snapshot and perturbation tracking."""

    def __init__(self) -> None:
        self.snapshots: dict[str, Any] = {}
        self.initialized: bool = False
        self.perturbed: bool = False
        self.last_scale: float = 0.0
        self.last_seed: int = -1


_DICT_MODEL_STATES_LOCK = threading.Lock()
_DICT_MODEL_STATES: dict[int, tuple[dict[str, Any], _ModelWssState]] = {}


def _get_model_wss_state(model: Any) -> _ModelWssState:
    """Attach state to the worker's model object so RPC serialization cannot desync it."""
    if isinstance(model, dict):
        key = id(model)
        with _DICT_MODEL_STATES_LOCK:
            entry = _DICT_MODEL_STATES.get(key)
            if entry is not None and entry[0] is model:
                return entry[1]
            state = _ModelWssState()
            _DICT_MODEL_STATES[key] = (model, state)
            return state
    state = getattr(model, "_norm_wss_state", None)
    if not isinstance(state, _ModelWssState):
        state = _ModelWssState()
        setattr(model, "_norm_wss_state", state)
    return state


class NormWssController:
    """In-place Norm-Layer Weight-Space Sampling controller for PyTorch / vLLM models.

    Lazily snapshots original normalization weights (`*norm*.weight`) on first
    perturbation, applies deterministic Gaussian noise scaled by each tensor's
    RMS, and restores exact original weights when `scale <= 0`.

    State is anchored on each worker's `model` instance so vLLM multi-process
    `apply_model` RPC serialization and multi-shard TP setups never drift or skip ranks.
    """

    def __init__(self, name_filter: Callable[[str], bool] = _is_norm_weight_name) -> None:
        self.name_filter = name_filter
        self._last_num_tensors: int = 0

    @property
    def num_tensors(self) -> int:
        return self._last_num_tensors

    def _iter_norm_params(self, model: Any) -> Iterable[tuple[str, Any]]:
        default_filter = self.name_filter is _is_norm_weight_name
        if hasattr(model, "named_parameters"):
            items = model.named_parameters()
        elif isinstance(model, dict):
            items = model.items()
        else:
            raise TypeError(f"Unsupported model type for NormWssController: {type(model)}")

        for name, param in items:
            if not self.name_filter(name):
                continue
            if default_filter and hasattr(param, "ndim") and getattr(param, "ndim") != 1:
                continue
            yield name, param

    def _ensure_snapshots(self, model: Any) -> _ModelWssState:
        state = _get_model_wss_state(model)
        if state.initialized:
            self._last_num_tensors = len(state.snapshots)
            return state
        for name, param in self._iter_norm_params(model):
            if torch is not None and isinstance(param, torch.Tensor):
                state.snapshots[name] = param.detach().clone()
            elif isinstance(param, list):
                state.snapshots[name] = list(param)
            else:
                state.snapshots[name] = param.copy() if hasattr(param, "copy") else list(param)
        state.initialized = True
        self._last_num_tensors = len(state.snapshots)
        return state

    def restore(self, model: Any) -> int:
        """Restore all snapshotted norm weights to their exact original values."""
        state = self._ensure_snapshots(model)
        count = len(state.snapshots)
        if not state.perturbed:
            return count

        no_grad = torch.no_grad() if torch is not None else _nullcontext()
        with no_grad:
            for name, param in self._iter_norm_params(model):
                orig = state.snapshots.get(name)
                if orig is None:
                    continue
                if torch is not None and isinstance(param, torch.Tensor):
                    param.data.copy_(orig)
                elif isinstance(param, list):
                    param[:] = orig
                else:
                    param[...] = orig
        state.perturbed = False
        state.last_scale = 0.0
        state.last_seed = -1
        self._last_num_tensors = count
        return count

    def apply(self, model: Any, scale: float, seed: int = 0) -> int:
        """Apply Norm-Layer WSS perturbation, or restore if `scale <= 0`."""
        state = self._ensure_snapshots(model)
        if scale <= 0.0:
            return self.restore(model)

        if seed <= 0:
            seed = random.SystemRandom().randint(1, 2**31 - 1)

        count = len(state.snapshots)
        if state.perturbed and state.last_scale == scale and state.last_seed == seed:
            self._last_num_tensors = count
            return count

        no_grad = torch.no_grad() if torch is not None else _nullcontext()
        with no_grad:
            for idx, (name, param) in enumerate(self._iter_norm_params(model)):
                orig = state.snapshots[name]
                tensor_seed = (int(seed) + idx * 1000003) & 0x7FFFFFFF

                if torch is not None and isinstance(param, torch.Tensor):
                    orig_f32 = orig.detach().to(torch.float32)
                    rms = torch.sqrt(torch.mean(orig_f32 * orig_f32)).clamp_min(1e-12)
                    gen = torch.Generator(device=orig.device)
                    gen.manual_seed(tensor_seed)
                    noise = torch.randn(
                        orig_f32.shape,
                        generator=gen,
                        device=orig.device,
                        dtype=torch.float32,
                    )
                    perturbed = orig_f32 + float(scale) * rms * noise
                    param.data.copy_(perturbed.to(dtype=param.dtype))
                elif np is not None and isinstance(param, np.ndarray):
                    orig_f32 = orig.astype(np.float32)
                    rms = max(float(np.sqrt(np.mean(orig_f32 * orig_f32))), 1e-12)
                    rng = np.random.default_rng(tensor_seed)
                    noise = rng.standard_normal(orig_f32.shape, dtype=np.float32)
                    param[...] = (orig_f32 + float(scale) * rms * noise).astype(param.dtype)
                else:
                    # Pure-Python list fallback
                    n = len(orig)
                    rms = max(math.sqrt(sum(float(x) * float(x) for x in orig) / max(n, 1)), 1e-12)
                    rng = random.Random(tensor_seed)
                    param[:] = [float(x) + float(scale) * rms * rng.gauss(0.0, 1.0) for x in orig]

        state.perturbed = True
        state.last_scale = float(scale)
        state.last_seed = int(seed)
        self._last_num_tensors = count
        return count


class _nullcontext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: Any) -> None:
        return None


def flex_extrapolate_logits(
    logits_c: Any,
    logits_f: Any,
    lam: float = 0.4,
    alpha: float = 0.01,
) -> Any:
    """Compute FLEx extrapolated logits with plausibility masking.

    Formula:
      threshold = max(z_c) + log(alpha)
      z(v) = (1 + lam) * z_c(v) - lam * z_f(v)   if z_c(v) >= threshold
             -inf                                 otherwise
    """
    if lam <= 0.0:
        return logits_c

    alpha_clamped = max(min(float(alpha), 1.0), 1e-12)
    log_alpha = math.log(alpha_clamped)

    if torch is not None and isinstance(logits_c, torch.Tensor):
        zc = logits_c.to(torch.float32)
        zf = logits_f.to(torch.float32)
        threshold = torch.max(zc, dim=-1, keepdim=True).values + log_alpha
        mask = zc >= threshold
        extrap = (1.0 + float(lam)) * zc - float(lam) * zf
        neg_inf = torch.full_like(extrap, float("-inf"))
        return torch.where(mask, extrap, neg_inf)

    if np is not None and isinstance(logits_c, np.ndarray):
        zc = logits_c.astype(np.float32)
        zf = logits_f.astype(np.float32)
        threshold = np.max(zc, axis=-1, keepdims=True) + log_alpha
        extrap = (1.0 + float(lam)) * zc - float(lam) * zf
        return np.where(zc >= threshold, extrap, -np.inf)

    # Pure-Python 1D sequence fallback
    zc_list = [float(x) for x in logits_c]
    zf_list = [float(x) for x in logits_f]
    threshold = max(zc_list) + log_alpha
    return [
        (1.0 + float(lam)) * c - float(lam) * f if c >= threshold else float("-inf")
        for c, f in zip(zc_list, zf_list)
    ]


def _argmax_1d(logits: Any) -> int:
    if torch is not None and isinstance(logits, torch.Tensor):
        return int(torch.argmax(logits, dim=-1).item())
    if np is not None and isinstance(logits, np.ndarray):
        return int(np.argmax(logits))
    best_i = 0
    best_v = float("-inf")
    for i, v in enumerate(logits):
        if v > best_v:
            best_v = v
            best_i = i
    return best_i


def _worker_apply_wss(
    model: Any,
    scale: float,
    seed: int,
    name_filter: Callable[[str], bool] = _is_norm_weight_name,
) -> int:
    """Top-level picklable entry point for vLLM `llm.apply_model(...)`."""
    return NormWssController(name_filter=name_filter).apply(model, scale, seed)


class VllmFlexWssEngine:
    """Version-agnostic wrapper for Norm-Layer WSS + 2-sequence FLEx on vLLM.

    In production with vLLM (`from vllm import LLM, SamplingParams`):
      - Pass `llm=<vllm.LLM instance>`.
      - Norm-Layer WSS is applied via `llm.apply_model(lambda m: wss.apply(m, scale, seed))`.
      - When `flex_lambda == 0`, generation delegates directly to `llm.chat(...)` / `llm.generate(...)`
        with full PagedAttention / speculative decoding speed.
      - When `flex_lambda > 0`, `step_logits_fn` (or a custom logits-processor / 2-request
        batched step) evaluates clean and failure prefixes in lockstep for up to
        `flex_max_tokens` steps, then seamlessly continues with clean-only decoding.
    """

    def __init__(
        self,
        llm: Any = None,
        step_logits_fn: Callable[[Sequence[int], Sequence[int] | None], tuple[Any, Any | None]] | None = None,
        eos_token_id: int = 2,
    ) -> None:
        self.llm = llm
        self.step_logits_fn = step_logits_fn
        self.eos_token_id = eos_token_id
        self.wss = NormWssController()
        self._lock = threading.Lock()

    def apply_wss(self, wss_scale: float, wss_seed: int) -> int:
        if self.llm is None:
            return 0
        if hasattr(self.llm, "apply_model"):
            counts = self.llm.apply_model(
                functools.partial(
                    _worker_apply_wss,
                    scale=wss_scale,
                    seed=wss_seed,
                    name_filter=self.wss.name_filter,
                )
            )
            return int(counts[0]) if isinstance(counts, (list, tuple)) else int(counts)
        return self.wss.apply(self.llm, wss_scale, wss_seed)

    def generate_tokens(
        self,
        clean_ids: Sequence[int],
        neg_ids: Sequence[int] | None = None,
        *,
        max_tokens: int = 256,
        wss_scale: float = 0.0,
        wss_seed: int = 0,
        flex_lambda: float = 0.0,
        flex_alpha: float = 0.01,
        flex_max_tokens: int = 0,
    ) -> tuple[list[int], dict[str, Any]]:
        """Run Norm-Layer WSS + 2-sequence FLEx (with optional prefix limit)."""
        if self.step_logits_fn is None:
            raise RuntimeError("step_logits_fn is required for token-by-token FLEx decoding.")

        with self._lock:
            n_norm = self.apply_wss(wss_scale, wss_seed)
            c_buf = list(clean_ids)
            f_buf = list(neg_ids) if (flex_lambda > 0.0 and neg_ids) else None

            generated: list[int] = []
            flex_steps = 0

            for step in range(max_tokens):
                use_flex = (
                    f_buf is not None
                    and flex_lambda > 0.0
                    and (flex_max_tokens <= 0 or step < flex_max_tokens)
                )
                logits_c, logits_f = self.step_logits_fn(c_buf, f_buf if use_flex else None)

                if use_flex and logits_f is not None:
                    combined = flex_extrapolate_logits(logits_c, logits_f, flex_lambda, flex_alpha)
                    next_tok = _argmax_1d(combined)
                    flex_steps += 1
                else:
                    next_tok = _argmax_1d(logits_c)

                generated.append(next_tok)
                c_buf.append(next_tok)
                if f_buf is not None and use_flex:
                    f_buf.append(next_tok)

                if next_tok == self.eos_token_id:
                    break

            return generated, {
                "norm_tensors": n_norm,
                "wss_scale": wss_scale,
                "wss_seed": wss_seed,
                "flex_steps": flex_steps,
                "total_tokens": len(generated),
            }


DEFAULT_MAX_REQUEST_BODY_BYTES = 4 * 1024 * 1024  # 4 MiB


def make_openai_handler(
    engine: VllmFlexWssEngine,
    max_body_bytes: int = DEFAULT_MAX_REQUEST_BODY_BYTES,
):
    """Create an OpenAI-compatible HTTP request handler for VllmFlexWssEngine.

    Note: Norm-Layer WSS (`flex_lambda <= 0`) is served directly via `engine.llm.chat()`.
    Interactive HTTP FLEx decoding (`flex_lambda > 0`) returns HTTP 501 Not Implemented
    in this minimal adapter; use `VllmFlexWssEngine.generate_tokens()` with a custom
    `step_logits_fn` (or the llama.cpp / Strata backend patches) for FLEx decoding.
    """

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "backend": "vllm_flex_wss"})
                return
            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "Not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0") or "0")
            except ValueError:
                self._send_json(400, {"error": "Invalid Content-Length header."})
                return
            if length < 0:
                self._send_json(400, {"error": "Content-Length must be non-negative."})
                return
            if length > max_body_bytes:
                self._send_json(
                    413,
                    {"error": f"Request body exceeds limit of {max_body_bytes} bytes."},
                )
                return

            try:
                raw_body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                body = json.loads(raw_body or "{}")
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": f"Invalid JSON body: {exc}"})
                return

            if not isinstance(body, dict):
                self._send_json(400, {"error": "Request body must be a JSON object."})
                return

            try:
                raw_wss_scale = body.get("wss_scale")
                raw_wss_seed = body.get("wss_seed")
                raw_flex_lambda = body.get("flex_lambda")
                raw_flex_alpha = body.get("flex_alpha")
                raw_flex_max = body.get("flex_max_tokens")
                raw_max_tokens = body.get("max_tokens")
                raw_temp = body.get("temperature")

                wss_scale = float(raw_wss_scale) if raw_wss_scale is not None else 0.0
                wss_seed = int(raw_wss_seed) if raw_wss_seed is not None else 0
                flex_lambda = float(raw_flex_lambda) if raw_flex_lambda is not None else 0.0
                flex_alpha = float(raw_flex_alpha) if raw_flex_alpha is not None else 0.01
                flex_max_tokens = int(raw_flex_max) if raw_flex_max is not None else 0
                max_tokens = int(raw_max_tokens) if raw_max_tokens is not None else 256
                temperature = float(raw_temp) if raw_temp is not None else 0.0
            except (TypeError, ValueError) as exc:
                self._send_json(400, {"error": f"Invalid parameter value: {exc}"})
                return

            if flex_lambda > 0.0:
                self._send_json(
                    501,
                    {
                        "error": (
                            "HTTP FLEx decoding (flex_lambda > 0) is not implemented in this minimal vLLM adapter. "
                            "Use VllmFlexWssEngine.generate_tokens() with a tokenizer + step_logits_fn, "
                            "or run the llama.cpp / Strata backend patches."
                        ),
                        "received": {
                            "wss_scale": wss_scale,
                            "wss_seed": wss_seed,
                            "flex_lambda": flex_lambda,
                            "flex_alpha": flex_alpha,
                            "flex_max_tokens": flex_max_tokens,
                        },
                    },
                )
                return

            if engine.llm is None:
                self._send_json(503, {"error": "No vLLM LLM instance attached."})
                return

            # When flex_lambda <= 0, apply WSS and delegate directly to vLLM's native .chat()
            from vllm import SamplingParams  # type: ignore

            with engine._lock:
                engine.apply_wss(wss_scale, wss_seed)
                sp = SamplingParams(
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                outputs = engine.llm.chat(body.get("messages", []), sampling_params=sp)
                if not outputs or not outputs[0].outputs:
                    self._send_json(502, {"error": "Empty completion from vLLM"})
                    return
                first_out = outputs[0].outputs[0]
                text = first_out.text
                finish_reason = getattr(first_out, "finish_reason", None) or "stop"
            self._send_json(
                200,
                {
                    "id": f"chatcmpl-{int(time.time())}",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish_reason}],
                },
            )

    return Handler


def serve_openai_adapter(
    engine: VllmFlexWssEngine,
    host: str = "127.0.0.1",
    port: int = 8000,
    max_body_bytes: int = DEFAULT_MAX_REQUEST_BODY_BYTES,
) -> None:
    """Minimal OpenAI-compatible HTTP server adapter for vLLM + Norm-Layer WSS.

    Supports Norm-Layer WSS (`flex_lambda <= 0`) via `engine.llm.chat()`. Requests with
    `flex_lambda > 0` return HTTP 501 Not Implemented (see `make_openai_handler`).
    """
    srv = ThreadingHTTPServer((host, port), make_openai_handler(engine, max_body_bytes=max_body_bytes))
    print(f"vllm_flex_wss listening on http://{host}:{port}", flush=True)
    srv.serve_forever()


def run_self_test() -> int:
    """Verify NormWssController, flex_extrapolate_logits, and VllmFlexWssEngine without GPU/vLLM."""

    # 1. Mock model with norm weights and non-norm weights
    class MockModel:
        def __init__(self) -> None:
            if torch is not None:
                self.params = {
                    "model.layers.0.input_layernorm.weight": torch.ones(16, dtype=torch.float32),
                    "model.layers.0.post_attention_layernorm.weight": torch.full((16,), 2.0, dtype=torch.float32),
                    "model.layers.0.mlp.gate_proj.weight": torch.ones(16, dtype=torch.float32),
                }
            else:
                self.params = {
                    "model.layers.0.input_layernorm.weight": [1.0] * 16,
                    "model.layers.0.post_attention_layernorm.weight": [2.0] * 16,
                    "model.layers.0.mlp.gate_proj.weight": [1.0] * 16,
                }

        def named_parameters(self) -> Iterable[tuple[str, Any]]:
            return self.params.items()

    def to_list(v: Any) -> list[float]:
        if torch is not None and isinstance(v, torch.Tensor):
            return [round(float(x), 6) for x in v.tolist()]
        return [round(float(x), 6) for x in v]

    model = MockModel()
    ctrl = NormWssController()

    # Apply WSS with seed 1234
    n_norm = ctrl.apply(model, scale=0.08, seed=1234)
    assert n_norm == 2, f"Expected 2 norm tensors, got {n_norm}"
    perturbed_1 = to_list(model.params["model.layers.0.input_layernorm.weight"])
    non_norm = to_list(model.params["model.layers.0.mlp.gate_proj.weight"])
    assert perturbed_1 != [1.0] * 16, "Norm weight should be perturbed"
    assert non_norm == [1.0] * 16, "Non-norm weight must remain untouched"

    # Different seed -> different perturbation
    ctrl.apply(model, scale=0.08, seed=5678)
    perturbed_2 = to_list(model.params["model.layers.0.input_layernorm.weight"])
    assert perturbed_2 != perturbed_1, "Different seeds must produce different perturbations"

    # Same seed -> exact deterministic replay
    ctrl.apply(model, scale=0.08, seed=1234)
    perturbed_1_replay = to_list(model.params["model.layers.0.input_layernorm.weight"])
    assert perturbed_1_replay == perturbed_1, "Same seed must be deterministic"

    # scale <= 0 -> exact restoration
    ctrl.apply(model, scale=0.0, seed=0)
    restored = to_list(model.params["model.layers.0.input_layernorm.weight"])
    assert restored == [1.0] * 16, f"Expected exact restore to 1.0, got {restored}"

    # 2. Verify FLEx plausibility mask and extrapolation math
    # Token 0: z_c=10.0, z_f=12.0 -> (1+0.5)*10 - 0.5*12 = 15 - 6 = 9.0
    # Token 1: z_c=9.0,  z_f=2.0  -> (1+0.5)*9  - 0.5*2  = 13.5 - 1 = 12.5 (wins!)
    # Token 2: z_c=0.0,  z_f=-5.0 -> below max(z_c)+log(0.01)=10-4.605=5.395 -> -inf!
    if torch is not None:
        zc = torch.tensor([10.0, 9.0, 0.0], dtype=torch.float32)
        zf = torch.tensor([12.0, 2.0, -5.0], dtype=torch.float32)
    else:
        zc = [10.0, 9.0, 0.0]
        zf = [12.0, 2.0, -5.0]

    out = flex_extrapolate_logits(zc, zf, lam=0.5, alpha=0.01)
    out_list = out.tolist() if hasattr(out, "tolist") else list(out)
    assert abs(out_list[0] - 9.0) < 1e-4, f"Expected 9.0, got {out_list[0]}"
    assert abs(out_list[1] - 12.5) < 1e-4, f"Expected 12.5, got {out_list[1]}"
    assert out_list[2] == float("-inf"), f"Expected -inf for implausible token, got {out_list[2]}"
    assert _argmax_1d(out) == 1, "FLEx should flip argmax from token 0 to token 1"

    # 3. Verify VllmFlexWssEngine prefix mode (flex_max_tokens=2)
    def mock_step(c_buf: Sequence[int], f_buf: Sequence[int] | None) -> tuple[list[float], list[float] | None]:
        step_idx = len(c_buf) - 1
        if step_idx >= 3:
            return [0.0, 0.0, 10.0], ([0.0, 0.0, 10.0] if f_buf is not None else None)
        lc = [10.0, 9.0, 0.0]
        lf = [12.0, 2.0, 0.0] if f_buf is not None else None
        return lc, lf

    engine = VllmFlexWssEngine(llm=model, step_logits_fn=mock_step, eos_token_id=2)
    toks, meta = engine.generate_tokens(
        clean_ids=[99],
        neg_ids=[88],
        max_tokens=10,
        wss_scale=0.08,
        wss_seed=1234,
        flex_lambda=0.5,
        flex_alpha=0.01,
        flex_max_tokens=2,
    )
    # Steps 0, 1 use FLEx -> token 1; step 2 drops FLEx -> token 0; step 3 -> EOS (2)
    assert toks == [1, 1, 0, 2], f"Unexpected prefix-FLEx sequence: {toks}"
    assert meta["flex_steps"] == 2, f"Expected 2 FLEx steps, got {meta['flex_steps']}"
    assert meta["norm_tensors"] == 2

    # 4. Verify norm weight name filtering (ln_1 / ln_f accepted, prenorm_proj / normalizer / bias rejected)
    assert _is_norm_weight_name("transformer.h.0.ln_1.weight")
    assert _is_norm_weight_name("transformer.ln_f.weight")
    assert _is_norm_weight_name("model.layers.0.ln1.weight")
    assert _is_norm_weight_name("model.layers.0.self_attn.q_norm.weight")
    assert _is_norm_weight_name("model.norm_f.weight")
    assert not _is_norm_weight_name("model.layers.0.prenorm_proj.weight")
    assert not _is_norm_weight_name("model.layers.0.normalizer.weight")
    assert not _is_norm_weight_name("model.layers.0.input_layernorm.bias")
    assert not _is_norm_weight_name("weight")

    # 5. Verify worker-side RPC serialization (apply_model) and multi-shard TP state isolation
    import pickle

    class FakeMultiprocLLM:
        def __init__(self, worker_model: Any) -> None:
            self.worker_model = worker_model

        def apply_model(self, fn: Callable[[Any], int]) -> list[int]:
            payload = pickle.dumps(fn)
            remote_fn = pickle.loads(payload)
            return [remote_fn(self.worker_model)]

    rpc_model = MockModel()
    rpc_engine = VllmFlexWssEngine(llm=FakeMultiprocLLM(rpc_model))
    rpc_engine.apply_wss(0.08, 1234)
    rpc_first = to_list(rpc_model.params["model.layers.0.input_layernorm.weight"])
    assert rpc_first != [1.0] * 16
    rpc_engine.apply_wss(0.08, 1234)
    assert to_list(rpc_model.params["model.layers.0.input_layernorm.weight"]) == rpc_first
    rpc_engine.apply_wss(0.0, 0)
    assert to_list(rpc_model.params["model.layers.0.input_layernorm.weight"]) == [1.0] * 16

    shard_0 = MockModel()
    shard_1 = MockModel()
    tp_ctrl = NormWssController()
    tp_ctrl.apply(shard_0, scale=0.08, seed=777)
    tp_ctrl.apply(shard_1, scale=0.08, seed=777)
    assert to_list(shard_0.params["model.layers.0.input_layernorm.weight"]) != [1.0] * 16
    assert to_list(shard_1.params["model.layers.0.input_layernorm.weight"]) != [1.0] * 16
    tp_ctrl.restore(shard_0)
    tp_ctrl.restore(shard_1)
    assert to_list(shard_0.params["model.layers.0.input_layernorm.weight"]) == [1.0] * 16
    assert to_list(shard_1.params["model.layers.0.input_layernorm.weight"]) == [1.0] * 16

    # 6. Verify HTTP adapter JSON error handling, body size limit, and 501 FLEx constraint
    http_engine = VllmFlexWssEngine(llm=None)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_openai_handler(http_engine, max_body_bytes=128))
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/health", timeout=5) as r:
            assert json.loads(r.read().decode())["status"] == "ok"

        def _post_expect(data: bytes, expected_code: int) -> dict:
            req = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                urllib.request.urlopen(req, timeout=5)
                raise AssertionError(f"Expected HTTP {expected_code}")
            except urllib.error.HTTPError as err:
                assert err.code == expected_code, f"Expected {expected_code}, got {err.code}"
                return json.loads(err.read().decode("utf-8"))

        _post_expect(b"{invalid-json", 400)
        _post_expect(b"[1, 2, 3]", 400)
        _post_expect(b"x" * 256, 413)
        resp_501 = _post_expect(json.dumps({"flex_lambda": 0.4}).encode("utf-8"), 501)
        assert "not implemented" in resp_501["error"].lower()
        _post_expect(json.dumps({"flex_lambda": 0.0}).encode("utf-8"), 503)
    finally:
        srv.shutdown()
        srv.server_close()

    backend = "PyTorch" if torch is not None else ("NumPy" if np is not None else "pure-Python")
    print(f"vllm_flex_wss.py --self-test ({backend}): PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Version-agnostic Norm-Layer WSS + FLEx for vLLM")
    parser.add_argument("--self-test", action="store_true", help="Run built-in unit self-test (no GPU/vLLM required)")
    parser.add_argument("--serve", action="store_true", help="Start OpenAI-compatible HTTP adapter")
    parser.add_argument("--model", default="", help="HuggingFace model ID or local path (with --serve)")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    if args.serve:
        if not args.model:
            print("Error: --model is required with --serve", file=sys.stderr)
            return 2
        from vllm import LLM  # type: ignore

        llm = LLM(model=args.model)
        engine = VllmFlexWssEngine(llm=llm)
        serve_openai_adapter(engine, host=args.host, port=args.port)
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
