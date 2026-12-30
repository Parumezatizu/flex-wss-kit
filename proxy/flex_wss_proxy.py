#!/usr/bin/env python3
"""Universal Norm-Layer WSS + FLEx transparent OpenAI-compatible proxy.

Listens on <host>:<port> (default 127.0.0.1:18197) and proxies /v1/* and
/health to an upstream OpenAI-compatible server (default http://127.0.0.1:18196).
Supports both streaming SSE and non-streaming /v1/chat/completions.
"""

from __future__ import annotations

import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request


MAX_REQUEST_BYTES = 32 * 1024 * 1024
MAX_LATENCY_SAMPLES = 1000
DEFAULT_MAX_LATENCY_SAMPLES = MAX_LATENCY_SAMPLES

DEFAULT_CONTROL = {
    "temperature": None,
    "wss_scale": None,
    "wss_seed": None,
    "flex_lambda": None,
    "flex_alpha": None,
    "flex_neg_prefix_messages": [],
    "flex_only_first_turn": True,
    "flex_max_tokens": None,
}


def _is_finite_number(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def validate_control_update(payload: object) -> dict:
    """Validate and normalize a /_control payload before applying it."""
    if not isinstance(payload, dict):
        raise ValueError("Control payload must be a JSON object")

    validated: dict = {}

    if "temperature" in payload:
        val = payload["temperature"]
        if val is not None:
            if not _is_finite_number(val) or not (0.0 <= float(val) <= 2.0):
                raise ValueError("temperature must be null or a finite number in [0.0, 2.0]")
            val = float(val)
        validated["temperature"] = val

    if "wss_scale" in payload:
        val = payload["wss_scale"]
        if val is not None:
            if not _is_finite_number(val) or not (0.0 <= float(val) <= 2.0):
                raise ValueError("wss_scale must be null or a finite number in [0.0, 2.0]")
            val = float(val)
        validated["wss_scale"] = val

    if "wss_seed" in payload:
        val = payload["wss_seed"]
        if val is not None and (not isinstance(val, int) or isinstance(val, bool) or val < 0):
            raise ValueError("wss_seed must be null or a non-negative integer")
        validated["wss_seed"] = val

    if "flex_lambda" in payload:
        val = payload["flex_lambda"]
        if val is not None:
            if not _is_finite_number(val) or not (0.0 <= float(val) <= 10.0):
                raise ValueError("flex_lambda must be null or a finite number in [0.0, 10.0]")
            val = float(val)
        validated["flex_lambda"] = val

    if "flex_alpha" in payload:
        val = payload["flex_alpha"]
        if val is not None:
            if not _is_finite_number(val) or not (0.0 < float(val) <= 1.0):
                raise ValueError("flex_alpha must be null or a finite number in (0.0, 1.0]")
            val = float(val)
        validated["flex_alpha"] = val

    if "flex_neg_prefix_messages" in payload:
        val = payload["flex_neg_prefix_messages"]
        if not isinstance(val, list) or not all(
            isinstance(m, dict) and isinstance(m.get("role"), str) and "content" in m
            for m in val
        ):
            raise ValueError(
                "flex_neg_prefix_messages must be a list of message objects with string 'role' and 'content'"
            )
        validated["flex_neg_prefix_messages"] = list(val)

    if "flex_only_first_turn" in payload:
        val = payload["flex_only_first_turn"]
        if not isinstance(val, bool):
            raise ValueError("flex_only_first_turn must be a boolean")
        validated["flex_only_first_turn"] = val

    if "flex_max_tokens" in payload:
        val = payload["flex_max_tokens"]
        if val is not None and (not isinstance(val, int) or isinstance(val, bool) or val < 0):
            raise ValueError("flex_max_tokens must be null or a non-negative integer")
        validated["flex_max_tokens"] = val

    return validated


def _validate_upstream_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Unsupported upstream URL (expected http/https): {url!r}")
    return url.rstrip("/")


class ProxyState:
    def __init__(self, upstream: str, max_latency_samples: int = DEFAULT_MAX_LATENCY_SAMPLES) -> None:
        if max_latency_samples <= 0:
            raise ValueError("max_latency_samples must be positive")
        self.upstream = _validate_upstream_url(upstream)
        self.max_latency_samples = max_latency_samples
        self.lock = threading.Lock()
        self.control = dict(DEFAULT_CONTROL)
        self.stats = {
            "requests_total": 0,
            "chat_completions_total": 0,
            "streaming_requests": 0,
            "non_streaming_requests": 0,
            "flex_injected_turns": 0,
            "flex_skipped_turns": 0,
            "errors": 0,
            "last_injected_params": {},
            "streaming_latencies_ms": deque(maxlen=max_latency_samples),
            "non_streaming_latencies_ms": deque(maxlen=max_latency_samples),
        }

    def update_control(self, payload: object) -> dict:
        validated = validate_control_update(payload)
        with self.lock:
            self.control.update(validated)
            return dict(self.control)

    def get_control(self) -> dict:
        with self.lock:
            return dict(self.control)

    def record_request(self, *, is_chat: bool = False, is_stream: bool = False,
                       latency_ms: float | None = None, injected: dict | None = None,
                       flex_injected: bool | None = None, error: bool = False) -> None:
        with self.lock:
            self.stats["requests_total"] += 1
            if error:
                self.stats["errors"] += 1
            if is_chat:
                self.stats["chat_completions_total"] += 1
                if is_stream:
                    self.stats["streaming_requests"] += 1
                    if latency_ms is not None:
                        self.stats["streaming_latencies_ms"].append(round(latency_ms, 2))
                else:
                    self.stats["non_streaming_requests"] += 1
                    if latency_ms is not None:
                        self.stats["non_streaming_latencies_ms"].append(round(latency_ms, 2))
                if injected is not None:
                    self.stats["last_injected_params"] = injected
                if flex_injected is True:
                    self.stats["flex_injected_turns"] += 1
                elif flex_injected is False:
                    self.stats["flex_skipped_turns"] += 1

    def get_stats(self) -> dict:
        with self.lock:
            return {
                **self.stats,
                "streaming_latencies_ms": list(self.stats["streaming_latencies_ms"]),
                "non_streaming_latencies_ms": list(self.stats["non_streaming_latencies_ms"]),
                "last_injected_params": dict(self.stats["last_injected_params"]),
                "control": dict(self.control),
            }


def _is_prior_assistant_turn(msg: object) -> bool:
    """Detect real prior assistant turns while ignoring standard OpenAI few-shot examples."""
    if not isinstance(msg, dict) or msg.get("role") != "assistant":
        return False
    name = msg.get("name")
    if isinstance(name, str) and name.startswith("example_"):
        return False
    return True


def inject_chat_params(body: dict, control: dict) -> tuple[dict, dict, bool | None]:
    """Inject WSS/FLEx/temperature parameters into a /v1/chat/completions payload."""
    out = dict(body)
    injected = {}

    if control.get("temperature") is not None:
        out["temperature"] = control["temperature"]
        injected["temperature"] = control["temperature"]

    if control.get("wss_scale") is not None:
        wss_scale = float(control["wss_scale"])
        out["wss_scale"] = wss_scale
        injected["wss_scale"] = wss_scale
    if control.get("wss_seed") is not None:
        wss_seed = int(control["wss_seed"])
        out["wss_seed"] = wss_seed
        injected["wss_seed"] = wss_seed

    raw_flex_lambda = control.get("flex_lambda")
    raw_flex_alpha = control.get("flex_alpha")
    raw_flex_max = control.get("flex_max_tokens")
    neg_prefix = control.get("flex_neg_prefix_messages") or []
    only_first = bool(control.get("flex_only_first_turn", True))

    messages = out.get("messages") or []
    has_assistant = any(_is_prior_assistant_turn(m) for m in messages)

    flex_injected: bool | None = None
    if raw_flex_lambda is not None:
        flex_lambda = float(raw_flex_lambda)
        flex_alpha = float(raw_flex_alpha) if raw_flex_alpha is not None else 0.01
        flex_max_tokens = int(raw_flex_max) if raw_flex_max is not None else 0
        if flex_lambda > 0.0 and neg_prefix:
            if (not only_first) or (not has_assistant):
                out["flex_lambda"] = flex_lambda
                out["flex_alpha"] = flex_alpha
                out["flex_neg_messages"] = list(neg_prefix)
                if flex_max_tokens > 0:
                    out["flex_max_tokens"] = flex_max_tokens
                    injected["flex_max_tokens"] = flex_max_tokens
                injected["flex_lambda"] = flex_lambda
                injected["flex_alpha"] = flex_alpha
                injected["flex_neg_messages_len"] = len(neg_prefix)
                flex_injected = True
            else:
                out["flex_lambda"] = 0.0
                injected["flex_lambda"] = 0.0
                flex_injected = False
        else:
            out["flex_lambda"] = 0.0
            injected["flex_lambda"] = 0.0
            flex_injected = False
    elif raw_flex_alpha is not None:
        flex_alpha = float(raw_flex_alpha)
        out["flex_alpha"] = flex_alpha
        injected["flex_alpha"] = flex_alpha

    return out, injected, flex_injected


def make_handler(state: ProxyState):
    class ProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:
            # Keep stdout/stderr clean unless debugging
            pass

        def _send_json(self, status: int, data: dict) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_body(self) -> bytes:
            try:
                length = int(self.headers.get("Content-Length", "0") or "0")
            except ValueError as exc:
                raise ValueError("Invalid Content-Length header") from exc
            if length < 0:
                raise ValueError("Negative Content-Length header")
            if length > MAX_REQUEST_BYTES:
                raise OverflowError(f"Request body exceeds {MAX_REQUEST_BYTES} bytes")
            return self.rfile.read(length) if length > 0 else b""

        def do_GET(self) -> None:
            if self.path == "/_stats":
                self._send_json(200, state.get_stats())
                return
            if self.path == "/_control":
                self._send_json(200, state.get_control())
                return
            if self.path == "/health" or self.path.startswith("/v1/"):
                self._proxy_request("GET")
                return
            self._send_json(404, {"error": f"Unknown path: {self.path}"})

        def do_POST(self) -> None:
            if self.path == "/_control":
                try:
                    raw = self._read_body()
                    payload = json.loads(raw.decode("utf-8") or "{}")
                    updated = state.update_control(payload)
                    self._send_json(200, {"ok": True, "control": updated})
                except OverflowError as exc:
                    self._send_json(413, {"ok": False, "error": str(exc)})
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return
            if self.path.startswith("/v1/"):
                self._proxy_request("POST")
                return
            self._send_json(404, {"error": f"Unknown path: {self.path}"})

        def _proxy_request(self, method: str) -> None:
            t0 = time.monotonic()
            try:
                raw_body = self._read_body() if method == "POST" else None
            except OverflowError as exc:
                state.record_request(error=True)
                self._send_json(413, {"error": str(exc)})
                return
            except ValueError as exc:
                state.record_request(error=True)
                self._send_json(400, {"error": str(exc)})
                return

            is_chat = method == "POST" and self.path.split("?")[0] == "/v1/chat/completions"
            is_stream = False
            injected = None
            flex_injected = None

            if is_chat and raw_body:
                try:
                    parsed = json.loads(raw_body.decode("utf-8"))
                    if not isinstance(parsed, dict):
                        raise ValueError("Expected JSON object")
                    is_stream = bool(parsed.get("stream", False))
                    modified, injected, flex_injected = inject_chat_params(parsed, state.get_control())
                    raw_body = json.dumps(modified, ensure_ascii=False).encode("utf-8")
                except Exception as exc:
                    state.record_request(is_chat=True, error=True)
                    self._send_json(400, {"error": f"Invalid JSON body: {exc}"})
                    return

            headers = {}
            for k, v in self.headers.items():
                kl = k.lower()
                if kl in {"host", "content-length", "connection", "accept-encoding"}:
                    continue
                headers[k] = v
            if raw_body is not None:
                headers["Content-Length"] = str(len(raw_body))
                headers.setdefault("Content-Type", "application/json")

            req = urllib.request.Request(
                f"{state.upstream}{self.path}",
                data=raw_body,
                headers=headers,
                method=method,
            )

            headers_sent = False
            try:
                with urllib.request.urlopen(req, timeout=600) as resp:
                    status = resp.status
                    resp_ct = resp.headers.get("Content-Type", "")
                    streaming_resp = is_stream or ("text/event-stream" in resp_ct.lower())

                    self.send_response(status)
                    for k, v in resp.headers.items():
                        kl = k.lower()
                        if kl in {"transfer-encoding", "connection", "content-length"}:
                            continue
                        self.send_header(k, v)

                    if streaming_resp:
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        headers_sent = True
                        self.close_connection = True
                        # Read and flush line-by-line so SSE token events are forwarded immediately
                        # without waiting to fill a fixed-size read buffer.
                        while True:
                            line = resp.readline()
                            if not line:
                                break
                            self.wfile.write(line)
                            self.wfile.flush()
                    else:
                        data = resp.read()
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        headers_sent = True
                        self.wfile.write(data)

                latency_ms = (time.monotonic() - t0) * 1000.0
                state.record_request(
                    is_chat=is_chat,
                    is_stream=streaming_resp if is_chat else False,
                    latency_ms=latency_ms,
                    injected=injected,
                    flex_injected=flex_injected,
                )
            except urllib.error.HTTPError as exc:
                err_body = exc.read()
                state.record_request(is_chat=is_chat, is_stream=is_stream, error=True)
                if headers_sent:
                    self.close_connection = True
                    return
                self.send_response(exc.code)
                self.send_header("Content-Type", exc.headers.get("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(err_body)))
                self.end_headers()
                self.wfile.write(err_body)
            except Exception as exc:
                state.record_request(is_chat=is_chat, is_stream=is_stream, error=True)
                if headers_sent:
                    self.close_connection = True
                    return
                self._send_json(502, {"error": f"Upstream error: {exc}"})

    return ProxyHandler


def run_self_test() -> int:
    """Spin up a dummy upstream server + proxy and verify JSON, SSE, /_control, and /_stats."""
    received_payloads: list[dict] = []

    class DummyUpstreamHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            pass

        def do_GET(self) -> None:
            if self.path == "/health":
                body = json.dumps({"status": "ok"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            received_payloads.append(payload)

            if payload.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                events = [
                    {"id": "1", "choices": [{"delta": {"content": "hello "}}]},
                    {"id": "2", "choices": [{"delta": {"content": "world"}}]},
                ]
                for ev in events:
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                body = json.dumps({
                    "id": "chatcmpl-test",
                    "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                    "echo_injected": {
                        "wss_scale": payload.get("wss_scale"),
                        "wss_seed": payload.get("wss_seed"),
                        "flex_lambda": payload.get("flex_lambda"),
                        "flex_max_tokens": payload.get("flex_max_tokens"),
                        "flex_neg_messages": payload.get("flex_neg_messages"),
                        "temperature": payload.get("temperature"),
                    },
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

    upstream_srv = ThreadingHTTPServer(("127.0.0.1", 0), DummyUpstreamHandler)
    upstream_port = upstream_srv.server_address[1]
    threading.Thread(target=upstream_srv.serve_forever, daemon=True).start()

    state = ProxyState(f"http://127.0.0.1:{upstream_port}")
    proxy_srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    proxy_port = proxy_srv.server_address[1]
    threading.Thread(target=proxy_srv.serve_forever, daemon=True).start()

    base = f"http://127.0.0.1:{proxy_port}"
    try:
        # 1. Health check
        with urllib.request.urlopen(f"{base}/health", timeout=5) as r:
            assert json.loads(r.read().decode())["status"] == "ok"

        # 1b. Client passthrough when /_control fields are at default (None)
        pt_req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({
                "model": "test",
                "wss_scale": 0.05,
                "wss_seed": 99,
                "flex_lambda": 0.3,
                "flex_neg_messages": [{"role": "user", "content": "prior"}],
                "messages": [{"role": "user", "content": "hi"}],
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(pt_req, timeout=5) as r:
            pt_res = json.loads(r.read().decode())["echo_injected"]
        assert pt_res["wss_scale"] == 0.05
        assert pt_res["wss_seed"] == 99
        assert pt_res["flex_lambda"] == 0.3
        assert len(pt_res["flex_neg_messages"]) == 1

        # 1c. Invalid /_control payload returns HTTP 400 and does not poison state
        bad_ctrl = urllib.request.Request(
            f"{base}/_control",
            data=json.dumps({"wss_scale": "bad-string"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(bad_ctrl, timeout=5)
            raise AssertionError("Expected HTTP 400 for invalid /_control payload")
        except urllib.error.HTTPError as err:
            assert err.code == 400

        # 2. Check explicit flex_alpha=0.0 and few-shot example_assistant handling
        zero_alpha, _, _ = inject_chat_params(
            {"messages": [{"role": "user", "content": "hi"}]},
            {
                **DEFAULT_CONTROL,
                "flex_lambda": 0.4,
                "flex_alpha": 0.0,
                "flex_neg_prefix_messages": [{"role": "user", "content": "bad"}],
            },
        )
        assert zero_alpha["flex_alpha"] == 0.0

        fewshot_out, _, fewshot_injected = inject_chat_params(
            {
                "messages": [
                    {"role": "user", "name": "example_user", "content": "q"},
                    {"role": "assistant", "name": "example_assistant", "content": "a"},
                    {"role": "user", "content": "real"},
                ]
            },
            {
                **DEFAULT_CONTROL,
                "flex_lambda": 0.4,
                "flex_neg_prefix_messages": [{"role": "user", "content": "bad"}],
                "flex_only_first_turn": True,
            },
        )
        assert fewshot_injected is True and fewshot_out["flex_lambda"] == 0.4

        # Set /_control
        ctrl_req = urllib.request.Request(
            f"{base}/_control",
            data=json.dumps({
                "temperature": 0.0,
                "wss_scale": 0.08,
                "wss_seed": 4001,
                "flex_lambda": 0.4,
                "flex_alpha": 0.01,
                "flex_neg_prefix_messages": [{"role": "user", "content": "bad attempt"}],
                "flex_only_first_turn": True,
                "flex_max_tokens": 256,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(ctrl_req, timeout=5) as r:
            assert json.loads(r.read().decode())["ok"] is True

        # 3. Turn 1 non-streaming (no assistant message -> FLEx injected)
        req1 = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({"model": "test", "messages": [{"role": "user", "content": "hi"}]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req1, timeout=5) as r:
            res1 = json.loads(r.read().decode())
        inj1 = res1["echo_injected"]
        assert inj1["wss_scale"] == 0.08
        assert inj1["wss_seed"] == 4001
        assert inj1["temperature"] == 0.0
        assert inj1["flex_lambda"] == 0.4
        assert inj1["flex_max_tokens"] == 256
        assert len(inj1["flex_neg_messages"]) == 1

        # 4. Turn 2 streaming (assistant message present -> flex_lambda == 0.0)
        req2 = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({
                "model": "test",
                "stream": True,
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "calling tool"},
                    {"role": "user", "content": "tool result"},
                ],
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req2, timeout=5) as r:
            sse_text = r.read().decode("utf-8")
        assert "hello " in sse_text and "[DONE]" in sse_text
        assert received_payloads[-1]["flex_lambda"] == 0.0

        # 5. Check /_stats
        with urllib.request.urlopen(f"{base}/_stats", timeout=5) as r:
            stats = json.loads(r.read().decode())
        assert stats["chat_completions_total"] == 3
        assert stats["streaming_requests"] == 1
        assert stats["non_streaming_requests"] == 2
        assert stats["flex_injected_turns"] == 1
        assert stats["flex_skipped_turns"] == 1

        # 6. Verify /_control validation rejects bad types and out-of-range values
        invalid_payloads = [
            {"wss_scale": -0.1},
            {"wss_scale": "high"},
            {"wss_seed": -1},
            {"wss_seed": True},
            {"flex_lambda": -0.5},
            {"flex_alpha": 0.0},
            {"flex_alpha": 1.5},
            {"temperature": 3.0},
            {"flex_only_first_turn": "yes"},
            {"flex_max_tokens": -10},
            {"flex_neg_prefix_messages": ["not-a-dict"]},
            ["not-a-dict"],
        ]
        for bad in invalid_payloads:
            bad_req = urllib.request.Request(f"{base}/_control", data=json.dumps(bad).encode("utf-8"),
                                             headers={"Content-Type": "application/json"}, method="POST")
            try:
                urllib.request.urlopen(bad_req, timeout=5)
                raise AssertionError(f"Expected HTTP 400 for invalid payload: {bad}")
            except urllib.error.HTTPError as err:
                assert err.code == 400, f"Expected 400 for {bad}, got {err.code}"

        # 7. Verify bounded deque prevents unbounded latency list growth
        bounded_state = ProxyState("http://127.0.0.1:1", max_latency_samples=3)
        for i in range(5):
            bounded_state.record_request(is_chat=True, is_stream=True, latency_ms=float(i))
            bounded_state.record_request(is_chat=True, is_stream=False, latency_ms=float(i * 10))
        b_stats = bounded_state.get_stats()
        assert b_stats["streaming_latencies_ms"] == [2.0, 3.0, 4.0]
        assert b_stats["non_streaming_latencies_ms"] == [20.0, 30.0, 40.0]

        # 8. Verify null reset and upstream URL scheme validation (PR #1 semantics)
        state.update_control({"wss_scale": 0.1})
        reset_ctrl = state.update_control({"wss_scale": None})
        assert reset_ctrl["wss_scale"] is None
        try:
            ProxyState("ftp://127.0.0.1:21")
            raise AssertionError("Expected ValueError for non-http upstream scheme")
        except ValueError:
            pass

        print("flex_wss_proxy.py --self-test: PASS")
        return 0
    finally:
        proxy_srv.shutdown()
        upstream_srv.shutdown()


def main() -> int:
    parser = argparse.ArgumentParser(description="Universal Norm-Layer WSS + FLEx OpenAI-compatible Proxy")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=18197, help="Port to listen on (default: 18197)")
    parser.add_argument("--upstream", default="http://127.0.0.1:18196", help="Upstream base URL")
    parser.add_argument("--self-test", action="store_true", help="Run built-in mock self-test")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    state = ProxyState(args.upstream)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"flex_wss_proxy listening on http://{args.host}:{args.port} -> {state.upstream}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
