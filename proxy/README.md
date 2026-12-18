# Universal WSS + FLEx OpenAI-Compatible Proxy

`flex_wss_proxy.py` is a zero-dependency, transparent HTTP/SSE proxy that injects `wss_scale`, `wss_seed`, `flex_lambda`, `flex_alpha`, `flex_max_tokens`, and `flex_neg_messages` into `/v1/chat/completions` requests on the fly.

This lets **any unmodified OpenAI-compatible coding agent** (DSH, OpenCode, Codex CLI, Continue, Aider, etc.) use **Norm-Layer WSS** and **FLEx** against `llama.cpp`, `Strata`, or `vLLM`.

---

## Architecture

```
Coding Agent (DSH / OpenCode / Codex)
        │  POST /v1/chat/completions (standard OpenAI JSON, streaming or non-streaming)
        ▼
flex_wss_proxy.py (:18197)
        │  Injects wss_scale, wss_seed, flex_lambda, flex_alpha,
        │  flex_max_tokens, flex_neg_messages (turn 1 only by default)
        ▼
Inference Server (llama.cpp / Strata / vLLM on :18196)
```

---

## Quick Start

### 1. Run Self-Test
```bash
python3 flex_wss_proxy.py --self-test
```

### 2. Start the Proxy
```bash
python3 flex_wss_proxy.py \
  --port 18197 \
  --upstream http://127.0.0.1:18196
```

Point your coding agent's `OPENAI_BASE_URL` to `http://127.0.0.1:18197/v1`.

### 3. Configure WSS / FLEx Dynamically via `/_control`

Before each retry attempt, send a `POST /_control` request:

```bash
curl -s http://127.0.0.1:18197/_control \
  -H "Content-Type: application/json" \
  -d '{
    "temperature": 0.0,
    "wss_scale": 0.08,
    "wss_seed": 4001,
    "flex_lambda": 0.4,
    "flex_alpha": 0.01,
    "flex_max_tokens": 128,
    "flex_only_first_turn": true,
    "flex_neg_prefix_messages": [
      {"role": "user", "content": "Solve the task..."},
      {"role": "assistant", "content": "...failed attempt..."},
      {"role": "user", "content": "Previous attempt failed: ..."}
    ]
  }'
```

- **`flex_only_first_turn: true`** (default): Injects `flex_lambda` and `flex_neg_messages` only on the first turn (when `messages` has no `assistant` message yet), and sets `flex_lambda: 0.0` on subsequent multi-turn tool-call rounds so tool execution stays fast and focused.
- **`GET /_stats`**: Returns request counts, streaming/non-streaming latencies, and active control state.
