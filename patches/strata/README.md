# Strata Patch: Norm-Layer WSS + Prefix FLEx + MTP Speculative Decoding

This patch (`norm-wss-prefix-flex-mtp.patch`, 3 files, `+557 / -6` lines) brings **Norm-Layer WSS**, **GPU-resident 2-slot Batched FLEx**, and **Prefix FLEx with automatic mid-generation MTP resume (`flex_max_tokens`)** to the Strata inference engine.

- **Modified files**:
  - `engine/src/program/generate.cpp` (`+522` lines, pre-patch blob `8d4682a`)
  - `terminal/serve/server.py` (`+38 / -6` lines, pre-patch blob `88fc5ef`)
  - `terminal/serve/server_parts/http_api.py` (`+3` lines, pre-patch blob `ca6ceaf`)
- **Target / Base Commit Note**: This patch targets the Strata inference engine source tree containing `engine/src/program/generate.cpp`, `terminal/serve/server.py`, and `terminal/serve/server_parts/http_api.py` at the pre-patch Git blob revisions listed above. Because Strata does not pin a single public release tag here, verify applicability with `git apply --check` before applying; if your checkout has drifted, use `git apply --3way` or port the `NormWssManager` and 2-slot Prefix FLEx hunks manually.

---

## 1. Key Capabilities

1. **Norm-Layer WSS (MTP Preserved)**:
   - Perturbs F32 norm weights in-place per request (`wss_scale`, `wss_seed`) and restores exact original weights when `wss_scale <= 0`.
   - **Multi-Token Prediction (MTP) speculative decoding remains 100% active** during Norm-Layer WSS, delivering full speculative throughput (`~87.95 tok/s` on `Qwen4-35B-A3B`).
2. **GPU-Resident 2-Slot Batched FLEx**:
   - Evaluates the clean context and failure context simultaneously in a single 2-slot batch without host-side logit round-trips.
3. **Prefix FLEx + Automatic Mid-Generation MTP Resume (`flex_max_tokens`)**:
   - FLEx steers the critical **opening tokens** (e.g., `flex_max_tokens: 96` or `128`) where algorithmic or tool-call attractors are decided.
   - Once `flex_max_tokens` tokens are generated under FLEx, the engine automatically drops the companion failure slot and **re-enables MTP speculative decoding** for the remainder of the response!
   - Result on `Qwen4-35B-A3B` (35B MoE): `7.5 tok/s` (early unoptimized) → `61.1 tok/s` (MTP-assisted batched FLEx) → **`87.95 tok/s`** (Prefix FLEx + MTP resume, **11.7× speedup**).

---

## 2. Apply the Patch

```bash
cd /path/to/strata/source
git apply /path/to/flex-wss-kit/patches/strata/norm-wss-prefix-flex-mtp.patch
```

Rebuild the Strata engine using your standard CMake / HIP / CUDA build configuration, then start the OpenAI-compatible server:

```bash
python3 -m terminal.serve.server --model /path/to/model --host 127.0.0.1 --port 8080
```

---

## 3. `/v1/chat/completions` JSON API

```json
{
  "model": "qwen4-35b-a3b",
  "messages": [
    {"role": "user", "content": "Solve the following challenge..."}
  ],
  "temperature": 0.0,
  "wss_scale": 0.08,
  "wss_seed": 4001,
  "flex_lambda": 0.4,
  "flex_alpha": 0.01,
  "flex_max_tokens": 128,
  "flex_neg_messages": [
    {"role": "user", "content": "Solve the following challenge..."},
    {"role": "assistant", "content": "...failed attempt..."},
    {"role": "user", "content": "That attempt failed: ..."}
  ]
}
```

| Field | Default | Description |
|---|---:|---|
| `wss_scale` | `0.0` | Norm-layer perturbation scale (`0.0` restores original weights) |
| `wss_seed` | `0` | Deterministic seed (`<= 0` picks a random positive seed per request) |
| `flex_lambda` | `0.0` | FLEx extrapolation weight $\lambda$ (`0.0` = disabled) |
| `flex_alpha` | `0.01` | FLEx plausibility mask threshold $\alpha$ |
| `flex_max_tokens` | `0` | Number of prefix tokens steered by FLEx before automatically resuming MTP (`0` = full generation) |
| `flex_neg_messages` | `[]` | Negative/failure conversation history tokenized into `flex_neg_ids` |
