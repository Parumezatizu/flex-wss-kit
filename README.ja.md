# flex-wss-kit

**再学習ゼロ・速度劣化2%未満でローカル LLM の難問正解率を引き上げる推論時探索キット（`llama.cpp` / `Strata` / `vLLM` 対応）**

`flex-wss-kit` は、2つの最新推論時探索手法を OpenAI 互換 API で統一的に利用できる OSS リリースキットです：

1. **Norm-Layer Weight-Space Sampling (WSS)**（*arXiv:2612.27227*）— デコードは Greedy（`temperature=0.0`）のまま、正規化層（`*norm*.weight`、全重みの `0.01%` 未満・`2 MiB` 未満）にのみシード決定的な微小ガウス摂動（$\widetilde{W} = W + s \cdot \mathrm{RMS}(W) \cdot \varepsilon$）を加えます。`wss_scale=0` で元重みへバイト完全復元。
2. **Failure Logit Extrapolation (FLEx)**（*arXiv:2612.21487*）— クリーン文脈（$z_c$）と失敗履歴文脈（$z_f$）をロックステップ評価し、妥当性マスク内で失敗アトラクターから逆方向へ外挿します：$z(v) = (1+\lambda)z_c(v) - \lambda z_f(v)$（$z_c(v) \ge \max_w z_c(w) + \ln \alpha$）。

[English README](README.md) · [詳細ベンチマークレポート (日本語)](docs/BENCHMARK_REPORT.ja.md)

---

## 主な実証結果

| ベンチマーク / 指標 | ベースライン | `flex-wss-kit` | 改善幅 |
|---|---|---|---|
| **MBPP+ ($N=100$, `Qwen3.5-9B-Q4_K_M`)** | `65.0%` (Greedy) / `76.0%` (Self-Repair) | **`87.0%`** (`WSS + FLEx`) | **`+22.0 pt`** ($p < 0.001$) / **`+11.0 pt`** ($p = 0.0192$)、**全手法中最速** (`692.5s`) |
| **Batched FLEx 速度・VRAM (`llama.cpp`)** | `22.17 tok/s`（直列 FLEx） | **`46.86 tok/s`**（ベースライン比 **`98.1%`**） | **`2.11倍` 高速化**、**VRAM 増分 `+0 MiB`** (`5,577.77 MiB`) |
| **LiveCodeBench Med/Hard ($N=16$)** | `12.5%` (Greedy / `Temp=0.7` は難問 `0/10`) | **`25.0%`**（各単独）、**`31.3%`**（和集合） | **正解率 `2.0〜2.5倍`** |
| **Strata + `Qwen4-35B-A3B` Prefix FLEx + MTP** | `7.5 tok/s`（初期実装） | `61.1` → **`87.95 tok/s`** | **`11.7倍` 高速化**、16GB VRAM で**ゼロスワップ** |
| **DSH 自律エージェント MoD CTF（5問）** | `1 / 5` (`Temp=0.7`, 実フラグ基準) | **`3 / 5`** (`Norm-Layer WSS`), `2 / 5` (`FLEx`, `WSS+FLEx`) | **実フラグ獲得 `3倍`** |

---

## 検証グラフ

### 1. MBPP+ ($N=100$)：正解率・難問リカバリ率・所要時間
![MBPP+ N=100 比較](docs/charts/fig1_mbpp100_comparison.png)

### 2. Batched FLEx 高速化（`22.2 → 46.9 tok/s`, VRAM `+0 MiB`）
![Batched FLEx 速度改善](docs/charts/fig2_speed_optimization.png)

### 3. ベンチマーク横断比較（MBPP+ vs LiveCodeBench Med/Hard）
![ベンチマーク横断比較](docs/charts/fig3_cross_benchmark.png)

---

## リポジトリ構成

```
flex-wss-kit/
├── patches/
│   ├── llama.cpp/
│   │   ├── norm-wss-batched-flex.patch   # ggml-org/llama.cpp@0c93da0d との統合パッチ
│   │   └── README.md                     # ビルド手順 (CUDA / ROCm HIP / Vulkan / CPU) & API 例
│   └── strata/
│       ├── norm-wss-prefix-flex-mtp.patch# Norm-Layer WSS + 2-slot FLEx + Prefix FLEx + MTP
│       └── README.md                     # Strata 適用手順 & flex_max_tokens 解説
├── vllm/
│   ├── vllm_flex_wss.py                  # バージョン非依存 PyTorch/vLLM 実装 & --self-test
│   └── README.md                         # vllm==0.23.0 固定を回避する設計解説
├── proxy/
│   ├── flex_wss_proxy.py                 # 依存ゼロ OpenAI 互換 HTTP/SSE プロキシ + /_control
│   └── README.md                         # DSH / OpenCode / Codex 等への接続ガイド
└── docs/
    ├── BENCHMARK_REPORT.ja.md            # 詳細ベンチマークレポート（日本語）
    └── charts/                           # 300 DPI PNG グラフ
```

---

## 統一 OpenAI 互換 API 仕様（`/v1/chat/completions`）

3エンジンすべて（および `proxy/flex_wss_proxy.py`）で共通のリクエストパラメータをサポートしています：

| フィールド | 型 | デフォルト | `llama.cpp` | `Strata` | `vLLM` | 説明 |
|---|---|---:|:---:|:---:|:---:|---|
| `wss_scale` | `float` | `0.0` | ✅ | ✅ | ✅ | 正規化層摂動スケール（`0.0` で元重みへ復元） |
| `wss_seed` | `int` | `0` | ✅ | ✅ | ✅ | 決定論的 PRNG シード（`<= 0` でリクエスト毎ランダム） |
| `flex_lambda` | `float` | `0.0` | ✅ | ✅ | ✅ | FLEx 外挿重み $\lambda$（`0.0` で無効） |
| `flex_alpha` | `float` | `0.01` | ✅ | ✅ | ✅ | FLEx 妥当性マスク閾値 $\alpha \in (0, 1]$ |
| `flex_neg_messages` | `array` | `[]` | ✅ | ✅ | ✅ | 失敗履歴コンテキスト（$z_f$ 用） |
| `flex_max_tokens` | `int` | `0` | — | ✅ | ✅ | 先頭 N トークンのみ FLEx を適用し途中から MTP/通常デコードへ復帰（`0` = 全長） |

---

## クイック動作確認（GPU 不要）

```bash
python3 vllm/vllm_flex_wss.py --self-test
python3 proxy/flex_wss_proxy.py --self-test
```

---

## 参考文献

- **Norm-Layer Weight-Space Sampling (WSS)**: `arXiv:2612.27227`
- **Failure Logit Extrapolation (FLEx)**: `arXiv:2612.21487`

## ライセンス

[MIT License](LICENSE)
