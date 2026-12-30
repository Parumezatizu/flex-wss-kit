# flex-wss-kit

**再学習ゼロ・速度劣化2%未満でローカル LLM の難問正解率を引き上げる推論時探索キット（`llama.cpp` / `Strata` / `vLLM` 対応）**

`flex-wss-kit` は、2つの最新推論時探索手法を OpenAI 互換 API で統一的に利用できる OSS リリースキットです：

1. **Norm-Layer Weight-Space Sampling (WSS)**（*arXiv:2612.27227*）— デコードは Greedy（`temperature=0.0`）のまま、正規化層（`*norm*.weight`、全重みの `0.01%` 未満・`2 MiB` 未満）にのみシード決定的な微小ガウス摂動（$\widetilde{W} = W + s \cdot \mathrm{RMS}(W) \cdot \varepsilon$）を加えます。`wss_scale=0` で元重みへバイト完全復元。
2. **Failure Logit Extrapolation (FLEx)**（*arXiv:2612.21487*）— クリーン文脈（$z_c$）と失敗履歴文脈（$z_f$）をロックステップ評価し、妥当性マスク内で失敗アトラクターから逆方向へ外挿します：$z(v) = (1+\lambda)z_c(v) - \lambda z_f(v)$（$z_c(v) \ge \max_w z_c(w) + \ln \alpha$）。

[English README](README.md) · [詳細ベンチマークレポート (日本語)](docs/BENCHMARK_REPORT.ja.md)

---

## 主な実証結果

### 大規模統計検証（2モデル統合 $N=1{,}356$・両側厳密 McNemar 検定）

**Full MBPP+（378問）＋ Full HumanEval+（164問）＋ Full MATH-500（500問）** を `Qwen2.5-Coder-7B-Instruct`（BF16, $N=1{,}042$）で全問検証し、`Qwen3.5-9B-Q4_K_M`（$N=314$）と統合した厳密 McNemar 検定結果：

| 比較 (`WSS + FLEx` vs.) | 統合 $N$ | 勝ち / 負け | 厳密 $p$ 値 | 証明できたこと |
|---|---:|---:|---:|---|
| vs. `Greedy`（`Qwen2.5-Coder-7B`） | `1,042` | **`136 / 0`** | **`2.30e-41`** | 圧倒的な難問回復効果 |
| vs. `FLEx-Placebo`（無関係な負プロンプト） | `1,042` | **`70 / 8`** | **`1.75e-13`** | **因果の確定**：実際の失敗軌跡を引くから効く |
| vs. `Norm-Layer WSS` 単体 | `1,042` | **`61 / 17`** | **`5.66e-07`** | **相乗効果 ①**：FLEx が統計的に不可欠 |
| vs. `FLEx` 単体 | `1,042` | **`35 / 17`** | **`0.0175`** | **相乗効果 ②**：WSS が統計的に不可欠 |
| vs. `Temp=0.7`（`Qwen2.5-Coder-7B` 単体） | `1,042` | **`43 / 25`** | **`0.0385`** | 標準温度サンプリングに有意勝ち ($p < 0.05$) |
| vs. `Temp=0.7`（**2モデル統合**） | `1,356` | **`58 / 29`** | **`0.00248`** | **勝率 2:1（$p < 0.003$）** |
| vs. `Temp=1.0`（**2モデル統合**） | `1,306` | **`56 / 35`** | **`0.0355`** | **高温 $T=1.0$ にも有意勝ち（$p < 0.05$）** |

> **`Qwen2.5-Coder-7B-Instruct`（$N=1{,}042$, $k=4$, BF16）内訳**：
> - **MBPP+（378問）**: `WSS+FLEx` **`82.5%`**（難問47/113, **最少341試行**）vs `Temp=0.7` `81.2%` / `Temp=1.0` `82.8%` / `Placebo` `76.5%`
> - **HumanEval+（164問）**: `WSS+FLEx` **`87.8%`**（難問18/38, **最少105試行**）vs `Temp=0.7` `85.4%` / `Temp=1.0` `87.8%`（111試行） / `Placebo` `83.5%`
> - **MATH-500（500問）**: `WSS+FLEx` **`60.6%`**（**難問71/268・単独首位・最少913試行**）vs `FLEx` `59.2%` / `Temp=0.7` `58.8%` / `Temp=1.0` `57.6%`（MATH-500 単体でも vs $T=1.0$ で $p=0.0489$ 有意） / `Placebo` `54.2%`
> - **正直な考察**: `Temp=1.0` はコーディング単体では健闘するものの数学では温度過多で崩壊するのに対し、`WSS+FLEx` はコード・数学の両領域で最高水準かつ**総試行回数最少（1,359回 vs 1,406 / 1,411回）**を達成。また Norm 層の最適摂動スケール `wss_scale` はモデル構造（QK-Norm の有無等）に応じた軽い調整が有効です。

### エンジン高速化・実戦エージェント実証

| ベンチマーク / 指標 | ベースライン | `flex-wss-kit` | 改善幅 |
|---|---|---|---|
| **MBPP+ ($N=100$, `Qwen3.5-9B-Q4_K_M`)** | `65.0%` (Greedy) / `76.0%` (Self-Repair) | **`87.0%`** (`WSS + FLEx`) | **`+22.0 pt`** ($p < 0.001$) / **`+11.0 pt`** ($p = 0.0192$)、**全手法中最速** (`692.5s`) |
| **MBPP+ 難問 $k=1..8$ スケーリング (`Qwen3.5-9B`)** | `Temp=0.7` `51.4%` / `Temp=1.0` `57.1%` ($k=8$) | **`k=4` で `62.9%`** / **`k=8` で `68.6%`** | **半分の試行回数 ($k=4$) で $T=0.7/1.0$ の $k=8$ を上回る** |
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

### 4. 大規模マルチベンチ検証（$N=1{,}042$, `Qwen2.5-Coder-7B-Instruct` BF16）
![大規模マルチベンチ N=1042](docs/charts/fig4_colab_multi_benchmark_n1042.png)

### 5. Full MBPP+（378問・難問113問）：因果プラセボ対照と相乗スケーリング（$k=1..4$）
![MBPP+ 378 スケーリング曲線](docs/charts/fig5_colab_mbpp378_scaling.png)

---

## 使いどころと前提条件（正直な適用範囲）

`flex-wss-kit` は **「失敗時のリトライ・探索」を強化する仕組み** であり、通常の1問1答チャットに置くだけで勝手に賢くなる魔法のスイッチではありません：

- **FLEx には「何が失敗だったか」の判定が必要**: 推論エンジン単体では回答の正誤を知らないため、デフォルト（`wss_scale=0`, `flex_lambda=0`）では通常の OpenAI 互換サーバーとして動作します。同梱の `proxy/flex_wss_proxy.py` も正誤判定は行わず、外部から `/_control` で指示された WSS / FLEx パラメータを無改造クライアントの通信へ注入するアダプターです。
- **実用的にハマる 3 つのユースケース**:
  1. **検証器つき開発エージェント / 自動リトライ**: ユニットテスト（`pytest`）、コンパイラ、CTF ジャッジ、検算器などが失敗を検知したタイミングで、失敗回答を `flex_neg_messages` に入れて `WSS + FLEx` で自動再試行する。
  2. **チャット UI の「再生成（Regenerate）」ボタン**: ユーザーがハズレ回答に対して「再生成」を押す行為自体が失敗シグナルになります。直前のハズレ回答を `flex_neg_messages` に入れて `wss_scale > 0` で再生成すれば、同じハズレを繰り返さない賢い再生成ボタンとして汎用的に使えます。
  3. **Best-of-N / 多数決（検証器なし）**: `Norm-Layer WSS` 単体を別シードで複数回回し、リランカーや多数決と組み合わせる。
- **セルフホスト専用**: 正規化層の重みと全語彙ロジットを直接扱うため、パッチ済みの自前推論サーバー（`llama.cpp` / `Strata` / `vLLM`）が必要で、商用の外部 API 経由では利用できません。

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
├── benchmarks/
│   └── colab/                            # Colab 大規模検証ランナー＆ノートブック
└── docs/
    ├── BENCHMARK_REPORT.ja.md            # 詳細ベンチマークレポート（日本語）
    └── charts/                           # 軽量化済み PNG グラフ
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
python3 benchmarks/colab/flex_wss_colab_runner.py --self-test
```

### Google Colab 大規模検証の再現

再現用の Colab 実行資産（`flex_wss_colab_runner.py` と `flex_wss_large_scale_eval.ipynb`、旧 `flex-wss-colab` から統合）は [`benchmarks/colab/`](benchmarks/colab/) にあります。`flex_wss_large_scale_eval.ipynb` を Google Colab（L4 / A100 GPU）で開き、セル 1〜6 を実行すると Google Drive へチェックポイント保存しながら大規模検証を再現できます。

---

## 参考文献

- **Norm-Layer Weight-Space Sampling (WSS)**: `arXiv:2612.27227`
- **Failure Logit Extrapolation (FLEx)**: `arXiv:2612.21487`

## ライセンス

[MIT License](LICENSE)
