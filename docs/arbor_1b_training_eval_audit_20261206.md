# Arbor 1B 学習・検証プロセス監査 & BLT Entropy Patching 計測見直し（2026-12-06）

対象リポジトリ: `arbor-llm`（branch: `codex/review-training-inference-contracts`）  
前提モデル: Arbor 1B（`configs/arbor.yaml`）+ 凍結 41M Entropy LM（`configs/entropy_lm.yaml`, `checkpoints/entropy_lm/latest` → `step_0000007640`）

---

## 1. BLT における Entropy Patching の目的と `show_entropy_threshold_stats.py` の見直し

### 1.1 BLT 論文（Pagnoni et al. 2024, arXiv:2412.09871）の本来の目的
Byte Latent Transformer (BLT) において Entropy LM が担う役割は、**patch 長の分散を抑えること（均一化）ではない**。本来の目的は以下の 2 点である。

1. **予測エントロピー $H(x_t \mid x_{<t})$ による抽象化（Abstraction）**  
   予測しやすい連続バイト列を 1 つの latent patch へ束ね、次バイトの不確実性が高い遷移位置（高エントロピー点）に patch 境界を置くことで、不確実性を境界へ分離する。
2. **動的計算配分（Dynamic Compute Allocation）**  
   低エントロピー領域（反復・定型文・高予測性ドメイン）では長い patch にまとめて Global Transformer の計算を節約し、高エントロピー領域（コード・数式・希少語・文脈転換）では短い patch にして Global 計算密度（`patches / 1KB`）を集中させる。  
   → **ドメイン間・文脈間で patch 長の分散が大きいことは欠陥ではなく、情報密度に応じた望ましい動作である。**

### 1.2 旧 `scripts/show_entropy_threshold_stats.py` の問題点
| 問題点 | 旧実装の挙動 | BLT の目的とのズレ |
|---|---|---|
| エントロピー・抽象化指標が皆無 | patch 長の分位点・`capped`・`over_frame`・`frame_pad` のみ | 境界が実際に高不確実性位置に置かれているか（$H_{\text{bnd}}$ vs $H_{\text{in}}$）や 1 patch の情報量（bits/patch）を一切観測できなかった |
| 全 8 ソースを合算 | 全体平均のみ出力 | ソース別の情報密度（`H/B`）に応じて Global 計算密度（`patches/KB`）が適応しているか確認できなかった |
| 実行フレーム指標と境界評価の混在 | `frame_pad` を固定 `max_bytes=8192` 基準で算出（`byte_buckets` 無視） | 実際の `bucket_pad`（26.4%）より過大な PAD 率（59.7%）が表示され、PAD 削減や均一化のために閾値を歪める誤判断を招いた |
| 超過指標の未分離 | 512-patch 行全体の枠超えのみ表示 | 単一 patch が物理枠 `max_bytes` を超える率（`patch_over_frame`）と区別できなかった |

### 1.3 修正内容（`scripts/show_entropy_threshold_stats.py` / `tests/test_entropy_threshold_stats.py`）
- 出力を 3 系統へ明確に分離し、JSON 保存（`--json`）にも対応（既存 `stats()` 戻り値互換を維持）：
  1. **抽象化・動的計算配分（BLT 本来の目的）**：`B/patch`, `patch/KB`, `H_bnd`（非強制境界の予測エントロピー）, `H_in`（patch 内部の予測エントロピー）, `ΔH = H_bnd - H_in`, `境界H比`, `H/patch (bits)`
  2. **実行フレーム観測（計算機都合の枠であり境界規則の目的関数ではないと明記）**：系列 byte 分布, `over_frame`, `patch_over_frame`, `frame_pad`, `bucket_pad`（`speed.byte_buckets` 考慮）
  3. **ソース別 動的計算配分**：設定閾値での各ソース別 `H/B`, `B/patch`, `patch/KB`, `H_bnd`, `H_in`, `H/patch(b)`
- 単体テスト追加・WSL2 検証済み（`pytest -q tests/test_entropy_threshold_stats.py tests/test_train_eval_bugfixes.py` → `18 passed`）。

### 1.4 41M Entropy LM 実測結果（`configs/arbor.yaml`, 32 chunk × 8192B = 262KB, RTX 4090）

#### 閾値スイープ（抽象化・実行フレーム）
| 閾値 (nats) | B/patch | patch/KB | `H_bnd` | `H_in` | `ΔH` | 境界H比 | H/patch (bits) | 系列 byte p50/p90/p99/max | 枠超え | 単patch超 | 固定枠PAD | **bucketPAD** |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 0.500 | 1.74 | 575.7 | 1.56 | 0.13 | +1.43 | 93.9% | 2.40 | 868/991/1647/1819 | 0.0% | 0.000% | 89.2% | 78.3% |
| 1.000 | 2.54 | 394.4 | 1.94 | 0.32 | +1.62 | 79.9% | 3.50 | 1257/1557/1819/3751 | 0.0% | 0.000% | 84.2% | 68.3% |
| 1.500 | 3.80 | 263.2 | 2.29 | 0.48 | +1.81 | 62.9% | 5.24 | 1876/2340/2626/7603 | 0.0% | 0.000% | 76.2% | 52.8% |
| 1.750 | 4.86 | 205.8 | 2.47 | 0.56 | +1.91 | 53.2% | 6.70 | 2330/3102/3791/3808 | 0.0% | 0.000% | 70.4% | 40.8% |
| **2.000 (現行)** | **6.63** | **150.7** | **2.69** | **0.65** | **+2.05** | **42.4%** | **9.15** | **2952/4637/6035/6280** | **0.0%** | **0.000%** | **59.7%** | **26.4%** |
| 2.250 | 8.54 | 117.1 | 2.86 | 0.70 | +2.16 | 35.0% | 11.78 | 3704/5644/8689/9573 | 1.8% | 0.000% | 48.4% | 18.1% |
| 2.500 | 10.87 | 92.0 | 3.00 | 0.75 | +2.25 | 28.7% | 14.99 | 4850/7157/10579/11846 | 9.1% | 0.000% | 34.8% | 15.0% |

#### ソース別 動的計算配分（`threshold = 2.000`）
| source | bytes | `H/B` (bits) | B/patch | patch/KB | `H_bnd` | `H_in` | H/patch (bits) | len p50/p90/max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fineweb2_ja` | 106,496 | 1.328 | 7.73 | 129.4 | 2.68 | 0.66 | 10.26 | 6 / 17 / 98 |
| `wikipedia_ja` | 49,152 | 1.462 | 6.61 | 151.4 | 2.70 | 0.71 | 9.66 | 4 / 15 / 85 |
| `fineweb_edu_en` | 32,768 | 1.407 | 5.60 | 178.6 | 2.68 | 0.60 | 7.88 | 5 / 11 / 35 |
| `opc_code_web` | 24,576 | 1.514 | 5.12 | 195.5 | 2.74 | 0.64 | 7.75 | 4 / 10 / 119 |
| `fineweb_en` | 16,384 | 1.491 | 5.24 | 190.8 | 2.73 | 0.63 | 7.81 | 5 / 10 / 32 |
| `finemath_4plus` | 16,384 | 1.442 | 5.01 | 199.6 | 2.67 | 0.58 | 7.22 | 4 / 10 / 31 |
| `aozora_modern` | 8,192 | 1.503 | 7.59 | 131.7 | 2.83 | 0.77 | 11.41 | 6 / 16 / 60 |
| `japan_law` | 8,192 | 0.561 | 53.89 | 18.6 | 2.51 | 0.35 | 30.21 | 28 / 126 / 333 |

#### 実測から得られた知見
- **動的計算配分は正常に機能**：`finemath_4plus` / `opc_code_web` に ~196–200 patches/KB、`japan_law` に 18.6 patches/KB と 10 倍以上の計算密度差が自然に生じている。全体平均 `6.63 B/patch`・`ΔH = +2.05 nats`・`over_frame = 0.0%` で BLT の代表的動作域（4.5–8 B/patch）内。
- **日本語（3-byte UTF-8）vs 英語/コード/数式（1-byte ASCII）の非対称性**：`H/B` はほぼ同等（1.33–1.51 bits/byte）だが、日本語は 1 patch あたり `9.7–11.4 bits`（`129–151 patch/KB`）、英語/コード/数式は `7.2–7.9 bits`（`179–200 patch/KB`）と日本語側の 1 patch 情報負荷が約 3 割高い。UTF-8 継続バイトの低エントロピー性により絶対閾値判定が 1 バイト目に偏るため。
- **絶対閾値単独での長大パッチ蓄積**：`japan_law` は最大 333 bytes・`30.2 bits/patch` まで Global 更新無しで伸びる。必要に応じて BLT 論文 §2.2 の近似単調性条件（$H(x_t) - H(x_{t-1}) > \theta_r$）併用を実験対象にできる。
- **実行フレーム側の効率化余地**：`threshold=2.0` の `row_p50=2952B` に対し `byte_buckets` 下限が `4096`。境界規則を触らずに `byte_buckets` に `2048`/`3072` を加える余地がある（CUDA Graph compile 数とのトレードオフ）。

---

## 2. Arbor 1B の学習プロセス・検証プロセスにおける構造的問題点

スクリプトの不具合ではなく、**最適化・学習ダイナミクス・評価設計そのものの問題**を優先度順に整理する。

### 一覧サマリー

| 優先度 | ID | 領域 | 概要 | 主な該当箇所 |
|---|---|---|---|---|
| **P0** | PROC-01 | 最適化 | 全パラメータ一律 `weight_decay: 0.1` が 230.4M の疎 `HashNgramEmbedding` と 1D `RMSNorm` を過剰減衰 | `src/train/train.py:1672`, `src/train/optim.py:787-826` |
| **P0** | PROC-02 | モデル学習構造 | `local_attn_window: null` による Local バイパス（Global 勾配弱化）と $O(T^2)$ 計算量 | `configs/arbor.yaml:45`, `src/model/arbor.py:1514-1541, 1700` |
| **P0** | PROC-03 | 検証設計 | Train/Val の `text_filter` 不一致・`revision: main` 未固定・完全一致 dedup のみ・`mean_bpb` 重み乖離 | `configs/arbor.yaml:81-129, 226-254`, `src/data/eval_split.py`, `src/train/train.py:680-713` |
| **P1** | PROC-04 | Patch 境界整合 | 凍結 41M Entropy LM 重みが Arbor 1B 内で FP32 → BF16 に丸められる | `src/train/train.py:1527-1536`, `configs/arbor.yaml:179-183` |
| **P1** | PROC-05 | 学習 vs 検証数値 | 学習（compiled `ternary` + `int8_block` + BF16 shadow）と検証（eager BF16 fake-quant）の乖離・勾配未検証（`TRAIN-07`） | `configs/arbor.yaml:185-207, 222`, `src/train/train.py:1274-1370` |
| **P1** | PROC-06 | 評価プロトコル | `PatchPacker` 連続 KV と単独推論/下流評価の文脈境界非対称（`TRAIN-04`）、下流タスク未固定 & UTF-8 長さバイアス | `src/train/train.py:666-678`, `src/model/arbor.py:1588-1600`, `src/eval/tasks.py` |
| **P2** | PROC-07 | LR スケジュール | `grad_accum_lr_scaling: sqrt` による短期評価時の実効 LR 半減（`4e-4`）および BitLinear / FP 層の単一 LR | `configs/arbor.yaml:158, 215-216`, `src/train/train.py:1675-1695` |

---

### [P0] PROC-01: 全パラメータ一律 `weight_decay: 0.1` による Sparse Hash N-gram（230.4M）と RMSNorm の過剰減衰
- **該当箇所**：`src/train/train.py:1672`, `src/train/optim.py:787-826`, `configs/arbor.yaml:50-51, 158-161`
- **メカニズム**：
  - `build_optimizer(model.parameters(), ...)` が単一 param group に全パラメータを投入し、一律 `wd=0.1` を適用している。
  - `HashNgramEmbedding` は 6 テーブル × 50,000 行 × 768 次元 = **230.4M パラメータ（1.21B モデルの約 19%）**。1 step で参照されない行も dense zero 勾配（`grad = 0`）を受け、decoupled AdamW により毎 step $(1 - \mathrm{lr} \cdot \mathrm{wd})$ 倍で縮小する。
  - `lr = 8e-4, wd = 0.1` では 50,000 step で $(1 - 8 \times 10^{-5})^{50000} \approx 0.018$（**希少ハッシュ行の表現が約 98% 消去**）。さらに `param_rounding: stochastic` の採用により、以前は BF16 最近接丸めで偶然無視されていた微小 WD が確実に効く状態になっている。
  - すべての 1D `RMSNorm.weight`（BitNet SubLN を含む）と `global_bos` も同様に 0 方向へ減衰している。
  - また `WeightDecaySwitchLR._apply_weight_decay`（`src/train/optim.py:822-825`）は全 `param_groups` の `weight_decay` を一律上書きするため、param group 分離時には `no_decay` グループを保護する修正が併せて必要。
- **推奨対策**：
  - Optimizer の param group を `decay`（2D 以上の線形層重み）と `no_decay`（1D norm / bias / `global_bos` / `hash_emb` / `byte_emb`）に分離し、`no_decay` には `weight_decay = 0.0` を固定適用する。
  - `WeightDecaySwitchLR` は `group.get("apply_weight_decay", True)`（または初期 WD > 0 のグループのみ切替）で `no_decay` を上書きしない仕様へ修正する。

### [P0] PROC-02: `local_attn_window: null` による「Local バイパス」と $O(T^2)$ スケーリング
- **該当箇所**：`configs/arbor.yaml:45`, `src/model/arbor.py:1514-1541, 1684-1705`
- **メカニズム**：
  - BLT は Local Encoder / Local Decoder の causal attention を有限窓（例: 512 bytes）に制限することで、長距離依存を必ず Patch 抽象化 → Global Transformer 経由へ流す設計になっている。
  - 現行 Arbor 1B は `local_attn_window: null`（文書内最大 8192 bytes 全域への direct causal attention）＋ Decoder への直接残差 `d = h`（`src/model/arbor.py:1700`）のため、Local 層と 230M Hash N-gram が Global を迂回して長距離依存まで処理してしまう。
  - 既存レビュー（`docs/development_review_20261204.md`）でも、Global 出力を別系列に差し替えた際の BPB 悪化が `+0.027` に留まる現象が確認されており、主力である Global 20 層への勾配信号・役割分担が弱くなっている可能性が高い。
  - Local attention の計算量も byte 長に対して $O(T^2)$ のままで、8k → 32k 拡張時に BLT の効率優位が失われる。
- **推奨対策**：
  - 短期 A/B 実験で `local_attn_window: null` vs `512`（および `1024`）を比較し、**held-out BPB・スループット・Global 差し替え感度（$\Delta\text{BPB}_{\text{swap}}$）** を同時計測して決定する。

### [P0] PROC-03: 学習・検証データの分布ミスマッチと再現性欠如
- **該当箇所**：`configs/arbor.yaml:81-129, 226-254`, `src/data/eval_split.py:21-58`, `src/train/train.py:680-713`
- **問題の内訳**：
  1. **`text_filter` の非対称性**：学習側は `fineweb2_ja`（`ja_web_v1`）・`finemath_4plus` / `opc_code_web`（`en_web_quality_v1`）に品質フィルタを適用している一方、`validation.domains`（`ja_web`, `math`, `code`）には `text_filter` が未設定。学習対象外のスパム・低品質テキスト上で val BPB を評価している。
  2. **HF `revision: main` の未固定**：学習 8 ソース・検証 5 ドメイン・下流評価タスク（`src/eval/tasks.py`）のいずれも commit SHA 未固定。`data/eval_split/` キャッシュは `"revision": "main"` をキーにしているため、上流データセット更新時に train/val リークや過去実験との非互換がサイレントに発生する。
  3. **完全一致 dedup のみ**：`eval_split.py` は文書全文の blake2b 完全一致のみ除外しており、部分重複・テンプレート重複は未検出。
  4. **`mean_bpb` の集計重み**：`evaluate_validation` の `mean_bpb` は 5 ドメインの byte 合算（各約 20% 均等）で、学習比率（`ja_web` 46.5%, `wikipedia_ja` 19%, `english` 12%, `math` 6%, `code` 9%）とは異なる。ドメイン均等を意図するなら、ドメイン別 BPB の非加重平均と学習分布加重平均の両方を明示的に記録する方が誤読を防げる。
- **推奨対策**：
  - `configs/arbor.yaml` の `validation.domains`（`ja_web`, `math`, `code`）へ学習側と同一の `text_filter` を設定し、`data/eval_split/` を再生成する。
  - 全 HF ソースおよび `validation.domains` の `revision` を確定 commit SHA にピン留めする（あるいはローカル固定スナップショットの validation セットを用意する）。

### [P1] PROC-04: 凍結 41M Entropy LM 重みの FP32 → BF16 丸め
- **該当箇所**：`src/train/train.py:1527-1536`, `configs/arbor.yaml:179-183`
- **メカニズム**：
  - 41M Entropy LM は `configs/entropy_lm.yaml` で `param_dtype: fp32`（FP32 重み + BF16 autocast）で学習・評価された。
  - `configs/arbor.yaml` は `speed.param_dtype` 未指定のため、`train.py` がモデル全体（凍結 `model.entropy_model` 含む）を BF16 重みへ変換する。
  - 41M の FP32 保持はわずか **+83 MB VRAM**（24 GB の 0.3%）だが、重みの BF16 丸めによりエントロピー予測に微小ドリフトが生じ、閾値近傍で FP32 校正時と異なる patch 境界を引く。
- **推奨対策**：
  - `ArborModel` 内の凍結 `entropy_model` は本体 `param_dtype` によらず FP32 重みで保持し、推論時のみ BF16 autocast を通す（`show_entropy_threshold_stats.py` も同一仕様へ揃える）。

### [P1] PROC-05: 学習（compiled `ternary` + `int8_block`）と検証（eager BF16 fake-quant）の数値乖離・勾配未検証（`TRAIN-07`）
- **該当箇所**：`configs/arbor.yaml:185-207, 222`, `src/train/train.py:1274-1370`
- **メカニズム**：
  - 学習は `bitlinear_compute_mode: ternary`（`kmajor_single_dot` 2-bit packed forward + `int8_block` 量子化 dW backward + FP32 master 無し BF16 shadow 重み + `torch.compile(reduce-overhead)` CUDA Graphs）。
  - 検証は eager BF16 fake-quant（`F.linear`）。
  - 1B + 41M 構成での **`ternary + int8_block` vs eager STE 参照（`bitlinear_compute_mode: off`）の数百 step 学習曲線・grad norm パリティは実機未検証**。
- **推奨対策**：
  - 1B 本格評価の前に RTX 4090 上で 200〜500 step の同一シード・同一データ比較（`off` vs `int8` vs `ternary + int8_block`）を実施し、train loss・val BPB・grad norm の乖離上限を確認する。

### [P1] PROC-06: コンテキスト境界の非対称（`TRAIN-04`）と下流多肢選択評価のプロトコル
- **該当箇所**：`src/train/train.py:666-678`, `src/model/arbor.py:1588-1600`, `src/eval/tasks.py`
- **メカニズム**：
  - 学習および `evaluate_validation` では `PatchPacker` が 512-patch 行を跨いで Entropy LM の KV 文脈を連続保持する一方、`ArborModel` 本体は行頭で文脈がリセットされる（文書途中の分割）。単独生成・`run_downstream.py` では両者とも位置 0 から開始するため、境界分布に微妙なズレが生じる。
  - 下流多肢選択（`src/eval/multiple_choice.py`）では、UTF-8 日本語 1 文字 = 3 byte のため選択肢長の違いが生 NLL 合計（`acc`）に強いバイアスを与える。
- **推奨対策**：
  - 単独評価時にも「同一テキストを連続ストリーム区切り vs 先頭単独区切り」の BPB 差を定期確認する。
  - 下流評価では `acc_norm`（byte 長正規化）と `margin_mean` を主指標とし、`src/eval/tasks.py` のデータセット読み込みにも revision 固定を導入する。

### [P2] PROC-07: Batch-size Warmup と短期 1B 評価時の実効 LR 半減・FP 層との単一 LR
- **該当箇所**：`configs/arbor.yaml:158, 215-216`, `src/train/train.py:1675-1695`
- **メカニズム**：
  - `grad_accum_steps: [[0, 8], [20000, 16], [50000, 32]]` + `grad_accum_lr_scaling: sqrt` により、先頭 20,000 step の実効 LR は設定値 `8e-4` ではなく **`4e-4`**（$\sqrt{8/32} = 0.5$ 倍）。105GB 本番設定をそのまま短期 1B 評価（数千 step）へ流用すると、意図せず半分の LR で評価することになる。
  - また、W1.58 `BitLinear` 層と FP 層（`byte_emb`, `hash_emb`, `head`, `patch_proj`）が同一 LR を共有しており、PROC-01 で `no_decay` を導入した後は FP 層側の更新振幅・安定性も監視が必要。
- **推奨対策**：
  - 短期 1B 評価用 config（または CLI override）では、総予算と `grad_accum_steps` に整合した LR スケジュールを明示的に設計する。
  - PROC-01 修正後の短期ランで、FP 層（特に `hash_emb` / `head`）のパラメータノルム・勾配ノルムの推移をログ確認する。

---

## 3. 推奨アクション（実行順）

1. **P0 コード・設定修正**
   - [x] Optimizer param group 分離（`no_decay` に 1D norm / bias / `global_bos` / `hash_emb` / `byte_emb`）＋ `WeightDecaySwitchLR` の `no_decay` 保護（PROC-01）
   - [x] `configs/arbor.yaml` の `validation.domains`（`ja_web`, `math`, `code`）へ `text_filter` 追加および `macro_mean_bpb` 記録（PROC-03）
   - [x] 凍結 `entropy_model` の FP32 重み保持（PROC-04：`ArborModel.to()` / `ArborByteGenerator` / `show_entropy_threshold_stats.py`）
   - [x] 同期チェックポイント保存時（`async_save=False` / `is_final` / `force_sync`）の CPU 一括複製を回避し、16GB RAM WSL2 環境でのホスト OOM を防止（`src/train/checkpoint.py`）
2. **RTX 4090 短期検証実験（各 200〜500 step）**
   - [ ] `bitlinear_compute_mode`: `off`（eager STE 参照）vs `int8` vs `ternary + int8_block` の loss / val BPB / grad norm パリティ検証（PROC-05 / `TRAIN-07`）
     - 途中確認（Run A `ternary + int8_block`, 41M Entropy LM）：`decay_params=937.76M / no_decay_params=230.86M`、初回 packed ternary autotune（`4096/6144/8192` 全バケット）完了・キャッシュ保存済み、定常速度 `65.8–67.8 KB/s`（`step_ms ≈ 425ms`、`loss: 3.51 → 2.38` @ step 100）。
   - [ ] `local_attn_window`: `null` vs `512` の A/B 比較＋ Global 差し替え感度テスト（PROC-02）
3. **再現性・記録整備**
   - [x] HF データセット `revision` の SHA ピン留め（PROC-03 / PROC-06：`configs/arbor.yaml`, `src/eval/tasks.py`, `src/eval/cloze.py`）
   - [x] `show_entropy_threshold_stats.py` 修正および本ドキュメントの commit（GitHub Issue #2 更新は別途）
