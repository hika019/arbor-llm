# Arbor-LLM：Entropy LMの学習・評価・モデル選定

## 1. 目的

Arbor本体のアーキテクチャ研究および長期学習に先立ち、Entropy LMのモデル構成、学習済み重み、Entropy算出規則、Patching規則を確定させる。

Entropy LMは単なる補助モデルではなく、BLTにおける情報の抽象化と計算資源配分を担う基盤モデルである。次byteの条件付き確率分布を適切に推定し、予測が困難になる位置でpatchを分割することを目的とする。

以下を目的にしてはならない。

- Patch長の均一化
- Patch長の分散の最小化
- Patch数の均一化
- UTF-8文字境界との一致
- 単語境界との一致
- 人間にとって意味のある文字列への分割
- 特定の平均patch長への強制的な収束

UTF-8の2～4 byte文字の途中でpatchが分割されることは許容する。予測不確実性に基づく合理的な分割であれば問題としない。

## 2. 実行環境

- WSL2上の構築済み環境を使用する。
- GPUはRTX 4090を基本とする。
- 既存のPython、PyTorch、CUDA、Triton環境を再利用する。
- 環境の再構築や依存パッケージの変更は原則行わない。
- Windowsネイティブ対応、MSVC対応、専用推論エンジン開発は対象外とする。
- 既存checkpoint、データセット、実験結果を無断で削除・上書きしない。
- 最新HEADと既存の開発レビュー文書を確認してから作業を開始する。

## 3. 比較対象モデル

既存の `scripts/make_entropy_size_configs.py` を使用する。

| モデル | Parameters | Hidden | Layers | Q Heads | KV Heads | FFN |
|---|---:|---:|---:|---:|---:|---:|
| small_19m | 19,147,264 | 512 | 6 | 8 | 4 | 1536 |
| medium_38m | 38,027,776 | 512 | 12 | 8 | 4 | 1536 |
| medium_41m | 41,697,024 | 768 | 6 | 12 | 4 | 2304 |
| large_55m | 55,462,656 | 768 | 8 | 12 | 4 | 2304 |
| baseline_83m | 82,993,920 | 768 | 12 | 12 | 4 | 2304 |

実際のパラメータ数はモデル生成時に再計算すること。

全モデルで以下を共通とする。

```yaml
model:
  arch: byte_lm
  vocab_size: 260
  max_bytes: 32768
  attention_window: 512
  sub_norm: false
  ffn_activation: swiglu
  rope_theta: 10000.0
  bitnet: false
  gradient_checkpointing: false
```

初期比較ではモデルサイズ以外の研究変数を変更しない。
Attention Window、量子化精度、Attention方式の比較はモデルサイズ選定後の独立した実験とする。

## 4. 学習設定

以下を本走候補とする。

```yaml
data:
  context_length: 8192
  packing: document
  streaming: true
  num_workers: 0

optim:
  optimizer: adamw
  state_precision: fp32
  lr: 4.0e-4
  betas: [0.9, 0.95]
  eps: 1.0e-8
  weight_decay: 0.1
  grad_clip: 1.0
  scheduler: wsd
  decay_start_ratio: 0.8
  decay_end_ratio: 1.0
  decay_shape: inv_sqrt
  min_lr_ratio: 0.02
  warmup_steps: 1000
  total_steps: 200000

speed:
  precision: bf16
  param_dtype: fp32
  torch_compile: true
  micro_batch_size: 8
  grad_accum_steps: 4
  cuda_prefetch: true
```

上記では1 optimizer stepあたり262,144 bytes、200,000 stepsで公称52.4288GBとなる。
ただし、このBatch SizeとLearning Rateが最適であるとは仮定しない。

### 4.1 学習効率の事前検証

83Mモデルについて以下を比較する。

| Micro Batch | Grad Accum | Effective Batch |
|---:|---:|---:|
| 4 | 2 | 8 |
| 8 | 1 | 8 |
| 8 | 2 | 16 |
| 8 | 4 | 32 |
| 4 | 8 | 32 |

測定項目：

- Steady-state valid bytes/s
- GPU peak allocated / reserved memory
- GPU utilization
- GPU memory bandwidth utilization
- Optimizer step time
- Compilation time
- CPU RAM使用量
- OOMおよび共有メモリへの退避の有無

初回compile、Autotuning、warmupを定常性能から分離する。各条件で定常状態の最低100 optimizer stepsを測定する。

83Mがmicro batch 8で安定動作しない場合は、micro batchを減らし、grad accumulationを増やしてEffective Batch Sizeを維持する。モデルサイズの品質比較ではEffective Batch Sizeを統一する。

Learning Rateについては、必要に応じて以下を独立した短期実験で比較する。

- 2.0e-4
- 4.0e-4
- 8.0e-4

単に最大のBatch Sizeを採用するのではなく、同一学習量および同一時間に対するValidation BPBの改善量を評価する。

## 5. 学習データ

既存の `configs/entropy_lm.yaml` にある28ソースの混合を基本とする。

以下の領域を十分にカバーすること。

- 日本語Web、百科事典、文学、法令、会話、話し言葉
- 英語
- 多言語UTF-8
- プログラミング言語
- Markdown、LaTeX、数学、Mermaid
- 絵文字、顔文字、誤字、記号、空白、改行

全候補で以下を統一する。

- データセットrevision
- データの混合比
- データ順序
- 文書境界処理
- Train / Validation / Testの分離
- 学習byte予算
- 評価対象

データセットrevisionは可能な限りimmutable commitに固定する。小規模コーパスを大量に繰り返すことで、見かけ上の学習byte数を増やしてはならない。

各ソースについて以下を記録する。

- 総消費byte数
- 有効学習target byte数
- ユニークデータ量
- 推定epoch数
- 重複率
- 実際の混合比

Train / Validation / Test間の文書重複を検査する。Testデータをモデル・閾値・ハイパーパラメータの選定に使用してはならない。

## 6. 学習フェーズ

### Phase 1：全候補の初期比較

5モデルすべてを同一条件で最低1GB学習する。

途中の評価checkpoint：100MB、300MB、500MB、1GB。

学習曲線、ドメイン別BPB、Entropy Calibration、学習費用を比較する。100～512 step程度の動作確認を品質比較の代用にしない。

### Phase 2：有望候補の追加学習

Phase 1の結果から有望な2～3モデルを選定する。

以下の学習量まで段階的に継続する。

- 3GB
- 6GB
- 13.1072GB

単純にBPBが最も低いモデルを選ばず、品質・推論費用・下流計算費用のPareto Frontを考慮する。初期比較で劣っていても、学習曲線から追加学習による改善余地が大きい場合は候補に残す。

### Phase 3：最終候補の追加学習

必要に応じて以下まで学習を継続する。

- 26.2144GB
- 52.4288GB

| 公称学習量 | Optimizer Steps（8×4×8192） |
|---|---:|
| 100MB以上 | 382 |
| 300MB以上 | 1,145 |
| 500MB以上 | 1,908 |
| 1GB以上 | 3,815 |
| 3GB以上 | 11,445 |
| 6GB以上 | 22,889 |
| 13.1072GB | 50,000 |
| 26.2144GB | 100,000 |
| 52.4288GB | 200,000 |

上記はPadding等を除外していない公称値である。実際の消費byte数および有効raw-byte target数を使用して比較すること。

WSDの途中評価と最終decay後の評価を区別する。候補間で学習率スケジュールを統制し、途中でdecayを完了したモデルを単純にstable phaseへ戻して比較しない。

最終候補については最低3 seedで再現性を確認する。

## 7. 評価指標

### 7.1 Next-byte Prediction

評価対象の真のbyteを $x_t$、Entropy LMの予測分布を $q_t$ とする。

測定する指標：

- Negative Log Likelihood
- Raw-byte BPB
- Byte Perplexity
- Top-1 Accuracy
- Top-5 Accuracy
- Multiclass Brier Score

BPBを主指標とする。

Raw-byte BPBは次式とする。

$$
\mathrm{BPB}=-\frac{\sum_t\log_2 q_t(x_t)}{N_{\mathrm{raw\ bytes}}}
$$

PAD、BOS、EOSなどの特殊tokenはraw-byte BPBから除外する。Objective Lossとは区別して報告する。ドメインを平均する際は、BPBの単純平均ではなくNLL総和と有効byte数から加重平均を計算する。

### 7.2 Entropy Calibration

予測Entropyと実際のSurprisalを区別する。

```text
H_t = -Σ q_t(b) × ln(q_t(b))
S_t = -ln(q_t(x_t))
```

単位はnatsとする。

予測Entropyが適切なら、十分な評価データにおいて以下が近似的に成立することが期待される。

```text
E[S_t | H_t ≈ h] ≈ h
```

予測Entropyをbinに分け、以下を測定する。

- Binごとの平均Entropy
- Binごとの平均Surprisal
- Binごとのサンプル数
- Signed Calibration Error
- Absolute Calibration Error
- Entropy Calibration Error（ECE-H）

ECE-Hを以下のように定義する。

```text
ECE-H = Σ_k (N_k / N) × |mean(S_k) - mean(H_k)|
```

Bin幅は原則0.2 natsとする。サンプル不足のbinは明示し、必要に応じて統合する。

過信と過小信頼を区別する。

- mean(S) > mean(H)：過信の可能性
- mean(S) < mean(H)：過小信頼の可能性

Patchingに直接使用するEntropyは既存実装と同じ260次元の予測分布から計算する。

特殊tokenを除外した条件付き評価を行う場合は、予測分布を再正規化した別指標として報告する。既存Patching規則と混同しない。

Entropy Calibration単独で真の条件付き確率分布との一致を証明できるとは扱わない。

### 7.3 閾値近傍の評価

現在の標準設定：

```yaml
patching_mode: entropy
entropy_threshold: 2.0
min_patch_len: 1
max_patch_len: null
```

2.0 nats付近の推定誤差は、patch境界に直接影響する。

以下の領域を重点評価する。

- 1.8～1.9 nats
- 1.9～2.0 nats
- 2.0～2.1 nats
- 2.1～2.2 nats

測定項目：

- Entropy Calibration Error
- Entropyの数値誤差
- 境界判定の変化率
- FP32/BF16間の境界不一致率
- Checkpoint間の閾値横断率

閾値近傍の誤差と、閾値から十分離れている位置の誤差を分ける。

### 7.4 UTF-8位置別評価

以下を独立した評価カテゴリとする。

- ASCII
- 2-byte文字の第1・第2 byte
- 3-byte文字の第1・第2・第3 byte
- 4-byte文字の第1～第4 byte
- 数字
- 空白・改行
- 記号
- EOS前後
- コード
- 絵文字

カテゴリごとにBPB、Surprisal、予測Entropy、Calibration Error、境界発生率を測定する。

UTF-8 continuation byteについて、文脈から判明している有効な次byteの集合への確率質量も評価する。

実際に出現したbyteの種類によって事後的に分類した統計と、予測時点のprefixだけから決定できるカテゴリのCalibrationを区別する。

UTF-8文字内部の境界発生率が高いことだけを学習不足の根拠にしてはならない。

### 7.5 Checkpoint間の予測分布・境界の安定性

同じ固定評価データに対して異なるcheckpointを比較する。

測定項目：

- BPB差
- Entropy MAE / RMSE
- Entropy差のp50 / p95 / p99
- Jensen-Shannon Divergence
- Patch境界のPrecision / Recall / F1
- Patch境界のJaccard Similarity
- 境界の追加率・消失率

Jaccard Similarity：

```text
J(A, B) = |A ∩ B| / |A ∪ B|
```

先頭位置やEOS直後などの強制境界は、Entropy由来の境界と分離して集計する。

比較対象checkpointを真の正解境界とは扱わない。境界の安定性は学習収束の補助指標であり、直接最適化する対象ではない。

### 7.6 Patchの統計

以下を診断目的で測定する。

- Mean / Median Patch Length
- Standard Deviation
- p1 / p5 / p25 / p75 / p95 / p99
- 最大patch長
- 1-byte patchの割合
- ドメイン別patch数
- UTF-8文字内部の境界割合
- Entropy由来と強制境界の割合
- max_bytesによる物理的な分割の割合

これらに目標値を設定して均一化してはならない。

### 7.7 計算費用

Entropy LMはArbor本体の学習・推論中に継続して実行されるため、単体の学習費用だけで判断しない。

測定項目：

- Parameters
- Weight Memory
- Peak VRAM
- Training bytes/s
- Frozen Forward bytes/s
- Incremental Decode latency
- Prefill latency
- GPU memory bandwidth
- FLOPs/byte
- Entropy LMを含むArbor本体の学習bytes/s

GPU実測値と理論見積りを区別する。

## 8. 学習終了の暫定基準

以下は今回の研究で採用する暫定的な工学上の基準であり、BLT論文によって保証された基準ではない。

| 指標 | 目標・判断基準 |
|---|---|
| Held-out BPB | 学習量倍増時の改善が0.01 BPB未満 |
| BPB収束 | 上記が原則2回連続で成立 |
| ECE-H | 全体0.1 nats以下を目標 |
| 閾値近傍ECE-H | 0.1 nats以下を目標 |
| 主要ドメイン別ECE-H | 0.2 nats以下を目標 |
| Checkpoint間Jaccard | 0.95以上を収束の参考値とする |
| FP32/BF16境界不一致率 | 0.1%以下を初期目標 |
| Full/Streaming/Cached | 同一数値条件・論理文脈で境界規則が整合 |
| 因果性 | 未来byteの変更が過去の境界に影響しない |
| Exact Resume | 対応するdeterministic条件で最終重みが一致 |

評価にはドメインごとに最低1,000,000 raw-byte targetsを目標とする十分な未知データを用いる。

閾値近傍の各binについても十分なサンプル数を確保する。確保できない場合は判定保留とする。

文書単位のpaired bootstrapなどを用いて95%信頼区間を算出する。

BPBの頭打ちだけで十分学習したと判断してはならない。

Calibrationや下流モデルの品質が不十分な状態でBPBが頭打ちになった場合は、モデル容量、データ品質、学習設定の問題を調査する。

Jaccardや境界不一致率の目標を満たすために、Entropy Patchingの意味を変えてはならない。

## 9. Arbor本体による下流評価

Entropy LM単体の評価だけで最終選定してはならない。

有望な2～3モデルを凍結し、既存の標準1B Arbor構成で比較学習する。

Entropy LM以外のモデル構成、初期化seed、データ、Optimizer、Local/Globalの量子化設定を揃える。

### 実験A：同一Entropy閾値

全候補で以下を共通とする。

```yaml
patching_mode: entropy
entropy_threshold: 2.0
min_patch_len: 1
max_patch_len: null
```

Entropy LMの予測分布の違いが、PatchingとArbor本体の学習に与える影響を比較する。

### 実験B：同等計算予算

Entropy LM自身のforwardを含めた総計算費用を揃えて比較する。

必要に応じてValidationデータのみを使用し、閾値を独立した研究変数として探索する。

閾値候補：1.0、1.5、2.0、2.5、3.0 nats。

同等の計算予算で比較することは実験の公平性を確保するためであり、patch長やpatch数を均一化するためではない。

### 実験C：Static Patching対照

既存のStatic Patchingを使用したArborを対照として学習する。

Entropy Patchingそのものに価値があるかを確認する。

各実験の初期学習予算は最低100MBとし、有望候補について500MB～1GB以上へ延長する。

単一seed、極小データ、初期学習だけで最終的な優位性を宣言しない。

### 下流評価指標

- Held-out raw-byte BPB
- ドメイン別BPB
- BPB対累積FLOPs
- BPB対経過時間
- BPB対消費byte数
- Entropy LMを含む総学習bytes/s
- Global Modelの実行回数
- Global Modelへの内容依存性
- Peak VRAM
- 推論時のbytes/s

## 10. 最終モデルの選定規則

以下の優先順位で選定する。

1. 学習・推論・境界判定の正当性を満たす。
2. 十分な未知データで予測能力とCalibrationを確認する。
3. Arbor本体の下流品質と計算費用を比較する。
4. 品質差が実用上同等なら、小さく高速なモデルを採用する。

例えば下流BPBの非劣性マージンを暫定的に0.01 BPBとする。

小さいEntropy LMの下流BPB悪化量について、95%信頼区間の上限が0.01 BPB以下であり、学習・推論費用も削減できる場合は、その小さいモデルを優先する。

統計的に判断できない場合は追加実験を実施する。

83Mが必ず最良であるとも、19Mが十分であるとも事前に仮定しない。

## 11. 確定時の成果物

最終的に以下を確定・保存する。

- Entropy LMのモデル構成
- 学習済みcheckpoint
- Parameter count
- 学習データmanifest
- 学習済みbyte数
- 学習設定
- Weight SHA256
- Git commit SHA
- Token ID / Vocabulary仕様
- EOS / PAD / BOS処理規則
- Attention Window
- RoPE設定
- Entropy計算規則と単位
- Entropy threshold
- Patching規則
- 数値精度
- Streaming / Cached実行規則
- Full / Streaming / Cached整合性テスト
- 評価結果
- 選定理由
- 他候補を不採用とした理由

確定したEntropy LMはversion管理し、Arbor本体のcheckpointと紐付ける。

学習済みArborに対してEntropy LMを暗黙的に差し替えてはならない。

将来的にEntropy LMを更新する場合は別versionとして扱い、再学習や移行の影響を評価する。

## 12. 実験結果の保存

最低限、以下を成果物として生成する。

```text
docs/
  entropy_lm/
    research_plan.md
    evaluation_protocol.md
    model_comparison.md
    final_selection.md

logs/
  entropy_lm_research/
    data_manifest.json
    environment.json
    benchmark_results.json
    evaluation_results.json
    training_curves.jsonl
    runs/
```

各runについて、実行時HEAD、dirty状態、source hash、config、seed、学習byte数、checkpoint hash、実測値を保存する。

Gitにはコード、設定、要約、再現手順、重要な測定値を保存する。巨大checkpointや大量の生ログはGitへ格納しない。

## 13. 作業上の注意

- 既存実装と既存Issueを確認し、重複実装を避ける。
- 実験スクリプトを追加しただけで実験完了としない。
- 実学習・実評価を行い、測定結果を残す。
- 理論値、実測値、仮説、暫定基準を区別する。
- 研究仮説が否定された場合も結果を隠さない。
- 学習不足による現象をアーキテクチャの欠陥と断定しない。
- 収束していないモデルを最終モデルとして採用しない。
- 実測なしで改善率を記載しない。
- 未解決事項を解決済みとして扱わない。
- GPU時間および保存容量の消費見込みを記録し、無制限に実験を拡大しない。

最終目的はEntropy LMを大きくすることでも、小さくすることでも、patchを均一化することでもない。

予測不確実性を適切に推定し、Arbor本体に対して品質と計算効率の両面で有効な抽象化を提供できるEntropy LMを選定することである。
