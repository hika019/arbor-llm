# Entropy LM研究の評価プロトコル

2026-12-05再開時の追加指示を優先する。研究計画は保持し、本書で評価対象と実行条件を明確にする。
WSL2の既存Python3.14.4 / PyTorch2.15.0+cu134環境を使用し、依存を変更しない。

## データと品質比較

現行configは29ソース（外部28ソースとReazonSpeech）。外部revisionはimmutable commit、
ローカルparquetは内容SHA256に固定する。全ソース・全split間の完全一致文書hashを除外する。
Phase 1用trainは1,166,828,134 unique bytes、3GB段階向けに新規2,225,444,633 bytesを保持する。
重複率、実混合比、消費input raw bytes、有効raw targets、epoch上限1をソース別に記録する。
Testは選定に使用しない。全候補で同じValidation文書・順序・論理履歴を使う。
各ドメイン最低100万raw targetsを目標とし、集計BPBはNLL総和/countから算出する。

Phase 1は全5モデルでmicro batch4 × accumulation8、context8192、seed/data seed4、
FP32 parameters / BF16 compute、同一WSDとする。19Mは再学習せず保存済み4時点を再評価する。
38Mはstep53のmodel/optimizer/scheduler/RNG/exact loader/prefetchを復元し、LRをrebaseしない。
残り41M/55M/83Mは同じ条件で新規学習する。全5候補の1GB結果が揃うまでPhase 2候補を選ばない。

## 評価versionと3種のECE-H

新規評価は `arbor.entropy_evaluation.v2`、保存名は `step_*.validation.v2.json`。
旧 `*.validation.json` は保持し、旧数値の意味を変更しない。
旧 `aggregate.ece_h` / `metrics.ece_h` は互換目的でPatching診断値として維持する。
新しい `calibration` に以下をそれぞれ明示する。

| 指標 | Entropy | Surprisal | 評価target |
|---|---|---|---|
| Full-distribution ECE-H v1 | H(q260) | -ln q260(y) | 有効labelすべて。EOS等の有効特殊tokenを含む |
| Raw-conditional ECE-H v1 | H(qraw256) | -ln qraw256(y) | ID4..259のみ |
| Patching ECE-H v1（旧指標） | H(q260) | -ln q260(y) | ID4..259のみ。条件不一致の診断値 |

qrawは260-way分布のraw部分を再正規化する。log-spaceで算出し、raw massのunderflowを避ける。
Fullは予測分布の特殊tokenを除外しない。無効labelは既存maskに従い除外する。
source laneはBOSから開始し、EOSを観測してKVを保持する。EOSから次文書へのlabelは-100にする。
特殊tokenの出現をraw BPBの分母へ加えない。

3指標を全体・29ドメイン別に集計する。各指標自身のEntropyで0.2-nat幅のbinと、
1.8–1.9 / 1.9–2.0 / 2.0–2.1 / 2.1–2.2の閾値近傍0.1-nat幅のbinを作る。
ECE-HはΣ |bin NLL総和 − bin Entropy総和| / 対象count。
各binのcount、平均Entropy/Surprisal、符号付き/絶対誤差を報告し、1000未満は不足と明示する。
Raw-conditionalの2.0付近は同じ数値領域での診断であり、Arborの実Patching閾値を変更しない。
UTF-8位置など事後カテゴリの旧統計も保持する。prefixだけで決まるsupport massとは区別する。
境界規則・強制境界・FP32/BF16比較・checkpoint比較・paired文書bootstrapは従来どおり。
校正は分布一致の証明と扱わず、bin不足の判定を保留する。

## Byte予算、WSD、Resume

公称262,144 tokens/stepは有効raw targets数ではない。EOS、無効label等を除いたID4..259を
実際に数え、累積 `consumed_raw_byte_targets` で100/300/500MB/1GB等の段階停止を判定する。
停止はoptimizer step完了後のため最大1step分の超過を許し、実数を記録する。
milestone checkpointはpruneから保護し、段階停止でscheduler・累積countをresetしない。

Phase 1の既存configは変更しない。WSDは全候補でstep時計：warmup1000、
stableはstep160000まで、decayは160000–200000、min LR ratio0.02。
1GB段階はdecay前の途中評価であり、decay完了モデルとは比較しない。

最終52.4288GB等を厳密なraw target予算として実行する場合は、全比較候補に共通の
`optim.total_raw_byte_targets` を明示する。この値を指定した場合、終了条件はstep上限でなく
累積raw targetsへ切り替わる。step時計のWSDは維持し、200kを超える不足分は最低LRで補う。
warmup/decayを暗黙に引き伸ばしたり、decay済みモデルをstableへ戻したりしない。
このfloor区間も学習量・時間として報告する。最終予算の実行はまだ未実施。
旧checkpointの累積raw count、scheduler stateを利用できる。raw count不明のcheckpointから
推定値で再開しない。既存の `total_bytes`（input側時計）とraw targetsを混同しない。

## バッチ性能の実測

83M、同一初期seed、window512、context8192、FP32 parameters/BF16 compute、
compile/CUDA prefetch、AdamW FP32 stateで、各20 warmup +100 steady stepsを完了した。
測定専用ローカルparquetを循環させた費用測定であり、29ソース混合の品質比較ではない。

| micro × accum | Effective Batch | valid raw bytes/s | step wall ms | peak allocated GiB |
|---|---:|---:|---:|---:|
| 4 × 2 | 8 | 171,306.70 | 382.41 | 11.00 |
| 8 × 1 | 8 | 23,821.40 | 2,750.04 | 20.29 |
| 8 × 2 | 16 | 31,111.91 | 4,211.25 | 20.60 |
| 8 × 4 | 32 | 28,491.67 | 9,197.06 | 20.60 |
| 4 × 8 | 32 | 185,001.47 | 1,416.42 | 11.00 |

根拠は `../experiments/entropy_lm_batch_complete_20261205.json`。
初期の途中停止測定は履歴として保持し、上表の完了測定とは分ける。
WDDM shared memoryと電力も別途採取済み。メモリ圧迫との因果は断定しない。
NVML memory utilizationは達成DRAM帯域GB/sではない。pure compile時間、ncu帯域測定は未実施。
step wallはデータ待ち・転送・forward/backward・更新・同期を含む。初回compileを定常性能と分ける。
小型モデルの4×8/8×4/16×2/32×1比較は品質条件を変えず別runで行えるが、Phase 1を優先する。

Phase 2/条件付きPhase 3、最低3 seed、Arbor A/B/Cと下流非劣性CIは省略しない。
Patch長の均一化やUTF-8文字境界との一致を目的とせず、最終選定は下流評価を含めて判断する。

## 2026-12-06の追加指示：19M/41Mを累積2GBで比較

全5候補の完了前だが、ユーザーがこの2モデルの追加学習を明示したため独立した比較runとして行う。
これはPhase 2の候補選定ではない。1GB checkpointと元データを変更せず、別run directoryを使用する。
追加snapshotは前段階の全Train/Validation/Test文書と重複しない新規train約2.225GB、
held-out58ファイルは内容hashまで元のものと同じ。両モデルで同じ追加データ・混合比・順序を使う。
累積有効raw targetsが2,000,000,000以上になったstepで止め、超過と追加段階の消費量を記録する。
Optimizer、Scheduler、RNG、累積countsは復元し、data設定が異なるためloaderは新snapshotへresetする。
同一データのexact resumeとは主張しない。Phase 1と同じmicro4×accum8、WSDを維持しLRをrebaseしない。
2GB評価では1GB checkpointを明示referenceにし、同じv2・8192 chunk・固定Validationを用いる。
19M対41M、各モデルの2GB対1GBについて同じ文書・raw countを照合し、paired bootstrapを行う。
95%区間は評価文書のサンプリング変動を対象とし、学習seedの変動を表さない。
他候補の再開、test評価、最終選定はこの追加指示に含めない。
