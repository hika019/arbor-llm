# Entropy LMモデル比較の作業記録

ユーザー指示により中断中。最終モデルは未選定。再開位置は [paused_state.md](paused_state.md)、全スコープの進捗は [execution_status.md](execution_status.md) に記録する。
開始HEADは fe5e616、既存WSL2環境を再利用し、既存checkpoint・データを保持している。

## モデル構成

既存generatorでモデルを生成し、parameter数を再計算した。

| 候補 | 実parameter数 |
|---|---:|
| small_19m | 19,147,264 |
| medium_38m | 38,027,776 |
| medium_41m | 41,697,024 |
| large_55m | 55,462,656 |
| baseline_83m | 82,993,920 |

## 83Mのバッチ効率：全5条件を完走

各条件で20 warmup後の100 optimizer stepsを測定した。
[実測値・環境・ソースhash](../experiments/entropy_lm_batch_complete_20261205.json) を保存した。

| Micro × Accum | Effective batch | 有効raw bytes/s | Step wall ms | Peak allocated GiB |
|---|---:|---:|---:|---:|
| 4 × 2 | 8 | 171,307 | 382.4 | 11.00 |
| 8 × 1 | 8 | 23,821 | 2,750.0 | 20.29 |
| 8 × 2 | 16 | 31,112 | 4,211.3 | 20.60 |
| 8 × 4 | 32 | 28,492 | 9,197.1 | 20.60 |
| 4 × 8 | 32 | 185,001 | 1,416.4 | 11.00 |

同じeffective batch32では4×8が高速だったため、初期サイズ比較を4×8に統一した。
各条件1 runの測定であり、短い動作確認を学習品質の比較として扱わない。
最初の途中停止・事前測定は元ログに残し、上の全5条件の結果で置き換えた。

## GPU消費電力

補助カウンターを記録した定常区間では、8×4が平均144.1W、4×8が平均438.2W。
WDDM共有領域の平均は約662MBと177MBだった。
共有メモリの使用と低速化が同時に観測されたが、達成VRAM帯域GB/sをNVML使用率から推定しない。
計測はdevice全体の値で、CPU/システム全体のエネルギーを表さない。

## 固定データと学習開始

現行configのソース数は計画書の28ではなく29。勝手に除外せず全29ソースを固定した。
[Phase 1データ監査](../experiments/entropy_lm_data_audit_20261205.json) のユニークtrainは1,166,828,134 bytes。
各ソースのValidation/Testを約1.1MBずつ分離し、文書完全一致を全ソース共通で除去した。
[追加データ監査](../experiments/entropy_lm_stage_data_audit_20261205.json) では、新規train 2,225,444,633 bytes、
過去文書の役割変更0件、同一のheld-outファイル58件を確認した。

19Mは1,000,066,592有効raw-byte targetsを学習し、100/300/500MB/1GBのcheckpointを保存した。
19Mの4時点の評価は完了し、38Mは53step・13,875,162 raw targetsで安全保存して中断した。
残る候補の同予算学習・評価は未完了。
WSDのhorizonは共通200k stepsのまま、段階停止でdecayを完了させない。
一部モデル・途中checkpointの結果から最終的な優位性は宣言しない。

| 19M学習量 | Validation raw BPB | ECE-H nats | 閾値近傍ECE-H nats |
|---|---:|---:|---:|
| 100MB以上 | 2.582067 | 0.157720 | 0.171595 |
| 300MB以上 | 1.852921 | 0.023075 | 0.035488 |
| 500MB以上 | 1.619086 | 0.014348 | 0.004899 |
| 1GB以上 | 1.459686 | 0.013841 | 0.031899 |

全点で同じ32,326,261 raw targetsを評価し、29ドメインすべてで100万targets以上を確保した。
単一seedの初期学習曲線であり、他候補・下流・収束の比較結果ではない。

## 正当性と評価処理

実83MのFP32/eager/deterministic controlで、16steps連続学習と9steps中断＋7steps再開の
全82,993,920 parametersがbitwise一致した。Batch/labels、LR、勾配norm、raw countersも一致した。

19M・100MB checkpointの固定JA/EN/code文字列検査では、FP32/CPUのFull/Streaming/Cached境界不一致は0。
Entropy最大差は約5.3e-6 nats。短い固定文字列による整合性検査であり、未知データの品質指標ではない。

評価側の細かいCPU/GPU同期をまとめ、同じ重み・held-out文書の共通ドメインで集計時間を約11倍短縮した。
[変更前後の実測](../experiments/entropy_lm_evaluation_optimization_20261205.json) に件数一致と数値差を保存した。
Chunkを2048から8192へ統一したためBF16数値差を含み、最大BPB差は約2.7e-5、最大ECE差は約3.6e-4 nats。
旧版の未完了出力とソースを保存し、モデル選定には使用しない。全曲線を新版で評価する。

基本の関連189 testsに加え、集約統計の参照一致、immutable snapshot、段階停止・復元、
再学習を避けた評価再開などの追加テストが成功した。

## 未完了

残る候補のPhase 1、Phase 2/必要なPhase 3、最低3 seed、標準1B ArborのA/B/C、
下流BPB非劣性CI、最終weight/versionの確定は未完了。ユーザー指示により実験を停止している。
学習曲線・校正・実測費用のPareto frontを確認してから追加学習候補を選ぶ。
パッチ長・文字境界一致・分散の小ささを選定目標にしない。
