# Entropy LM研究の全スコープ実行状況

## 2026-12-06：ユーザー指定の19M/41M・累積2GB比較

ユーザーの追加指示に従い、19M/41Mだけを保存済み1GB checkpoint（step3820）から累積2GBへ継続する。
これは全5候補からのPhase 2選定ではなく、明示指定された2候補の追加比較。83Mはstep826のまま停止する。
新規の固定snapshot `phase2_3gb_data_20261205` を両候補に同じ順序で与える。
Optimizer/Scheduler/RNG/累積raw countersを復元し、新データ段階なのでloaderとその先読みだけresetする。
micro4×accum8・seed4・200k-step WSDは保持し、2GBをcheckpoint milestoneへ追加する。
19M学習→v2評価→41M学習→v2評価→paired比較を専用controllerで順次実行する。
出力先は `logs/entropy_lm_research/two_gb_runs_20261206/`、予定要約は
`docs/experiments/entropy_lm_2gb_comparison_20261206.json`。現時点では未完了。
同じ29ドメインでBPB、3種ECE-H（全体・ドメイン・閾値近傍）、推論費用、
1GB→2GBの変化と19M対41Mの文書paired BPB差95%区間を比較する。
単一seedの追加比較であり、下流・複数seed・最終選定の代替にはしない。

## 2026-12-05の全スコープ中断履歴

2026-12-05 23:14 JST、ユーザーの指示により研究を再中断した。学習・評価・コントローラーは停止済み。
19M/38M/41M/55Mの各1GB学習・4時点v2評価が完了。
83Mはstep826、216,239,246有効raw targetsで安全保存して正常終了した。
最新の再開位置は `paused_state.md`、指標・byte予算の定義は `evaluation_protocol.md`。
以下は途中状態であり、研究完了・最終選定の宣言ではない。

| 計画の範囲 | 状態 | 根拠・成果物 |
|---|---|---|
| HEAD・開発レビュー・既存Issue確認 | 確認済み | 開始HEAD `fe5e616`、既存レビュー参照、Issue検索0件 |
| WSL2既存環境 | 確認済み | Python3.14.4 / PyTorch2.15.0+cu134 / Triton3.9.0 / RTX4090。環境再構築なし |
| 5候補の設定・parameter数 | 再計算済み | 19,147,264 / 38,027,776 / 41,697,024 / 55,462,656 / 82,993,920 |
| 83Mの5バッチ条件 | 全5条件完了 | `../experiments/entropy_lm_batch_complete_20261205.json`。各条件20 warmup +100 steady steps |
| Compile時間の内訳 | 未測定 | 初回step wall timeは保存済み。pure compileとの区別のため、fresh cacheでproduction trainerのcompiler timerを採取する補助測定を用意。GPUの空き時間に実行する |
| Dataset revision・内容固定 | 完了 | 外部28ソースはimmutable commit、ReazonSpeechは既存変換処理で生成して各ファイルSHA256保存 |
| 全ソースのTrain/Validation/Test分離 | Phase 1分を作成済み | 現行configは29ソース。ユニークtrain 1,166,828,134 bytes。各ソースValidation/Test約1.1MBずつ |
| 文書重複検査 | 完全一致検査済み | 全ソース・全split共通BLAKE2b-128/SQLite primary key。fuzzy/部分文書重複の保証ではない |
| Phase 1の5モデル各1GB | 4/5候補完了・中断 | 19M/38M/41M/55Mは各1GB学習・v2評価完了。83Mはstep826で保存。全候補完了までPhase 2候補は選ばない |
| raw-byte milestone / データ消費監査 | 実装・テスト済み | raw-byte targetで段階停止。milestone checkpointをpruneから保護。source別input raw bytes/valid targetsを保存 |
| Phase 2 3/6/13.1072GB | 3GB向けデータ準備済み・品質結果待ち | 前段階と重複しない新規2,225,444,633 bytesを確保。候補はValidationの曲線・校正・実測費用から暫定選定 |
| Phase 3 / 3 seed再現性 | 未実施 | 収束結果に応じ26.2144/52.4288GBを判断。最終候補の3 seed確認は省略しない |
| BPB/accuracy/Brier/Calibration | 4モデル各4時点、計16点をv2実測済み | Full-distribution/Raw-conditional/Patchingを分離。各点で29ドメイン・32,326,261 raw targets。83Mは未評価 |
| UTF-8位置・prefix continuation support | 評価器実装・テスト済み、実モデル結果待ち | 事後byte位置カテゴリとprefixだけで決まる有効continuation集合を区別 |
| 精度・checkpoint間分布/境界差 | 評価器実装・テスト済み、実モデル結果待ち | JS、entropy誤差、境界P/R/F1/Jaccard、追加・消失、閾値近傍/遠方を分離 |
| Full/Streaming/Cached・因果性 | 小型fixture検証済み、各学習checkpointの実測待ち | 新規stream logits経路のfull parity/causality test成功。評価器で実held-out prefixを再検証する |
| Exact resume | 実83M検証成功 | 16steps連続と9steps中断＋7steps再開で全82,993,920 parametersがbitwise一致。batch/labels、LR、勾配norm、raw countersも一致。FP32/eager/deterministic条件に限定 |
| Frozen forward/prefill/decode費用 | 測定器準備済み、学習checkpoint待ち | `bench_entropy_inference.py`。GPU実測とmatmul FLOPs理論値を分離 |
| 達成VRAM帯域GB/s | 未測定 | Windowsの既存Nsight Compute 2026.3.1内にLinux ncuを発見し、WSLでversionを確認済み。profiling自体は未実施 |
| Arbor下流 A/B/C | 未実施 | 候補を学習・評価後、同一標準1B、量子化、データ、初期化で比較。Static対照・計算予算・閾値gridを省略しない |
| 最終選定・version・Arbor紐付け | 未完了 | 十分な未知データ、校正、3 seed、下流非劣性CIが必要。既存ArborのEntropy LMは差し替えていない |

## 中断時の実行経路

固定データの監査要約は `../experiments/entropy_lm_data_audit_20261205.json`。
実ファイルと全manifestはGit管理外の `logs/entropy_lm_research/` に保存する。

```bash
source scripts/env.sh
# 以下は実施したコマンド。現在は停止済みで、既存出力への新規実行は上書き拒否になる。
python scripts/bench_entropy_training.py \
  --output logs/entropy_lm_research/batch_complete_20261205 \
  --corpus logs/research_20261204/corpus --timeout-seconds 1800
python scripts/run_entropy_research.py run \
  --snapshot logs/entropy_lm_research/phase1_data_20261205 \
  --output logs/entropy_lm_research/phase1_runs_20261205
```

Phase 1はmicro4×accum8、effective batch32、seed4/data seed4、
FP32 parameters/BF16 compute、AdamW FP32 state、WSD 200k-step horizonを共通にする。
100/300/500MB/1GBはraw-byte targetsでcheckpointを作る。
1GBで段階停止してもWSDのdecayを完了させず、後段の再開にoptimizer/schedulerを引き継ぐ。
同一snapshot内の中断復元と、新しいユニークデータへの意図的な段階移行は区別する。
後者でloaderをresetすることをexact replayとは称さない。

## 消費見込みと制限

初回dataset snapshotは約1.2GB raw、別途ReazonSpeech TSV約2.14GBと変換parquetを保持する。
Phase 1のcheckpoint/評価/ログは30GB程度を保存予算の目安とし、
次モデル開始時に空き容量10GB未満なら停止する。
学習は1モデルあたり既定8時間のwall-time上限を設け、上限時には停止処理を行う。
性能比較は各条件30分上限。全runは新規専用ディレクトリへ保存する。

83Mの約17万raw bytes/sを単純外挿すると、1GBだけでも約1.6 GPU時間、
52.4GBは1 seedあたり約85 GPU時間になる。これは実測済み学習時間ではなく、
データ供給・評価・再compile・保存を含まない規模の見積りである。
全スコープの学習・下流比較・複数seedを短いpilotの結果で代用しない。

## GPU消費電力の確認

8×4中の5サンプルは136–152W（設定上限450W）、GPU utilization100%、
memory-controller utilization5–16%、SM clock2700MHzだった。
Windows CIMで同時刻の共有GPUメモリも約0.6GBを観測した。
VM workerのカウンターにも共有領域の使用があり、メモリ圧迫は原因候補だが、
低電力の原因をこの観測だけで断定しない。続く4×8と同じカウンターで比較する。
補助ログは `batch_complete_20261205/windows_gpu_memory.jsonl` と `power_telemetry.jsonl`。

完了後の定常集計では、同じeffective batch32の8×4が28,492 raw bytes/s・平均144.1W、
4×8が185,001 raw bytes/s・平均438.2Wだった。
WDDM共有領域の平均はそれぞれ約662MBと177MB。
単純なdevice電力/throughput換算は約1.405/0.658kWh per raw GBとなる。
これは補助計測が存在する区間の概算であり、CPU/システム電力を含まず、
GPU上の他利用を分離したエネルギー測定でもない。
