# Entropy LM研究の評価プロトコル

## 開始時点

2026-12-05。開始HEADは `fe5e616`。既存開発レビュー
`docs/development_review_20261204.md` と既存実装を照合した。
GitHub `repo:hika019/arbor-llm is:issue` の取得結果は0件。
既存checkpoint、データ、過去の測定結果は保持する。

## バッチ効率の事前測定

既存WSL2環境で `source scripts/env.sh` を実行する。
`scripts/bench_entropy_training.py` は既存trainerのbenchmark modeを使用する。
モデルは83M、FP32 parameters / BF16 compute、window512、context8192、
document packing、AdamW FP32 state、torch.compile、CUDA prefetchを共通とする。
micro/accum は4/2、8/1、8/2、8/4、4/8の5条件。
各条件を別process・同じ初期seedから開始し、20 warmup stepsの後100 steps測定する。
timeoutは各条件30分、全5条件の上限150分。保存見込み100MB未満、checkpoint保存なし。

```bash
source scripts/env.sh
python scripts/bench_entropy_training.py \
  --output logs/entropy_lm_research/batch_20261205 \
  --corpus logs/research_20261204/corpus
```

既存ローカルparquetの実データを循環させ、実行費用だけを測る。
28ソース混合でのデータ取得性能・品質比較をこの結果から主張しない。
各runのconfig、実行コマンド、seed、HEAD/dirty状態、ソースhash、入力hash、
環境、stdout、10-stepごとのmetrics、1秒ごとのtelemetryを保存する。
既存runディレクトリへの上書きは拒否する。

集計は区間の開始stepがwarmup終了以降のログだけを使用する。
raw-byte targetsはlabelsのID 4..259を数え、PAD/BOS/EOS/-100を除外する。
定常bytes/sは対象countの合計を対象区間の実時間合計で割る。
optimizer step wall timeはデータ待ち・転送・forward/backward・更新・同期を含む。
trainer内の `opt_ms` は更新部分の別の計測値であり混同しない。

CUDA peak allocated/reservedはwarmupを含むprocess全体のpeak。
初回step時間はlazy compile/autotuningと学習演算の合計であり、compile単独時間ではない。
GPU utilizationとmemory-controller utilizationはdevice全体のNVML値。
memory-controller utilizationを実効帯域GB/sとして扱わない。
CPU RSS/HWM/swapはtrainer processの `/proc` 値で、compiler子processは含まない。
共有WDDMメモリへの退避はこのtelemetryでは確定できず、未測定として残す。
20-step warmup後の再compileがあれば定常測定を再検討する。

初回実測では8×1のstep21–30が約1.68万bytes/s、4×2の定常100stepsが
約17.7万raw bytes/sとなり、8×1を途中停止した。8×2/8×4は未実施として保持し、
4×8を別の専用runで測定した。途中停止条件を100steps完了として扱わない。
同一effective batch=8の4×2/8×1比較も、後者が未完了のため暫定観測に留める。
WindowsのGPU performance counter一覧は取得エラーになり、shared memory使用量は未確認。

```bash
python scripts/bench_entropy_training.py \
  --output logs/entropy_lm_research/batch_fallback_20261205 \
  --corpus logs/research_20261204/corpus --cases mb4_ga8 --timeout-seconds 600
```

## 品質比較の開始条件

性能測定が成功してもPhase 1品質比較の完了ではない。
既存サイズgeneratorを再利用し、5候補の実parameter数を再計算する。
28ソースのimmutable revision（外部ファイルは内容hash）、固定データ順序、
Train/Validation/Testの文書hash重複検査、ソース別ユニーク量・epoch上限を先に確定する。
既定configの `revision: main` や小規模pilotの反復を品質研究の学習量に代用しない。

全5候補を同じeffective batch・LR schedule・raw-byte予算で最低1GB学習し、
100/300/500MB/1GBで評価する。200k-step WSDの途中評価とdecay後評価を区別する。
Testは選定に使用しない。ドメイン各100万raw targetsを目標とし、
NLL総和/countからraw BPBを集計、objective lossを分離する。
260-way分布のentropy/surprisal、0.2-nat calibration bins、閾値近傍0.1-nat bins、
UTF-8位置別統計、checkpoint/精度間境界比較は研究計画に従う。
未実装・未測定の項目を既存BPB評価だけで完了扱いにしない。
