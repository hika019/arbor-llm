# GPT-6.1 Sol 向け　段階1の再試行

実験 `20261209_001` の段階1を担当してください。前回の `attempt_001` は学習開始前に停止しました。今回は **修正版のみ、新規初期化から200 optimizer stepsを1回** 実行します。閾値は `entropy_char 0.75`、seed 42、micro batch 1、勾配累積8です。この文書が前回の実行手順に優先します。

## 実行

WSL2 Ubuntu-26.04 で次のブロックを一度だけ実行してください。実行前に別の学習ジョブが同じ GPU を使用していないことと、チェックポイントを保存する空き容量を確認してください。

```bash
cd /mnt/d/develop/arbor-llm || exit 1
source scripts/env.sh || exit 1
nvidia-smi
df -h .
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=2
python -u -m scripts.run_proc08 --run
```

事前検査、設定生成、学習、100・200 step の保存と検証、両 checkpoint の再読込、勾配測定、Global 介入、完全性検査、引き渡しファイルの更新まで自動です。観測コードの作成・編集、手動の学習起動、旧版 A、再校正、別 seed、後続段階の実行は不要です。指定した処理以外は実行しないでください。

## 進捗と停止

`R=logs/arbor_100m/20261209_001`、`O=$R/01_proc08/attempt_002` です。学習中の出力は端末から `$O/stdout.log` と `$O/stderr.log` に切り替わります。初回コンパイル中や診断中は step が増えません。端末の待機がタイムアウトしても元のプロセスを追跡し、二重起動しないでください。既存試行を削除・上書きしないでください。

- 正常終了時は `$R/HANDOFF.json` と `$O/integrity.json` を確認します。期待件数は steps 200、checkpoint 2、validation 12（5群と全体を各2回）、gradients 200、interventions 480 です。
- 異常終了時は学習をやり直しません。200 step、検証12行、両 checkpoint がそろい、診断だけが失敗した場合に限り、元のプロセスが終了した後、同じ環境で `python -u -m scripts.run_proc08 --diagnose-only` を1回だけ実行できます。これは学習を呼びません。
- それ以外の失敗は停止し、最初の具体的な例外とログの場所を返してください。事前検査で停止した場合は試行ディレクトリや HANDOFF が更新されていなくても、そのまま報告します。記録を手作業で補完しないでください。

## 返信

5行以内で、実験ID・段階・状態、HANDOFF パス、試行パスと最終完了 step、各出力の件数と欠損、停止理由を返してください。分析と次の判断は元のチャットで行います。

## 分析担当者向けの記録仕様

段階0の `attempt_002/data` と `attempt_003` の有効な校正を照合し、固定した学習用8ソースと検証用5群を分離します。学習条件と診断設計の詳細は同じフォルダの `arbor_100m_stage1_proc08_200step_20261209.md` にあります。学習は FlexAttention、独立した診断は動的な patch 数に対応するため SDPA と BF16 autocast を使用します。診断時の勾配は更新・clip なしの通常条件で測定します。

`steps.jsonl` のハッシュは各更新で消費した8 microbatchを順に連結し、入力・ラベル・境界ごとに記録します。時間は同期と観測の負荷を含みます。Dynamo のコンパイル時間はその内数です。保存・検証時間は `validation.jsonl` の mean 行に分けて記録します。mean の BPB は全対象 byte で重み付けし、macro_bpb は5群の単純平均です。
