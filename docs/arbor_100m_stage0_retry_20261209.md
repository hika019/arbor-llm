# Arbor 100M 段階0の校正再実行

実験 ID は `20261209_001`。GPT-6.1 Sol 作業者は、修正コミット `d6ebba8` のプログラムで **段階0の校正だけ** を実行する。結果を保存し、完全性を確認したら停止する。閾値選定とデータの解釈は元の分析チャットが担当する。PROC-08 A/B、GPT-2 の測定、本体学習は後続の別依頼とする。

## 使用するデータとプログラム

- Windows の作業場所は `D:\develop\arbor-llm`。同じワークスペースの WSL2 Ubuntu-26.04 と既存の仮想環境を使う。固定データはローカルの `logs/` にあり、Git のチェックアウトだけでは再現できない。
- `logs/arbor_100m/20261209_001/00_prepare/attempt_002/data/` の文書と分割を再利用する。既存の失敗試行と `tools/` は監査用に保持する。旧 `stage0.py`、`stage0_data.py`、`finalize_failure.py` は実行しない。旧 `calibration_entropies.pt` はハッシュ検査だけに使う。
- 新しい入口は `python -m scripts.retry_arbor_calibration`。入力 ID、特殊 ID、UTF-8 文字境界、長さ上限なしの場合の処理は修正済み。作業者によるソース修正、文書再抽出、設定変更は不要。

## 1　事前検査

WSL の Bash で以下を実行する。各コマンドが失敗したら、その時点で停止する。

```bash
cd /mnt/d/develop/arbor-llm
source scripts/env.sh
git merge-base --is-ancestor d6ebba8 HEAD
git rev-parse HEAD
git status --short
nvidia-smi
df -h .
python -m scripts.retry_arbor_calibration logs/arbor_100m/20261209_001
```

最後のコマンドは読み取り検査。出力の `verified_files` が 42、`sources` が 8 件、合計 713,030 ID（本文 712,883 bytes、EOS 147 個）、`calibration_records` が 0 であることを確認する。各ソースの期待 ID の SHA-256 はプログラムが前回の独立監査値と照合する。Git の未追跡表記 `.venv` と `checkpoint` は既知の WSL リンク。

## 2　校正を1回実行

同じ Bash で次のコマンドを **1回だけ** 実行し、終了コードを確認する。正常終了まで待つ。起動時に表示される出力先を控える。

```bash
python -m scripts.retry_arbor_calibration logs/arbor_100m/20261209_001 --run
```

新規出力先は通常 `00_prepare/attempt_003/`。既存試行が増えた場合は次の未使用番号になる。標準出力とエラーは新試行内の `stdout.log` と `stderr.log` に入る。処理中は `HANDOFF.json` に前回の失敗状態が残る。進行状況は新試行のログを確認する。二重起動しない。

## 3　保存結果の確認と報告

実験ルートの `HANDOFF.json` から `stages["0"].valid_attempt_path` を開く。成功時には次を確認する。

- `HANDOFF.json` の `status` は `complete`、`completed_stages` は `[0]`、`missing` は空。旧試行の履歴と `data_path` が残っている。旧試行の `invalid_artifacts` は過去の無効データの記録として保持される。
- 新しい `run.json` と `integrity.json` が `complete`。全 8 ソースで `expected_sha256` と `lane_sha256` が一致し、`optimizer_steps` は 0、`proc08_ab_executed` は false。
- `calibration.jsonl` は 0.0〜3.0 を 0.25 刻みで 13 閾値、各 8 ソースと `target_weighted_all` の計 117 行。`examples.txt` は日英各 13 例、計 26 行。全体の加重 patch 数は小数になり得る。
- `configs/calibration.yaml` の `entropy_threshold: 0.0` は測定範囲の始点。採用値は未決定。

失敗時は新試行のログと終了コードを残し、追加の試行を開始せずに報告する。起動前の失敗で新試行がない場合は失敗コマンドとエラーを報告する。返信は次の5行以内とする。

```text
20261209_001 / 段階0 / 完了または失敗
HANDOFF の相対パス
新試行の相対パス、終了コード
照合結果、測定行数、例文数、欠損またはエラー
段階0で停止、採用閾値は未決定、PROC-08 A/B 未実施
```
