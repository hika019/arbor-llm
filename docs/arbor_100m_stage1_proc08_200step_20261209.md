# Arbor 100M 段階1　PROC-08 修正版の200 step検証

> **再試行時は [段階1の再試行手順](arbor_100m_stage1_retry_20261209.md) だけを実行してください。** 以下は初回試行の設計記録です。初回は学習開始前に停止しました。

GPT-6.1 Sol は実験 ID `20261209_001` の **PROC-08 修正版を、新規初期化から 200 optimizer steps だけ学習**する。ユーザー確定値は **`entropy_char`、閾値 0.75、修正版 1 run**。本書が旧指示書の段階1と、段階0終了時の「閾値未決定」という記録に優先する。

目的は、Global 各層に勾配が届くか、文書固有の Global 表現が予測に寄与するか、検証 BPB と処理速度がどう推移するかを測ること。実行、記録、完全性検査を担当し、解釈と採否判断は元の分析チャットに委ねる。旧構造 A、再校正、追加 seed、GPT-2 評価、5 GB 本学習は今回の範囲外。

## 1　作業場所と固定入力

同じ PC の WSL2 Ubuntu-26.04、RTX 4090、既存の仮想環境を使う。リポジトリ直下から実行する。

```bash
cd /mnt/d/develop/arbor-llm
source scripts/env.sh
git rev-parse HEAD
git status --short
nvidia-smi
df -h .
R=logs/arbor_100m/20261209_001
cat "$R/HANDOFF.json"
python -m scripts.retry_arbor_calibration "$R"
```

最後のコマンドは読み取り検査。再校正用の `--run` は付けない。42件のファイル照合、8ソース計713,030 ID、検査時の `calibration_records=0` が正常。既知の未追跡 `.venv` と `checkpoint` は WSL リンク。

| 用途 | R からの相対パス | 確認内容 |
|---|---|---|
| 固定文書 D | `00_prepare/attempt_002/data/` | `manifest.json`、`documents.jsonl`、`overlap.json`、`pairs.jsonl`、各ソースの Parquet |
| 有効な校正 C | `00_prepare/attempt_003/` | `integrity.json`、`calibration.jsonl`、`configs/calibration.yaml` |
| 今回の出力 O | `01_proc08/attempt_001/` | 新規作成。既存の試行があれば重複起動を確認し、再実行の明示指示がある場合だけ次の空き番号を使う |

段階0の有効試行、データパス、校正117行、日英26例、8ソースの期待 ID と実入力のハッシュ一致を確認する。閾値0.75の `target_weighted_all` の記録は平均6.64848 bytes/patch、p99は24、最大141、文字内境界0。これらは校正データの参照値で、学習時の合否基準には使わない。旧 `attempt_002/calibration_entropies.pt` は無効。

## 2　実験用設定を作る

必要な補助コードを `R/tools/` に新規作成してよい。設定は `O/configs/train.yaml`、展開後は `O/configs/resolved.yaml` に保存する。`configs/arbor.yaml` を基に C のモデル寸法を反映する。**C の YAML には校正用データ、閾値 0.0、1B 用の run 名、保存間隔 3000 が残る。学習にそのまま渡さない。** 既存の共通実装、既定設定、データ、チェックポイントを保持する。

| 項目 | 実効設定 |
|---|---|
| 新規 run | `run_name: arbor_100m_proc08_fixed_s42`、seed 42。Arbor 本体の resume・init-from なし |
| PROC-08 | `cross_attn_bitnet: false`、`cross_attn_sub_norm: false`、`decoder_cross_attn_norm_kv: false` |
| 境界 | `patching_mode: entropy_char`、`entropy_threshold: 0.75`、`entropy_char_rest: false`、`min_patch_len: 1`、`max_patch_len: null` |
| 凍結モデル | `entropy_lm_config` はリポジトリの `configs/entropy_lm.yaml` の絶対パス。`model.entropy_model_ckpt` は `checkpoints/entropy_lm/step_0000007640` の絶対ディレクトリ。FP32 重み、BF16 autocast、eval、勾配なし |
| Global | 幅768、12層、heads 12、KV heads 4、FFN 2048 |
| Local | 幅256、encoder 1層、decoder 2層、heads 4、KV heads 4、FFN 768、窓512 bytes |
| 接続・埋め込み | cross-attention heads 4、k=2、全 decoder 層に適用。hash n-gram 3〜8 の6表、各12,288行 |
| 系列 | `seq_patches: 512`、`max_bytes: 8192`、`context_length: 8192`、byte buckets [4096, 6144, 8192] |
| 最適化 | AdamW、FP32 moments、stochastic rounding、最大 LR 8e-4、betas [0.9, 0.95]、eps 1e-8、WD 0.1、既定 no_decay 分離、clip 1.0。WSD、warmup 20、decay 開始比 0.8、終了比 1.0 |
| 終了条件 | `optim.total_steps: 200` のみ。`total_bytes`、`total_raw_byte_targets` を除く。micro batch 1、固定 `grad_accum_steps: 8`、`grad_accum_lr_scaling: none`。計1,600 microsteps |
| 演算 | CUDA、BF16、BitNet W1.58/A8、`ternary` + `int8_block`、`global_attn_impl: flex`、torch.compile 有効、`entropy_prefetch_mode: synchronous` |
| 記録 | `logging.log_every_steps: 1`、`checkpoint.dir` は O 配下の `checkpoints/` の絶対パス。`save_every_steps: 100`、`async_save: false`、両時点を保持。validation 有効、sampling と probes は無効 |

41M の `model.safetensors` の SHA-256 は `0b5a045a02190c2cc0f9a2bb45618db876d231214be69213faaa1f0715584756`。実モデルの学習対象 98,824,448、凍結 41,697,024 パラメータを確認する。凍結部は初期・100・200 step で同じキー順、dtype、shape、tensor 内容を用いて比較する。ファイル全体のハッシュと部分 tensor のハッシュを混同しない。

### データ接続

- D の `manifest.json` の順序で、各 `<source>/train.parquet` だけを本体学習に使う。8ソースの `weight_bytes` は順に FineWeb-2 日本語 0.465、Wikipedia 日本語 0.19、青空文庫 0.02、法令 0.005、FineWeb-Edu 0.12、FineWeb 0.05、FineMath 0.06、OpenCoder Web 0.09。固定済みの `text` 列を使い、再取得・再フィルタを行わない。各 source は `max_epochs: 1`、`data.repeat_on_exhaustion: false`、`shuffle_buffer: 0`、document packing、EOS 2、PAD 3、byte offset 4、num_workers 0。
- validation は D の `fineweb2_ja`、`wikipedia_ja`、`fineweb_edu_en`、`finemath_4plus`、`opc_code_web` の各 `validation.parquet` を使う。ローカル Parquet の split 名と data_files のキーを揃え、元の HF 用 skip は 0。検証 micro batch 2、max_batches 64、順序固定、各文書は最大1回。100、200 step の両方で同じ対象を採点する。校正用 Parquet は学習・検証に含めない。
- 学習前に展開済みの入力パス、文書ハッシュ、各 split の件数と byte 数、検証対象5群、各8ペアの所属を検査する。事前確認で消費したイテレータは学習開始時に再生成する。

## 3　実行と測定

必要な観測処理を先に準備する。標準入口は `python -m src.train.train --config "$O/configs/train.yaml"`。O は上記の今回の出力パスに設定する。実験用ラッパーを使う場合も既存の学習処理を呼び出し、実際の起動コマンドを残す。学習は1回だけ開始し、終了と保存を確認してから診断する。診断用 backward で学習状態を更新しない。

| O 配下の出力 | 内容 |
|---|---|
| `run.json`、`commands.sh`、`stdout.log`、`stderr.log` | HEAD、環境、GPU、seed、入出力パスと SHA-256、補助コード、実行コマンド、時刻、終了コード、異常 |
| `steps.jsonl` | 1〜200 の各更新で step、累積入力 bytes、有効 raw targets、train loss、実効 LR、clip 前の勾配 norm、時間、bytes/s、peak VRAM。先読みを除き、消費した入力・ラベル・patch 境界の順序付きハッシュを残す。compile、warmup、保存・検証、定常学習の時間を区別する |
| `validation.jsonl` | 100、200 step の各ドメインで自然対数 NLL 合計、有効 raw byte 数、BPB。全体は総 NLL ÷ (ln 2 × 総対象 byte 数)。ドメイン均等の macro BPB も別に残す |
| `gradients.jsonl` | 両 checkpoint で、各ドメインの先頭固定ペアを使い、通常条件の有効 raw byte 平均損失を backward。ペアごとに勾配をリセットし、clip・更新なし。Global 全12層を個別に、global_norm、global_to_local、patch_proj、decoder cross-attention 各層、decoder 各層、head も測る。step、ドメイン、ペア ID、モジュール、勾配 L2、要素数、RMS、有限性を記録。RMS は L2 ÷ √要素数。勾配なしと数値0を区別する |
| `interventions.jsonl` | 次節の40ペアを両 checkpoint で測定。各ペア・条件・範囲につき1行、計480行 |
| `integrity.json` | 実測した step 数、入力と採点対象の整合性、凍結部の一致、欠損、非有限値、各出力の件数、保存重みの再読込結果。未取得項目は理由付きで明記する |

### 別文書の Global 表現への差し替え

既存の `scripts/diagnose_global_contribution.py` の `unpacked_forward` と `_run_global` 介入を参照する。対象は D の `pairs.jsonl` にある同一ドメイン内の別文書40組。文書 ID で `documents.jsonl` と照合する。既存スクリプトの既定ペア選択、窓128、位置反転は使用しない。

1. 各文書先頭の UTF-8 2049 bytes をそのまま使い、先頭2048 bytes を入力、1 byte ずらした2048 bytes を正解にする。両方の ID に offset 4 を一度だけ加える。独立文書の先頭から境界を算出し、窓512、動的 patch 枠、同一精度で測定する。
2. 通常、Global 出力のゼロ化、ペア内で同じ patch 番号の Global 出力を交換、の3条件。全条件で入力・境界・ラベルを固定する。両文書に存在する共通 patch 範囲に同じマスクを適用し、交換対象外の末尾を全条件から除く。
3. 各条件で全域と入力位置512以降（0始まり）の2範囲を集計。step、ドメイン、ペア ID、両文書 ID、条件、範囲、各 patch 数、共通 patch 数、対象 byte 数、自然対数 NLL 合計、BPB を保存する。対象が0件なら BPB は null とし理由を残す。境界と対象件数が条件間・時点間で同じか検査する。

## 4　終了と引き渡し

200 step 到達後は残りの診断と検査だけを行う。入力不一致、OOM、非有限損失、更新数超過の恐れがあれば学習を止め、原因と最終完了 step を記録する。計測処理だけが失敗した場合は既存 checkpoint から診断を復旧する。復旧のための再学習、構造・閾値・予算の変更は行わない。未完了の測定を成功扱いしない。

`R/HANDOFF.json` は既存の段階0と全試行履歴を残し、一時ファイルから原子的に更新する。`stages["1"]` に修正版単独の実行であること、閾値0.75、試行パス、状態、完了 step、各出力と checkpoint のパス、欠損、停止理由を記録する。`no_threshold_selected` を false にし、上位の状態、完了段階、完了 step、次の判断事項も実績に合わせる。欠損がある場合は部分完了として引き渡す。

作業者の返信は次の5行以内にする。詳細ログと成績の分析は元のチャットで確認する。

```text
20261209_001 / 段階1 / 修正版のみ / 完了・部分完了・失敗
HANDOFF のリポジトリ相対パス
今回の試行パスと最後の完了 step
checkpoint・検証・勾配・介入の件数と欠損
停止理由
```
