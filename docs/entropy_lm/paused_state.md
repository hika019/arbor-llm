# 中断状態と再開位置

## 最新の中断：2026-12-05 23:14 JST

ユーザーの再中断指示により、83Mはaccumulationの残り2 microbatchesを完了し、
step826、216,239,246有効raw-byte targetsでcheckpointをdurable保存して正常終了した。
コントローラーも終了済み。学習・評価を自動再開しない。

- 19M / 38M / 41M / 55M：各1,000,066,592 raw targets、step3820。各4時点のv2評価が完了。
- 83M：1GB未到達、v2評価未実施。100MB milestoneは保存済みで、後で同じ評価器を使う。
- Phase 1は4/5候補完了。Phase 2候補・最終モデルは未選定。
- 52.4288GB、複数seed、Arbor下流A/B/C、最終version確定は未実施。

83Mの再開元：

```text
logs/entropy_lm_research/phase1_runs_20261205/runs/baseline_83m/step_0000000826
weight SHA256: daea3c6096afb78fc38909137dbd15b03b650aea8c062141789bc0cd1af6457b
```

詳細と全4候補の曲線は `../experiments/entropy_lm_second_pause_20261205.json`。
研究checkpoint・固定データ・評価生ログはGit管理外の `logs/entropy_lm_research/` に保持する。
`checkpoints` は `/mnt/wsl-volume/checkpoints` へのリンクで、現在の研究の保存先とは異なる。
そのリンク先にあった過去の別実験checkpointはユーザーの明示承認後に削除済み。

ユーザーが次に再開を指示した後は、83Mを同一config・全状態から復元する。

```bash
source scripts/env.sh
python -m src.train.train \
  --config logs/entropy_lm_research/phase1_runs_20261205/configs/baseline_83m.yaml \
  --resume logs/entropy_lm_research/phase1_runs_20261205/runs/baseline_83m/latest \
  --stop-after-raw-bytes 1000000000
```

再開前にweight SHA、config SHA、空き容量を確認し、中断前checkpointを世代管理対象外へ保全する。
中断前run_manifestと再開時ソース・コマンドを別sessionに保存し、中断時間を実行時間に含めない。
1GB到達と正常保存を確認した後にrun_manifestをtrained状態・最新weight SHA・累積source accountingに更新する。
`run_entropy_research.py continue` はpaused_by_userのままでは拒否する。
既存の `resume-phase1` actionは38M用なので、この83M再開にはそのまま使用しない。
全5候補のv2評価が完了してからPhase 2候補を選ぶ。既存4候補は再学習しない。

## 過去の中断履歴：2026-12-05 15:54 JST

この文書は2026-12-05の中断時点の履歴として保持する。その後の再開指示により、
38Mのstep53から復元を開始した。19Mは再学習せず、追加指示の3種ECE-Hを含むv2評価を
別ファイルに保存する。現在の条件は `evaluation_protocol.md` と `execution_status.md` を参照。

2026-12-05 15:54 JST、ユーザーの「一旦作業中断」に従って学習・評価とコントローラーを停止した。
モデル・optimizer・scheduler・RNG・dataloader状態を保存し、既存成果物は削除していない。

## 保存済み状態

- 19M: 1,000,066,592 raw targets、step3820まで学習。100/300/500MB/1GBの全29ドメイン評価が完了。
- 19M・1GBのValidation: BPB 1.459686、ECE-H 0.013841 nats、閾値近傍ECE-H 0.031899 nats。
- 38M: step53、13,875,162 raw targets。SIGTERM後にaccumulationを完了し、checkpointをdurable保存して正常終了。
- 41M/55M/83M: Phase 1品質本走は未開始。
- 83Mの5バッチ条件各100定常steps、FP32/eager/deterministic実exact-resume controlは完了。
- Phase 1用ユニークtrain約1.167GB、新規の3GB段階用train約2.225GBを保存済み。Testのモデル評価・選定利用は行っていない。

38M checkpoint:

```text
logs/entropy_lm_research/phase1_runs_20261205/runs/medium_38m/step_0000000053
weight SHA256: e6a959b152e2480f75a536608cce89c753ff455e09a7df854d29921da0c726fb
```

詳細は `../experiments/entropy_lm_pause_20261205.json`。
重み、大容量ログ、データ、実行時ソースZIPはGit管理外の `logs/entropy_lm_research/` に保持している。
Gitにはコード、プロトコル、重要な実測要約を保存する。

## ユーザーが再開を指示した後の手順

1. 既存WSL環境、空き容量、他のGPU jobがないこととcheckpoint SHAを確認する。依存を作り直さない。
2. 38Mを同一config・保存済みlatestから再開する。新規runやweights-only初期化にしない。

```bash
source scripts/env.sh
python -m src.train.train \
  --config logs/entropy_lm_research/phase1_runs_20261205/configs/medium_38m.yaml \
  --resume logs/entropy_lm_research/phase1_runs_20261205/runs/medium_38m/latest \
  --stop-after-raw-bytes 1000000000
```

3. 正常終了と1GB raw targets到達を検証し、38Mのrun_manifestをtrained状態・最新weight SHA・source accountingへ更新する。
   `paused_by_user`のままcontinueすると意図的に拒否される。経過時間に中断中の時間を混ぜない。
4. `run_entropy_research.py continue`で保存済み学習をやり直さず評価し、残る候補を順次実行する。
   19Mの評価は、同じソース・データ・weight hashであれば再利用する。
5. 全5候補の1GB評価完了後に、学習曲線・校正・実測費用から追加学習候補を選ぶ。
   Phase 2、必要なPhase 3、最低3 seed、Arbor A/B/C、下流非劣性CI、最終version確定は未完了。

本走BF16/compiledの再開をbitwise同一とは主張しない。実証済みexact controlは別のFP32/eager/deterministic条件。

## 未実施の補助測定

- Fresh cacheのcompiler timer採取: `scripts/profile_entropy_compile.py` を準備済み、未実行。
- 達成VRAM帯域: 既存Linux ncuは次の場所にある。WSLでversionだけ確認済みで、profileは未実施。

```text
/mnt/c/Program Files/NVIDIA Corporation/Nsight Compute 2026.3.1/target/linux-desktop-glibc_2_11_3-x64/ncu
```
