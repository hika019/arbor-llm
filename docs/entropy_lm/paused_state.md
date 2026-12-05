# 中断状態と再開位置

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
