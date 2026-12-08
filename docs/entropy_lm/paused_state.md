# Entropy LMの保存済み状態と再開位置

2026-12-08更新。19M/41Mは累積2GB学習・v2評価が完了した。
この文書は保存位置を示すもので、自動再開の指示ではない。

| モデル | 最新の保存状態 | checkpoint参照 |
|---|---|---|
| 19M | 2,000,261,462 raw targets、step7640、評価完了 | `logs/entropy_lm_research/two_gb_runs_20261206/runs/small_19m/latest` |
| 41M | 2,000,261,462 raw targets、step7640、評価完了 | `logs/entropy_lm_research/two_gb_runs_20261206/runs/medium_41m/latest` |
| 38M / 55M | 各1,000,066,592 raw targets、step3820、4時点v2評価完了 | `logs/entropy_lm_research/phase1_runs_20261205/runs/<モデル名>/latest` |
| 83M | 216,239,246 raw targets、step826、2026-12-05に安全停止 | `logs/entropy_lm_research/phase1_runs_20261205/runs/baseline_83m/latest` |

19M/41Mの2GB weight SHAと実測は [2GB比較結果](../experiments/entropy_lm_2gb_comparison_20261206.json)。
元の1GB checkpointと、38M/55Mの曲線・weight SHAは
[1GB実測・83M中断記録](../experiments/entropy_lm_second_pause_20261205.json)に残す。
83M step826のweight SHA256は
`daea3c6096afb78fc38909137dbd15b03b650aea8c062141789bc0cd1af6457b`。

同じデータ段階の中断から再開するときは、同一configと保存済みmodel/Optimizer/Scheduler/RNG/Dataloader/先読みを復元する。
新たなunique snapshotへ移るときはloader resetを明示し、累積raw countとOptimizer/Schedulerを保持する。
既存の200k-step WSDを無断で変更せず、decay済みモデルをstableへ戻さない。
再開前にはcheckpoint/config hash・空き容量を確認し、既存checkpointを世代管理対象外へ保全する。
再開時ソース・コマンドを別sessionへ保存し、中断時間を学習費用に含めない。
`run_entropy_research.py continue` は `paused_by_user` のrunをそのまま再開しない。
`resume-phase1` actionは38M用なので、83Mにはそのまま使わない。

`checkpoints` は `/mnt/wsl-volume/checkpoints` へのリンクで、上記研究runの保存先とは異なる。
リンク先にあった過去の別実験checkpointはユーザーの明示承認後に削除済み。
今回のGit整理では研究checkpoint・データ・生ログを削除しない。
