# Entropy LM研究の実行状況

2026-12-08更新。19M/41Mの累積2GB比較は学習・評価とも完了。
[比較と解釈](model_comparison.md)、[全実測結果](../experiments/entropy_lm_2gb_comparison_20261206.json)。
これは単一seed・指定2候補の比較であり、研究全体の完了ではない。

| 範囲 | 状態 |
|---|---|
| 19M / 41Mの2GB比較 | 完了。両方step7640、2,000,261,462有効raw targets。v2評価・推論費用・文書paired CIを保存 |
| 全5候補の1GB比較 | 19M/38M/41M/55Mは学習・4時点v2評価完了。83Mはstep826・216,239,246 raw targetsで中断 |
| 3種ECE-H | Full-distribution / Raw-conditional / Patchingを分離して全体・ドメイン・閾値近傍を実測 |
| データ固定 | 現行29ソース。Phase 1 unique train 1,166,828,134 bytes。追加stageは新規2,225,444,633 bytes |
| データ分離・重複 | 全source/split共通の文書完全一致hash検査。追加stageのheld-out58ファイルは同一hash。fuzzy重複保証ではない |
| 83Mバッチ性能 | 5条件の各20 warmup＋100 steady stepsを完了。品質比較の代用にはしない |
| Exact resume control | 実83M、FP32/eager/deterministic条件の連続16step対9＋7stepで全parameter一致。BF16/compiled全般のbitwise一致を主張しない |
| Phase 2 3/6/13.1072GB・条件付きPhase 3 | 未完了。正式な候補選定は全5候補の1GB評価後 |
| 最終候補の複数seed | 未完了。最低3seedを省略しない |
| 研究計画のArbor A/B/C・非劣性CI | 未完了。関連する後続監査や動作確認を、この比較研究の完了に代用しない |
| Pure compile時間・達成VRAM帯域GB/s | 未測定。NVML memory utilizationを帯域GB/sと扱わない |
| 最終モデル・version・Arbor紐付け | 研究計画の最終選定は未完了 |

既存WSL2環境を再利用。2GB比較はmicro4×accum8、seed4、既存200k-step WSDを維持した。
新snapshotへ移るときだけloaderをresetし、Optimizer/Scheduler/RNGと累積countsを復元した。
2GB比較のrunは `logs/entropy_lm_research/two_gb_runs_20261206/`、
元の1GB runは `logs/entropy_lm_research/phase1_runs_20261205/` に保持する。

再開用の保存位置は [paused_state.md](paused_state.md)、評価規則は [evaluation_protocol.md](evaluation_protocol.md)。
[Phase 1データ監査](../experiments/entropy_lm_data_audit_20261205.json)、
[追加データ監査](../experiments/entropy_lm_stage_data_audit_20261205.json)、
[完了したバッチ測定](../experiments/entropy_lm_batch_complete_20261205.json)、
[exact-resume実測](../experiments/entropy_lm_exact_resume_20261205.json)を根拠として保持する。
旧進捗速報・重複した中断/再開要約はGit管理対象から外した。実データ・checkpoint・生ログはGit管理外で保持する。
