# Entropy LM：19Mと41Mの2GB比較

2026-12-08更新。両モデルの累積2GB学習・v2評価は完了した。
予測品質は41M、校正と学習・batch推論費用は19Mが良い結果だった。
研究計画に定めた複数seed・Arbor下流評価を満たした最終選定を、この比較だけでは行わない。

## 比較条件

両モデルともstep3820の1GB checkpointからOptimizer・Scheduler・RNG・累積counterを復元した。
新規の固定データ段階へ移ったため、Dataloaderと先読みだけをresetした。同一データのexact replayではない。
micro batch4×accumulation8、effective batch32、context8192、seed4、FP32 parameters/BF16 compute、
200k-step WSDを共通とし、LRをrebaseしていない。
両モデルともstep7640、2,000,261,462有効raw targetsで終了した。
同じ29ドメイン・32,326,261 raw targets（Fullは特殊tokenを含め32,348,793 targets）で評価した。
実行時ソース・config・weight hashは各runに保存されている。後日のコード修正を遡及適用した結果ではない。

[実測結果・校正bin・paired CI・費用・source accounting](../experiments/entropy_lm_2gb_comparison_20261206.json)

## 予測品質と費用

| 指標 | 19M | 41M |
|---|---:|---:|
| Parameters | 19,147,264 | 41,697,024 |
| 1GB raw BPB | 1.459686 | 1.399140 |
| 2GB raw BPB | 1.392615 | 1.329116 |
| 1GB→2GBのBPB改善 | 0.067070 | 0.070024 |
| 追加1GBの学習時間（評価を除く） | 1,604.86秒 | 2,838.92秒 |
| Frozen forward batch4 raw bytes/s | 1,117,778 | 699,980 |
| Cached decode平均 | 10.024ms | 10.073ms |

41M−19MのBPB差は−0.063500、文書paired bootstrapの95%区間は
[−0.064701, −0.062315]（22,528文書、2,000反復、bootstrap seed19）。
この区間は評価文書のサンプリング変動を表し、学習seedの変動を含まない。
追加学習の95%区間は19Mが[−0.069909, −0.064282]、41Mが[−0.072733, −0.067390] BPB。

19Mは追加学習が約1.77倍速く、batch4 frozen forwardが約1.60倍高速だった。
推論は既存Python/eager/KV参照経路のGPU実測であり、専用最適化エンジンの上限性能ではない。
1byte decodeは今回の測定ではほぼ同じ。平均値だけから厳密な同等性を証明したとは扱わない。

## 校正

値は全体／閾値近傍、単位はnats。旧Patching診断値の意味は維持した。

| ECE-H | 19M | 41M |
|---|---:|---:|
| Full-distribution | 0.006910 / 0.004530 | 0.013248 / 0.015802 |
| Raw-conditional | 0.006127 / 0.004476 | 0.012595 / 0.015884 |
| Patching | 0.005669 / 0.003986 | 0.012043 / 0.014976 |

両モデルとも全体・閾値近傍は暫定目標0.1以内。
ドメイン別最大ECE-Hは19MがFull/Raw/Patchingで0.099132/0.098634/0.098427、
41Mが0.103111/0.092078/0.091128で、暫定目標0.2以内。
3指標とも全29ドメインで閾値近傍binのサンプル不足はなかった。
校正では19Mが良好だったが、校正だけで予測分布の正しさや下流品質を保証しない。

## 判断と残作業

品質・費用のトレードオフがあるため、両モデルを追加検証の対象として残す。
41MのBPB改善がArbor全体の品質・総計算費用に見合うかは下流比較で確認する。
これはユーザー指定の2候補比較であり、全5候補のPhase 2選定ではない。
[1GB時点の4モデルの曲線・weight hash](../experiments/entropy_lm_second_pause_20261205.json)は実測根拠として保持する。
83Mは1GB未到達。正式なPhase 2選定、複数seed、Arbor A/B/Cと下流非劣性CI、最終version確定は未完了。
