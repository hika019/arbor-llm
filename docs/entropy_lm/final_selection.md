# Entropy LM最終選定

状態: **未選定**（2026-12-05）。

現時点の実測は83Mモデルの学習実行費用の事前検証であり、
5モデルの最低1GB品質比較、追加学習、複数seed検証、Arbor下流比較は未完了。
4×8はeffective batch32の性能測定候補であり、最適batch/LRや最終モデルの決定ではない。

選定には `research_plan.md` の優先順位と非劣性評価を適用する。
確定checkpoint・weight hash・データmanifest・選定/不採用理由は未確定。
既存Arborに紐付いたEntropy LMの差し替えは行っていない。
