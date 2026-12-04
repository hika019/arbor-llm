# 開発レビュー対応記録（2026-12-04）

## 対象と方針

- Baseline: `c5f475e4b7f779c21fe9b5f1f0625a2269ea711e`、branch `main`。
- `53226ae` は PR #1 の merge に含まれる。開始時 `git status --short` は空。
- AGENTS.md / CLAUDE.md は workspace 内と直上に見つからず。README と既存テストを確認。
- GitHub connector の `repo:hika019/arbor-llm is:issue` 検索結果は空。取得範囲内で対応する既存 Issue 番号は確認できない。起票・push は実施していない。
- 対象: Single GPU / attention-only の学習開始と PyTorch 推論参照。SFT、multi-GPU、hybrid cached decode、native CUDA runtime は完成扱いにしない。
- 既定 `configs/arbor.yaml`: entropy、threshold=2.0、min=1、max=null、512 patches、8192 bytes。既定 Entropy LM は83M、window512、FP32 parameter / BF16 compute。
- Entropy LM は条件付き next-byte 分布を学習し、境界から抽象化・動的計算配分を得る。patch長の分散の大小は目的関数にしない。threshold・min/max・予算ガードを変更していない。

## TRAIN-01 Entropy LM の重み検証

- Status: implemented（旧checkpointのメタデータ制約は下記）。
- 根拠: `src/model/arbor.py:build_arbor` は欠落時に警告して継続していた。新規runの欠落テスト4件が修正前に失敗。
- Changes: entropy / entropy_char で path 未指定・ファイル欠落をモデル構築前に拒否。破損、key/shape不一致は strict load で拒否。語彙サイズを照合する。
- `config.yaml` 同梱時は `arch=byte_lm`、window、RoPE、FFN、SubLN、量子化、head構成などの演算設定と byte_offset / EOS / PAD 規約を照合する。max_bytes はRoPE buffer容量として比較対象から除外し、gradient_checkpointingも演算意味論を変えないため除外。
- Resume / init-from / generate / eval / HF復元では `load_entropy_weights=False` で外部ByteLMを読まず、本体 state dict の strict load を用いる。外部ファイルが破損していても同梱重みの復元を妨げない。
- 実際に復元・dtype変換された entropy state の SHA256、演算dtype、境界設定、context policy、物理上限を checkpoint meta の `extra.run.entropy_patching` に保存する。
- Tests: 正常・欠落・破損・shape/key不一致・意味論不一致・同梱stateのstrict復元・static・hashの再現性。
- Remaining: `config.yaml` のない旧ByteLMは key/shape/vocab の照合のみ。学習済みかどうかは数値から保証できない。変更可能な外部ファイルの出所証明までは行わない。resume/init-fromは共通builderとstrict復元の単体検証であり、本走optimizerを含むGPU E2Eは未実施。

## TRAIN-03 Single GPU の実行制約

- Status: implemented。
- 根拠: train/dataにDDP、勾配同期、rank別shardingがなく、torchrunのprocess groupだけ初期化できた。
- Changes: WORLD_SIZE>1、または既存 process group が複数rankなら明示エラー。process group初期化前に止める。
- Tests: 複数rank環境を与え、init_process_groupへ到達しないことを確認。既存のpick_device/local_rankテストも維持。
- Remaining: multi-GPU対応自体は未実装。autotuneの分散補助を学習のDDP対応と混同しない。

## TRAIN-04 Patching context 契約

- Status: confirmed（差は明示、全面統一は deferred）。
- Evidence: `PatchPacker._entropy` / `ByteLMStream` は source laneごとにKVと位置を継続し、EOSでもByteLM履歴を消さない。`ArborModel.compute_patch_starts` は入力行頭から計算する。
- 同じ論理履歴なら既存 `test_bytelm_stream_matches_whole_stream` で chunk64/128 の境界一致を検証している。未上限patch、長いpatch、packer state roundtripも既存テストで検証する。
- packed `patch_starts` は authoritative として forwardへ渡す。学習系列の行頭をByteLMの論理文脈開始と誤認しない。raw promptは新たな論理文脈として開始する。
- EOSはArborのlocal/global/hashの文書分離を開始するが、ByteLMには観測tokenとして渡す。EOS後にByteLMまでresetする変更は今回行わない。
- Remaining: source lane全体と切り出した評価行は同一条件ではない。学習・評価・生成の完全統一、JA/EN/codeの境界差率・BPB比較、BF16閾値近傍の不一致率は未測定。

## INFER-03 EOSとincremental状態

- Status: confirmed → implemented（EOS修正と参照テスト。context上限まで含めた全契約の完成ではない）。
- 根拠: generatorはEOSでpatchを切るが、前文書のencoder/decoder/global KVとhash履歴を参照した。追加した6条件のテストすべてが修正前に失敗。
- Changes: EOS次byteでlocal KV・open patch集約・hash参照区間を分離。Globalはfull forwardのマスクに合わせ、絶対位置0の共有BOS KVだけ保持する。
- 注意: full global maskは「位置0のBOSは常に可視、右shiftした新文書BOSのkeyは以後不可視」という契約。単に新文書BOSを位置0に作り直すと、次patch以降のRoPE相対位置が変わる。cached側も元のBOSと絶対patch位置を保持し、新文書BOS queryは元のBOSのみを見る。
- ByteLM KV・entropy_char履歴はfull境界計算と同じ連続履歴を維持する。
- Tests: static / entropy / entropy_char、local window full / 1、Global2層、BOS、連続EOS、UTF-8 byte途中、全prompt分割位置。FP32 logits の atol=2e-5, rtol=1e-5。境界規則は変更しない。
- Remaining: hybrid SSDは既存の明示unsupported。context上限時のfull/cached差はINFER-06に残る。cacheの既定化・parallel prefill・GPU性能改善は行っていない。

## INFER-05 trim のedge case

- Status: implemented（trim修正のみ。cache再設計は deferred）。
- 根拠: `-0` slicingでtrim(0)後もKVが残り、window=1のincremental計算が全履歴を参照できた。
- Changes: trim(0)でK/Vを空にし、負数を拒否。通常appendの挙動は維持。
- Tests: clear→append、および上記window=1でのfull/cached parity。
- Remaining: torch.cat append / ring / paged cache / native GQA の性能測定と実装は未実施。

## 他のIssueの照合・次の作業

以下のIDはいずれも今回対応するGitHub Issue番号を確認できていない。性能項目は候補の存在を確認した状態であり、性能問題を実測確定した意味ではない。

| ID | Status | 根拠・次の作業 |
|---|---|---|
| TRAIN-02 | confirmed / deferred | Arbor学習はdocument以外を明示拒否し、SFT configは通らない。assistant-only labelsとturn/document EOSを別搬送する設計が必要。silentにSFTを実行しない既存制約を維持。 |
| TRAIN-05 | confirmed / deferred | packer/prefetch stateとlocal resumeテストは既存。HF shuffle厳密復元は未保証、revision=main。immutable shardと実streamで中断比較が必要。 |
| TRAIN-06 | confirmed / deferred | evaluate_validationはEOS等を含むvalid label数で割る。raw-byte BPBとobjectiveの分離を次の学習評価修正にする。現行bpbを新定義のraw-byte指標として扱わない。 |
| TRAIN-07 | needs benchmark | forward_segmentsのFP32 einsum/gather/scatter。GPU peak memory/時間を先に測る。 |
| TRAIN-08 | needs benchmark | byte bucket / fixed patch axisは既存。padding・compile・valid bytesを測る。 |
| TRAIN-09 | needs benchmark | streaming/prefetchは既存。ByteLMと本体の競合を実測する。 |
| TRAIN-10 | needs benchmark | hash table/optimizer容量と時間を実測する。品質比較前に削減しない。 |
| INFER-01 | confirmed / deferred | SSD generatorはNotImplementedError。native scan/recurrence/conv state parityから実装。 |
| INFER-02 | confirmed / deferred | HF forwardのattention_maskは未使用。mask対応か明示拒否の別変更が必要。 |
| INFER-04 | confirmed / deferred | prefillはpushループ。今回の任意prompt分割テストをparallel実装の参照に使う。 |
| INFER-06 | confirmed / deferred | cachedはmax_bytesで半分をrecompute。full生成のcontextと一致しない。新native APIではerror/window/recomputeを明示的に分ける。 |
| INFER-07 | needs benchmark | dequant cacheと元weightの常駐。exporter/loaderの量子化parityを先に確定する。 |
| INFER-08 | needs benchmark | byteごとのcross K/V再計算が候補。patch更新時cacheをprofilerで比較する。 |
| INFER-09 | needs benchmark | float(entropy)とCPU sampling等。不要なsyncを実測する。 |
| INFER-10 | deferred | 通常decode/SSD state/rollbackの正当性が前提。 |
| INFER-11 | deferred | request state分離とnative weight/cacheが前提。 |
| RESEARCH-01 | deferred | token/BLT × BF16/BitNetの同一条件比較。未実証。 |
| RESEARCH-02 | needs benchmark | サイズ比較config生成とparameter数確認を実装。品質・性能の学習runは未実施。 |
| RESEARCH-03 | needs benchmark | local_bitnet=falseは既存。新しい線形層を再実装しない。 |
| RESEARCH-04 | needs benchmark | hybrid/window/GQAは既存configで比較。推論SSD stateは別途必要。 |
| RESEARCH-05 | needs benchmark | hash/cross-attention/poolingの品質・費用比較。 |
| RESEARCH-06 | needs benchmark | 既存mode間のBPBと費用比較。文字内境界・長さ分散だけで優劣を判定しない。 |
| RESEARCH-07 | deferred | 別の研究変数。現entropyを置換しない。 |

## Entropy LM比較計画と再現コマンド

`scripts/make_entropy_size_configs.py` は既存83M設定をdeep copyし、run/checkpointを分離した5候補を生成する。既存出力の上書きは拒否。data、seed、window512、精度、optimizer、学習量は共通。既存83Mのファイル・重みは変更しない。

| 候補 | Meta deviceで数えたparams | BF16 weightのみ MB |
|---|---:|---:|
| small_19m | 19,147,264 | 38.295 |
| medium_38m | 38,027,776 | 76.056 |
| medium_41m | 41,697,024 | 83.394 |
| large_55m | 55,462,656 | 110.925 |
| baseline_83m | 82,993,920 | 165.988 |

```bash
python scripts/make_entropy_size_configs.py --output-dir logs/entropy_sizes
# GPU機で実行する性能baseline（学習品質のpilotとは別）:
python -m src.train.train --config logs/entropy_sizes/baseline_83m.yaml --benchmark-steps 120
python -m src.train.train --config logs/entropy_sizes/medium_38m.yaml --benchmark-steps 120
# 同一checkpointに対する観測統計。分布の均一化には使わない:
python scripts/show_entropy_threshold_stats.py --config configs/arbor.yaml --checkpoint checkpoints/entropy_lm/latest --thresholds 2.0
```

品質pilot前に全候補のdata revisionを同じimmutable revisionにpinする。学習データ量、held-out、seed、precisionを揃え、短いpilotの総stepsとschedulerも同時に揃える。上記benchmarkはcheckpointもvalidationも保存しないため品質比較には使用しない。コーパス全体の予算校正は同じthresholdの比較と別実験にする。

記録項目: ByteLM NLL/BPB、校正、境界差、ドメイン別記述統計、本体BPB/下流品質、processed/valid bytes、device time/wall time、VRAM、warmupと測定区間、反復とばらつき。patch長分散を選定指標にしない。frozen本体へのByteLM交換だけで学習後品質の同等性を主張しない。

## Native推論エンジンの最小実装単位

1. 参照は `ArborModel.forward` と修正済み `ArborByteGenerator`。対象モデルはまずattention-only、batch=1、FP32の小型モデル。byte位置とpatch位置を独立に保持する。
2. APIは reset / prefill(nonempty bytes) / push(token) → next-byte logits とし、空入力は明示エラー。open patchをprefillの末尾だけで確定しない。EOSは上記参照契約を維持。
3. context上限は最初は明示errorとし、暗黙のevictionを導入しない。window/truncationは別policyとする。現Python generatorの半分rebuildとは区別する。
4. 最小parity matrixは全patch境界、1 byte / long patch、全prompt分割、EOS、UTF-8途中、window=1/full、quantization parity。次にparallel prefill、ring/paged cache、SSD scan/recurrenceを一単位ずつ検証する。
5. packed exporter/loader/kernelは同じquantizerとscale契約で検証してからdecodeへ導入。speculationとbatchingは最後。

native C++/CUDAの雛形や未使用の抽象クラスは今回作っていない。PyTorch参照の数学的整合性を先に検証した段階であり、native engineの完成・速度改善は主張しない。

## 検証環境と結果

- Windows、Python3.13.16、PyTorch2.15.0+cpu、pytest9.2.0。既存Linux用 `.venv` は変更せず、workspace内 `.venv-review` を使用。
- CUDAは利用不可。4090 / PRO6000 / DGX Sparkの実測、GPU E2E、本体品質の学習比較は未実施。
- 修正前: 初回14回帰ケースで9失敗、5成功。EOS追加6条件は全失敗。
- 修正後: 下記の関連テストは **302 passed, 10 skipped**。`git diff --check` と変更Pythonのcompile確認も成功。

```powershell
.\.venv-review\Scripts\python.exe -m pytest tests/test_review_regressions.py tests/test_arbor.py tests/test_patch_packer.py tests/test_generate.py tests/test_train.py -q --disable-warnings --ignore=checkpoints --ignore=.venv --ignore=.venv-review
git diff --check
```

`--ignore=checkpoints` は、このcheckoutにあるLinux向けリンクをWindowsのpytestがstatできないため必要。GPU専用テストはskipされる。
