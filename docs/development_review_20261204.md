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

---

## 追加対応: TRAIN-04〜07 / INFER-02・04〜06

ユーザー指定の追加範囲を `fd07bc0` から新規branch
`codex/review-training-inference-contracts` で実装。上の状況表は初回対応時点の記録で、
今回の対象8項目については以下が最新。境界threshold・min/max・patch予算の規則を均一化していない。

### TRAIN-04: Patching context

- Status: implemented（学習済みcheckpointの大規模品質評価は未実施）。
- 学習・validation・standalone評価は同じ `PatchPacker` / `ByteLMStream` のsource-lane連続文脈を使用する。standalone評価の従来のraw-row forwardを置き換え、held-out `validation.domains` を必須にした。
- Packerのstateにcontext/boundary契約、EOS/PAD、物理上限、flush状態を保存し、契約が違うstateの復元を拒否。CPU上のKV/tailを含めsnapshotと復元先のtensorをcloneする。
- source laneの開始だけがByteLMのreset。EOSはArborのdocument境界であり、ByteLMの履歴を消さない。packing行は論理文脈の開始ではなく、渡された `patch_starts` をそのまま使う。
- 推論はrequest/promptの開始を論理文脈開始にする。parallel prefill、push、任意prompt分割が同じ境界・logitsを持つ。上限超過のrecomputeは別context policyであり、無制限文脈と同等とは称さない。
- `scripts/audit_entropy_context.py` を追加。CPUの決定論的小型fixture、JA/EN/code、chunk1/7/32/64で境界不一致率は全て0。entropy最大誤差は3.34e-6以下。意図的な途中restartではentropyが最大0.00021〜0.00025変化した。このfixtureのthresholdではrestartの境界差は0であり、「境界が必ず変わる」とは主張しない。
- fixtureのraw-byte BPB: JA 8.06288、EN 8.03487、code 8.07267。未学習の小型fixtureによる意味論確認であり、83M本体の品質比較ではない。閾値近傍位置数もJSONに出す。BF16での境界不一致率は実機で追加測定が必要。

### TRAIN-05: exact / best-effort resume

- Status: implemented（保証範囲を限定して明示）。
- `data.resume_mode: exact` を追加。num_workers=0、HFは全sourceの40桁commit revision、local `file:` は内容SHA256、設定・除外hash集合が一致することを要求する。SFT、fingerprintされない外部 `data_files` / prepare、worker prefetch、legacy checkpointをexactとして扱わずエラーにする。
- exactでは `StatefulShuffle` がupstream cursor、全shuffle buffer、RNG、epoch、exhaustedを保存する。メモリは設定buffer内に限定し全コーパスを展開しない。未保存のfirst-row並列先読みもexactでは停止する。
- 既定best_effortは既存HF shuffleを維持し、学習データ順序を勝手に変更しない。新規state/run metaにresume modeを明示する。旧HF bufferを厳密復元できるとは称さない。
- localの連続chunk読み出しでlookahead byteを飛ばさないよう修正。mmapはWindowsでも使えるACCESS_READにした。
- 実HF IterableDataset + shuffle + document packingの中断復元で次8 batchのinputs/labelsが完全一致。
- 小型Arbor + local immutable bytes + ByteLM KV + packer + AdamW + scheduler + RNGのserialize/restartで次3 batchのbytes/labels/patch starts、LR、最終モデルtensorが完全一致。
- 既存checkpoint公開テストはWindowsでは元からfsyncに非対応。保存契約を弱める変更は残さず、使い捨てLinuxコンテナで既存11テストの成功を確認した。Windowsでのcheckpoint公開を新たに保証する変更ではない。

### TRAIN-06: 評価指標

- Status: implemented（新規の下流品質実験は未実施）。
- 共通 `src/eval/metrics.py`: raw-byte target ID 4..259だけのNLL/count/BPBと、EOS等を含むobjective NLL/count/bits-per-targetを分離する。-100は両方から除外。objectiveのmaskは渡されたlabelsを尊重し、packer/HF adapterがpaddingをmaskする。
- `evaluate_validation` はdomain別とbyte数による重み付きaggregateを報告。従来名 `domain_bpb` / `mean_bpb` はraw-byte BPBのaliasとなる。旧objectiveは `domain_objective_bpb` / `mean_objective_bpb` で読める。
- 文書内context距離0–127 / 128–511 / 512+、patch内位置first4 / restのraw-byte NLL/count/BPBも出す。下流評価は既存 `run_downstream` を維持。
- checkpointのbest metricを `validation_raw_byte_bpb_v1` としてversion化。旧objective BPBのbest値をresume時にraw-byte BPBと比較せずresetする。
- standalone評価はtraining streamをheld-outと称さない。validation domainでtrainingと同じpacking経路を使う。byte_perplexityもraw-byte分母に統一し、空の評価はエラー、例外時もmodelのtrain/eval状態を戻す。
- 手計算fixture: uniform260-way distributionのraw-byte BPB = log2(260)。EOS/PAD/-100の分母、domain count、context/patch strataを検証。既存のheld-out hash除外テストも成功。

### TRAIN-07: Cross Attention

- Status: implemented / needs benchmark on target GPUs。
- 変更前にCPU baselineを取得。既存のreference実装を保持し、latent queryごとにsegmented softmax/reductionする `model.cross_attn_impl: chunked` を追加。FP32 weighted-value中間の次元からkを除き、patch長に上限を設けない。既定は `reference` のまま。
- 1 byte / 170 byte patch / empty PADを含むforward、input gradient、全parameter gradientのparityを検証。実モデルのencoder呼び出しとHF configにも接続した。
- CPU、FP32、threads=1、B2/T8192/K512/k2/d768/H12、warmup3、測定5回、forward+backward: reference中央値1684.03ms（1648.58–1709.32）、chunked1521.07ms（1510.86–1537.14）。
- profilerの正のself allocation総量はreference 1,896,530,984 bytes、chunked 1,913,848,876 bytesで増えた。これはpeak RSSではない。GPU peak VRAMは未測定。CPUの約9.7%短縮からCUDAでの優位性や学習メモリ削減を断定せず、GPUの既定設定は変更しない。
- `scripts/bench_cross_attention.py` はCUDA peak allocation、各測定時間、dtype、shapeをJSONに出せる。

### INFER-02: HF attention_mask

- Status: implemented。
- left/right edge paddingをrowごとに除去し、単独入力と同じbyte/patch位置・entropy contextでforward。元の配置へlogitsを戻す。
- label lossはHFのnext-token shiftを維持し、targetと直前位置が両方validの箇所だけを学習する。全PADのlossは微分可能な0。
- maskはshape一致・0/1を要求。途中のholesは明示unsupported。generation準備でもmaskを落とさず渡す。
- 単独/padded/batch、left/right、all-pad backward、holes拒否をテスト。ByteTokenizerの特殊token自動挿入も明示的に無効化し、transformersの版によって未定義CLS/SEPが混ざる問題を修正。

### INFER-04: Parallel prefill

- Status: implemented（PyTorch参照エンジン。native CUDAエンジンではない）。
- byteごとのpushループを除去。ByteLM、Local Encoder、segmented aggregation、Global、Local Decoderを各層でまとめてforwardし、KVと末尾open patchの全encoder層出力を残す。
- document/windowを適用してKVをseedし、absolute byte/patch位置と共有BOS anchorを保持する。entropy_charの直前文字Hとrest headも復元する。
- 任意prompt分割、EOS、UTF-8途中、BitNet on/off、local window1/5/full、encoder/decoder複数層、k2、char rest、prefill後のpushで逐次/fullとのparity。
- CPU小型モデル（global64×2、local32×1/1、static16、FP32、256 bytes、構築時間除外、warmup1、測定5）: sequential中央値395.95ms、parallel5.33ms。BF16の別測定3回: 437.26ms / 24.43ms。1BモデルやGPUの速度倍率とは区別する。
- 複数回のprefill呼び出しではlogical prefixをまとめて再計算する。これは正しいchunked APIだが、streaming prefillの全chunkを追加分だけで処理する最適化は残る。通常pushは履歴をreplayしない。

### INFER-05: KV cache

- Status: implemented（preallocated / fixed-window ring）。
- unbounded層はrequestのmax_context+1容量を先に確保し、appendで履歴全体をcat/copy/reallocしない。明示capacity超過はエラー。容量未指定の単体cacheだけ幾何級数で拡張する。
- window層はmirrored ring。各appendで新KVを2箇所へ書き、wrap後も連続viewをSDPAへ渡す。保持履歴の毎byte移動を避け、window=1 / trim(0)も扱う。windowのない層へ任意evictionを入れない。
- KVはnative KV-head数で保存。cached/dense prefillはSDPA native GQAに渡し、明示repeatを除去。未計測のcompiled training dense/window pathは維持する。
- pointer安定、15回wrap、capacity、trim、full/prefill/decode parityをテスト。mirrored ringは最大2Wのstorageを使う。paged cacheは今回のsingle-request参照エンジンには追加していない。

### INFER-06: Context policy

- Status: implemented。
- generator APIに `max_context` と `context_policy=error|recompute`。暗黙の「半分だけ残してrebuild」を廃止。
- errorは変更前に上限超過を拒否。recomputeは次byteを含む末尾max_context全体でboundary/local/global/entropyを再計算する。cache有無で同じ窓、同じ位置の再開始を用いる。
- generation API/CLIにもpolicyを公開。APIの未指定contextはmodel.max_bytes。明示的にmodel上限を超えた値は拒否する。generatorの既定はerror、生成CLIの既定は明示されたrecompute。
- static/entropy/entropy_charで、長いpromptと上限越えのgreedy生成がcache有無で一致。windowはモデル固有のattention window、recomputeはprefix切り捨てとして区別する。
- SSD cached decodeは引き続き明示unsupportedであり、SSD stateの任意evictionは追加しない。上限後は毎byteの全window再計算となるためlatency spike/コストは残る。

### 検証コマンドと制約

Windows: Python3.13.16 / torch2.15.0+cpu / datasets4.8.5 / transformers5.0.0 /
huggingface_hub1.17.0。CUDA機は今回利用していない。新規scriptは実checkpointを指定して
同じ監査を再実行できる。既存83Mを交換・再学習した結果は含まない。

```powershell
$env:HF_DATASETS_CACHE='D:\develop\arbor-llm\logs\hf_test_cache'
.\.venv-review\Scripts\python.exe -m pytest tests/test_review_contracts.py tests/test_review_regressions.py tests/test_arbor.py tests/test_train.py tests/test_generate.py tests/test_byte_dataset.py tests/test_patch_packer.py tests/test_eval_split.py tests/test_hf_tokenizer.py -q --ignore=checkpoints --ignore=.venv --ignore=.venv-review
python scripts/audit_entropy_context.py --tiny --threshold 5.555 --output logs/entropy_context_audit.json
python scripts/audit_entropy_context.py --checkpoint checkpoints/entropy_lm/latest --threshold 2.0 --output logs/entropy_context_trained.json
python scripts/bench_prefill.py --device cpu --bytes 256 --output logs/prefill_review.json
python scripts/bench_cross_attention.py --bytes 8192 --hidden 768 --heads 12 --patches 512 --repeats 5 --output logs/cross_attention_8k.json
# 4090 / PRO6000 / DGX Sparkの各実機で別々に測定:
python scripts/bench_cross_attention.py --device cuda --dtype bf16 --bytes 8192 --hidden 768 --heads 12 --patches 512 --repeats 20 --output logs/cross_attention_cuda.json
```

Windowsの関連テストは361件成功・10件skip。Linuxのcheckpoint公開テストは11件成功。
ruffとPythonコンパイルも確認。checkpoint.pyのWindows対応試作は残していない。

## GPU追加検証の環境（2026-12-04）

- 実機: NVIDIA GeForce RTX 4090、driver617.42、capability8.9。
- 本走用 `.python/py313` のPython3.13.15 / PyTorch2.14.0+cu130 / CUDA13.0を、GPU対応Linuxコンテナから読み取り専用で再利用した。CPU専用の `.venv-review` とは別環境。
- 既存環境にnvcc13.0.88とNVVM/CRT13.4.59が混在しており、初回extension buildでPTX9.4対assembler9.0、続いてCUDA launch stub/headerの不一致を再現した。GPU演算自体は成功していた。
- `scripts/run_gpu_review.py --isolated-cuda13` はNVCC/NVVM/CRT13.0.88、runtime13.0.96、CCCL13.0.85だけを `logs/gpu_review/toolkit13.0` に分離する。既存の学習用環境を直接書き換えない。
- 再発防止としてrequirements.txtにNVVM/CRTの13.0系列制約を追加。nvccの間接依存が無制約のため、nvccだけpinしても13.4系列が選ばれていた。
- 計測はB2/T8192/K512/k2/d768/H12のCross Attention forward/backward、FP32/BF16、eager/compiledを分ける。prefillは先述の小型モデル。GPU試験は `tests/test_gpu_review.py` を追加し、FP32/BF16・window・EOS・open patch・context再計算・gradient parityを実機で確認する。
- JSON / JUnit XML / ビルドcacheは `logs/gpu_review/`。環境とmodel/dataコードSHA256は `environment.json` に保存する。

### GPU実測

同じ4090、BF16、warmupとcompileを測定区間から除外。Cross Attentionはforward+backward、
prefillは小型モデルのprompt処理だけ（request構築は除外）。値はwall time中央値。

| GPU case | reference / sequential | chunked / parallel | peak allocated |
|---|---:|---:|---|
| Cross Attention eager BF16、30反復 | 6.069ms | 8.980ms | 564.0 → 543.9 MiB |
| Cross Attention compiled BF16、30反復 | 3.953ms | 3.550ms | 292.6 → 253.6 MiB |
| Cross Attention eager FP32、20反復 | 7.897ms | 8.495ms | 626.4 → 534.6 MiB |
| Prefill BF16、256 bytes、10反復 | 831.17ms | 9.82ms | 8.51 → 8.77 MiB |
| Prefill BF16、1024 bytes、5反復 | 3490.64ms | 11.17ms | 8.83 → 10.21 MiB |

compiled BF16のCUDA event中央値は3.729 → 3.388ms。候補はeagerで遅くcompiledで速いため、
既定referenceは維持する。compiledでのpeak allocated低下は約13.3%。デスクトップ兼用GPUの
wall timeには外れ値があり、raw JSONにmin/maxとevent中央値も保存している。
prefillの大きい倍率は毎byteのPython/kernel launchを除去した小型参照モデルでの結果であり、
1B本体の学習throughputや実checkpointの品質改善を意味しない。

境界判定kernelは未使用のCUDAContext（cuSPARSE/cuBLAS依存）とpybind headerをCUDA側から
除去し、ATen Tensorとc10のstream/guardだけを使用するようにした。kernel本体・境界規則・
stream選択の意味論は維持。pip runtime wheelのlink名は検証用toolkit内に補った。

その後、ユーザーの承認により本走 `.python/py313` のNVVM13.4.59を13.0.88へ置換。
同じ不整合を起こすCRT13.4.59も13.0.88へ揃えた。分離環境だけで回避した状態から、
既存環境のcompiler構成も修正した。再インストール時の再発をrequirementsの制約で防ぐ。

GPU有効のLinux実行で **418 passed、skipなし**（283.36秒）。新規GPU parityに加え、
既存のCUDA boundary、flex/compile、gradient accumulation、prefetch、packer、checkpoint
テストを含む。警告24件はTritonのPython3.15向けAST deprecationで、テスト失敗はなかった。
JUnitは `logs/gpu_review/pytest.xml`、実行結果は `tests.json`。
置換後の本走環境でもnvcc/NVVM/CRT13.0.88・runtime13.0.96、torch2.14.0+cu130、
RTX4090上のmatmul成功を再確認した。

追加のBF16閾値近傍監査（未学習fixture、threshold5.555）では、JAのchunk1/7で境界差
1.37%、chunk32/64およびEN/codeの全chunkで0%。entropy最大誤差は2.87e-5以下。
これは主設定threshold2.0の学習済み83Mでの不一致率ではない。数値許容差内でも離散境界が
変わり得ることを確認したため、BF16でのbitwiseなchunk境界一致は保証しない。
精度・canonical scoring chunkを固定する厳密な境界再現性は引き続き課題であり、
分散を抑えたり境界を強制一致させたりして隠していない。
JA/EN/codeのfixture raw-byte BPBは8.06283 / 8.03476 / 8.07269。
詳細は `logs/gpu_review/entropy_context_cuda_bf16.json`。

## 継続対応: C++23/CUDA推論エンジンの段階導入（基準 `1e9d3f1`）

対象branchは `codex/review-training-inference-contracts`、開始HEADは
`1e9d3f11743a4287551286a37e1b764952e8c5a3`。開始時working treeはclean。
以下は上記の初回確認・前回対応に対する最新追記であり、レビュー全体の完了宣言ではない。
元の28件を末尾の追跡表に維持する。

### INFER-01: SSD incremental inference — 実装済み / 専用engine全体は部分対応

- `src/infer/recurrent.py::SSDState/ssd_step` が各Global層にFP32の `[B,H,D,D]` recurrence stateと
  causal depthwise-convolution historyを保持する。新しいpatchだけを処理し、全prefixをscanし直さない。
  GQA、output gate、SubLN、FFN、文書先頭でのconv/state resetを既存SSDMixerと同じ順序で処理する。
- `src/model/arbor.py::Block.forward/ArborByteGenerator` は全SSD・hybridを実行できる。
  full training scanは維持。prefill後もopen patch、conv、recurrenceからbyte生成を継続する。
  SSD prefill自体はpatchの逐次処理であり、高速なnative parallel scan prefillは未実装。
- `arbor-engine/src/kernels.cu::recurrent` はdecay、outer product、query contractionを1 kernelにまとめ、
  GQAのKVを複製せずFP32 stateを更新する。conv/projection/gate/FFNのスケジューリングはまだPython/PyTorch側。
- `tests/test_inference_next.py` はS/AS、conv幅1/4、EOS/連続EOS、prefill→continuationをfull scanと照合。
  `tests/test_native_engine.py` はnative recurrence、paged+SSDを含む全体logits、BF16のentropy/entropy_char/
  utf8/space、EOS、local windowをGPU上で照合する。小型fixtureの正当性であり、SSDの品質優越性は主張しない。

### INFER-07: Native Packed Ternary — 部分対応

- `arbor-engine/` にlibtorchから独立したC++23 runtimeとCUDA kernelを追加。
  `CMakeLists.txt` は共有cudartだけでビルドできる。CUDA translation unitはnvccのC++20、hostはC++23。
  PyTorch Tensorを渡す `src/bindings.cpp` は検証・段階移行用の別bridgeである。
- `src/infer/packed.py::NativePackedLinear` はpacked uint8とFP32 scalar scaleのみを保持。
  BitLinearのFP shadow parameter・persistent dense dequantized weightを保持しない。
  kernelは2bit codeをload時にdecodeし、BF16/FP16/FP32の入出力を直接扱う。
  BF16→FP32入力copyと出力の戻しcopyを除くためtyped kernelを追加した。
- 量子化規則は既存 `ternary_quantize_int8/pack_ternary_weight` を共有する。
  absmean・除算・RNEは元のshadow dtypeで実行し、4値/byte、rowごとにpadding code=1。
  BF16/FP32の復号値と学習側quantizerの一致をGPUテストする。
  STEの `w + (quant(w)-w).detach()` の浮動小数点相殺までbitwise一致するという意味ではない。
- version1 exporter/loaderはsafetensors、config、layer metadata、SHA256を保存・検証する。
  loaderはmeta modelから構築し、元のdense BitLinearを実体化しない。layer集合・shape・dtype・scale・
  reserved code・paddingを検証し、RoPEの非persistent bufferを再構築する。
  training projection fusion導入済みmodelは拒否し、checkpointからfresh modelをexportする。
- `scripts/export_native_model.py --checkpoint DIR --output BUNDLE`、
  `scripts/generate_native.py --model BUNDLE --prompt TEXT` が実行経路。
  後者はpacked module、native SSD、Global paged KV、GPU sampling、extendを接続するが、
  **モデル全体をC++で実行する完成済みengineではない**。Pythonのモデルスケジューラが残る。
- 現kernelはdecode向けの基本実装。Tensor Coreのpacked prefill、多request fused GEMM、
  activation quantization融合、全モデルのnative実行、学習済み1Bのthroughputは残課題。
  nativeというだけでdenseより速いとは扱わない。

### INFER-08: Decoder K/V projection cache — 実装済み

- `CrossAttention.project_kv/forward_per_byte_projected` と
  `ArborByteGenerator._cache_decoder_context` を追加。
  decoder各層のnorm/K/Vをpatch更新時・文書BOS更新時・prefill時に保存し、同じpatch内のbyteではqueryだけを投影する。
  学習forwardは各batchの投影をその都度実行し、optimizer更新をまたぐ重みcacheは導入していない。
- projection hookの回数、cached/full logits、EOS、prefillをテスト。
  単体時間と1B全体時間は別表に記録する。

### INFER-05 / INFER-06: 独立cacheとfull-history継続 — 部分対応

- Byte encoder/decoder KV、Entropy LMのwindow KV、Global attention KV、SSD state、decoder cross K/Vを分離。
  `src/infer/paged.py::PagedKVCache` はGlobal attentionを固定サイズpageとGPU pointer tableで管理し、
  追記時に全KVをconcatしない。CUDA kernelはpageから直接GQA attentionを計算する。
  現段階はbatch1。EOS時のshared BOSの可視性はReference Modelと一致させる。
  page budget超過は明示的errorとし、履歴を黙ってevictしない。
- `context_policy=extend` を追加。初期max_context超過後もabsolute byte/patch位置と全履歴を維持し、
  毎byteの末尾窓prefillを実行しない。RoPE bufferは位置に応じて拡張する。
  initial budgetを超えるparallel prefillとその後のpushも検証する。
- `error` と `recompute` は別の明示policyとして維持。extendでlocal windowを勝手に追加しない。
  local window=Noneの既存modelはByte KVが履歴に比例して増える。open patchも人工的な上限で切らない。
  数学的なfull-history継続は、学習済み位置範囲外での品質保証を意味しない。
- prefill後のopen patch表現・現Global出力は必要部分をcloneし、viewが不要な全prefill activationを保持することを避ける。
- 複数request間のpage共有・prefix refcount・allocator/scheduler統合、実モデルの長文脈性能測定は未完。

### INFER-09: GPU state / sampling / synchronization — 部分対応

- `arbor::DualClock` はByte/PatchそれぞれのCUDA streamとevent依存を保持。
  byte位置、確定patch数、open長、last token、pending patch、doc ID、errorをGPUに置く。
  entropy/staticのboundary tickとpatch commitを別kernelにし、未commit patchの上書きをerrorにする。
  異なるGPUのtensorを渡す場合は拒否し、state Tensorはclockのownershipを保持する。
  state初期化もpatch_ready eventに含め、非default producer streamからの最初の呼出でraceしない。
- native samplingはGPU上でmask、temperature、argmax/categorical、counter-based RNGを実行。
  `sampling_backend=gpu` は既存top-k/top-pをCUDA Tensor上で実行し、nativeは現段階でtop_k=0/top_p=1だけを受け付ける。
  logits全体をCPUへ送る代わりに、Pythonへ返すsampled tokenだけを読み出す。
- Entropy/char-restのscalarをTensorのまま保持し、毎byteのfloat変換を除去。
  entropy_charのrise判定も同じTensorを二重にbool化しないようにした。
  entropy値、閾値、min/max、EOSの抽象化規則は変更していない。
- Python側のbyte ID、UTF-8 state、boundary bool、patch dispatchは依然hostにある。
  DualClockはnative制御のprimitiveであり、全モデルのGPU conditional dispatchには未接続。
  GPU resident化・同期除去が完了したという報告はしない。

### TRAIN-07: 実際の1B構成によるCross Attention比較 — 部分対応

- `scripts/bench_arbor_full.py` は `configs/arbor.yaml` と既存entropy configを読み、
  Global2048×20層・local768×1/2層・hash230.4M・Entropy LM82.99Mを持つ実モデルを構築する。
  総parameter1,251,611,648（Entropy LMを含む）。既存アーキテクチャを再実装していない。
- B1/T8192/K512、同一の不均一なprepacked boundary、固定乱数重み、BF16、forward+backwardを比較する。
  synthetic boundaryは同じ演算workloadの対照入力であり、Entropy Patchingの規則の変更でも、
  学習済みEntropy LMのboundary品質評価でもない。processed bytes/valid target bytesはいずれも8192。
- 実行backendは明示的にeager STE / SDPA。本走のcompiled flex / packed-lowbit autotuning / optimizerを含む
  end-to-end学習throughputではない。checkpoint symlink先 `/mnt/nas/checkpoints` が検証containerから
  見えないため、学習済みcheckpointによる品質・実データ評価は未測定。
- 全体の比較でautocastのprecision差を検出。`einsum(q.float(), k.float())` もautocast対象のため、
  reference segmented score/weighted valueとdecoder scoreのFP32演算を明示的にautocast対象外にした。
  trainingとincrementalの数式を変える最適化ではなく、意図したreduction精度の明示である。
- 全モデルのlossと代表cross projection gradientも比較する。BF16+STEでの同一reference再実行にも差があり、atomic reduction・離散量子化の
  影響を含む要因分離が必要。候補間のbitwise/full-gradient一致を主張しない。
  reference自身の再実行差も対照として保存し、chunkedの既定化はしない。

### TRAIN-09: Entropy LMと本体の競合 — 部分対応

- 同じ1B構成、同じ8192 bytes、実Entropy LM構成83M/window512を使い、main単独、Entropy単独、
  同じ仕事量の逐次実行、別host worker+別CUDA streamでの並行実行を測定。
  後者はGPU資源競合に加えてhost submission/GILの競合も含む。単一host threadでenqueue順だけを変えた
  試行は真のPrefetchedPacker相当の並行実行として採用しない。
- `PrefetchedPacker(mode="synchronous")` と `speed.entropy_prefetch_mode: synchronous` を追加。
  選択時はbackground ByteLM workerと先読みを行うCudaBatchPrefetcherを止め、現在stepと次のEntropy計算が
  同時に走らない実行policyを提供する。CPU source先読みは維持し、pending batchはresume時に先にreplayする。
  overlapは既定のまま。batch列・boundary・packer state/resumeを両policyで照合する。
- この切替は競合回避手段の実装であって、全構成での速度改善を意味しない。
  mainのcompiled kernel構成、data供給、Entropy scoring chunk、prefetch depthで有利なpolicyは変わる。
  本走のpacker/optimizer/compileを含めた長時間のvalid bytes/s比較は残す。

### 28件の追跡表（今回追記時点の最新状態）

「実装済み」は記載した機能の範囲を指す。実モデルの品質・本走性能の未測定を解消した意味ではない。
「部分対応」の残項目は元Issueに残し、別Issueへ分離したことにして削除しない。

| ID | 最新状態 | 実装・検証範囲 / 残課題 |
|---|---|---|
| TRAIN-01 | 実装済み | Entropy checkpoint欠落・構成不一致のfail-fast。学習済み境界品質は別途評価。 |
| TRAIN-02 | 未対応 | SFTのassistant-only labelとdocument/turn EOSをpackerへ統合。既存の明示拒否は維持。 |
| TRAIN-03 | 実装済み（契約） | Single GPU/torchrun環境の明示検証。multi-GPU本走性能の実機検証は未測定。 |
| TRAIN-04 | 部分対応 | continuous lane/EOS/window契約、state復元テスト。学習済み83Mの閾値近傍・precision/chunk依存監査は実測待ち。 |
| TRAIN-05 | 部分対応 | exact/best_effortの区別、local immutable shard/stateful shuffle復元。実HFデータ・長時間中断一致は実測待ち。 |
| TRAIN-06 | 実装済み（指標） | objectiveとraw-byte BPB、position/patch strata。学習済みrunでの評価値は未測定。 |
| TRAIN-07 | 部分対応 | Cross Attention候補、GPU単体・実1B構成のforward/backward比較、AMP精度明示。compiled本走と学習品質・勾配差の追加検証を残す。 |
| TRAIN-08 | 実測待ち | 既存byte bucket/fixed patch axisを利用。padding比、再compile、実データvalid bytes/sの実測を残す。 |
| TRAIN-09 | 部分対応 | 実1B+83Mの競合測定、同期/並行policyを実装。本走compile/optimizer/packerを含む長時間評価は未測定。 |
| TRAIN-10 | 実測待ち | hash230.4Mの容量は確認。optimizerメモリ・時間と品質ablationは未測定。 |
| INFER-01 | 部分対応 | SSD/hybridのincremental・conv/state resetとCUDA recurrenceを実装。全体native化と高速parallel SSD prefillを残す。 |
| INFER-02 | 実装済み（契約） | 無視されていたattention_maskを明示拒否。left/right paddingの汎用batch実行は未実装。 |
| INFER-03 | 部分対応 | Full/cached/prefill、EOS、open patch、window、SSD、packedのlogits parity。長時間・学習済み実モデルの監査を残す。 |
| INFER-04 | 部分対応 | attention byte/globalのparallel prefill。SSD prefillは逐次recurrence、native packed prefill高速化は未実装。 |
| INFER-05 | 部分対応 | Byte/Patch/SSD/Entropy/cross cache分離、Global paged KVとGPU pointer table。shared allocator・prefix共有・multi-requestは未実装。 |
| INFER-06 | 部分対応 | extendで毎byteの全context再計算を除去。長文脈実モデル性能・位置外挿品質・window=Noneのメモリ予算は課題。 |
| INFER-07 | 部分対応 | versioned packed exporter/loader、shadowなし直接CUDA演算、GPU quantizer/model parity。prefillと本番級GEMM、全モデルnative、実checkpoint throughputを残す。 |
| INFER-08 | 実装済み | decoder各層のK/Vをpatch単位でcache。呼出回数・logits・単体時間を検証。全体速度への寄与は別途評価。 |
| INFER-09 | 部分対応 | GPU sampling/RNG、entropy scalarの不要copy削減、dual-clock GPU primitive。Python byte/boundary同期と全体GPU dispatchは残る。 |
| INFER-10 | 未対応 | Speculative decoding、SSD/conv/KVのrollback、acceptance parityは未実装。 |
| INFER-11 | 未対応 | Dual-clock continuous batching、request間prefix共有・refcount・admission schedulerは未実装。 |
| RESEARCH-01 | 実測待ち | token/BLT × BF16/BitNetの同一品質・FLOPs比較。優越性は未実証。 |
| RESEARCH-02 | 部分対応 | 比較config生成・parameter countは既存。Entropy LM規模/window/精度別の学習結果は未測定。 |
| RESEARCH-03 | 実測待ち | 既存local_bitnet設定を使用。local BF16とGlobal contributionの品質・費用比較は未測定。 |
| RESEARCH-04 | 部分対応 | 既存hybrid/window/GQA設定とincremental基盤。1BのAttention対SSDの品質・長文脈性能比較は未測定。 |
| RESEARCH-05 | 実測待ち | hash/cross-attention/pooling ablation。今回のCross Attention実装比較で研究課題を代替しない。 |
| RESEARCH-06 | 実測待ち | patching方式別BPB/費用・文字内境界・抽象化品質。patch長や個数の均一化・分散最小化を目的にしない。 |
| RESEARCH-07 | 未対応 | Compute-aware patching/shared encoderは独立した探索。現Entropy Patchingを置換しない。 |

### 再現方法と成果物の区別

CPU正当性:

```powershell
.\.venv-review\Scripts\python.exe -m pytest tests/test_inference_next.py tests/test_review_contracts.py tests/test_arbor.py tests/test_generate.py tests/test_patch_packer.py tests/test_train.py -q --ignore=checkpoints --ignore=.venv --ignore=.venv-review
```

GPUはCUDA環境のLinuxで、GPU測定jobを重ねずに実行する。
`ARBOR_NATIVE_BUILD_DIR` はnative extensionの書込可能なbuild directory、
`ARBOR_TORCH_EXTENSIONS_DIR` は既存boundary extensionのbuild directoryを指す。
CUDA runtime wheelにlibcudart.soの開発用link名が無い場合はbuild directory内にversioned libraryへの
linkを作り、`LIBRARY_PATH` にそのdirectoryを指定する。元の本走環境を書き換える必要はない。

```bash
cmake -G Ninja -S arbor-engine -B BUILD -DCUDAToolkit_ROOT="$CUDA_HOME" \
  -DCUDA_CUDART="$CUDA_HOME/lib/libcudart.so.13" -DARBOR_CUDA_ARCH=89
cmake --build BUILD -j2
ctest --test-dir BUILD --output-on-failure
python -m pytest tests/test_native_engine.py tests/test_inference_next.py tests/test_gpu_review.py -q
python scripts/bench_arbor_full.py --config configs/arbor.yaml --repeats 10 --output RESULTS/arbor_1b.json
python scripts/bench_native_inference.py --output RESULTS/native_bench.json
python scripts/export_native_model.py --checkpoint TRAINING_CHECKPOINT --output PACKED_BUNDLE
python scripts/generate_native.py --model PACKED_BUNDLE --prompt '日本語で説明してください'
```

`logs/native_review/` のraw JSON、JUnit XML、build logはローカル検証成果物（gitignore対象）。
文書の表へ測定値を転記する。script追加だけを性能改善の完了条件にはしていない。
PRO6000 Blackwell / DGX Sparkは実機が無く未測定。生成品質・BPB・研究上の優劣は今回の乱数重み測定から判断しない。

### 最終GPU実測（上記継続対応の実装）

RTX4090 / driver617.42 / capability8.9、Python3.13.15、PyTorch2.14.0+cu130、
nvcc/NVVM/CRT13.0.88・runtime13.0.96。GPU jobを重ねず、warmupを除いた中央値。
デスクトップ兼用GPUでありclock固定・電力固定は行っていない。
source hashは `logs/native_review/environment_final.json` に記録する。

**TRAIN-07 / TRAIN-09: 実1B構成全体**（B1、8192 bytes、512 patches、BF16、warmup1、10反復）

| Case | wall中央値 / min–max (ms) | CUDA event中央値 (ms) | peak allocated (MiB) |
|---|---:|---:|---:|
| main forward+backward / reference | 196.013 / 191.32–230.36 | 195.847 | 6962.8 |
| main forward+backward / chunked | 195.398 / 191.21–268.78 | 195.310 | 7010.8 |
| frozen Entropy LM単独 / chunk1024×8 | 139.647 / 132.37–153.00 | 139.568 | 2454.8 |
| 同じ仕事量・逐次実行 | 327.489 / 322.10–370.27 | 327.402 | 6962.8 |
| 同じ仕事量・別worker/stream並行実行 | 465.712 / 434.06–497.60 | 465.614 | 7004.0 |

- Cross候補の全体wall差は約0.3%、分布が重なり、chunkedはpeakも増えた。
  この条件からchunkedの優位は結論しない。referenceを既定のまま維持する。
- 並行実行中のmain event中央値は465.067ms（単独195.847ms）。host/GPUの両方で
  競合する既存eager workloadでは、同期policyで同じ仕事量のwall中央値が約29.7%小さくなる。
  `entropy_prefetch_mode=synchronous` はこの競合を避ける選択肢として実装・resume検証した。
  本走のcompiled low-bit kernelで同じ改善率になるとの主張はしない。
- full-model lossはreference=5.70348358、同reference再実行=5.70332432、chunked=5.70382023。
  代表encoder cross parameterのgradient相対L2差はreference再実行で4.0–4.7%、
  chunked対referenceで5.6–5.9%。同一referenceの再実行差も検出した。atomic reduction等の
  有限精度差がSTEで増幅する可能性はあるが、再実行差の原因は未確定。
  これは「勾配一致を達成した」という結果ではない。数式上の同等性と有限精度の実測差を分け、
  deterministic reductionを用いた切り分けと学習品質比較をTRAIN-07の残課題にする。
- precision明示前の対照は `arbor_1b_amp_before.json` に保存。採用したworker並行測定は
  `arbor_1b.json`、stdoutは `full_model_final.log`。古い単一host thread enqueue試行を最終競合値に混ぜない。

**INFER-01 / INFER-07 / INFER-08: primitive比較**（30反復、warmup5）

| Case | 参照 wall / CUDA event (µs) | native/cache wall / CUDA event (µs) |
|---|---:|---:|
| packed M1 / N2048 K5632 | dense 273.30 / 224.42 | 269.00 / 220.54 |
| packed M1 / N5632 K2048 | dense 309.65 / 244.66 | 269.85 / 222.03 |
| packed M16 / N2048 K5632 | dense 272.50 / 217.41 | 405.85 / 354.64 |
| packed M16 / N5632 K2048 | dense 264.75 / 215.84 | 442.80 / 384.51 |
| decoder cross d768/H12/k2、patch K/V投影再利用 | 833.55 / 771.33 | 707.75 / 641.17 |
| SSD recurrence H16/HKV4/D128、FP32 state | Torch 257.30 / 200.50 | CUDA 93.85 / 42.13 |

- packedは両shapeともmatrix保存領域23,068,672 → 2,883,588 bytes（22.0 → 約2.75MiB）。
  nativeのshadow/dequant cacheは0 bytes。BF16 activation quantizationは両case共通で測定内に含む。
  dense側のweightは事前量子化済み。小さいMでの差と重み容量削減は確認できるが、M16では遅い。
  full1Bのnative prefill/decode throughputは未測定であり、INFER-07を完了扱いにしない。
- decoder cacheはこの単体条件でwall約15.1%短縮。SSD state kernelもこの単体条件で短縮。
  Python dispatch・ほかのprojection・conv・LM・samplingを含むend-to-endの改善率ではない。
- CUDA event区間にもPythonが次のkernelをenqueueするまでのidleが入り得る。
  このeager測定値をkernel単体のdevice実行時間やGPU帯域上限値として扱わない。
  raw sampleは `native_bench.json`、stdoutは `native_bench_final.log`。

### 最終検証結果

- Linux/RTX4090の関連回帰: **443 passed、skipなし**、235.27秒。
  native integration、既存CUDA boundary、flex/compile、gradient、packer/prefetch、checkpointを含む。
  `logs/native_review/regressions_final.xml` / `regressions_final.log`。
- Windows CPUの関連回帰: **312 passed、CUDA依存10 skipped**、30.82秒。
  `logs/native_review/cpu_final.xml`。CPU結果をGPU性能の根拠には使わない。
- libtorch非依存のCMake build/CTest: **1 passed**。
  単なる起動確認に留めず、raw CUDA pointerでpacked演算、SSD recurrence、独立clockのstateを照合した。
  `cmake_final.log` / `ctest_final.log`。
- 変更Pythonファイルのruff、`git diff --check`は成功。
- FP16追加後のnative専用GPUテスト: **18 passed**、40.11秒。
  FP32/BF16/FP16のpacked演算・paged GQA、SSD、export/load、モデル全体、sampling、seed/UTF-8を確認。
  `logs/native_review/native_final.xml` / `native_final.log`。443件の回帰と重複するため件数を単純加算しない。
