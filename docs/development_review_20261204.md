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

## 2026-12-04 実学習・比較実験への移行（§13）

### 方針・実装範囲

- 開始HEAD: `2a1b31d0e376026fa8d67c2975d71f537ce79cee`。
  ブランチ: `codex/review-training-inference-contracts`。Windows側の開始時worktreeはclean。
- 目的をアーキテクチャ研究・学習・評価の正当性へ変更した。
  専用推論エンジン、packed推論高速化、serving、ビルド環境再構築を追加開発の目標にしない。
- 既存trainer、ByteLM/Arbor、`local_bitnet`、既存Entropyサイズconfig生成scriptを使う。
  新しいscriptは実験の分離、固定データの保存、計測、checkpointからの評価を行う。
  モデル構造・Entropy threshold・無制限patch長の規則は変更しない。
- 本節の短時間探索を研究全体の完了と扱わない。小さいbyte予算・単一seedの結果から、
  長期学習後の品質、スケーリング、他ドメインへの一般化を結論しない。

### 実験環境と既存資産

- RTX 4090、VRAM 23,028 MiB、driver 617.42。調査時の使用量約2.8 GiB。
  Dドライブ空き約157 GiB。Windowsに学習中のPythonはなく、既存Dockerコンテナは停止中だった。
  既存コンテナの起動・停止は行っていない。
- 既存イメージ `cado-nfs-cognition:latest` と既存Linux Python 3.13 / PyTorch 2.14.0+cu130、
  Triton 3.8.0、datasets 4.8.5、CUDA toolkit 13.0.88を再利用した。環境を再構築していない。
  今回専用コンテナは `arbor-research-20261204`。
- ユーザー指示により専用venvを作成した。
  `/workspace/logs/research_20261204/venv` は `--system-site-packages --without-pip` で
  既存CUDA依存を参照する。新規依存のインストールや既存packageの変更は行っていない。
  Windows上の補助チェックには既存 `.venv-review` を使用する。
- `checkpoints` は `/mnt/nas/checkpoints` へのLinuxリンクで、このコンテナから実体が見えない。
  既存学習済みcheckpoint、`~/datasets/reazonspeech_text` と他の保存済みコーパスの再利用は
  **Blocked（保存先未接続）**。既存ファイルを交換・上書きしていない。
  利用可能なランダムbyteファイルを実データの代用にしない。

### データと比較条件

- 最初の予備実験はfineweb-edu単独、固定revision
  `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`。
  学習417文書 / 2,101,176 bytes、検証15文書 / 87,489 bytes。
  成果物は `logs/research_20261204/`。標準の複数ソース学習とは区別する。
- 比較実験は `configs/arbor.yaml` の全8ソースを固定revisionで取得した短時間用subsetを使う。
  保存済みコーパスを再利用したものではない。

| ソース | 設定上のbyte比率 |
|---|---:|
| fineweb2_ja | 0.465 |
| wikipedia_ja | 0.190 |
| aozora_modern | 0.020 |
| japan_law | 0.005 |
| fineweb_edu_en | 0.120 |
| fineweb_en | 0.050 |
| finemath_4plus | 0.060 |
| opc_code_web | 0.090 |

- 学習435文書 / 2,208,731 bytes、検証58文書 / 393,672 bytes。
  全ソースを通じて文書内容hashのtrain/validation重複は0。
  元のtext filterを適用した。revision、文書hash、ファイルSHA256、棄却数は
  `logs/research_mixture_20261204/data_manifest.json` に保存する。
  設定比率と実際の消費比率を混同せず、trainerのsource_statsも記録する。
- Seed=42、shuffleなしの固定データ順、context=1024、microbatch=1、accum=1、BF16計算。
  ByteLMはFP32 parameter、window512、AdamW/WSD、100 optimizer steps、warmup10。
  5サイズすべて同じデータ・順序・validation・optimizer・scheduler・byte予算を使う。
  元の長期学習設定のwarmup1000と区別する。
- ArborはGlobal2048×20 / Local768×1・2 / hash230.4Mの標準1B構造を維持する。
  短時間実験ではmax_bytes=1024、固定patch軸=1024、byte bucket=[1024]。
  packed ternary / kmajor_single_dot / custom_op / auto tuning / int8_block backward /
  torch.compile reduce-overhead / FP32 AdamW state / stochastic parameter roundingを使う。
  Entropy prefetchはsynchronous。CPU/H2D prefetchを止めて観測条件を固定する。
- 混合Arborの終了予算は102,400 consumed input bytes。最後の系列による超過と
  raw-byte target数を別記する。同一FLOPs・同一wall timeの比較ではない。
  seq_patchesの変更は固定padding枠であり、個々のpatch長上限や境界予算guardではない。
- この8ソースpilotはEntropy LMの元の全ソースrecipe（ReazonSpeech等を含む）の再現ではない。
  Entropy LMサイズ比較の公平性のため、全候補で同じ8ソース条件を使う。

### 仮説と検証方法

1. 小さいEntropy LMは同じbyte予算で品質と費用の異なる組合せを示す。
   19M / 38M / 41M / 55M / 83Mを実学習し、BPBと実測時間を比較する。
   非83M候補の追加本体実験は測定済みValidation BPBで選び、patch長・個数の均一性を使わない。
2. LocalのBF16化による初期学習挙動を、全階層BitNetと比較する。
   `local_bitnet: false` だけを変更する。単一LR・単一seedの短時間結果で最終優劣を断定しない。
3. StaticとEntropyは同じ連続データと検証byteに対して比較する。
   Entropyの補助モデル費用を含め、実際の消費byteと固定padding上の計算量を区別する。
4. 学習済み本体をstrict復元し、正常Global / zero / 別系列Globalへの置換を診断する。
   別アーキテクチャを再学習した比較とは区別する。遠方prefix変更の評価では
   Local window=nullもprefixを見られるため、Globalだけの寄与と解釈しない。

### 初回予備学習の測定結果

- 英語単独83M ByteLM: 100 optimizer steps / 102,400 consumed input bytes。
  step10 loss=3.3573、step100 loss=2.5774。
  held-out raw-byte BPB: step50 **4.0367** → step100 **3.8049**。
  実際のstep50/100にmodel、optimizer、scheduler、RNG、dataloader、完全configを保存した。
- 100 stepの勾配は有限。parameter先頭64要素ずつのsampleでは99 stepで更新を観測した
  （初回LR=0のstepは更新0）。このsampleを全要素のupdate検証と同一視しない。
- peak allocated=1.408 GiB、steady区間のraw target換算速度の中央値=15,634 bytes/s。
  計測用gradient/update hookを含む。checkpoint保存・validationを含む区間もあり、
  最適化済み本走の速度として扱わない。trainer内の所要時間=63.52秒。
- 線形GEMMのdense相当学習FLOPs概算=5.086×10^13。
  attention積、量子化、optimizer、packingの演算を含まない部分見積りである。
  low-bit hardwareのinteger演算数や完全な学習FLOPsとは区別する。

### 起動時の問題・検証範囲

- 計測ラッパーのoptimizer hook import漏れ、および実験configのEntropy参照不足を修正した。
  失敗はoptimizer step前。失敗ログを別名で保持し、実施済み学習に算入しない。
- 導入済みNinjaがPATHにないことによるCUDA境界extension起動失敗を、
  既存Python binをPATHへ追加して解消した。既存packageは交換していない。
- remote parquetの終了待ちは既存trainerにも記録済みの問題。
  データsnapshotの同期保存完了後に今回専用の準備プロセスを終了し、
  準備scriptも既存trainerと同様にflush後に終了する。
- Linux専用venvの `tests/test_eval_split.py tests/test_checkpoint.py`: **13 passed**。
  Windowsでは同じcheckpointテストに既知のfsync失敗があり、**9 failed / 4 passed**。
  Windows上でcheckpoint公開が使えるという保証を加えない。
- 本作業でモデル数学やSTEを変更していない。既存443件のGPU回帰を今回再実行したとは扱わない。
  元の4.0–4.7%勾配再実行差の原因特定、全FP32/BF16/atomic/compiled条件の切り分けは
  **Needs Experiment**のまま。有限gradientとその再現性は別の条件である。

### 実行と成果物

```bash
# 既存イメージを再利用したコンテナ内。専用venvは事前作成済み。
bash scripts/run_research_pilot.sh run --config logs/research_20261204/entropy_configs/baseline_83m.yaml
bash scripts/run_research_pilot.sh run --config logs/research_20261204/arbor_baseline.yaml
# 他のGPU学習終了後に直列実行する。
bash scripts/run_research_suite.sh
python scripts/summarize_research_pilot.py logs/research_mixture_20261204
```

各runの `pilot_manifest.json`、`runner_source.py`、`gradient_updates.jsonl`、`metrics.jsonl`、
`step_*/config.yaml`、`meta.json`、checkpoint一式、stdoutを保持する。
manifestはGit SHA、source hash、実行引数、venv、GPU、PyTorch、経過時間を記録する。
初期のLinux Git statusにはWindows CRLFによる見かけの差分が含まれるため、
後続runではGit設定をprocess環境内だけで揃える。リポジトリ設定を書き換えない。

混合データの学習・checkpoint復元・下流評価・Global介入・Entropy文脈監査は、
runの終了コードと保存済み測定値が得られてから実施済みへ更新する。
HellaSwagは固定revision `218ec52e09a7e7462a5400043bb9a69a41d06b76` の検証先頭16例を
byte平均NLLで選択する探索診断。完全なbenchmarkや最終test精度ではない。

### 28件の状態の再整理

この表は推論エンジン完成を必須とした以前の優先順位を置き換える。
Withdrawnは速度・serving開発要求を指し、既存推論の数学的な不具合の修正を免除しない。

| ID | 状態 | 今回の研究方針における扱い |
|---|---|---|
| TRAIN-01 | Partially Fixed | 既存fail-fastを利用。新規実学習では学習済みEntropy checkpointを必須とする。 |
| TRAIN-02 | Deferred | SFTは現在のSingle-GPU事前学習を妨げるP0としない。 |
| TRAIN-03 | Partially Fixed | Single GPUで実学習。multi-GPUは未測定。 |
| TRAIN-04 | Needs Experiment | 学習済みLMの文脈・precision・chunk依存監査結果を待つ。 |
| TRAIN-05 | Partially Fixed | 保存テスト成功。実checkpointからの継続学習とexact resume適用性は分けて検証。 |
| TRAIN-06 | Verified | raw-byte BPBとobjectiveを分離して実学習ログに保存。対象範囲を超える評価保証ではない。 |
| TRAIN-07 | Needs Experiment | 4.0–4.7%勾配差の原因未確定。今回の有限勾配を再現性の証明に使わない。 |
| TRAIN-08 | Needs Experiment | 実学習のpadding/bytes/sを記録。固定枠をpatch均一化と混同しない。 |
| TRAIN-09 | Partially Fixed | 同期policyを使用。compiled本走のoverlap比較は未実施。 |
| TRAIN-10 | Needs Experiment | hash容量を維持。無効化・規模別の再学習比較は未実施。 |
| INFER-01 | Partially Fixed | SSDの既存正当性対応を維持。native完成・高速化要求は撤回。 |
| INFER-02 | Partially Fixed | 既存padding契約を維持。汎用batch推論は今回のP0にしない。 |
| INFER-03 | Needs Experiment | 実学習checkpointの復元・参照推論の実測を追跡。 |
| INFER-04 | Withdrawn | native Tensor Core prefill高速化。 |
| INFER-05 | Withdrawn | paged/shared KVの高度化・serving統合。状態の正当性はINFER-03へ残す。 |
| INFER-06 | Partially Fixed | 長文脈の正当性は追跡。性能最適化の完成は要求しない。 |
| INFER-07 | Withdrawn | 専用packed推論エンジン・GEMM高速化。量子化の数学的問題は修正対象。 |
| INFER-08 | Withdrawn | decoder projection cacheの追加高速化。既存cacheの正当性は維持。 |
| INFER-09 | Withdrawn | GPU resident制御・sampling・DualClock完成。 |
| INFER-10 | Withdrawn | speculative decoding。 |
| INFER-11 | Withdrawn | continuous batching、prefix cache、serving。 |
| RESEARCH-01 | Deferred | Token Transformer/BitNet/BLT/Arbor比較は後続の計算予算で実施。 |
| RESEARCH-02 | Needs Experiment | 5サイズの実学習と本体への品質影響を優先。 |
| RESEARCH-03 | Needs Experiment | Global寄与とLocal量子化を優先。介入診断と再学習の結論を区別。 |
| RESEARCH-04 | Deferred | window、SSD、GQAの追加実学習は優先度B/C。 |
| RESEARCH-05 | Deferred | hash/poolingの再学習は優先度B。 |
| RESEARCH-06 | Needs Experiment | Static/Entropyの実学習比較を優先。均一性を選定指標にしない。 |
| RESEARCH-07 | Deferred | shared encoder等は独立した探索であり、今回の学習開始条件としない。 |

## Windowsネイティブへの移行と実測の確定（2026-12-04、上記の状況を更新）

### 実行環境と修正

- ユーザー指示に従い、今回専用Dockerコンテナを停止した。以後の学習はWindows上の
  `.venv-cuda\Scripts\python.exe` から実行した。既存 `.venv-review` は変更していない。
  Python 3.13.16、PyTorch **2.14.0+cu130**、Triton Windows **3.8.0.post29**、RTX4090。
  `platform.system()=Windows`、CUDA device=`cuda:0`、実GPU backwardとoptimizer更新を確認した。
- `requirements-windows.txt` と `scripts/train_windows.ps1` を追加した。
  Windowsの並列Inductor poolは `pass_fds not supported on Windows` で失敗するため、
  Windowsの既定compile threadを1にした。torch.compile自体は有効のまま。
  wrapperはUTF-8、venv PATH、HF/Triton/Inductorの書込み先を設定する。
- Windowsで再現したread-only fdのfsync失敗を修正した。payloadは書込み可能fdでflushし、
  metadata/stepの公開には `MoveFileExW(MOVEFILE_WRITE_THROUGH)` を使用する。
  Windowsのdirectory fsyncを単に省略して既存POSIX保証と同一だと主張するものではない。
  [使用APIの仕様](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-movefileexw)。
- Windowsではsymlink作成権限が無かった（WinError1314）。latest/best/finalをversion付き
  JSON pointer fileとして原子的に更新し、trainer・参照推論・Entropy checkpoint読込みで解決する。
  POSIXでは従来のsymlinkを維持する。無効なformatとroot外への参照は拒否する。
  config入出力もUTF-8を明示した。CUDA extensionのMSVC向け最適化flagは `/O2` とした。
- 複数ソースの並列open中、HF内部の `tqdm.contrib.concurrent.ensure_lock` が同じ未初期化lockを
  複数contextで削除し、`AttributeError: tqdm has no attribute _lock` になる起動失敗を再現した。
  worker起動前に公開API `tqdm.get_lock()` で初期化する。データ順・比率・モデル計算は変更しない。
  barrierで競合を再現する回帰テストは修正前に失敗し、修正後に成功した。
- 実resumeで、`optim.total_steps` 使用時に `consumed_bytes` が復元されず0から再計数される
  記録バグを発見した。51200-byte checkpointから50 steps継続しても51200と記録されていた。
  step基準でも保存された累積値を復元するよう修正した。
  実trainerの中断・復元を使う統合テストは修正前に8対16で失敗し、修正後に成功した。
  byte基準schedulerのmissing-metadata拒否は維持する。

### Entropy LM 5サイズの実学習比較 — 実施済み

全候補をWindows CUDAで新規学習した。既存サイズ生成scriptの構造を利用し、前記8ソースの
同じ固定subset、seed42、100 optimizer steps、context1024、microbatch1、accum1、window512、
BF16計算/FP32 parameter、FP32 AdamW、LR4e-4、WSD/warmup10に揃えた。
各候補の消費input=**102400 bytes**、有効raw target=**102342 bytes**。
検証raw target=**32752 bytes**。全8ソースの実消費が正で、ソース別消費byte vectorも5候補で一致した。

| LM | Validation BPB ↓ | steady valid bytes/s | peak allocated GiB | model FLOPs概算 T | trainer wall秒 |
|---|---:|---:|---:|---:|---:|
| 19M | **4.175783** | 34628 | 0.379 | 13.129 | 39.67 |
| 38M | 4.439869 | 20533 | 0.725 | 26.176 | 41.82 |
| 41M | 4.479338 | 33903 | 0.723 | 27.666 | 27.50 |
| 55M | 4.426860 | 27469 | 0.951 | 36.847 | 33.52 |
| 83M | 4.620507 | 20312 | 1.408 | 55.208 | 62.43 |

- 仮説「同一の短いbyte予算でも83Mが最良BPB」は支持されなかった。この範囲では19Mが
  品質・費用とも有望。次の候補は19Mとするが、**本走のEntropy LMを交換する決定ではない**。
  単一seed/LR・わずか0.1MBの結果であり、十分に学習した83Mとの優劣は未検証。
  次はbyte予算とLR条件を追加して初期の最適化速度と容量差を分ける。
- speedはgradient/update診断を含むsteady区間の中央値。cold compile・保存・validationを含む
  trainer wallも併記した。cache利用状況も異なるためwallだけで固有の速度差を断定しない。
  同一byte予算の比較であり、同一FLOPs・同一時間の比較ではない。
- FLOPsはdense相当linear forward/backwardにcausal-window QK/PVを加えた概算。
  文書resetを無視するattention上側見積りで、norm/activation/loss/embedding/optimizer/packingは除外する。
  実測hardware演算数ではない。linearだけの見積りもJSONへ別保存した。
- 5候補とも100回のgradientが有限で、初回LR=0を除く99回にsampled parameter updateを観測。
  全parameterの全要素が更新されたという意味ではない。

### 復元・評価・継続学習 — 実施済み／Exact Resumeは未達

- 5モデルすべてをcheckpointからfresh modelへstrict復元し、同一validationを再評価した。
  raw target数は保存時と一致。BPB差の最大絶対値は約 **2.46e-5**。
  各モデルから実際に生成したが、100 stepsの文章は未熟であり生成品質達成とは扱わない。
- 固定HellaSwag validation先頭16例のbyte平均NLL選択精度は、19M=1/16、38M=1/16、
  41M=3/16、55M=3/16、83M=4/16。非常に小さい探索診断であり、完全な下流benchmarkではない。
  BPBで有望な19Mがこの診断で優位とはいえず、BPBのみから一般的品質を断定しない。
- 83Mのstep50を別出力先へ復元し、実際にstep100まで50 optimizer steps継続した。
  byte計数修正後は、連続run/復元runとも **102400 consumed bytes**。
  連続runとの差はweight相対L2=**4.81e-4**、Validation BPB差=**+0.0003375**。
  原因は未確定で、有限精度誤差と決めつけない。**bitwise一致・Exact Resume達成とは報告しない**。
  local snapshot内容は固定したが、data.resume_modeはbest_effortである。
- ユーザー向けwrapperの `-CheckpointDir` と `-Resume` も実83M checkpointで確認した。
  元のstep50/100と失敗時ログは保持し、旧成果物を上書きしていない。

### Windows移行前に完了した1Bの観測

英語単独の全BitNet本体は100 steps、混合データのLocal BF16とStaticは各101 stepsで学習した。
それぞれcheckpoint・Validation BPB・生成を保存した。混合Local BF16のBPB=4.464779、
混合Static=4.601029。**両者はpatchingとLocal量子化の2変数が違うため、この差をablation結果にしない**。
混合全BitNet baselineはtqdm競合でstep前に失敗し、Windows移行の指示時点で再実行を止めた。

学習済み本体の英語2文書・2044 raw targetsによるGlobal出力の介入診断：

| 本体 | 正常BPB | Global zero | 別系列Global |
|---|---:|---:|---:|
| Local BF16 / Entropy | 4.439881 | 4.466095 | 4.439589 |
| 全BitNet / Static | 4.513244 | 4.522100 | 4.513107 |

zero化の影響はある一方、別系列置換への品質反応は極めて小さい。強い文脈依存を確認できるという
初期仮説はこの短時間runでは支持されなかった。学習量、Local全履歴経路、residual/cross attentionを
追加調査する。再学習した別アーキテクチャの優劣や、Global不要という結論には使わない。
遠方prefix変更はLocal window=nullも見られるため、Globalだけの寄与と解釈しない。

### NAS・阻害要因・検証の最終状態

- NASはユーザー指定の `\\192.168.20.100\wsl-volume\checkpoints` から読み取れた。
  本体74043-stepとEntropy LM200000-stepのconfig/meta/weightsをローカルへコピーした。
  元モデルは旧commit `53226ae...` のものであり、ユーザーの指摘に従い、今回の品質比較へ混ぜない。
  この接続確認により「既存checkpoint保存先未接続」のBlockedは解消した。
  既存の本体内Entropy LMは交換していない。
- Windowsのfull Arbor境界CUDA extensionは **Blocked**。
  Ninja/PATHを設定しても `where cl` が失敗する。MSVC C++ Build Toolsの導入は
  installer code1602で中断しており、cl.exe未導入。境界extensionを弱いfallbackへ変更していない。
  したがってWindowsの1B学習、対応する量子化/patchingの統制比較、選んだ19Mを用いた
  本体再学習は完了扱いにしない。既存の単体packed-ternary GPU経路の成功と区別する。
- Windows関連CPU回帰: **346 passed / 10 CUDA tests skipped**。
  `logs/windows_native_20261204/cpu_regressions_final.xml`。
  checkpoint/data単体は37件成功。GPU training contractの4件は **2 passed / 2 failed**：
  packed ternaryのforward/backward/optimizer/cache更新と外部grad buffer accumulationは成功。
  Arborを含む2件は未構築の境界extensionで失敗した。完全なGPU回帰成功とは扱わない。
- 既存の4.0–4.7% gradient再実行差の原因調査、全階層BF16、window/SSD/hash/pooling、
  MHA/GQA、Token各方式、スケーリングは未実施／Needs ExperimentまたはDeferred。
  研究全体の完了・1Bの品質保証は宣言しない。長期本走は開始していない。

### 成果物と次のコマンド

Gitへ残す測定記録は `docs/experiments/windows_entropy_pilot_20261204.json`。
ドメイン別BPB、loss/BPB/LR曲線、source revision・hash、実消費比率、checkpointのSHA256、
実行manifest、推定FLOPs、復元結果を収録する。実験時HEADは冒頭の `2a1b31d...`＋dirty treeで、
各manifest/source hash/runner sourceを実験成果物へ保存した。実験後のコミットをrunのSHAと偽らない。
raw logs、完全config、checkpoint、optimizer/scheduler/RNG/data状態、生成文は
`logs/windows_native_20261204/` 以下に保存し、巨大binaryはGitへ入れない。

標準Entropy LM本走をWindowsで開始するコマンド（**200000 stepsの長期設定**）：

```powershell
.\scripts\train_windows.ps1 -Config .\configs\entropy_lm.yaml -CheckpointDir .\checkpoints_windows\entropy_lm
# 再開
.\scripts\train_windows.ps1 -Config .\configs\entropy_lm.yaml -CheckpointDir .\checkpoints_windows\entropy_lm -Resume latest
```

`data_files` は実在するWindowsの配置に合わせる。`checkpoints` はこのcheckoutではLinux向け
リンクなので、新しいWindows保存先を明示する。pilotの短時間成功を長期・全データ設定の
検証済みと同一視しない。長期のGPU時間・保存容量の予算確認が済むまで本走は開始しない。


## WSL2 モデル正当性の再検証（2026-12-04、今回の継続作業）

対象 HEAD は `bc64a824862d6aa0f37f8382955d158876883d69`、branch は
`codex/review-training-inference-contracts`。レビュー基準 `6e48ed16...` からの
既存修正・working tree の変更を確認し、保持した。以下は dirty tree 上の測定であり、
HEAD の clean checkout だけで同じ実装になるという意味ではない。
実行環境は既存 WSL2 / RTX 4090、Python 3.14、PyTorch 2.15.0+cu134 / CUDA 13.4 /
Triton 3.9.0。依存追加・更新、Windows toolchain、Native Engine の変更は実施していない。

### checkpoint の由来と削除（後続のユーザー指示を適用）

既存重みの mtime を作成日時の証明に使わない。meta の step / Git SHA / dirty は確認できたが、
作成日時の記録はなかった。ユーザーの「作成日時不明なら全削除、きれいに評価して」に従い、
ローカル logs 内の日時不明 checkpoint 関連 29 件、86,740,272,000 bytes（約80.78 GiB）を削除した。
最初の19件が約11.04 GiB、nobody所有で拒否された残り10件が約69.74 GiB。
後者はユーザー端末での sudo 実行の manifest を確認し、全件 deleted を検証した。
`checkpoints -> /mnt/nas/checkpoints` はリンク先不在、`checkpoint -> /mnt/wsl-volume/checkpoint` は空。
外部 NAS の未接続領域を削除したとは報告しない。

削除対象、元 meta、容量、結果は
`docs/experiments/undated_checkpoint_cleanup_20261204.json` と
`docs/experiments/undated_checkpoint_cleanup_privileged_20261204.json` に保存した。
データセット・学習ログ・環境は残し、旧 checkpoint の評価は中止した。
新規の勾配診断は最初から旧重み非依存。以下の新規学習とも混ぜていない。

再発防止として `src/train/checkpoint.py` が新規保存時に `created_at_utc` を記録するよう修正した。
resume 元の日付を次の保存へ使い回さず、validation による metadata 更新は元の保存日時を保持する。
legacy load / metadata 更新で現在日時を捏造しない。回帰テストと実83Mの保存で確認した。

### TRAIN-07 — 原因を eager の対象範囲で再現、全体は Partially Fixed

`scripts/diagnose_gradient_replay.py` で、同じ重み、8192-byte 入力、512個の不規則な固定境界、
RNG、勾配初期化を使用。標準の名目1B構成（全体1,251,611,648 parameters、うちGlobal 902,010,880）、
random初期化 seed42、AMPはBF16条件だけ有効、量子化は既存eager STE、低ビットcache/FP8 backward/optimizerなし。
合成境界は演算切り分け専用で、標準 entropy 境界規則の置換ではない。
Dense対照は同じBitLinear Parameterをnn.Linearに引き継ぎ、初期化方式や入力の違いを排除した。

| 精度 / 線形演算 | 同Reference再forward+backwardの最大勾配相対L2 | 同一graph backward再実行 | deterministic時の両再実行 |
|---|---:|---:|---:|
| BF16 / BitNet | 0.0433915 | 0.0208438 | 0 |
| FP32 / BitNet | 0.0665509 | 0.000003451 | 0 |
| BF16 / 同じ重みのDense | 0.0371229 | 0.0206869 | 0 |
| FP32 / 同じ重みのDense | 0.000003445 | 0.000001959 | 0 |

最大値は記録したCross projection / Global各層wqなどのparameter集合に対する値。
層別値、logits、中間activation、norm、config、input/source SHA256は
`logs/wsl_model_audit_20261204/gradient_*.json`、主要値は
`docs/experiments/wsl_model_audit_20261204.json`。
全4条件で最初のforward差はEncoder Cross Attentionのattn_sub_norm出力に現れ、
その前のq/k/v projection出力は一致した。deterministic時は記録した全activation・logits・勾配が一致した。

モデルも量子化も除いた `scripts/diagnose_segment_reductions.py` で、同一tensorからの
FP32 scatter_add forward差を約1.17e-7、BF16 gather backward差を約0.00767（相対L2）として再現した。
deterministicにすると両者は0。BF16 gatherのFP32対照に対する誤差も約0.00599から約0.00235へ減少した。
したがって、forwardのreduction順序差とbackwardの低精度集約差は別に存在する。
FP32 DenseからFP32 BitNetへの差の増幅は離散量子化の感度と整合する。
この条件の再実行差をCross Attention数式の不一致と断定しない。

両候補をdeterministicにしても、ReferenceとChunkedの最大勾配相対L2は
BF16 BitNet=0.00736、FP32 BitNet=0.05993、BF16 Dense=0.00653、FP32 Dense=3.63e-6。
reductionの順序を固定することと、異なる数値実装を同じ丸めにすることは別である。
Chunkedを既定にせず、productionのdeterministicを強制していない。
`bench_arbor_full.py --deterministic` を診断用に追加し、precision/reduction条件をJSONに明示した。
compiled low-bit backward、実学習での品質への影響、速度・VRAMとの交換条件は未検証。
TRAIN-07全体の完了とはせず、eager再実行差の説明を検証済みの対象範囲とする。

### 新規83M pilot / TRAIN-04 / TRAIN-05

削除後に標準83M（82,993,920 parameters）を新規初期化し、seed42、512 steps、524,288 bytes学習。
既存の8ドメインtrain/validation Parquetを入力として別々のraw file snapshotを作成した。
元文書をround-robinし、UTF-8と改行2bytesを連結する連続byte streamで、標準本走の混合比の再現ではない。
train/validation間の文書SHA256重複は0。データrevisionは元manifest、各Parquetと新raw fileのSHA256、
構成・順序は `logs/wsl_model_audit_20261204/fresh_corpus/manifest.json` に記録した。
AMP BF16 / parameter FP32、AdamW FP32、lr4e-4、warmup32、window512、batch1×1024、
compileなし、deterministic、num_workers=0、shuffleなし、data.resume_mode=exact。
学習74.66秒（保存と診断を含む）。短期pilotであり83Mの十分学習やサイズ優位を意味しない。

起動時にfile: validationが自動文書ハッシュ生成でHFパス扱いされ失敗したため、
失敗ログを保持し、別runで自動validationを無効にした。
raw fileに文書境界の除外規約はなく、この自動処理への対応は今回実装していない。
独立したheld-outファイルと診断文を使う。失敗を成功数へ含めない。

step256から別runへexact復元してstep512まで実行した。
再開後256batchの入力・labels等のtensor SHA256、LR、全parameterの勾配norm、
sampled update normが一致。最終の全82,993,920 weight要素もbitwise一致、相対L2=0、
consumed bytesは双方524,288。日時は連続run=2026-12-04T13:44:58.605389+00:00、
再開run=2026-12-04T13:46:53.694163+00:00。
`fresh_exact_comparison.json` に結果を記録した。
全gradient tensor自体は保存しておらず、そのbitwise一致とは報告しない。
固定raw file・shuffleなしのByteLMという範囲でVerified。
Arborのpacker/Entropy stateやshuffle buffer、実remote sourceを含むTRAIN-05全体はPartially Fixed。

新しいstep512をstrict復元し、JA/EN/code、EOS後も連続する同一論理文脈、threshold2.0、
min1/maxなしでfull / stream(chunk1,7,32,64) / cachedを比較した。
FP32/BF16とも全観測境界が一致した。entropy最大絶対差はFP32で9.54e-6、BF16で0.03621。
BF16の最小threshold marginはJA=0.01029、EN=0.28022、code=0.06154。
全要素のentropy厳密一致や、未観測の閾値近傍での境界一致は保証しない。
短い診断文であり、windowを超える長文・PAD有効長・各文書条件を網羅したTRAIN-04の完了ではない。

### 検証コマンドと結果

GPU回帰（新規deterministic Cross Attention replay4件を含む）:

```bash
CUDA_HOME=/home/hikar/.venv/lib/python3.14/site-packages/nvidia/cu13 \
ARBOR_TORCH_EXTENSIONS_DIR=/tmp/arbor-wsl-model-audit-extensions \
PYTHONDONTWRITEBYTECODE=1 TORCHINDUCTOR_CACHE_DIR=/tmp/arbor-wsl-model-audit-inductor \
TRITON_CACHE_DIR=/tmp/arbor-wsl-model-audit-triton .venv/bin/python -m pytest -q -p no:cacheprovider \
tests/test_gpu_review.py tests/test_review_contracts.py tests/test_review_regressions.py \
tests/test_checkpoint.py tests/test_byte_dataset.py tests/test_patch_packer.py
```

**165 passed / 0 failed / 0 skipped**（71.95秒）。境界Extensionは既存WSL toolkitで/tmpへビルド成功。
その後のtimestamp / cleanup回帰は
`.venv/bin/python -m pytest tests/test_checkpoint.py tests/test_checkpoint_cleanup.py -q -p no:cacheprovider`:
**23 passed / 0 failed / 0 skipped**。GPU165件をその後もう一度全実行したという意味ではない。
`audit_entropy_context.py --tiny --cached` もCPU fixtureで境界一致を確認した。

勾配・reduction・復元比較の再現コマンド（outputは未使用の名前にする）:

```bash
.venv/bin/python scripts/diagnose_gradient_replay.py --output NEW/gradient_bf16_bitnet.json
.venv/bin/python scripts/diagnose_gradient_replay.py --dtype fp32 --output NEW/gradient_fp32_bitnet.json
.venv/bin/python scripts/diagnose_gradient_replay.py --no-bitnet --output NEW/gradient_bf16_dense.json
.venv/bin/python scripts/diagnose_gradient_replay.py --dtype fp32 --no-bitnet --output NEW/gradient_fp32_dense.json
.venv/bin/python scripts/diagnose_segment_reductions.py --output NEW/reductions.json
.venv/bin/python scripts/compare_exact_resume.py \
  --continuous logs/wsl_model_audit_20261204/fresh_entropy83m_seed42_manualeval \
  --resumed logs/wsl_model_audit_20261204/fresh_entropy83m_seed42_exactresume \
  --split 256 --final-step 512 --output NEW/exact.json
```

学習は既存 `scripts/run_research_pilot.py` のproduction trainer経路を使用した。
`run(config_path, record_batches=True)` とdeterministic指定の実コマンド、
config・source snapshot・gradient/LR/batch記録は各新規runのmanifest/logに保持する。
通常の既定実装や既存28件のIssue追跡は削除・解決扱いにしていない。

### 新規1B / RESEARCH-03 — 内容の寄与を検出、十分学習での設計判断は Needs Experiment

上記の新規83M step512を凍結し、標準の名目1B本体をseed42から512 steps学習した。
Local/Globalとも既存BitNet、Local window=null、entropy threshold2.0 / min1 / maxなし。
実際のoptimizer・packer・連続source laneを使用し、seq_patches512 / max_bytes1024 / batch1、
BF16 parameter/AMP、eager STE、FP32 optimizer state、lr8e-4、warmup32、deterministic、
entropy synchronous、compile/low-bit cacheなし。境界規則の長さ均一化は実施していない。
実消費478,669 bytes、全512 stepの観測勾配は有限、peak allocated14.05 GiB。
wall294.96秒（最終保存57.9秒を含む）、steadyログのbytes/s中央値2501.5。
診断hookを含む単一runの費用で、速度改善率やcompiled本走throughputの主張ではない。
保存日時は2026-12-04T13:55:13.406514+00:00。

この新規checkpointをstrict復元し、8ドメイン26文書について4介入×2 Local windowを評価した。
1024-byte条件と、学習時の512 patch枠内に必ず収まる512-byte条件を分けた。
各条件104回のforward。評価文脈の先頭はrequest開始で、学習source laneの途中とは区別する。
raw target数でNLLを合算したBPBは次のとおり（26文書の同一targetsを各介入で評価）。

| request上限 / Local window | raw targets | 正常 | Global zero | 別系列Global | Global位置反転 |
|---|---:|---:|---:|---:|---:|
| 1024 / null | 25,916 | 3.978860 | 4.202749 | 4.005972 | 4.003177 |
| 1024 / 128 | 25,916 | 3.985213 | 4.187761 | 4.012588 | 4.010354 |
| 512 / null | 13,116 | 3.900718 | 4.117618 | 3.930414 | 3.931566 |
| 512 / 128 | 13,116 | 3.904521 | 4.113329 | 3.934911 | 3.935524 |

別系列置換の悪化は約0.027–0.030 BPBで、このpilotではGlobal内容の寄与を検出した。
zero化だけから内容利用を推定せず、置換と位置介入を対照にした。
通常Local全文脈条件で、Global出力の系列間相対L2差の中央値は約0.180（1024-byte評価）。
出力が完全な定数に潰れているという説明だけでは、この結果を説明できない。
最後のWikipedia評価pairではGlobal層に非ゼロ勾配（全体L2約0.00246）が流入した。
Local Encoder層の勾配L2約0.245なども記録したが、parameter数・scaleが違うので
normの大小をそのまま寄与率に読み替えない。

Localの直接残差経路 `d=h` は残る。Local window=nullは全文脈参照可能。
window128介入ではLocalだけの経路はencoder1層＋decoder2層＋hash ngramの有限範囲に制限されるが、
Global経由の情報は残る。これは凍結モデルのmask介入であり、window128で再学習したablationではない。
位置反転は未来のGlobal stateを含み得る診断で、causalな生成品質評価ではない。
別系列の両行に実在する共通patch範囲だけを交換し、共通範囲のBPBも別記録した。
1024-byte英語/codeでは約1024 patchesになり、学習512 patch枠を超えるため512-byte条件と混ぜない。
閾値やpatch長を性能都合で調整していない。

元の100-step探索より広い観測だが、単一seed・0.479MBの学習にすぎない。
Global不要の判断、Local bypassの十分学習後の強さ、アーキテクチャ最終優劣は結論しない。
次は同じ設定の学習量を増やし、複数seed・文脈距離・Local window再学習で寄与の推移を測る。
境界分布・ドメイン別/距離帯BPB・gradient flow・config・source/data hashesは
`docs/experiments/wsl_model_audit_20261204.json` に主要値を残した。

初回の新しい介入scriptは、独立requestの境界数が学習固定512 patch枠を超える場合に
CUDA index errorとなった。これは今回追加した診断側のAPI誤用であり、モデルの境界規則を変更していない。
通常のunpacked forwardと同じ実patch数のtensorを確保するよう修正し、
`tests/test_model_diagnostics.py` の回帰1件成功後、両長さのGPU評価をやり直した。
失敗ログと失敗JSONも保持し、成功値に混ぜていない。

### 新規1Bによる INFER-01/03/06 等 — Partially Fixed

新規checkpointの44-token prompt（日本語、連続EOS、文書再開、UTF-8途中）を使い、
full / incremental decode / parallel prefill / split prefill（位置1,7,17,43）を比較した。

| 精度 | full対decode logits相対L2 / 最大絶対差 | full対prefill相対L2 / 最大絶対差 |
|---|---:|---:|
| BF16 | 0.00193934 / 0.125 | 0.00171976 / 0.0625 |
| FP32 | 1.30693e-5 / 0.00116622 | 6.26331e-8 / 1.90735e-6 |

両精度とも境界差0、44位置のargmax差0。split prefillの最終logitsはparallel prefillと同じ比較値。
右PAD追加で元44位置のlogits差0。未来6byteを変更し、同じ境界・tensor形状に固定する介入でも
先行38位置のlogits差0だった。短いpromptでの因果性とpaddingの確認であり、
SSD、長いopen patch、全context policy、全閾値近傍を検証したとは扱わない。
BF16の0.125等を隠して完全一致と報告せず、境界の一致とlogitsの有限精度差を分けた。

最終に実施したGPUコマンド（前節のCUDA環境を使用、全出力先は独立）:

```bash
.venv/bin/python scripts/diagnose_global_contribution.py \
  --checkpoint logs/wsl_model_audit_20261204/fresh_arbor1b_seed42/step_0000000512 \
  --bytes 1024 --output NEW/global1024.json
.venv/bin/python scripts/diagnose_global_contribution.py \
  --checkpoint logs/wsl_model_audit_20261204/fresh_arbor1b_seed42/step_0000000512 \
  --bytes 512 --output NEW/global512.json
.venv/bin/python scripts/audit_trained_inference.py \
  --checkpoint logs/wsl_model_audit_20261204/fresh_arbor1b_seed42/step_0000000512 \
  --dtype bf16 --output NEW/inference_bf16.json
# FP32も --dtype fp32 / 別outputで実行した。
.venv/bin/python scripts/audit_entropy_context.py \
  --checkpoint logs/wsl_model_audit_20261204/fresh_entropy83m_seed42_manualeval/step_0000000512 \
  --device cuda --dtype fp32 --cached --output NEW/entropy_fp32.json
# BF16も --dtype bf16 / 別outputで実行した。
```

新規学習・再開の実引数/環境変数、完全config、run manifestは同JSONの
`training_invocation` / `effective_run_configs` / 各training項目へ保存した。
生のcheckpoint、optimizer/RNG/data/packer state、log、完全な測定JSONは
`logs/wsl_model_audit_20261204/` に保持し、巨大binaryはコミットに含めない。
ユーザーの区切り指示以降は新しい実験を開始していない。

### 今回の区切りと残課題（既存28件の追跡は継続）

| 項目 | 状態 | 今回の検証範囲と残り |
|---|---|---|
| TRAIN-07 | Partially Fixed | eager再実行差を再現・切り分け。production compiled低精度backwardと品質影響は未検証。 |
| RESEARCH-03 | Needs Experiment | 新規1BのGlobal内容介入・8ドメイン・2長さで寄与を検出。十分学習・複数seed・再学習による設計判断が残る。 |
| TRAIN-04 | Partially Fixed | 新規83MのFP32/BF16 full/stream/cached境界一致。長文/window超過・PAD有効長・閾値近傍の網羅が残る。 |
| INFER-01/03/06等 | Partially Fixed | 実checkpoint/GPUの短文でlogits差・境界・因果性・PADを測定。全状態/SSD/長文は残る。 |
| TRAIN-05 | Partially Fixed | 固定raw file/no shuffleの実83Mで最終全重みbitwise一致。Arbor packer・shuffle・remote sourceを含むexactは残る。 |
| RESEARCH-02 | Needs Experiment | 新規83M pilotのみ。19/38/41/55/83Mの十分学習・複数seed比較は未実施。 |
| RESEARCH-01/06 | Needs Experiment | BLT×BitNet・Static/Entropy・Local BF16/BitNetの品質ablationは未実施。 |
| TRAIN-08/09/10 | Needs Experiment | eager実学習の費用記録のみ。compiled本走の同期/overlap、padding/bucket等の統制比較は未実施。 |
| Native Engine / serving / Windows環境整備 | Deferred | 今回の必須範囲外。実装の削除・巻き戻しや解決扱いはしていない。 |
| 新規checkpointの保存日時 | Verified | 作成UTCを実保存で記録し、legacyは日時不明のまま扱う。 |

追加検証はGPU回帰165件、checkpoint/cleanup23件、診断patch割当1件が成功（いずれもfailed/skip=0）。
起動失敗・中止・初回診断エラーは上記に別記した。
主な変更ファイルは `src/train/checkpoint.py`、`scripts/diagnose_gradient_replay.py`、
`diagnose_segment_reductions.py`、`diagnose_global_contribution.py`、`audit_trained_inference.py`、
`audit_entropy_context.py`、`compare_exact_resume.py`、`run_research_pilot.py`、`bench_arbor_full.py`、
`cleanup_undated_checkpoints.py`、4つの関連testファイル、および本レビュー/experiments JSON。
次の最優先は、今回の再現条件を保ったcompiled low-bit切り分けと、
十分な学習byte予算・複数seedでのGlobal内容寄与の再測定。


### WSL2環境・READMEの追加コミット

前項の `614cada` はモデル検証に関する変更のみをコミットし、開始時から残っていた
README / requirements / env の変更を保持していた。ユーザーの追加指示を受け、
改行コードを除外して差分を確認したところ、実質変更は次の5ファイルだった。
`README.md`、`requirements.txt`、`scripts/env.sh`、`scripts/env_common.sh`、
既に削除されていた `scripts/env313.sh`。その他の既存tracked差分はCRLF/LFのみ。

現在のインストール済みdistributionをmetadataで確認し、requirementsの既存変更が
PyTorch2.15.0+cu134、nvcc/NVVM/CRT13.4.59、runtime13.4.49、CCCL13.3.4.2.1と一致することを確認した。
依存の追加・更新や環境再構築は実施していない。
READMEは現在のPython3.14.4 / Triton3.9.0等と既存環境を再利用する手順を記載した。
過去の1000-step A/Bのtorch2.11+cu128は当時の値を維持し、現在のCUDA版へ書き換えない。
compile threadの説明も実際の既定6と上書き方法に合わせた。

`env.sh`のPython3.12固定includeを、選択した.venvのsysconfigから取得するよう修正した。
CUDA_HOMEはそのPythonのsite-packages内nvidia/cu13から検出し、既存指定を尊重する。
旧env313 launcherの削除を記録したが、Python環境自体は削除していない。

検証コマンド: `bash -n scripts/env.sh scripts/env_common.sh`、および別shellで
`unset CUDA_HOME; source scripts/env.sh` の後、Python.h / nvccの存在とPATHを確認した。
結果はPython3.14.4、torch2.15.0+cu134、include=/usr/include/python3.14、
CUDA_HOME=/home/hikar/.venv/lib/python3.14/site-packages/nvidia/cu13、compile threads=6。
構文検査・source確認は成功。モデルの追加実験は開始していない。
