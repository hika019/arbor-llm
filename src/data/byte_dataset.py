"""バイト直 streaming データローダ.

設計方針:
- 全件メモリ展開はしない。HF datasets の `streaming=True` で逐次取得。
- ローカル shard を使う場合も mmap (numpy memmap) で参照のみ、コピーしない。
- 再開時の連続性のため、(shard_index, byte_offset, samples_emitted) を
  state_dict で保存・復元できる。
- backend=`hf` (HF streaming) と `local` (ローカルファイル mmap) の 2 種類を持つ.
"""
from __future__ import annotations

import mmap
import copy
import hashlib
import json
import os
import itertools
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import torch
from torch.utils.data import DataLoader, IterableDataset

from src.data.eval_split import doc_hash
from src.data.text_filter import evaluate_text_filter
from src.data.text_filter import resolve_text_filter_config


@dataclass
class _ResumeState:
    samples_emitted: int = 0
    shard_index: int = 0
    byte_offset: int = 0
    extra: dict[str, Any] = field(default_factory=dict)



# pyarrow の parquet デコードスレッド数。datasets streaming は 1 プロセス内で全 source を
# 同時に開くので、既定 (CPU 数 = 20) だと source ごとにスレッド分の作業バッファが居座る。
# 2 で 5000 rows/5s 出るので学習 (数十 rows/s) には十分。環境変数 ARBOR_ARROW_THREADS で上書き。
_ARROW_THREADS = int(os.environ.get("ARBOR_ARROW_THREADS", "2"))
# parquet source の読み出し単位 (行)。row group 丸ごと読みを避けて host RAM を抑える
_PARQUET_BATCH_ROWS = 256


class StatefulShuffle:
    """Bounded row shuffle with explicit buffer, RNG and upstream cursor state.

    Unlike HF's shuffle state, this state includes every prefetched row. Column
    transforms belong upstream; no whole-dataset materialization is required.
    """
    def __init__(self, source, buffer_size: int, seed: int):
        if buffer_size < 1:
            raise ValueError("shuffle buffer_size must be positive")
        self.source, self.buffer_size, self.seed = source, buffer_size, seed
        self.epoch = int(getattr(source, "epoch", 0))
        self.buffer = []
        self.rng = random.Random(seed + self.epoch)
        self.exhausted = False

    def __iter__(self):
        it = iter(self.source)
        while not self.exhausted and len(self.buffer) < self.buffer_size:
            try:
                self.buffer.append(next(it))
            except StopIteration:
                self.exhausted = True
        while self.buffer:
            idx = self.rng.randrange(len(self.buffer))
            row = self.buffer[idx]
            try:
                if self.exhausted:
                    raise StopIteration
                self.buffer[idx] = next(it)
            except StopIteration:
                self.exhausted = True
                self.buffer.pop(idx)
            yield row

    def state_dict(self):
        if not hasattr(self.source, "state_dict"):
            raise RuntimeError("stateful shuffle requires an upstream state_dict cursor")
        return copy.deepcopy(dict(buffer=self.buffer, rng=self.rng.getstate(),
                                  source=self.source.state_dict(), epoch=self.epoch,
                                  exhausted=self.exhausted, buffer_size=self.buffer_size))

    def load_state_dict(self, state):
        if state["buffer_size"] != self.buffer_size:
            raise ValueError("shuffle buffer_size mismatch")
        self.epoch = state["epoch"]
        if hasattr(self.source, "set_epoch"):
            self.source.set_epoch(self.epoch)
        self.source.load_state_dict(copy.deepcopy(state["source"]))
        self.buffer = copy.deepcopy(state["buffer"])
        self.rng.setstate(state["rng"])
        self.exhausted = state["exhausted"]

    def set_epoch(self, epoch):
        self.epoch = epoch
        if hasattr(self.source, "set_epoch"):
            self.source.set_epoch(epoch)
        self.buffer = []
        self.exhausted = False
        self.rng = random.Random(self.seed + epoch)


def _load_hf_streaming(path: str, name: str | None, split: str | None, spec: dict):
    """HF dataset を streaming で開く (load_dataset(streaming=True) 相当 + 省メモリ設定).

    `data_files` を指定すると path は "json" / "parquet" 等の builder 名として扱い、
    Hub 上の生ファイルを直接 stream する (例: script 型で datasets 4.x が読めない
    repo の `hf://datasets/<repo>/<dir>/*.jsonl.zst`)。.zst は zstandard が必要。

    parquet source は pyarrow の pre_buffer (row group 先読み cache、解放されず
    source あたり +400MB 居座る) を切る: 1 source +415MB → +136MB (fineweb-2 実測)。
    28 source 混合の entropy_lm で dataloader だけで host RAM 19GB を食い、本走と
    同居して WSL ごと OOM した (2026-09-16)。
    """
    import pyarrow as pa
    from datasets import load_dataset_builder
    from datasets.packaged_modules.parquet.parquet import ParquetConfig

    if pa.cpu_count() > _ARROW_THREADS:
        pa.set_cpu_count(_ARROW_THREADS)
        pa.set_io_thread_count(_ARROW_THREADS)
    kwargs: dict = {}
    if spec.get("revision"):
        kwargs["revision"] = spec["revision"]
    if spec.get("data_files"):
        data_files = spec["data_files"]
        if isinstance(data_files, str) and "://" not in data_files:
            data_files = os.path.expanduser(data_files)   # ローカルは ~ 表記を許す (マシン間で共通の config)
        if spec.get("prepare"):
            # HF から直接読めないデータ (例: ReazonSpeech の書き起こし) を data_files の親ディレクトリに
            # 用意する。完了印があれば何もしない (src/data/prepare.py)
            from src.data.prepare import ensure_prepared

            if not isinstance(data_files, str):
                raise ValueError("prepare を使う source の data_files は 1 つの glob 文字列にすること")
            ensure_prepared(spec["prepare"], Path(data_files).parent)
        kwargs["data_files"] = data_files
    builder = load_dataset_builder(path, name=name, **kwargs)
    if isinstance(builder.config, ParquetConfig):
        import pyarrow.dataset as pds

        builder.config.fragment_scan_options = pds.ParquetFragmentScanOptions(pre_buffer=False)
        # 既定の batch は row group 丸ごと (fineweb 系で数万行) かつ全列を展開するため、
        # 大きい web source 1 つで ~1GB が常駐し、28 source 混合の ByteLM 学習で host RSS が
        # 21GB に達して止めた (2026-09-26)。使う列だけを小さい batch で読む。
        builder.config.batch_size = int(spec.get("parquet_batch_rows", _PARQUET_BATCH_ROWS))
        columns = [spec.get("conversation_column") or spec.get("text_column", "text")]
        if spec.get("min_score") is not None:
            columns.append(spec.get("score_column", "score"))
        builder.config.columns = columns
    return builder.as_streaming_dataset(split=split)


def _restart_stream_next_epoch(stream):
    """読み切った source を次の epoch として頭から読み直す.

    HF IterableDataset は load_state_dict で受け取った状態を覚えていて、epoch が保存時と同じ間は
    iter() のたびに再適用する。epoch を進めずに iter() し直すと、resume 後は毎周「checkpoint 時点の
    位置」から再開して前半を二度と読まず、そのたびに shuffle buffer も充填し直していた
    (ByteLM 学習で 50 step ごとに 3〜4 回 "Loading a state dict of a shuffle buffer" が出て
    17 万 → 13.5 万 bytes/s、2026-09-26)。set_epoch で epoch を進めれば状態は適用されず、
    shuffle 順も周ごとに変わる (HF は seed + epoch で shuffle する)。
    """
    if hasattr(stream, "set_epoch"):
        stream.set_epoch(int(getattr(stream, "epoch", 0)) + 1)
    return iter(stream)


class ByteStreamDataset(IterableDataset):
    """バイト列を context_length に区切って (input_ids, labels) を yield する.

    バックエンドは HuggingFace datasets の streaming iterator。テキスト列を
    UTF-8 バイトに変換し、リングバッファで詰めてから固定長に切り出す。
    全件メモリ展開しない。
    """

    def __init__(self, source: str | None = None, context_length: int = 2048,
                 split: str = "train", shuffle_buffer: int = 0,
                 text_column: str = "text", byte_offset: int = 4,
                 sources: list[dict[str, Any]] | None = None,
                 packing: str = "concat",
                 eos_token_id: int = 2,
                 pad_token_id: int = 3,
                 seed: int = 42,
                 skip_samples: int = 0,
                 name: str | None = None,
                 revision: str | None = None,
                 sft_loss_on: str = "completion",
                 sft_add_eos: bool = True,
                 contiguous: bool = False,
                 exclude_doc_hashes: frozenset[bytes] | None = None,
                 resume_mode: str = "best_effort",
                 data_files: Any = None,
                 text_filter: Any = None,
                 min_score: float | None = None,
                 score_column: str | None = None,
                 conversation_column: str | None = None,
                 max_epochs: int | None = None,
                 prepare: str | None = None) -> None:
        """byte_offset: バイト値 b を token id (b + offset) に写す.

        BLT は 0..3 を BOE/BOS/EOS/BPE の特殊 ID として使い, 生バイトは
        OFFSET=4 から始まる (vocab_size = OFFSET + 256 = 260). stub model
        ではこの分離が不要なので 0 でも回るが, 実 BLT を使う場合は 4 にする.

        ソース指定は 2 通り:
        - `source`: 単一データセット (str). `file:` prefix でローカル mmap.
        - `sources`: 複数データセットを重み付き混合 (list[dict]). 各要素は
          `{path, name?, weight?, text_column?, split?, data_files?}`. weight は確率に正規化し
          datasets.interleave_datasets で行レベルに混ぜる (例: 日本語 60% + 英語 40%).
          ローカル file: は混合対象外 (HF streaming のみ).
        """
        super().__init__()
        if sources:
            self.sources = [dict(s) for s in sources]
            self.source = None
        else:
            if not source:
                raise ValueError("source または sources のどちらかが必要")
            self.sources = None
            self.source = source
        self.context_length = context_length
        self.split = split
        self.shuffle_buffer = shuffle_buffer
        self.text_column = text_column
        self.name = name
        self.revision = revision
        self.data_files = data_files
        self.text_filter = text_filter
        self.min_score = min_score
        self.score_column = score_column
        self.conversation_column = conversation_column
        self.max_epochs = max_epochs
        self.prepare = prepare
        self.byte_offset = byte_offset
        self.packing = packing
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        self.seed = seed
        self.skip_samples = skip_samples
        self.sft_loss_on = sft_loss_on          # completion | all
        self.sft_add_eos = sft_add_eos
        # True: 各 sample を source の流れの連続した context_length byte にする (PatchPacker 用、labels なし)
        if contiguous and packing != "document":
            raise ValueError("contiguous は packing=document 専用")
        self.contiguous = bool(contiguous)
        # 評価文書の内容ハッシュ (src/data/eval_split.py)。一致する文書は読まない
        self.exclude_doc_hashes = exclude_doc_hashes or frozenset()
        # True なら各 source の準備 (shard 取得 + shuffle buffer 充填) の開始/完了を print
        self.verbose = False
        # 複数 source の open と初回充填 (shuffle buffer) を並列化する
        self.parallel_source_init = True
        self._state = _ResumeState()
        if resume_mode not in ("exact", "best_effort"):
            raise ValueError("data.resume_mode must be exact or best_effort")
        self.resume_mode = resume_mode
        if resume_mode == "exact":
            # Concurrent first-row prefetch lives in an itertools.chain and
            # would otherwise be outside the serializable upstream cursor.
            self.parallel_source_init = False
        self.resume_manifest = dict(source=self.source, sources=self.sources, revision=self.revision,
                                    context_length=context_length, packing=packing, contiguous=contiguous,
                                    seed=seed, shuffle_buffer=shuffle_buffer, byte_offset=byte_offset,
                                    eos=eos_token_id, pad=pad_token_id,
                                    exclude_doc_hashes=sorted(h.hex() for h in self.exclude_doc_hashes))
        if resume_mode == "exact":
            if packing == "sft":
                raise ValueError("exact resume is not supported for SFT")
            if self.source and self.source.startswith("file:"):
                path = Path(self.source[5:]).expanduser()
                with path.open("rb") as stream:
                    self.resume_manifest["file_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
            else:
                import re
                specs = self.sources or [{
                    "revision": self.revision,
                    "data_files": self.data_files,
                    "prepare": self.prepare,
                }]
                for spec in specs:
                    if spec.get("local_manifest"):
                        manifest_path = Path(spec["local_manifest"]).resolve()
                        content = manifest_path.read_bytes()
                        if hashlib.sha256(content).hexdigest() != spec.get("local_manifest_sha256"):
                            raise ValueError("local snapshot manifest hash mismatch")
                        manifest = json.loads(content)
                        if manifest.get("status") != "ready" or not manifest.get("files"):
                            raise ValueError("local snapshot must be complete")
                        declared = spec.get("data_files")
                        if spec.get("path") != "parquet" or not isinstance(declared, dict):
                            raise ValueError("local snapshots require explicit parquet split files")
                        if any(not isinstance(paths, list) or not paths for paths in declared.values()):
                            raise ValueError("snapshot split files must be nonempty lists")
                        actual = {split: {Path(p).resolve() for p in paths} for split, paths in declared.items()}
                        expected = {}
                        for item in manifest["files"]:
                            path = (manifest_path.parent / item["path"]).resolve()
                            if not path.is_relative_to(manifest_path.parent):
                                raise ValueError("snapshot file escapes manifest directory")
                            with path.open("rb") as stream:
                                if hashlib.file_digest(stream, "sha256").hexdigest() != item["sha256"]:
                                    raise ValueError(f"local snapshot file hash mismatch: {path}")
                            expected.setdefault(item["split"], set()).add(path)
                        if actual != expected or spec.get("prepare"):
                            raise ValueError("local snapshot file set mismatch")
                    else:
                        if not re.fullmatch(r"[0-9a-fA-F]{40}", spec.get("revision") or ""):
                            raise ValueError("exact resume requires immutable 40-hex dataset revisions for every source")
                        if spec.get("data_files") or spec.get("prepare"):
                            raise ValueError("exact resume requires repository snapshots or file: data; external data_files are not fingerprinted")

    # --- state_dict: 学習ループから保存/復元される -----------------------
    def state_dict(self) -> dict[str, Any]:
        state = copy.deepcopy(self._state.__dict__)
        state["resume_contract"] = dict(mode=self.resume_mode, manifest=copy.deepcopy(self.resume_manifest))
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        state = copy.deepcopy(state)
        contract = state.pop("resume_contract", None)
        if self.resume_mode == "exact" and (
            contract is None or contract.get("mode") != "exact"
            or contract.get("manifest") != self.resume_manifest
        ):
            raise ValueError("exact resume data manifest mismatch or legacy checkpoint")
        self._state = _ResumeState(**state)

    # --- iterator: 1 サンプル = context_length+1 バイト ------------------
    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        # backend は source の prefix で判定: 'file:' で始まればローカル mmap.
        if self.source is not None and self.source.startswith("file:"):
            yield from self._iter_local_file(self.source[len("file:"):])
            return
        if self.packing == "document":
            yield from self._iter_hf_document_packed()
            return
        if self.packing == "sft":
            yield from self._iter_hf_sft()
            return
        if self.packing != "concat":
            raise ValueError(f"unknown data.packing: {self.packing}")
        yield from self._iter_hf_stream()

    # --- SFT: 会話 1 件 = 1 サンプル, 応答部分のみ loss --------------------
    _ROLE_MARKERS = {
        "user": "user", "human": "user", "prompter": "user",
        "assistant": "assistant", "gpt": "assistant", "bot": "assistant",
        "system": "system",
    }

    def _messages_from_row(self, row: dict, fmt: str) -> list[tuple[str, str]] | None:
        """データ行を (role, content) のターン列へ正規化する."""
        if fmt == "instruction":
            instr = (row.get("instruction") or "").strip()
            inp = (row.get("input") or "").strip()
            out = (row.get("output") or "").strip()
            if not instr or not out:
                return None
            user = f"{instr}\n\n{inp}" if inp else instr
            return [("user", user), ("assistant", out)]
        if fmt == "messages":
            conv = row.get("conversations") or row.get("messages") or []
            msgs: list[tuple[str, str]] = []
            for turn in conv:
                role = self._ROLE_MARKERS.get(str(turn.get("role", "")).lower())
                content = (turn.get("content") or turn.get("value") or "").strip()
                if role is None or not content:
                    continue
                msgs.append((role, content))
            # 末尾が assistant で終わる (loss 対象がある) ことを保証
            while msgs and msgs[-1][0] != "assistant":
                msgs.pop()
            return msgs if any(r == "assistant" for r, _ in msgs) else None
        raise ValueError(f"unknown sft_format: {fmt}")

    def _render_sft_sample(self, messages: list[tuple[str, str]]) -> dict[str, torch.Tensor] | None:
        """(role, content) 列を token 列 + 応答のみ loss の labels に変換する.

        chat template: 各ターンを ``<|role|>\n{content}`` として連結。
        user/system は改行区切り、assistant は末尾に EOS を付け、
        assistant の content(+EOS)だけ loss 対象 (それ以外は -100)。
        """
        off = self.byte_offset
        loss_all = self.sft_loss_on == "all"
        tokens: list[int] = []
        is_target: list[bool] = []
        for role, content in messages:
            for b in f"<|{role}|>\n".encode("utf-8"):
                tokens.append(b + off)
                is_target.append(False)
            tgt = loss_all or (role == "assistant")
            for b in content.encode("utf-8"):
                tokens.append(b + off)
                is_target.append(tgt)
            if role == "assistant":
                if self.sft_add_eos:
                    tokens.append(self.eos_token_id)
                    is_target.append(True)
            else:
                tokens.append(ord("\n") + off)
                is_target.append(False)

        block = self.context_length + 1
        tokens = tokens[:block]
        is_target = is_target[:block]
        if len(tokens) < 2 or not any(is_target[1:]):
            return None  # loss 対象が残っていない (全マスク) サンプルは捨てる

        input_ids = tokens[:-1]
        labels = [
            tok if is_target[i + 1] else -100
            for i, tok in enumerate(tokens[1:])
        ]
        # context_length へ pad (labels は -100 で埋める)
        pad_n = self.context_length - len(input_ids)
        if pad_n > 0:
            input_ids = input_ids + [self.pad_token_id] * pad_n
            labels = labels + [-100] * pad_n
        fill = sum(1 for t in tokens if t != self.pad_token_id)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "fill_ratio": torch.tensor(fill / max(self.context_length, 1), dtype=torch.float32),
        }

    def _iter_hf_sft(self) -> Iterator[dict[str, torch.Tensor]]:
        import datasets  # noqa: F401 - 未インストール検出 (ImportError) 用

        specs = self.sources or [{
            "path": self.source, "name": self.name, "revision": self.revision,
            "split": self.split, "weight_bytes": 1.0,
            "sft_format": "messages",
        }]
        streams = []
        for s in specs:
            ds = _load_hf_streaming(s["path"], s.get("name"), s.get("split", self.split), s)
            if self.shuffle_buffer > 0:
                ds = (StatefulShuffle(ds, self.shuffle_buffer, self.seed) if self.resume_mode == "exact"
                      else ds.shuffle(buffer_size=self.shuffle_buffer, seed=self.seed))
            streams.append(ds)
        iters = [iter(ds) for ds in streams]
        fmts = [s.get("sft_format", "messages") for s in specs]
        weights = [float(s.get("weight_bytes", s.get("weight", 1.0))) for s in specs]
        active = [True] * len(streams)
        rng = random.Random(self.seed + self._state.samples_emitted)
        # coarse resume: 既に emit 済みの分を読み飛ばす
        skip = int(self._state.samples_emitted)

        while any(active):
            live = [i for i in range(len(streams)) if active[i]]
            idx = rng.choices(live, weights=[weights[i] for i in live], k=1)[0]
            try:
                row = next(iters[idx])
            except StopIteration:
                active[idx] = False
                continue
            messages = self._messages_from_row(row, fmts[idx])
            if not messages:
                continue
            sample = self._render_sft_sample(messages)
            if sample is None:
                continue
            if skip > 0:
                skip -= 1
                continue
            self._state.samples_emitted += 1
            yield sample

    def _build_hf_stream(self):
        """単一/複数ソースを HF streaming の行イテレータに組み立てる.

        複数の場合は各ソースを "text" 列に正規化してから weight を確率に
        正規化し interleave_datasets で混ぜる. seed 固定なので skip ベースの
        resume でも同じ順序を再現できる.
        """
        import datasets  # noqa: F401 - 未インストール検出 (ImportError) 用

        def _one(path, name, col, split, revision=None, skip_samples=0, data_files=None):
            spec = {"revision": revision, "data_files": data_files}
            ds = _load_hf_streaming(path, name, split, spec)
            if col != "text":
                ds = ds.rename_column(col, "text")
            ds = ds.select_columns(["text"])  # スキーマ衝突回避 (混合時)
            if skip_samples:
                ds = ds.skip(int(skip_samples))
            return ds

        if not self.sources:
            ds = _one(
                self.source, self.name, self.text_column, self.split,
                self.revision, self.skip_samples, self.data_files,
            )
            if self.shuffle_buffer > 0:
                ds = (StatefulShuffle(ds, self.shuffle_buffer, self.seed) if self.resume_mode == "exact"
                      else ds.shuffle(buffer_size=self.shuffle_buffer, seed=self.seed))
            return ds

        from datasets import interleave_datasets

        streams, weights = [], []
        for s in self.sources:
            streams.append(_one(
                s["path"], s.get("name"),
                s.get("text_column", self.text_column),
                s.get("split", self.split),
                s.get("revision"),
                s.get("skip_samples", self.skip_samples),
                s.get("data_files"),
            ))
            weights.append(float(s.get("weight_bytes", s.get("weight", 1.0))))
        total = sum(weights) or 1.0
        probs = [w / total for w in weights]
        # all_exhausted: 巨大コーパスでは実質無限。比率を保ちつつ枯渇分は再サンプル.
        ds = interleave_datasets(
            streams, probabilities=probs, seed=self.seed,
            stopping_strategy="all_exhausted",
        )
        if self.shuffle_buffer > 0:
            # source ごとに shuffle すると buffer_size * source数 の行を保持し、
            # WSL の小さめの RAM 上限では OOM になりやすい。混合後に一度だけ shuffle する。
            ds = (StatefulShuffle(ds, self.shuffle_buffer, self.seed) if self.resume_mode == "exact"
                      else ds.shuffle(buffer_size=self.shuffle_buffer, seed=self.seed))
        return ds

    def _build_hf_source_streams(self):
        """Return per-source HF streams normalized to a ``text`` column."""
        import datasets  # noqa: F401 - 未インストール検出 (ImportError) 用

        single_spec: dict[str, Any] = {
            "path": self.source,
            "name": self.name,
            "revision": self.revision,
            "text_column": self.text_column,
            "split": self.split,
            "weight_bytes": 1.0,
        }
        for key, val in (
            ("data_files", self.data_files),
            ("text_filter", self.text_filter),
            ("min_score", self.min_score),
            ("score_column", self.score_column),
            ("conversation_column", self.conversation_column),
            ("max_epochs", self.max_epochs),
            ("prepare", self.prepare),
        ):
            if val is not None:
                single_spec[key] = val
        specs = self.sources or [single_spec]
        def build_one(idx: int, s: dict[str, Any]):
            t0 = time.perf_counter()
            ds = _load_hf_streaming(s["path"], s.get("name"), s.get("split", self.split), s)
            if self.verbose:
                print(f"[data] source {s.get('id') or s.get('path')}: opened ({time.perf_counter() - t0:.1f}s)",
                      flush=True)
            conv_col = s.get("conversation_column")
            if conv_col:
                # 会話リスト ([{role, content}, ...]) の列を持つ source (例: llm-jp/magpie-sft-v1.0) は
                # 発話本文を空行でつないだ 1 文書にする (事前学習用。役割タグは付けない)
                ds = ds.map(
                    lambda row: {"text": "\n\n".join(
                        str(m.get("content") or m.get("value") or "") for m in (row[conv_col] or [])
                    )},
                    remove_columns=[conv_col],
                )
                col = "text"
            else:
                col = s.get("text_column", self.text_column)
            keep = [col]
            # min_score 指定の source は数値スコア列を残し next_doc_bytes で足切りする
            # (例: fineweb-2-edu-japanese は edu score でノイズ web を落として初めて
            #  「教育フィルタ版」として機能する。無指定なら従来どおり text のみ)。
            if s.get("min_score") is not None:
                sc_col = s.get("score_column", "score")
                if sc_col != "text":
                    keep.append(sc_col)
            # 先に列を絞ってから改名する (例: oasst2-135k-ja は原文 "text" と訳文 "text_ja" の
            # 両方を持ち、text_ja → text の改名が既存の text 列と衝突する)
            ds = ds.select_columns(keep)
            if col != "text":
                ds = ds.rename_column(col, "text")
            skip_samples = int(s.get("skip_samples", self.skip_samples))
            if skip_samples:
                ds = ds.skip(skip_samples)
            if self.shuffle_buffer > 0:
                # Divide the configured buffer across sources to avoid multiplying memory use.
                per_source_buffer = max(1, self.shuffle_buffer // max(len(specs), 1))
                ds = (StatefulShuffle(ds, per_source_buffer, self.seed + idx) if self.resume_mode == "exact"
                      else ds.shuffle(buffer_size=per_source_buffer, seed=self.seed + idx))
            return ds

        # source を開く処理 (Hub のファイル一覧解決。大きい repo は 30s 超) は
        # source ごとに独立なので並列に行う。
        t_all = time.perf_counter()
        if self.verbose:
            print(f"[data] {len(specs)} source を開いています (Hub のファイル一覧解決、並列)...", flush=True)
        if self.parallel_source_init and len(specs) > 1:
            from concurrent.futures import ThreadPoolExecutor
            from tqdm.auto import tqdm

            # HF builders use tqdm.contrib.concurrent.ensure_lock. If several
            # source-open threads first enter with no lock, each context can
            # delete the same class attribute on exit. Initialize it before
            # launching workers; keep the independent source opens parallel.
            tqdm.get_lock()
            with ThreadPoolExecutor(max_workers=len(specs), thread_name_prefix="source-open") as ex:
                streams = list(ex.map(build_one, range(len(specs)), specs))
        else:
            streams = [build_one(idx, s) for idx, s in enumerate(specs)]
        if self.verbose:
            print(f"[data] 全 source open 完了 ({time.perf_counter() - t_all:.1f}s)", flush=True)
        return streams, [dict(s) for s in specs]

    def _iter_hf_stream(self) -> Iterator[dict[str, torch.Tensor]]:
        try:
            ds = self._build_hf_stream()
        except ImportError as e:
            raise RuntimeError("`datasets` が必要 (pip install datasets)") from e
        if self.resume_mode == "exact" and (
            not hasattr(ds, "state_dict") or not hasattr(ds, "load_state_dict")
        ):
            raise ValueError("exact resume requires a stateful upstream stream")

        block = self.context_length + 1
        off = self.byte_offset

        # 正確 resume: datasets の state_dict API でストリーム位置を復元する
        # (旧来の「最初から流し直して skip」はデータ量に比例して遅い)。
        # exact: StatefulShuffle includes buffer/RNG. best_effort: HF shuffle
        # still cannot restore its buffer; preserve the legacy ordering policy.
        hf_state = self._state.extra.get("hf_state")
        ring = bytearray(self._state.extra.get("ring", b""))
        skip = 0
        if hf_state is not None and hasattr(ds, "load_state_dict"):
            ds.load_state_dict(hf_state)
        else:
            ring.clear()
            skip = self._state.samples_emitted  # 旧 checkpoint 向け fallback

        for row in ds:
            text = row.get("text")
            if not text:
                continue
            ring.extend(text.encode("utf-8", errors="ignore"))
            ring.extend(b"\n")
            row_state = ds.state_dict() if hasattr(ds, "state_dict") else None
            while len(ring) >= block:
                chunk = bytes(ring[:block])
                del ring[:block]
                if skip > 0:
                    skip -= 1
                    continue
                buf = torch.frombuffer(bytearray(chunk), dtype=torch.uint8).long() + off
                ids = buf[:-1]
                tgt = buf[1:]
                self._state.samples_emitted += 1
                if row_state is not None:
                    self._state.extra["hf_state"] = row_state
                    self._state.extra["ring"] = bytes(ring)
                yield {"input_ids": ids, "labels": tgt}

    def _iter_hf_document_packed(self) -> Iterator[dict[str, torch.Tensor]]:
        """Yield fixed-length samples while preserving document boundaries.

        Short documents are packed as ``doc EOS doc EOS ...``. Labels whose
        target crosses from an EOS token into the next document are masked with
        ``-100``. Until model-side attention reset exists, each sample contains
        documents from only one source.
        """
        try:
            streams, specs = self._build_hf_source_streams()
        except ImportError as e:
            raise RuntimeError("`datasets` が必要 (pip install datasets)") from e

        source_count = len(streams)
        if self.resume_mode == "exact" and any(
            not hasattr(s, "state_dict") or not hasattr(s, "load_state_dict") for s in streams
        ):
            raise ValueError("exact resume requires stateful upstream streams")
        document_stream_states = list(
            self._state.extra.get("document_stream_states", [None for _ in range(source_count)])
        )
        if len(document_stream_states) != source_count:
            document_stream_states = [None for _ in range(source_count)]
        for stream, stream_state in zip(streams, document_stream_states):
            if stream_state is not None and hasattr(stream, "load_state_dict"):
                # HF IterableDataset は保存時の epoch と一致するときだけ状態を適用する。
                # 読み切った source は set_epoch で epoch を進めて読み直すので、保存時の epoch に揃える
                if hasattr(stream, "set_epoch") and isinstance(stream_state, dict) and "epoch" in stream_state:
                    stream.set_epoch(int(stream_state["epoch"]))
                stream.load_state_dict(stream_state)

        document_pack_states = list(
            self._state.extra.get("document_pack_states", [{} for _ in range(source_count)])
        )
        if len(document_pack_states) != source_count:
            document_pack_states = [{} for _ in range(source_count)]

        source_iters = [iter(ds) for ds in streams]
        weights = [float(s.get("weight_bytes", s.get("weight", 1.0))) for s in specs]
        total_weight = sum(weights) or 1.0
        probs = [w / total_weight for w in weights]
        emitted_source_bytes = list(
            self._state.extra.get("emitted_source_bytes", [0 for _ in specs])
        )
        emitted_source_docs = list(
            self._state.extra.get("emitted_source_docs", [0 for _ in specs])
        )
        source_epochs = list(self._state.extra.get("source_epochs", [0 for _ in specs]))
        active = [True for _ in specs]
        rng = random.Random(self.seed + self._state.samples_emitted)
        off = self.byte_offset
        block = self.context_length + (0 if self.contiguous else 1)
        source_names = [
            s.get("id") or s.get("name") or s.get("path") or f"source_{i}"
            for i, s in enumerate(specs)
        ]
        source_generators = [
            self._source_document_samples(
                idx, streams, source_iters, specs, source_epochs,
                emitted_source_docs, document_stream_states,
                document_pack_states, block, off,
            )
            for idx in range(len(specs))
        ]

        def choose_source() -> int | None:
            live = [i for i, is_active in enumerate(active) if is_active]
            if not live:
                return None
            if sum(emitted_source_bytes[i] for i in live) == 0:
                return rng.choices(live, weights=[probs[i] for i in live], k=1)[0]
            return min(live, key=lambda i: emitted_source_bytes[i] / max(probs[i], 1e-12))

        if self.parallel_source_init and source_count > 1:
            self._prefill_sources(source_iters, source_names)

        while True:
            idx = choose_source()
            if idx is None:
                return
            try:
                sample = next(source_generators[idx])
            except StopIteration:
                active[idx] = False
                continue
            source_bytes = int(sample.pop("_source_bytes"))
            emitted_source_bytes[idx] += source_bytes
            self._state.samples_emitted += 1
            stats = {
                "source_names": source_names,
                "target_byte_probs": probs,
                "emitted_source_bytes": emitted_source_bytes,
                "emitted_source_docs": emitted_source_docs,
                "source_epochs": source_epochs,
                "eval_excluded_docs": dict(self._state.extra.get("eval_excluded_docs", {})),
            }
            self._state.extra["source_stats"] = stats
            self._state.extra["emitted_source_bytes"] = emitted_source_bytes
            self._state.extra["emitted_source_docs"] = emitted_source_docs
            self._state.extra["source_epochs"] = source_epochs
            self._state.extra["document_stream_states"] = document_stream_states
            self._state.extra["document_pack_states"] = document_pack_states
            yield sample

    def _prefill_sources(self, source_iters: list[Iterator], source_names: list[str]) -> None:
        """全 source の初回 next() (shard 取得 + shuffle buffer 充填) を並列に走らせる.

        source は初めて選ばれた時に充填が走るため、逐次だと source 数ぶんの待ちが
        直列に積み上がる。先頭 1 行を先取りして iterator の前に戻すだけなので、
        消費順も stream.state_dict() の位置 (先取り行を消費した後にしか保存されない)
        も逐次時と変わらない。
        """
        from concurrent.futures import ThreadPoolExecutor

        n = len(source_iters)
        t_all = time.perf_counter()
        if self.verbose:
            print(f"[data] {n} source の準備開始 (shard 取得 + shuffle buffer 充填、並列)...", flush=True)

        def first_row(i: int):
            t0 = time.perf_counter()
            try:
                row = next(source_iters[i])
            except StopIteration:
                row = None
            if self.verbose:
                print(f"[data] source {source_names[i]}: ready ({time.perf_counter() - t0:.1f}s)", flush=True)
            return row

        with ThreadPoolExecutor(max_workers=n, thread_name_prefix="source-prefill") as ex:
            rows = list(ex.map(first_row, range(n)))
        for i, row in enumerate(rows):
            if row is None:
                source_iters[i] = iter(())  # 空 source は next_doc_bytes の epoch 処理に任せる
            else:
                source_iters[i] = itertools.chain([row], source_iters[i])
        if self.verbose:
            print(f"[data] 全 source 準備完了 ({time.perf_counter() - t_all:.1f}s)", flush=True)

    def _source_document_samples(
        self,
        source_idx: int,
        streams: list[Any],
        source_iters: list[Iterator],
        specs: list[dict[str, Any]],
        source_epochs: list[int],
        emitted_source_docs: list[int],
        document_stream_states: list[Any],
        document_pack_states: list[dict[str, Any]],
        block: int,
        off: int,
    ) -> Iterator[dict[str, torch.Tensor]]:
        restored_pack = document_pack_states[source_idx] if source_idx < len(document_pack_states) else {}
        if not isinstance(restored_pack, dict):
            restored_pack = {}
        pack: list[int] = list(restored_pack.get("pack", []))
        pack_is_raw_byte: list[bool] = list(restored_pack.get("pack_is_raw_byte", []))
        boundary_label_positions: list[int] = list(restored_pack.get("boundary_label_positions", []))
        text_filter = resolve_text_filter_config(specs[source_idx].get("text_filter"))

        def save_source_resume_state() -> None:
            document_pack_states[source_idx] = {
                "pack": list(pack),
                "pack_is_raw_byte": list(pack_is_raw_byte),
                "boundary_label_positions": list(boundary_label_positions),
            }
            stream = streams[source_idx]
            if hasattr(stream, "state_dict"):
                document_stream_states[source_idx] = stream.state_dict()
            self._state.extra["document_stream_states"] = document_stream_states
            self._state.extra["document_pack_states"] = document_pack_states

        def next_doc_bytes() -> bytes | None:
            max_epochs = specs[source_idx].get("max_epochs")
            if max_epochs is not None and source_epochs[source_idx] >= int(max_epochs):
                return None
            while True:
                try:
                    row = next(source_iters[source_idx])
                except StopIteration:
                    source_epochs[source_idx] += 1
                    if max_epochs is not None and source_epochs[source_idx] >= int(max_epochs):
                        return None
                    source_iters[source_idx] = _restart_stream_next_epoch(streams[source_idx])
                    continue
                min_score = specs[source_idx].get("min_score")
                if min_score is not None:
                    sc = row.get(specs[source_idx].get("score_column", "score"))
                    if sc is None or float(sc) < float(min_score):
                        continue
                text = row.get("text")
                if not text:
                    continue
                if self.exclude_doc_hashes and doc_hash(text) in self.exclude_doc_hashes:
                    excluded = self._state.extra.setdefault("eval_excluded_docs", {})
                    key = specs[source_idx].get("id") or str(source_idx)
                    excluded[key] = excluded.get(key, 0) + 1
                    continue
                if text_filter is not None:
                    decision = evaluate_text_filter(text, text_filter)
                    stats = self._state.extra.setdefault("text_filter_stats", {})
                    source_key = specs[source_idx].get("id") or str(source_idx)
                    source_stats = stats.setdefault(source_key, {"accepted": 0, "rejected": 0})
                    if not decision.accepted:
                        source_stats["rejected"] += 1
                        continue
                    source_stats["accepted"] += 1
                data = text.encode("utf-8", errors="ignore")
                if not data:
                    continue
                emitted_source_docs[source_idx] += 1
                return data

        def make_sample(*, pad_final: bool = False) -> dict[str, torch.Tensor]:
            nonlocal pack, pack_is_raw_byte, boundary_label_positions
            seq = list(pack[:block])
            raw_flags = list(pack_is_raw_byte[:block])
            labels_mask = torch.zeros(self.context_length, dtype=torch.bool)
            fill_tokens = min(sum(tok != self.pad_token_id for tok in seq[:self.context_length]), self.context_length)
            if len(seq) < block:
                if not pad_final:
                    raise RuntimeError("internal error: attempted to emit a short non-final pack")
                seq.extend([self.pad_token_id] * (block - len(seq)))
                raw_flags.extend([False] * (block - len(raw_flags)))
            if self.contiguous:
                pack = pack[block:]
                pack_is_raw_byte = pack_is_raw_byte[block:]
                boundary_label_positions = []  # labels は patch_packer が作る
                return {
                    "input_ids": torch.tensor(seq, dtype=torch.long),
                    "source_id": torch.tensor(source_idx, dtype=torch.long),
                    "fill_ratio": torch.tensor(fill_tokens / max(self.context_length, 1), dtype=torch.float32),
                    "_source_bytes": sum(raw_flags),
                }
            ids = torch.tensor(seq[:-1], dtype=torch.long)
            labels = torch.tensor(seq[1:], dtype=torch.long)
            for pos in boundary_label_positions:
                if 0 <= pos < self.context_length:
                    labels_mask[pos] = True
            labels_mask |= labels == self.pad_token_id
            labels[labels_mask] = -100
            source_bytes = sum(raw_flags[:self.context_length])
            fill_ratio = fill_tokens / max(self.context_length, 1)
            pack = pack[block:]
            pack_is_raw_byte = pack_is_raw_byte[block:]
            boundary_label_positions = [pos - block for pos in boundary_label_positions if pos >= block]
            return {
                "input_ids": ids,
                "labels": labels,
                "source_id": torch.tensor(source_idx, dtype=torch.long),
                "fill_ratio": torch.tensor(fill_ratio, dtype=torch.float32),
                "_source_bytes": source_bytes,
            }

        while True:
            raw = next_doc_bytes()
            if raw is None:
                if pack:
                    sample = make_sample(pad_final=True)
                    save_source_resume_state()
                    yield sample
                return
            tokens = [b + off for b in raw]
            doc_seq = tokens + [self.eos_token_id]
            if pack:
                boundary_label_positions.append(len(pack) - 1)
            pack.extend(doc_seq)
            pack_is_raw_byte.extend([True] * len(tokens) + [False])
            while len(pack) >= block:
                sample = make_sample()
                save_source_resume_state()
                yield sample

    def _iter_local_file(self, path_str: str) -> Iterator[dict[str, torch.Tensor]]:
        """ローカルファイルを mmap で参照し、context_length バイトずつ切り出す.

        ファイル全体はメモリに読まない (mmap = カーネルのページキャッシュ経由).
        終端まで来たら循環して継続する.
        """
        path = Path(path_str).expanduser()
        if not path.is_file():
            raise FileNotFoundError(path)
        block = self.context_length + (0 if self.contiguous else 1)
        # byte_offset is exact for in-process local iteration. If it is missing
        # (for example a parent DataLoader tracking worker output), fall back to
        # samples_emitted-based skipping.
        skip = self._state.samples_emitted if self._state.byte_offset == 0 else 0

        off = self.byte_offset
        with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            size = len(mm)
            if size < block:
                raise ValueError(f"file too small: {size} < {block}")
            cursor = self._state.byte_offset
            while True:
                if cursor + block > size:
                    cursor = 0  # 循環
                chunk = mm[cursor:cursor + block]
                # block 単位で進める (1 byte stride だと隣接サンプルが 2047 byte 重複する)
                cursor += block
                self._state.byte_offset = cursor
                if skip > 0:
                    skip -= 1
                    continue
                if self.contiguous:
                    self._state.samples_emitted += 1
                    yield {"input_ids": torch.frombuffer(bytearray(chunk), dtype=torch.uint8).long() + off,
                           "source_id": torch.tensor(0)}
                    continue
                ids = torch.frombuffer(bytearray(chunk[:-1]), dtype=torch.uint8).long() + off
                tgt = torch.frombuffer(bytearray(chunk[1:]), dtype=torch.uint8).long() + off
                self._state.samples_emitted += 1
                yield {"input_ids": ids, "labels": tgt}


class _ResumableLoader(DataLoader):
    """DataLoader に state_dict / load_state_dict を生やしたラッパ."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._samples_emitted = 0

    def __iter__(self):
        for batch in super().__iter__():
            if isinstance(batch, dict) and "input_ids" in batch:
                self._samples_emitted += int(batch["input_ids"].shape[0])
            yield batch

    def state_dict(self) -> dict[str, Any]:
        ds = self.dataset
        state = ds.state_dict() if hasattr(ds, "state_dict") else {}
        state["samples_emitted"] = self._samples_emitted
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        ds = self.dataset
        self._samples_emitted = int(state.get("samples_emitted", 0))
        if hasattr(ds, "load_state_dict"):
            ds.load_state_dict(state)

    def shutdown_workers(self) -> None:
        """Stop persistent DataLoader workers before process teardown."""
        iterator = getattr(self, "_iterator", None)
        if iterator is not None and hasattr(iterator, "_shutdown_workers"):
            iterator._shutdown_workers()
        self._iterator = None

    def source_stats(self) -> dict[str, Any] | None:
        ds = self.dataset
        if not hasattr(ds, "state_dict"):
            return None
        extra = ds.state_dict().get("extra", {})
        stats = extra.get("source_stats")
        return dict(stats) if isinstance(stats, dict) else None


def build_byte_dataloader(
    cfg: dict, split: str = "train", exclude_doc_hashes: frozenset[bytes] | None = None,
) -> _ResumableLoader:
    ds = ByteStreamDataset(
        source=cfg.get("source"),
        sources=cfg.get("sources"),
        context_length=cfg["context_length"],
        split=cfg.get("split", split),
        shuffle_buffer=cfg.get("shuffle_buffer", 0),
        text_column=cfg.get("text_column", "text"),
        name=cfg.get("name"),
        revision=cfg.get("revision"),
        byte_offset=cfg.get("byte_offset", 4),
        packing=cfg.get("packing", "concat"),
        eos_token_id=cfg.get("eos_token_id", 2),
        pad_token_id=cfg.get("pad_token_id", 3),
        seed=cfg.get("seed", 42),
        skip_samples=cfg.get("skip_samples", 0),
        sft_loss_on=cfg.get("sft_loss_on", "completion"),
        sft_add_eos=cfg.get("sft_add_eos", True),
        contiguous=cfg.get("contiguous", False),
        exclude_doc_hashes=exclude_doc_hashes,
        resume_mode=cfg.get("resume_mode", "best_effort"),
        data_files=cfg.get("data_files"),
        text_filter=cfg.get("text_filter"),
        min_score=cfg.get("min_score"),
        score_column=cfg.get("score_column"),
        conversation_column=cfg.get("conversation_column"),
        max_epochs=cfg.get("max_epochs"),
        prepare=cfg.get("prepare"),
    )
    ds.verbose = split == "train"
    num_workers = cfg.get("num_workers", 4)
    if cfg.get("resume_mode") == "exact" and num_workers != 0:
        raise ValueError("exact resume requires num_workers=0 (worker prefetch state is not captured)")
    if num_workers > 1 and not cfg.get("allow_multi_worker_iterable", False):
        raise ValueError(
            "ByteStreamDataset is resumable only with num_workers <= 1. "
            "Set allow_multi_worker_iterable=true only for non-resumable throughput experiments."
        )
    kwargs: dict[str, Any] = dict(
        batch_size=cfg.get("micro_batch_size", 4),
        num_workers=num_workers,
        pin_memory=cfg.get("pin_memory", True),
        drop_last=bool(cfg.get("drop_last", split == "train")),
    )
    if num_workers > 0:
        kwargs["prefetch_factor"] = cfg.get("prefetch_factor", 4)
        kwargs["persistent_workers"] = True
    return _ResumableLoader(ds, **kwargs)
