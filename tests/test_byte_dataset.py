from __future__ import annotations

import pytest

from src.data.byte_dataset import ByteStreamDataset
from src.data.byte_dataset import build_byte_dataloader
from src.data.text_filter import evaluate_text_filter


def test_parallel_source_open_preserves_tqdm_lock(monkeypatch):
    """Concurrent HF builders must not delete each other's progress lock."""
    pytest.importorskip("datasets")  # initialize its tqdm subclass before substituting the race fixture
    import threading
    from tqdm.contrib import concurrent

    get_lock_barrier = threading.Barrier(2)
    opened_barrier = threading.Barrier(2)

    class Progress:
        _lock = None

        @classmethod
        def get_lock(cls):
            # Force both worker contexts to observe an uninitialized lock in
            # the failing implementation. A main-thread initialization avoids
            # this interleaving without serializing the actual source opens.
            if threading.current_thread() is not threading.main_thread():
                get_lock_barrier.wait(timeout=5)
            cls._lock = threading.RLock()
            return cls._lock

        @classmethod
        def set_lock(cls, lock):
            cls._lock = lock

    class Stream:
        def select_columns(self, columns):
            return self

    def open_source(*args):
        with concurrent.ensure_lock(Progress):
            opened_barrier.wait(timeout=5)
        return Stream()

    monkeypatch.setattr(concurrent, "tqdm_auto", Progress)
    monkeypatch.setattr("tqdm.auto.tqdm", Progress)
    monkeypatch.setattr("src.data.byte_dataset._load_hf_streaming", open_source)
    ds = ByteStreamDataset(sources=[{"path": "a"}, {"path": "b"}], context_length=16,
                           packing="document")
    streams, specs = ds._build_hf_source_streams()
    assert len(streams) == 2 and [s["path"] for s in specs] == ["a", "b"]
    assert Progress._lock is not None


def test_hf_stream_uses_byte_offset(monkeypatch):
    ds = ByteStreamDataset(source="dummy", context_length=3, byte_offset=4)
    monkeypatch.setattr(ds, "_build_hf_stream", lambda: iter([{"text": "abcde"}]))

    sample = next(ds._iter_hf_stream())

    assert sample["input_ids"].tolist() == [ord("a") + 4, ord("b") + 4, ord("c") + 4]
    assert sample["labels"].tolist() == [ord("b") + 4, ord("c") + 4, ord("d") + 4]


def test_resumable_loader_counts_emitted_samples(tmp_path):
    data_file = tmp_path / "bytes.txt"
    data_file.write_text("abcdefghijklmnopqrstuvwxyz")
    loader = build_byte_dataloader(
        {
            "source": f"file:{data_file}",
            "context_length": 3,
            "micro_batch_size": 2,
            "num_workers": 0,
            "pin_memory": False,
        }
    )

    next(iter(loader))
    next(iter(loader))

    assert loader.state_dict()["samples_emitted"] == 4


def test_multi_worker_iterable_requires_explicit_opt_in(tmp_path):
    data_file = tmp_path / "bytes.txt"
    data_file.write_text("abcdefghijklmnopqrstuvwxyz")

    with pytest.raises(ValueError, match="num_workers <= 1"):
        build_byte_dataloader(
            {
                "source": f"file:{data_file}",
                "context_length": 3,
                "micro_batch_size": 2,
                "num_workers": 2,
                "pin_memory": False,
            }
        )


class _FakeStatefulStream:
    """datasets の IterableDataset (state_dict/load_state_dict 持ち) を模す."""

    def __init__(self, rows: list[dict]):
        self.rows = rows
        self.idx = 0

    def __iter__(self):
        while self.idx < len(self.rows):
            row = self.rows[self.idx]
            self.idx += 1
            yield row

    def state_dict(self):
        return {"idx": self.idx}

    def load_state_dict(self, state):
        self.idx = state["idx"]


def test_hf_stream_exact_resume_via_state_dict(monkeypatch):
    rows = [{"text": "abcdefgh"}, {"text": "ijklmnop"}]
    ds = ByteStreamDataset(source="dummy", context_length=3, byte_offset=0)
    monkeypatch.setattr(ds, "_build_hf_stream", lambda: _FakeStatefulStream(rows))
    it = ds._iter_hf_stream()
    first = next(it)
    state = ds.state_dict()

    ds2 = ByteStreamDataset(source="dummy", context_length=3, byte_offset=0)
    monkeypatch.setattr(ds2, "_build_hf_stream", lambda: _FakeStatefulStream(rows))
    ds2.load_state_dict(state)
    second = next(ds2._iter_hf_stream())

    # 1 サンプル目 "abcd" の続き ("efgh") が、再走査スキップなしで出ること
    assert first["input_ids"].tolist() == [ord("a"), ord("b"), ord("c")]
    assert second["input_ids"].tolist() == [ord("e"), ord("f"), ord("g")]


def test_document_packing_resume_restores_per_source_stream_states(monkeypatch):
    specs = [{"path": "a", "weight_bytes": 1.0}, {"path": "b", "weight_bytes": 1.0}]
    rows_a = [{"text": "abc"}, {"text": "def"}]
    rows_b = [{"text": "XYZ"}, {"text": "UVW"}]
    ds = ByteStreamDataset(
        sources=specs,
        context_length=3,
        byte_offset=0,
        packing="document",
        seed=1,
    )
    monkeypatch.setattr(
        ds,
        "_build_hf_source_streams",
        lambda: ([_FakeStatefulStream(rows_a), _FakeStatefulStream(rows_b)], specs),
    )

    iterator = ds._iter_hf_document_packed()
    first = next(iterator)
    second = next(iterator)
    state = ds.state_dict()

    restored = ByteStreamDataset(
        sources=specs,
        context_length=3,
        byte_offset=0,
        packing="document",
        seed=1,
    )
    monkeypatch.setattr(
        restored,
        "_build_hf_source_streams",
        lambda: ([_FakeStatefulStream(rows_a), _FakeStatefulStream(rows_b)], specs),
    )
    restored.load_state_dict(state)
    third = next(restored._iter_hf_document_packed())

    assert first["input_ids"].tolist() == [ord("a"), ord("b"), ord("c")]
    assert second["input_ids"].tolist() == [ord("X"), ord("Y"), ord("Z")]
    assert third["input_ids"].tolist() == [ord("d"), ord("e"), ord("f")]


def test_document_packing_resume_restores_in_progress_pack_buffer(monkeypatch):
    specs = [{"path": "a", "weight_bytes": 1.0, "max_epochs": 1}]
    rows = [{"text": "abc"}, {"text": "defgh"}, {"text": "ij"}]
    ds = ByteStreamDataset(
        sources=specs,
        context_length=6,
        byte_offset=0,
        packing="document",
        eos_token_id=2,
        pad_token_id=3,
    )
    monkeypatch.setattr(
        ds,
        "_build_hf_source_streams",
        lambda: ([_FakeStatefulStream(rows)], specs),
    )

    first = next(ds._iter_hf_document_packed())
    state = ds.state_dict()

    restored = ByteStreamDataset(
        sources=specs,
        context_length=6,
        byte_offset=0,
        packing="document",
        eos_token_id=2,
        pad_token_id=3,
    )
    monkeypatch.setattr(
        restored,
        "_build_hf_source_streams",
        lambda: ([_FakeStatefulStream(rows)], specs),
    )
    restored.load_state_dict(state)
    second = next(restored._iter_hf_document_packed())

    assert first["input_ids"].tolist() == [ord("a"), ord("b"), ord("c"), 2, ord("d"), ord("e")]
    assert first["labels"].tolist() == [ord("b"), ord("c"), 2, -100, ord("e"), ord("f")]
    assert second["input_ids"].tolist() == [ord("g"), ord("h"), 2, ord("i"), ord("j"), 2]
    assert second["labels"].tolist() == [ord("h"), 2, -100, ord("j"), 2, -100]


def test_local_file_resume_uses_byte_offset_without_double_skip(tmp_path):
    data_file = tmp_path / "bytes.txt"
    data_file.write_text("abcdefghijklmnopqrstuvwxyz")
    ds = ByteStreamDataset(source=f"file:{data_file}", context_length=3, byte_offset=0)
    iterator = iter(ds)

    first = next(iterator)
    state = ds.state_dict()

    restored = ByteStreamDataset(source=f"file:{data_file}", context_length=3, byte_offset=0)
    restored.load_state_dict(state)
    second = next(iter(restored))

    # block 単位 stride (重複なし): 1 サンプル目 "abcd" の次は "efgh"
    assert first["input_ids"].tolist() == [ord("a"), ord("b"), ord("c")]
    assert second["input_ids"].tolist() == [ord("e"), ord("f"), ord("g")]


def test_document_packing_masks_cross_document_label(monkeypatch):
    ds = ByteStreamDataset(
        sources=[{"path": "a", "weight_bytes": 1.0}],
        context_length=6,
        byte_offset=0,
        packing="document",
        eos_token_id=2,
        pad_token_id=3,
    )
    monkeypatch.setattr(
        ds,
        "_build_hf_source_streams",
        lambda: ([[{"text": "abc"}, {"text": "de"}]], [{"path": "a", "weight_bytes": 1.0}]),
    )

    sample = next(ds._iter_hf_document_packed())

    assert sample["input_ids"].tolist() == [ord("a"), ord("b"), ord("c"), 2, ord("d"), ord("e")]
    assert sample["labels"].tolist() == [ord("b"), ord("c"), 2, -100, ord("e"), 2]
    assert sample["fill_ratio"].item() == 1.0


def test_contiguous_document_packing_keeps_every_byte(monkeypatch):
    """contiguous: sample は source の流れを byte を落とさず連続に切ったもの (labels は出さない)."""
    ds = ByteStreamDataset(
        sources=[{"path": "a", "weight_bytes": 1.0, "max_epochs": 1}],
        context_length=4,
        byte_offset=0,
        packing="document",
        eos_token_id=2,
        pad_token_id=3,
        contiguous=True,
    )
    monkeypatch.setattr(
        ds,
        "_build_hf_source_streams",
        lambda: ([[{"text": "abc"}, {"text": "defgh"}]], [{"path": "a", "weight_bytes": 1.0, "max_epochs": 1}]),
    )
    ds.parallel_source_init = False

    samples = list(ds._iter_hf_document_packed())
    assert all("labels" not in smp for smp in samples)
    flat = [t for smp in samples for t in smp["input_ids"].tolist()]
    assert flat == [ord(c) for c in "abc"] + [2] + [ord(c) for c in "defgh"] + [2, 3, 3]


def test_contiguous_requires_document_packing():
    with pytest.raises(ValueError, match="contiguous"):
        ByteStreamDataset(source="x", context_length=4, packing="concat", contiguous=True)


def test_ja_web_text_filter_accepts_paragraph_text():
    text = 3 * (
        "日本の四季には春、夏、秋、冬があり、それぞれに異なる気候と風景があります。"
        "春には桜が咲き、夏には海や山の行楽が楽しまれます。"
        "秋には紅葉が色づき、冬には雪景色や温かい料理が人々の暮らしを彩ります。"
        "地域によって季節の移ろい方は少しずつ異なり、同じ日本の中でも多様な文化が育まれてきました。"
        "こうした変化は観光や農業だけでなく、日々の服装や食事にも深く関わっています。"
    )

    result = evaluate_text_filter(text, {"preset": "ja_web_v1"})

    assert result.accepted
    assert result.reasons == ()


def test_ja_web_text_filter_rejects_boilerplate_listing():
    text = """
    ログイン
    会員登録
    お問い合わせ
    サイトマップ
    ランキング
    関連記事
    続きを読む
    Copyright 2025 Example All rights reserved
    https://example.com/item/1
    https://example.com/item/2
    """

    result = evaluate_text_filter(text, {"preset": "ja_web_v1"})

    assert not result.accepted
    assert "boilerplate" in result.reasons


def test_ja_web_text_filter_rejects_suspicious_sequences():
    text = 3 * (
        "保険の選択では、保証内容と毎月の保険??料を比べることが大切です。"
        "資料を読みながら、聞??いておきたい点を整理して相談すると判断しやすくなります。"
        "家族構成や働き方によって必要な保障は変わるため、複数の商品を比較します。"
    )

    result = evaluate_text_filter(text, {"preset": "ja_web_v1"})

    assert not result.accepted
    assert "suspicious_sequences" in result.reasons


def test_document_packing_skips_rejected_documents(monkeypatch):
    accepted = 3 * (
        "日本の四季には春、夏、秋、冬があり、それぞれに異なる気候と風景があります。"
        "春には桜が咲き、夏には海や山の行楽が楽しまれます。"
        "秋には紅葉が色づき、冬には雪景色や温かい料理が人々の暮らしを彩ります。"
        "地域によって季節の移ろい方は少しずつ異なり、同じ日本の中でも多様な文化が育まれてきました。"
        "こうした変化は観光や農業だけでなく、日々の服装や食事にも深く関わっています。"
    )
    rejected = "ログイン\n会員登録\nお問い合わせ\nランキング\n関連記事\nCopyright\nhttps://example.com"
    ds = ByteStreamDataset(
        sources=[{"id": "fineweb2_ja", "path": "a", "weight_bytes": 1.0, "max_epochs": 1, "text_filter": {"preset": "ja_web_v1"}}],
        context_length=16,
        byte_offset=0,
        packing="document",
        eos_token_id=2,
        pad_token_id=3,
    )
    monkeypatch.setattr(
        ds,
        "_build_hf_source_streams",
        lambda: (
            [[{"text": rejected}, {"text": accepted}]],
            [{"id": "fineweb2_ja", "path": "a", "weight_bytes": 1.0, "max_epochs": 1, "text_filter": {"preset": "ja_web_v1"}}],
        ),
    )

    sample = next(ds._iter_hf_document_packed())
    state = ds.state_dict()

    assert sample["input_ids"][0].item() == accepted.encode("utf-8")[0]
    assert state["extra"]["text_filter_stats"]["fineweb2_ja"] == {"accepted": 1, "rejected": 1}


def test_document_packing_masks_padding_labels(monkeypatch):
    ds = ByteStreamDataset(
        sources=[{"path": "a", "weight_bytes": 1.0, "max_epochs": 1}],
        context_length=8,
        byte_offset=0,
        packing="document",
        eos_token_id=2,
        pad_token_id=3,
    )
    monkeypatch.setattr(
        ds,
        "_build_hf_source_streams",
        lambda: ([[{"text": "abc"}]], [{"path": "a", "weight_bytes": 1.0, "max_epochs": 1}]),
    )

    sample = next(ds._iter_hf_document_packed())

    assert sample["input_ids"].tolist() == [ord("a"), ord("b"), ord("c"), 2, 3, 3, 3, 3]
    assert sample["labels"].tolist() == [ord("b"), ord("c"), 2, -100, -100, -100, -100, -100]
    assert sample["fill_ratio"].item() == 0.5


def test_document_packing_carries_over_instead_of_padding_when_more_docs_exist(monkeypatch):
    ds = ByteStreamDataset(
        sources=[{"path": "a", "weight_bytes": 1.0, "max_epochs": 1}],
        context_length=6,
        byte_offset=0,
        packing="document",
        eos_token_id=2,
        pad_token_id=3,
    )
    monkeypatch.setattr(
        ds,
        "_build_hf_source_streams",
        lambda: (
            [[{"text": "abc"}, {"text": "defgh"}, {"text": "ij"}]],
            [{"path": "a", "weight_bytes": 1.0, "max_epochs": 1}],
        ),
    )

    iterator = ds._iter_hf_document_packed()
    first = next(iterator)
    second = next(iterator)

    assert first["input_ids"].tolist() == [ord("a"), ord("b"), ord("c"), 2, ord("d"), ord("e")]
    assert first["labels"].tolist() == [ord("b"), ord("c"), 2, -100, ord("e"), ord("f")]
    assert first["fill_ratio"].item() == 1.0
    assert second["input_ids"].tolist() == [ord("g"), ord("h"), 2, ord("i"), ord("j"), 2]
    assert second["labels"].tolist() == [ord("h"), 2, -100, ord("j"), 2, -100]
    assert second["fill_ratio"].item() == 1.0


class _HFLikeEpochStream:
    """HF IterableDataset の epoch 付き状態復元を模す.

    load_state_dict の状態は「epoch が保存時と同じ間は iter() のたびに再適用」される。
    """

    def __init__(self, rows: list[dict]):
        self.rows = rows
        self.epoch = 0
        self.idx = 0
        self._starting = None
        self.state_applied = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        self.idx = 0
        if self._starting is not None and self.epoch == self._starting["epoch"]:
            self.idx = self._starting["idx"]
            self.state_applied += 1
        order = self.rows if self.epoch % 2 == 0 else self.rows[::-1]  # epoch で shuffle が変わる
        while self.idx < len(order):
            row = order[self.idx]
            self.idx += 1
            yield row

    def state_dict(self):
        return {"epoch": self.epoch, "idx": self.idx}

    def load_state_dict(self, state):
        self._starting = dict(state)


def test_exhausted_source_restarts_next_epoch_from_beginning_after_resume(monkeypatch):
    """resume 後に小さい source を読み切ったら、次の周は頭から (状態を再適用しない)."""
    specs = [{"path": "small", "weight_bytes": 1.0}]
    rows = [{"text": t} for t in ("aaa", "bbb", "ccc", "ddd")]

    def make(ds):
        stream = _HFLikeEpochStream(rows)
        monkeypatch.setattr(ds, "_build_hf_source_streams", lambda: ([stream], specs))
        return stream

    ds = ByteStreamDataset(sources=specs, context_length=3, byte_offset=0, packing="document", seed=0)
    make(ds)
    it = ds._iter_hf_document_packed()
    next(it)
    next(it)  # "aaa", "bbb" まで消費
    state = ds.state_dict()

    restored = ByteStreamDataset(sources=specs, context_length=3, byte_offset=0, packing="document", seed=0)
    stream = make(restored)
    restored.load_state_dict(state)
    it2 = restored._iter_hf_document_packed()
    got = [bytes(next(it2)["input_ids"].tolist()).decode() for _ in range(6)]
    # 残り (ccc, ddd) の後、次の周は epoch 1 (逆順) を頭から 4 件すべて読む
    assert got == ["ccc", "ddd", "ddd", "ccc", "bbb", "aaa"]
    assert stream.state_applied == 1  # 復元は resume 時の 1 回だけ


def test_parquet_stream_reads_all_rows_in_order_and_resumes(tmp_path):
    """parquet source (iter_batches 読み) が複数 row group を順に全行返し、state_dict から続きを読めること."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from src.data.byte_dataset import _load_hf_streaming

    path = tmp_path / "part-00000.parquet"
    texts = [f"doc{i:03d}" for i in range(50)]
    pq.write_table(pa.table({"text": texts, "extra": list(range(50))}), path, row_group_size=12)
    spec = {"data_files": str(path), "parquet_batch_rows": 5}

    stream = _load_hf_streaming("parquet", None, "train", spec)
    assert [row["text"] for row in stream] == texts

    it = iter(stream)
    head = [next(it)["text"] for _ in range(17)]
    state = stream.state_dict()
    resumed = _load_hf_streaming("parquet", None, "train", spec)
    resumed.load_state_dict(state)
    assert head + [row["text"] for row in resumed] == texts
    assert set(next(iter(resumed)).keys()) == {"text"}


def test_parquet_stream_is_picklable(tmp_path):
    import pickle

    import pyarrow as pa
    import pyarrow.parquet as pq

    from src.data.byte_dataset import _load_hf_streaming

    pq.write_table(pa.table({"text": ["abc", "def", "ghi"], "other": [1, 2, 3]}), tmp_path / "part-0.parquet")
    ds = _load_hf_streaming("parquet", None, "train", {"data_files": str(tmp_path / "part-*.parquet")})
    restored = pickle.loads(pickle.dumps(ds))
    assert [row["text"] for row in restored] == ["abc", "def", "ghi"]


def test_document_packing_skips_eval_documents(monkeypatch):
    from src.data.eval_split import doc_hash

    spec = {"id": "web", "path": "a", "weight_bytes": 1.0, "max_epochs": 1}
    ds = ByteStreamDataset(
        sources=[spec], context_length=4, byte_offset=0, packing="document",
        eos_token_id=2, pad_token_id=3, contiguous=True, exclude_doc_hashes=frozenset({doc_hash("evalx")}),
    )
    monkeypatch.setattr(ds, "_build_hf_source_streams",
                        lambda: ([[{"text": "abc"}, {"text": "evalx"}, {"text": "de"}]], [spec]))
    ds.parallel_source_init = False
    flat = [t for smp in ds._iter_hf_document_packed() for t in smp["input_ids"].tolist()]
    assert flat == [ord(c) for c in "abc"] + [2] + [ord(c) for c in "de"] + [2, 3]
    assert ds.state_dict()["extra"]["eval_excluded_docs"] == {"web": 1}
