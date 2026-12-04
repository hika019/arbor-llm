"""Training/inference contracts requested in the second development review."""
import copy

import pytest
import torch

from src.model.arbor import ArborByteGenerator, ArborConfig, ArborModel, _LayerKVCache
from test_review_regressions import tiny


def test_cache_append_does_not_reallocate_or_copy_history():
    cache = _LayerKVCache(capacity=32)
    kv = torch.randn(1, 2, 1, 8)
    cache.append(kv, kv)
    ptr = cache.k.data_ptr()
    for _ in range(20):
        cache.append(kv, kv)
        assert cache.k.data_ptr() == ptr
    assert cache.size() == 21


def test_window_cache_wrap_matches_tail():
    cache = _LayerKVCache(capacity=4, window=4)
    history = []
    for i in range(15):
        kv = torch.full((1, 1, 1, 2), float(i))
        history.append(kv)
        k, v = cache.append(kv, kv)
        torch.testing.assert_close(k, torch.cat(history[-4:], 2))
        torch.testing.assert_close(v, k)


@pytest.mark.parametrize("mode", ["static", "entropy", "entropy_char"])
def test_parallel_prefill_matches_sequential_and_continuation(mode, monkeypatch):
    torch.manual_seed(6)
    model = ArborModel(ArborConfig.from_dict(dict(tiny(mode), max_bytes=64, seq_patches=32,
                      num_hidden_layers=2, min_patch_len=1, max_patch_len=None,
                      entropy_threshold=5.56, hash_ngram_sizes=[3], hash_ngram_vocab=31))).eval()
    ids = [1, 80, 2, 81, 231, 133, 134, 90, 91, 92]
    seq = ArborByteGenerator(model)
    expected = [seq.push(t) for t in ids]
    gen = ArborByteGenerator(model)
    monkeypatch.setattr(gen, "push", lambda _: pytest.fail("prefill must not loop over push"))
    actual = gen.prefill(ids[:7])
    torch.testing.assert_close(actual, expected[6], atol=2e-5, rtol=1e-5)
    monkeypatch.undo()
    for i in range(7, len(ids)):
        torch.testing.assert_close(gen.push(ids[i]), expected[i], atol=2e-5, rtol=1e-5)


def test_context_error_and_explicit_recompute():
    model = ArborModel(ArborConfig.from_dict(dict(tiny("static"), max_bytes=8))).eval()
    gen = ArborByteGenerator(model, max_context=4, context_policy="error")
    gen.prefill([80, 81, 82, 83])
    with pytest.raises(ValueError, match="context"):
        gen.push(84)
    gen = ArborByteGenerator(model, max_context=4, context_policy="recompute")
    gen.prefill([80, 81, 82, 83])
    logits = gen.push(84)
    expected = model(torch.tensor([[81, 82, 83, 84]])).logits[0, -1]
    torch.testing.assert_close(logits, expected, atol=2e-5, rtol=1e-5)


def test_resume_state_is_an_immutable_snapshot(tmp_path):
    from src.data.byte_dataset import ByteStreamDataset

    path = tmp_path / "data.txt"
    path.write_text("abcdefghijklmnopqrstuvwxyz" * 2)
    ds = ByteStreamDataset(source=f"file:{path}", context_length=4)
    ds._state.extra["nested"] = {"queue": [1]}
    state = ds.state_dict()
    ds._state.extra["nested"]["queue"].append(2)
    assert state["extra"]["nested"]["queue"] == [1]


def test_raw_byte_bpb_excludes_special_and_masked_targets():
    from src.eval.metrics import byte_metrics

    # Uniform distribution over 260 tokens: exactly log2(260) bits per byte.
    import math
    logits = torch.zeros(1, 5, 260)
    labels = torch.tensor([[4, 259, 2, -100, 3]])
    result = byte_metrics(logits, labels)
    assert result["raw_byte_count"] == 2
    assert result["objective_count"] == 4
    assert result["raw_byte_bpb"] == pytest.approx(math.log2(260), abs=1e-6)


def test_stateful_shuffle_roundtrip_preserves_buffer_and_rng():
    from src.data.byte_dataset import StatefulShuffle

    class Source:
        def __init__(self):
            self.i = 0
        def __iter__(self):
            while self.i < 30:
                self.i += 1
                yield {"text": str(self.i)}
        def state_dict(self):
            return {"i": self.i}
        def load_state_dict(self, state):
            self.i = state["i"]
    stream = StatefulShuffle(Source(), 7, 42)
    it = iter(stream)
    for _ in range(5):
        next(it)
    state = copy.deepcopy(stream.state_dict())
    expected = list(it)
    resumed = StatefulShuffle(Source(), 7, 42)
    resumed.load_state_dict(state)
    assert list(resumed) == expected


@pytest.mark.parametrize("lengths", [[1, 1, 1], [1, 170, 2], [0, 0, 0]])
def test_cross_attention_candidate_output_and_gradient_parity(lengths):
    from src.model.arbor import CrossAttention

    torch.manual_seed(5)
    a = CrossAttention(16, 2, 1e-5, False, "bf16", 1.0).double()
    b = copy.deepcopy(a)
    ids = [i for i, n in enumerate(lengths) for _ in range(n)]
    pid = torch.tensor([ids or [0]], dtype=torch.long)
    valid = torch.ones_like(pid, dtype=torch.bool) if ids else torch.zeros_like(pid, dtype=torch.bool)
    x = torch.randn(1, 3, 2, 16, dtype=torch.float64, requires_grad=True)
    kv = torch.randn(1, pid.size(1), 16, dtype=torch.float64, requires_grad=True)
    xx, kk = x.detach().clone().requires_grad_(), kv.detach().clone().requires_grad_()
    out = a.forward_segments(x, kv, pid, valid)
    other = b.forward_segments_chunked(xx, kk, pid, valid)
    torch.testing.assert_close(out, other, atol=2e-6, rtol=2e-5)
    out.square().sum().backward()
    other.square().sum().backward()
    torch.testing.assert_close(x.grad, xx.grad, atol=2e-5, rtol=2e-4)
    torch.testing.assert_close(kv.grad, kk.grad, atol=2e-5, rtol=2e-4)
    for p, q in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(p.grad, q.grad, atol=2e-5, rtol=2e-4)


def test_exact_resume_rejects_mutable_revision_and_changed_file(tmp_path):
    from src.data.byte_dataset import ByteStreamDataset, build_byte_dataloader

    with pytest.raises(ValueError, match="immutable"):
        ByteStreamDataset(source="remote", revision="main", resume_mode="exact")
    path = tmp_path / "data.txt"
    path.write_text("abcdefgh" * 10)
    cfg = dict(source=f"file:{path}", context_length=4, num_workers=0, resume_mode="exact")
    loader = build_byte_dataloader(cfg)
    state = loader.state_dict()
    path.write_text("replaced" * 10)
    with pytest.raises(ValueError, match="manifest"):
        build_byte_dataloader(cfg).load_state_dict(state)
    with pytest.raises(ValueError, match="num_workers=0"):
        build_byte_dataloader(dict(cfg, num_workers=1))


def test_exact_resume_preserves_batches_patches_lr_and_updates(tmp_path):
    import io
    from src.data.byte_dataset import build_byte_dataloader
    from src.data.patch_packer import PatchPacker

    path = tmp_path / "bytes.txt"
    path.write_bytes(("日本語 EN code: def f(x): return x+1\n" * 20).encode())
    data_cfg = dict(source=f"file:{path}", context_length=8, packing="document", contiguous=True,
                    num_workers=0, micro_batch_size=1, resume_mode="exact", pin_memory=False)
    cfg = ArborConfig.from_dict(dict(tiny(), seq_patches=4, min_patch_len=1,
                                     max_patch_len=None, entropy_threshold=5.555,
                                     entropy_model=dict(tiny()["entropy_model"], attention_window=8)))
    def setup():
        model = ArborModel(cfg)
        loader = build_byte_dataloader(data_cfg)
        packer = PatchPacker(cfg, model.entropy_model, chunk_len=8, device=torch.device("cpu"),
                              use_autocast=False)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
        scheduler = torch.optim.lr_scheduler.StepLR(opt, 1, gamma=0.9)
        return model, loader, packer, opt, scheduler
    model, loader, packer, opt, scheduler = setup()
    packer.set_source(iter(loader))
    def step(model, packer, opt, scheduler):
        batch = packer.next_batch(1)
        opt.zero_grad()
        logits = model(batch["input_ids"], batch["patch_starts"]).logits
        loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), batch["labels"].flatten(), ignore_index=-100)
        loss.backward()
        opt.step()
        scheduler.step()
        return batch, scheduler.get_last_lr()
    step(model, packer, opt, scheduler)
    stream = io.BytesIO()
    torch.save(dict(model=model.state_dict(), data=loader.state_dict(), packer=packer.state_dict(),
                    opt=opt.state_dict(), scheduler=scheduler.state_dict(), rng=torch.get_rng_state()), stream)
    expected = [step(model, packer, opt, scheduler) for _ in range(3)]
    restored, dl, pp, oo, ss = setup()
    stream.seek(0)
    state = torch.load(stream, weights_only=False)
    restored.load_state_dict(state["model"])
    dl.load_state_dict(state["data"])
    pp.load_state_dict(state["packer"])
    oo.load_state_dict(state["opt"])
    ss.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["rng"])
    pp.set_source(iter(dl))
    actual = [step(restored, pp, oo, ss) for _ in range(3)]
    for (wanted, lr), (got, actual_lr) in zip(expected, actual):
        assert lr == actual_lr
        for key in ("input_ids", "labels", "patch_starts"):
            assert torch.equal(wanted[key], got[key])
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[key], atol=0, rtol=0)


@pytest.fixture
def hf_model(monkeypatch, tmp_path):
    import sys
    import src.model.arbor as arbor
    import src.hf.modeling_arbor as hf

    monkeypatch.setattr(hf, "_resolve_code_root", lambda _: tmp_path)
    monkeypatch.setitem(sys.modules, "arbor_model.arbor", arbor)
    return hf.ArborForCausalLM(hf.ArborConfig(**tiny("static"))).eval()


@pytest.mark.parametrize("left", [True, False])
def test_hf_edge_padding_and_labels_match_single_input(hf_model, left):
    ids = torch.tensor([[80, 81, 82]])
    expected = hf_model(ids, labels=ids)
    padded = torch.tensor([[3, 3, 80, 81, 82] if left else [80, 81, 82, 3, 3]])
    mask = padded != 3
    actual = hf_model(padded, attention_mask=mask, labels=padded)
    torch.testing.assert_close(actual.logits[0, mask[0]], expected.logits[0])
    torch.testing.assert_close(actual.loss, expected.loss)


def test_hf_rejects_holes_and_preserves_generation_mask(hf_model):
    ids = torch.tensor([[80, 81, 82]])
    with pytest.raises(ValueError, match="holes"):
        hf_model(ids, attention_mask=torch.tensor([[1, 0, 1]]))
    mask = torch.tensor([[0, 1, 1]])
    assert hf_model.prepare_inputs_for_generation(ids, attention_mask=mask)["attention_mask"] is mask


def test_hf_batch_invariance_and_all_padding_backward(hf_model):
    ids = torch.tensor([[3, 80, 81, 82], [83, 84, 3, 3]])
    batch = hf_model(ids, attention_mask=ids != 3).logits
    for i, tokens in enumerate(([80, 81, 82], [83, 84])):
        expected = hf_model(torch.tensor([tokens])).logits[0]
        torch.testing.assert_close(batch[i, ids[i] != 3], expected)
    pads = torch.full((1, 4), 3)
    result = hf_model(pads, attention_mask=torch.zeros_like(pads), labels=pads)
    assert float(result.loss.detach()) == 0
    result.loss.backward()


def test_real_hf_shuffle_document_resume_preserves_next_batches(monkeypatch):
    from datasets import Dataset
    from src.data.byte_dataset import ByteStreamDataset, StatefulShuffle

    spec = dict(path="fixture", revision="a" * 40, max_epochs=1)
    rows = {"text": [f"document number {i}: " + "xyz" * i for i in range(1, 25)]}
    def setup():
        ds = ByteStreamDataset(sources=[spec], packing="document", context_length=16,
                               resume_mode="exact", shuffle_buffer=5)
        def build():
            source = Dataset.from_dict(rows).to_iterable_dataset(num_shards=3)
            return [StatefulShuffle(source, 5, 19)], [spec]
        monkeypatch.setattr(ds, "_build_hf_source_streams", build)
        return ds
    original = setup()
    it = iter(original)
    for _ in range(3):
        next(it)
    state = original.state_dict()
    expected = [next(it) for _ in range(8)]
    resumed = setup()
    resumed.load_state_dict(state)
    actual = iter(resumed)
    for wanted in expected:
        got = next(actual)
        assert torch.equal(wanted["input_ids"], got["input_ids"])
        assert torch.equal(wanted["labels"], got["labels"])


@pytest.mark.parametrize("mode", ["static", "entropy", "entropy_char"])
def test_cache_and_full_generation_share_context_policy(mode):
    from src.infer.generate import generate_byte_stream

    torch.manual_seed(11)
    model = ArborModel(ArborConfig.from_dict(dict(tiny(mode), max_bytes=16))).eval()
    opts = dict(max_new_bytes=12, max_context=8, context_policy="recompute",
                 dtype=torch.float32, temperature=0.0, utf8_mask=False)
    full = list(generate_byte_stream(model, "abcdefghijk", use_cache=False, **opts))
    cached = list(generate_byte_stream(model, "abcdefghijk", use_cache=True, **opts))
    assert full == cached


def test_validation_reports_raw_and_objective_with_position_strata():
    from src.train.train import evaluate_validation
    from src.model.arbor import ArborOutput
    import math

    class Uniform(torch.nn.Module):
        def forward(self, ids, starts):
            return ArborOutput(torch.zeros(*ids.shape, 260))
    batch = dict(input_ids=torch.tensor([[80, 2, 81, 82, 83, 84]]),
                  labels=torch.tensor([[2, -100, 82, 83, 84, 85]]),
                  patch_starts=torch.tensor([[True, False, True, False, False, False]]))
    result = evaluate_validation(Uniform(), {"fixture": [batch]}, torch.device("cpu"),
                                  torch.float32, False, 1)
    assert result["mean_bpb"] == pytest.approx(math.log2(260), abs=1e-6)
    assert result["fixture_raw_byte_count"] == 4
    assert result["fixture_objective_count"] == 5
    assert result["fixture_raw_context_0_127_count"] == 4
    assert result["fixture_raw_patch_first4_count"] == 4


@pytest.mark.parametrize("bitnet", [False, True])
@pytest.mark.parametrize("window", [1, 5, None])
def test_prefill_preserves_open_patch_layers_char_rest_and_window(bitnet, window):
    torch.manual_seed(29)
    cfg = dict(tiny("entropy_char"), bitnet=bitnet, entropy_char_rest=True,
               local_attn_window=window, min_patch_len=1, max_patch_len=None,
               num_local_encoder_layers=2, num_local_decoder_layers=2,
               cross_attn_k=2, hash_ngram_sizes=[3], hash_ngram_vocab=31,
               entropy_model=dict(tiny()["entropy_model"], attention_window=5))
    model = ArborModel(ArborConfig.from_dict(cfg)).eval()
    ids = [1, 231, 133, 134, 81, 2, 82, 83, 84, 85, 86]
    seq = ArborByteGenerator(model)
    expected = [seq.push(t) for t in ids]
    parallel = ArborByteGenerator(model)
    got = parallel.prefill(ids[:8])
    torch.testing.assert_close(got, expected[7], atol=2e-5, rtol=1e-5)
    for i in range(8, len(ids)):
        torch.testing.assert_close(parallel.push(ids[i]), expected[i], atol=2e-5, rtol=1e-5)


def test_context_and_cache_capacity_are_explicit():
    from src.infer.generate import generate_byte_stream
    model = ArborModel(ArborConfig.from_dict(tiny("static"))).eval()
    for cache in (False, True):
        with pytest.raises(ValueError, match="model.max_bytes"):
            list(generate_byte_stream(model, "x", max_context=100, use_cache=cache))
    kv = torch.zeros(1, 1, 2, 4)
    buffer = _LayerKVCache(capacity=2)
    buffer.append(kv, kv)
    with pytest.raises(ValueError, match="capacity"):
        buffer.append(kv[:, :, :1], kv[:, :, :1])


def test_entropy_context_changes_are_explicit_on_packer_restore():
    from src.data.patch_packer import PatchPacker
    cfg = ArborConfig.from_dict(tiny("static"))
    packer = PatchPacker(cfg, None, chunk_len=8, device=torch.device("cpu"))
    state = packer.state_dict()
    changed = PatchPacker(cfg, None, chunk_len=8, device=torch.device("cpu"), threshold=9.0)
    with pytest.raises(ValueError, match="contract"):
        changed.load_state_dict(state)


def test_continuous_entropy_context_matches_chunks_and_differs_from_restart():
    from src.data.patch_packer import ByteLMStream
    from src.model.arbor import ByteLM
    torch.manual_seed(19)
    lm = ByteLM(dict(tiny()["entropy_model"], attention_window=8)).eval()
    ids = torch.tensor([[80 + i % 17 for i in range(43)]])
    full, _ = lm.boundary_entropy(ids)
    stream = ByteLMStream(lm, torch.device("cpu"), torch.float32, False, False)
    state, scores = None, []
    for piece in ids.split(7, dim=1):
        ent, _, states = stream(piece, [piece.size(1)], [state])
        state = states[0]
        scores.append(ent)
    torch.testing.assert_close(torch.cat(scores, 1), full, atol=4e-6, rtol=1e-6)
    reset, _ = lm.boundary_entropy(ids[:, 21:])
    assert float((full[:, 21:] - reset).abs().max()) > 1e-5
