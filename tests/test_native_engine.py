import pytest
import torch

from test_review_regressions import tiny

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="native CUDA required")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_native_packed_quantizer_and_linear(dtype):
    from src.model.bitlinear import BitLinear, weight_quant, quantize_activation
    from src.infer.packed import NativePackedLinear
    torch.manual_seed(11)
    layer = BitLinear(19, 7, activation_precision="int8").to(device="cuda", dtype=dtype).eval()
    native = NativePackedLinear.from_linear(layer)
    codes = torch.stack([(native.packed >> (2 * j)) & 3 for j in range(4)], dim=-1).flatten(1)[:, :19]
    decoded = (codes.to(torch.int8) - 1).to(dtype) * native.scale.to(dtype)
    assert torch.equal(decoded, weight_quant(layer.weight))
    x = torch.randn(4, 19, device="cuda", dtype=dtype)
    with torch.inference_mode():
        expected = torch.nn.functional.linear(quantize_activation(x, "int8"), weight_quant(layer.weight))
        torch.testing.assert_close(native(x), expected, atol=2e-5 if dtype == torch.float32 else .02, rtol=.01)
    assert not list(native.parameters())
    assert not hasattr(native, "weight")


def test_native_ssd_recurrence():
    from src.infer.native import ssd_update
    torch.manual_seed(4)
    state = torch.zeros(2, 4, 8, 8, device="cuda")
    ref = state.clone()
    for _ in range(25):
        q = torch.randn(2, 4, 8, device="cuda")
        k, v = (torch.randn(2, 2, 8, device="cuda") for _ in range(2))
        a = torch.rand(2, 4, device="cuda")
        kk, vv = (x.repeat_interleave(2, 1) for x in (k, v))
        ref = a[:, :, None, None] * ref + kk[:, :, :, None] * vv[:, :, None, :]
        expected = torch.einsum("bhd,bhde->bhe", q / 8**.5, ref)
        actual = ssd_update(q, k, v, a, state)
        torch.testing.assert_close(actual, expected, atol=4e-6, rtol=2e-5)
        torch.testing.assert_close(state, ref, atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_native_paged_attention_wrap_and_gqa(dtype):
    from src.infer.paged import PagedKVCache
    torch.manual_seed(3)
    cache = PagedKVCache(page_size=4, max_pages=16)
    keys, vals = [], []
    for _ in range(35):
        q = torch.randn(1, 4, 1, 16, device="cuda", dtype=dtype)
        k, v = (torch.randn(1, 2, 1, 16, device="cuda", dtype=dtype) for _ in range(2))
        keys.append(k)
        vals.append(v)
        actual = cache.native_attention(q, k, v)
        expected = torch.nn.functional.scaled_dot_product_attention(q, torch.cat(keys, 2), torch.cat(vals, 2), enable_gqa=True)
        torch.testing.assert_close(actual, expected, atol=2e-5 if dtype == torch.float32 else .02, rtol=.01)
    first = cache.pages[0][0].data_ptr()
    cache.retain_first(1)
    assert cache.size() == 1 and len(cache.pages) == 1 and cache.pages[0][0].data_ptr() == first


def test_gpu_sampling_distribution_and_clock_state():
    from src.infer.native import backend, sample
    n = 8192
    logits = torch.tensor([.2, .8], device="cuda").log().expand(n, -1).contiguous()
    counters = torch.zeros(n, device="cuda", dtype=torch.int64)
    tokens = sample(logits, counters, seed=23)
    assert abs(float(tokens.float().mean()) - .8) < .02
    assert bool((counters == 1).all())
    clock = backend().DualClock(1)
    producer = torch.cuda.Stream()
    with torch.cuda.stream(producer):
        for token, entropy in [(80, 0.), (81, 0.), (82, 3.), (2, 0.), (83, 0.)]:
            clock.byte_tick(torch.tensor([entropy], device="cuda"), torch.tensor([token], device="cuda"), 1, 2., 1, -1, 2)
            clock.patch_tick()
        state = clock.state().cpu()[0]
    assert state[0] == 5 and state[1] == 2 and state[6] == 1 and state[7] == 0


def test_packed_export_loader_end_to_end(tmp_path):
    from src.model.arbor import ArborModel, ArborConfig
    from src.infer.packed import export_packed, load_packed
    torch.manual_seed(7)
    model = ArborModel(ArborConfig.from_dict(dict(tiny("static"), bitnet=True))).cuda().eval()
    ids = torch.tensor([[80, 81, 82, 83, 84, 2, 85]], device="cuda")
    with torch.inference_mode():
        expected = model(ids).logits
        export_packed(model, tmp_path / "packed")
        loaded = load_packed(tmp_path / "packed")
        torch.testing.assert_close(loaded(ids).logits, expected, atol=3e-5, rtol=1e-4)
        from src.model.arbor import ArborByteGenerator
        gen = ArborByteGenerator(loaded, global_cache="paged", page_size=2, native_ssd=True)
        torch.testing.assert_close(gen.prefill(ids[0,:3]), expected[0,2], atol=3e-5, rtol=1e-4)
        for i in range(3,ids.size(1)):
            torch.testing.assert_close(gen.push(int(ids[0,i])), expected[0,i], atol=3e-5, rtol=1e-4)
    import json
    manifest = tmp_path / "packed/manifest.json"
    info = json.loads(manifest.read_text())
    info["layers"][next(iter(info["layers"]))]["in_features"] += 1
    manifest.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="shape/dtype mismatch"):
        load_packed(tmp_path / "packed")


@pytest.mark.parametrize("pattern", [None, "S", "SA"])
def test_native_cached_model_matches_full(pattern):
    from src.model.arbor import ArborModel, ArborConfig, ArborByteGenerator
    torch.manual_seed(33)
    cfg = dict(tiny("static"), max_bytes=8, num_hidden_layers=2, global_layer_pattern=pattern,
                ssd_backend="torch", ssd_chunk=4, local_attn_window=5)
    model = ArborModel(ArborConfig.from_dict(cfg)).cuda().eval()
    ref = ArborModel(ArborConfig.from_dict(dict(cfg, max_bytes=64))).cuda().eval()
    ref.load_state_dict(model.state_dict())
    ids = [80 + i % 10 for i in range(30)]
    ids[9] = ids[19] = 2
    gen = ArborByteGenerator(model, global_cache="paged", page_size=2, native_ssd=True, context_policy="extend")
    with torch.inference_mode():
        for i, token in enumerate(ids):
            torch.testing.assert_close(gen.push(token), ref(torch.tensor([ids[:i+1]], device="cuda")).logits[0,-1], atol=4e-5, rtol=1e-4)


@pytest.mark.parametrize("mode", ["entropy", "entropy_char", "utf8", "space"])
def test_native_entropy_ssd_prefill_and_byte_continuation(mode):
    from src.model.arbor import ArborModel, ArborConfig, ArborByteGenerator
    torch.manual_seed(33)
    cfg = dict(tiny(mode), global_layer_pattern="AS", num_hidden_layers=2,
               ssd_backend="torch", local_attn_window=5)
    model = ArborModel(ArborConfig.from_dict(cfg)).cuda().bfloat16().eval()
    ids = [b + 4 for b in "日 ab 本".encode()] + [2, 80, 81, 82, 83, 84]
    with torch.inference_mode():
        gen = ArborByteGenerator(model, global_cache="paged", page_size=2, native_ssd=True)
        torch.testing.assert_close(gen.prefill(ids[:7]), model(torch.tensor([ids[:7]], device="cuda")).logits[0,-1], atol=.025, rtol=.025)
        for i in range(7,len(ids)):
            torch.testing.assert_close(gen.push(ids[i]), model(torch.tensor([ids[:i+1]], device="cuda")).logits[0,-1], atol=.025, rtol=.025)


@pytest.mark.parametrize("backend", ["gpu", "native"])
def test_gpu_sampling_generation_preserves_constraints_and_seed(backend):
    from src.model.arbor import ArborModel, ArborConfig
    from src.infer.generate import generate_byte_stream
    torch.manual_seed(5)
    model = ArborModel(ArborConfig.from_dict(tiny("static"))).cuda().eval()
    options = dict(max_new_bytes=12, seed=7, use_cache=True, sampling_backend=backend,
                   context_policy="extend", top_p=1., dtype=torch.float32)
    a = bytes(generate_byte_stream(model, "a", **options))
    b = bytes(generate_byte_stream(model, "a", **options))
    assert a == b
    assert len(a) == 12
    a.decode("utf-8", errors="strict")
