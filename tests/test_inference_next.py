import pytest
import torch

from src.model.arbor import ArborByteGenerator, ArborConfig, ArborModel
from test_review_regressions import tiny


@pytest.mark.parametrize("pattern", ["S", "AS"])
@pytest.mark.parametrize("conv", [1, 4])
def test_ssd_cached_and_prefill_match_scan(pattern, conv):
    torch.manual_seed(33)
    cfg = dict(tiny("static"), global_layer_pattern=pattern, num_hidden_layers=2,
               ssd_backend="torch", ssd_conv_width=conv, ssd_chunk=4)
    model = ArborModel(ArborConfig.from_dict(cfg)).eval()
    ids = [80, 81, 82, 83, 84, 85, 2, 86, 87, 2, 2, 88, 89, 90, 91]
    with torch.inference_mode():
        gen = ArborByteGenerator(model)
        for i, token in enumerate(ids):
            cached = gen.push(token)
            full = model(torch.tensor([ids[:i + 1]])).logits[0, -1]
            torch.testing.assert_close(cached, full, atol=3e-5, rtol=2e-5)
        gen = ArborByteGenerator(model)
        torch.testing.assert_close(gen.prefill(ids[:9]), model(torch.tensor([ids[:9]])).logits[0, -1], atol=3e-5, rtol=2e-5)
        for i in range(9, len(ids)):
            torch.testing.assert_close(gen.push(ids[i]), model(torch.tensor([ids[:i + 1]])).logits[0, -1], atol=3e-5, rtol=2e-5)


def test_decoder_projection_runs_only_on_patch_updates():
    model = ArborModel(ArborConfig.from_dict(tiny("static"))).eval()
    calls = []
    for module in model.decoder_cross_attn:
        module.wk.register_forward_hook(lambda *args: calls.append(1))
    gen = ArborByteGenerator(model)
    initial = len(calls)
    for token in [80, 81, 82, 83]:
        gen.push(token)
    assert len(calls) == initial
    gen.push(84)
    assert len(calls) == 2 * initial


def test_extend_preserves_history_without_recomputing(monkeypatch):
    torch.manual_seed(9)
    model = ArborModel(ArborConfig.from_dict(dict(tiny("static"), max_bytes=8))).eval()
    gen = ArborByteGenerator(model, context_policy="extend")
    reference = ArborModel(ArborConfig.from_dict(dict(tiny("static"), max_bytes=64))).eval()
    reference.load_state_dict(model.state_dict())
    monkeypatch.setattr(gen, "_parallel_prefill", lambda _: pytest.fail("must not replay the context"))
    ids = [80 + i % 15 for i in range(40)]
    with torch.inference_mode():
        for i, token in enumerate(ids):
            actual = gen.push(token)
            expected = reference(torch.tensor([ids[:i + 1]])).logits[0, -1]
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-5)


def test_extend_parallel_prefill_beyond_initial_budget():
    torch.manual_seed(9)
    model = ArborModel(ArborConfig.from_dict(dict(tiny("static"), max_bytes=8))).eval()
    ref = ArborModel(ArborConfig.from_dict(dict(tiny("static"), max_bytes=64))).eval()
    ref.load_state_dict(model.state_dict())
    ids = [80 + i % 11 for i in range(25)]
    gen = ArborByteGenerator(model, context_policy="extend")
    with torch.inference_mode():
        torch.testing.assert_close(gen.prefill(ids), ref(torch.tensor([ids])).logits[0, -1], atol=2e-5, rtol=1e-5)
        torch.testing.assert_close(gen.push(90), ref(torch.tensor([ids + [90]])).logits[0, -1], atol=2e-5, rtol=1e-5)
