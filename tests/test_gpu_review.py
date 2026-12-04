"""GPU parity for the training/inference development-review changes."""
import copy

import pytest
import torch

from src.model.arbor import ArborByteGenerator, ArborConfig, ArborModel, CrossAttention
from test_review_regressions import tiny

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mode", ["static", "entropy", "entropy_char"])
@pytest.mark.parametrize("window", [1, 5, None])
def test_gpu_prefill_decode_and_full_parity(dtype, mode, window):
    torch.manual_seed(31)
    cfg = dict(tiny(mode), max_bytes=128, seq_patches=64, min_patch_len=1,
                max_patch_len=None, entropy_threshold=2.0,
                num_hidden_layers=2, num_local_encoder_layers=2,
                local_attn_window=window, cross_attn_k=2,
                hash_ngram_sizes=[3], hash_ngram_vocab=31,
                entropy_model=dict(tiny()["entropy_model"], attention_window=8))
    model = ArborModel(ArborConfig.from_dict(cfg)).to(device="cuda", dtype=dtype).eval()
    ids = [1, 80, 81, 2, 2, 1, 231, 133, 134, 82, 83, 84, 85, 86]
    tol = 2e-5 if dtype == torch.float32 else 0.02
    with torch.inference_mode():
        sequential = ArborByteGenerator(model)
        wanted = [sequential.push(token) for token in ids]
        parallel = ArborByteGenerator(model)
        actual = parallel.prefill(ids[:9])
        torch.testing.assert_close(actual, wanted[8], atol=tol, rtol=tol)
        for i in range(9, len(ids)):
            full = model(torch.tensor([ids[:i + 1]], device="cuda")).logits[0, -1]
            torch.testing.assert_close(parallel.push(ids[i]), full, atol=tol, rtol=tol)
            torch.testing.assert_close(wanted[i], full, atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gpu_cross_attention_forward_backward_parity(dtype):
    torch.manual_seed(7)
    ref = CrossAttention(64, 4, 1e-5, False, "bf16", 1).to(device="cuda", dtype=dtype)
    other = copy.deepcopy(ref)
    q = torch.randn(2, 6, 2, 64, device="cuda", dtype=dtype, requires_grad=True)
    kv = torch.randn(2, 137, 64, device="cuda", dtype=dtype, requires_grad=True)
    pid = torch.tensor([[0] + [1] * 129 + [3] * 3 + [4] * 4], device="cuda").expand(2, -1)
    valid = torch.arange(137, device="cuda")[None] < 133
    valid = valid.expand(2, -1)
    qq, vv = q.detach().clone().requires_grad_(), kv.detach().clone().requires_grad_()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        a = ref.forward_segments(q, kv, pid, valid)
        b = other.forward_segments_chunked(qq, vv, pid, valid)
    tol = 2e-5 if dtype == torch.float32 else 0.02
    torch.testing.assert_close(a, b, atol=tol, rtol=tol)
    a.float().square().mean().backward()
    b.float().square().mean().backward()
    grad_atol = 2e-6 if dtype == torch.float32 else 3e-5
    grad_rtol = 2e-4 if dtype == torch.float32 else 0.05
    for x, y in [(q, qq), (kv, vv)] + list(zip(ref.parameters(), other.parameters())):
        torch.testing.assert_close(x.grad, y.grad, atol=grad_atol, rtol=grad_rtol)


@pytest.mark.parametrize("mode", ["static", "entropy", "entropy_char"])
def test_gpu_recompute_context_parity(mode):
    torch.manual_seed(18)
    model = ArborModel(ArborConfig.from_dict(dict(tiny(mode), max_bytes=16))).cuda().eval()
    ids = [80 + i % 20 for i in range(25)]
    generator = ArborByteGenerator(model, max_context=8, context_policy="recompute")
    with torch.inference_mode():
        for i, token in enumerate(ids):
            actual = generator.push(token)
            full = model(torch.tensor([ids[max(0, i - 7):i + 1]], device="cuda")).logits[0, -1]
            torch.testing.assert_close(actual, full, atol=2e-5, rtol=1e-5)
