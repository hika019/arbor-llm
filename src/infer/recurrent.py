"""Explicit SSD reference state, separate from byte/global attention KV."""
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class SSDState:
    matrix: torch.Tensor
    history: torch.Tensor
    native: bool = False

    @classmethod
    def create(cls, mixer, batch, device, dtype, native=False):
        return cls(torch.zeros(batch, mixer.n_heads, mixer.head_dim, mixer.head_dim,
                               device=device, dtype=torch.float32),
                   torch.zeros(batch, max(0, mixer.conv_width - 1), mixer.wq.in_features,
                               device=device, dtype=dtype), native)


def ssd_step(mixer, x, state: SSDState, reset=False):
    """One patch; same conv/gate/FP32 recurrence as SSDMixer.forward.

    State tensors are updated in place. Reset may be a per-batch device mask.
    This function is a correctness reference, not the native CUDA implementation.
    """
    b, _, dim = x.shape
    reset = torch.as_tensor(reset, device=x.device, dtype=torch.bool).expand(b)
    if not state.native:
        state.matrix.masked_fill_(reset[:, None, None, None], 0)
    state.history.masked_fill_(reset[:, None, None], 0)
    conv = x * mixer.conv_weight[0].to(x.dtype)
    for j in range(1, mixer.conv_width):
        conv = conv + state.history[:, -j:-j + 1 if j > 1 else None] * mixer.conv_weight[j].to(x.dtype)
    xc = F.silu(conv)
    h, hkv, d = mixer.n_heads, mixer.n_kv_heads, mixer.head_dim
    q = mixer.wq(xc).view(b, h, d)
    k = mixer.wk(xc).view(b, hkv, d)
    v = mixer.wv(xc).view(b, hkv, d)
    gate = F.linear(x, mixer.wa.weight.to(x.dtype), mixer.wa.bias.to(x.dtype))[:, 0]
    decay = F.logsigmoid(gate.float()).exp()
    if state.native:
        from src.infer.native import ssd_update
        decay = decay.masked_fill(reset[:, None], 0)
        y = ssd_update(q, k, v, decay, state.matrix)
    else:
        k, v = (value.repeat_interleave(h // hkv, dim=1) for value in (k, v))
        state.matrix.mul_(decay[:, :, None, None]).add_(k.float()[:, :, :, None] * v.float()[:, :, None, :])
        y = torch.einsum("bhd,bhde->bhe", q.float() * d ** -0.5, state.matrix)
    y = mixer.sub_norm(y.to(x.dtype).reshape(b, 1, dim))
    if mixer.wg is not None:
        y = y * F.silu(mixer.wg(x))
    if state.history.size(1):
        state.history.copy_(torch.cat((state.history[:, 1:], x), dim=1))
    return mixer.wo(y)
