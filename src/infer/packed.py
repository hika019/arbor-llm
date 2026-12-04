"""Versioned native packed export/loader. Quantizer is shared with training."""
import hashlib
import json
from pathlib import Path

import torch
from torch import nn

from src.model.bitlinear import BitLinear, BitLinearGroup, pack_ternary_weight, quantize_activation, ternary_quantize_int8
from src.infer.native import backend


class NativePackedLinear(nn.Module):
    def __init__(self, packed, scale, in_features, activation_precision, dtype):
        super().__init__()
        self.register_buffer("packed", packed)
        self.register_buffer("scale", scale)
        self.in_features, self.out_features = in_features, packed.size(0)
        self.activation_precision, self.output_dtype = activation_precision, dtype
        self.eval()

    @classmethod
    def from_linear(cls, module):
        values, scale = ternary_quantize_int8(module.weight)
        return cls(pack_ternary_weight(values), scale, module.in_features,
                   module.activation_precision, module.weight.dtype)

    def forward(self, x):
        if self.training or torch.is_grad_enabled() and x.requires_grad:
            raise RuntimeError("NativePackedLinear is inference only")
        values = quantize_activation(x, self.activation_precision).reshape(-1, self.in_features)
        out = backend().packed_linear(values.contiguous(), self.packed, self.scale)
        dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
        return out.to(dtype).reshape(*x.shape[:-1], self.out_features)


def convert_packed_(model):
    if any(isinstance(m, BitLinearGroup) for m in model.modules()):
        raise ValueError("export a fresh checkpoint model before installing training projection fusions")
    count = 0
    for name, module in list(model.named_children()):
        if isinstance(module, BitLinear):
            setattr(model, name, NativePackedLinear.from_linear(module))
            count += 1
        else:
            count += convert_packed_(module)
    return count


def export_packed(model, directory):
    """Consume a dedicated eval model; the caller must retain its reference separately."""
    from dataclasses import asdict
    from safetensors.torch import save_file
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=False)
    model.eval()
    convert_packed_(model)
    layers = {name: dict(in_features=m.in_features, activation=m.activation_precision,
                        dtype=str(m.output_dtype).removeprefix("torch."))
              for name, m in model.named_modules() if isinstance(m, NativePackedLinear)}
    weights = path / "weights.safetensors"
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(weights))
    with weights.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    meta = dict(version=1, encoding="row-major 4 ternary codes per byte; -1=0,0=1,+1=2; low bits first; pad=1",
                quantizer="ternary_quantize_int8 (shadow dtype absmean/division/RNE)",
                config=asdict(model.cfg), layers=layers, sha256=digest)
    (path / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_packed(directory, device="cuda"):
    from safetensors.torch import load_file
    from src.model.arbor import ArborConfig, ArborModel, RotaryEmbedding
    path = Path(directory)
    meta = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if meta["version"] != 1:
        raise ValueError("unsupported packed format version")
    with (path / "weights.safetensors").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != meta["sha256"]:
            raise ValueError("packed weights integrity mismatch")
    state = load_file(str(path / "weights.safetensors"), device=str(device))
    with torch.device("meta"):
        model = ArborModel(ArborConfig.from_dict(meta["config"]))
    expected = {name for name, m in model.named_modules() if isinstance(m, BitLinear)}
    if set(meta["layers"]) != expected:
        raise ValueError("packed layer manifest does not match model configuration")
    for name, info in meta["layers"].items():
        parent, _, child = name.rpartition(".")
        owner = model.get_submodule(parent) if parent else model
        packed = state[name + ".packed"]
        original = owner.get_submodule(child)
        k = info["in_features"]
        if (k != original.in_features or info["activation"] != original.activation_precision
                or info["dtype"] not in ("float32", "float16", "bfloat16")
                or packed.dtype != torch.uint8 or packed.shape != (original.out_features, (k + 3) // 4)):
            raise ValueError("packed tensor shape/dtype mismatch")
        scale = state[name + ".scale"]
        codes = torch.stack([(packed >> (2 * j)) & 3 for j in range(4)], -1).flatten(1)
        if (scale.dtype != torch.float32 or scale.numel() != 1 or not bool(torch.isfinite(scale).all())
                or not bool((scale > 0).all()) or bool((codes[:, :k] == 3).any())
                or not bool((codes[:, k:] == 1).all())):
            raise ValueError("invalid ternary scale/code/padding")
        setattr(owner, child, NativePackedLinear(packed, scale, k,
                                                 info["activation"], getattr(torch, info["dtype"])))
    model.load_state_dict(state, strict=True, assign=True)
    dtype = next(model.parameters()).dtype
    for module in model.modules():
        if isinstance(module, RotaryEmbedding):
            cos, sin = module._compute()
            module.cos, module.sin = cos.to(device=device, dtype=dtype), sin.to(device=device, dtype=dtype)
    return model.eval()
