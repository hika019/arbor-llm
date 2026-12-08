"""Arbor v2 (バイトレベル階層 Transformer × BitNet b1.58) の HuggingFace 互換ラッパ.

このファイルはエクスポートされたモデルディレクトリに同梱され、
`AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True)` で読み込まれる。

モデル本体は同梱の `arbor_model/` パッケージ (torch のみに依存) を使って構築する。
transformers は trust_remote_code の .py をキャッシュへコピーして import するため、
`__file__` 基準だけでは同梱パッケージを見つけられないことがある。そこで config の
`_name_or_path` / `code_root` も探索候補に入れる (ローカル利用前提)。

注意: KV cache は未実装。generate() は 1 トークンごとに全系列を再フォワードする。
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from transformers import PretrainedConfig, PreTrainedModel
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import CausalLMOutput

_ARBOR_FIELDS = (
    "vocab_size", "patch_size", "max_bytes",
    "patching_mode", "min_patch_len", "max_patch_len",
    "entropy_threshold", "entropy_model",
    "entropy_char_rest", "activation_precision", "eos_token_id", "pad_token_id",
    "hidden_size", "num_heads", "num_kv_heads", "intermediate_size",
    "num_hidden_layers",
    "local_hidden_size", "local_num_heads", "local_num_kv_heads",
    "local_intermediate_size", "num_local_encoder_layers", "num_local_decoder_layers",
    "local_attn_window", "local_bitnet", "seq_patches",
    "cross_attn_k", "cross_attn_heads", "decoder_cross_attn_all_layers", "cross_attn_impl",
    "cross_attn_bitnet", "cross_attn_sub_norm", "decoder_cross_attn_norm_kv",
    "hash_ngram_sizes", "hash_ngram_vocab",
    "rope_theta", "rope_theta_global", "rope_theta_local", "norm_eps", "bitnet",
)

_ARBOR_DEFAULTS = dict(
    vocab_size=260, patch_size=16, max_bytes=2048,
    patching_mode="static", min_patch_len=2, max_patch_len=16,
    entropy_threshold=1.5, entropy_model=None,
    entropy_char_rest=False, activation_precision="int8", eos_token_id=2, pad_token_id=3,
    hidden_size=2048, num_heads=16, num_kv_heads=4, intermediate_size=5632,
    num_hidden_layers=20,
    local_hidden_size=768, local_num_heads=12, local_num_kv_heads=12,
    local_intermediate_size=2048, num_local_encoder_layers=1,
    num_local_decoder_layers=2,
    local_attn_window=None, local_bitnet=None, seq_patches=128,
    cross_attn_k=2, cross_attn_heads=None, decoder_cross_attn_all_layers=True,
    cross_attn_impl="reference",
    cross_attn_bitnet=None, cross_attn_sub_norm=True, decoder_cross_attn_norm_kv=True,
    hash_ngram_sizes=(3, 4, 5, 6, 7, 8), hash_ngram_vocab=50000,
    rope_theta=500000.0, rope_theta_global=None, rope_theta_local=None,
    norm_eps=1e-5, bitnet=True,
)


class ArborConfig(PretrainedConfig):
    model_type = "arbor"

    def __init__(self, code_root: str | None = None, **kwargs):
        for name in _ARBOR_FIELDS:
            setattr(self, name, kwargs.pop(name, _ARBOR_DEFAULTS[name]))
        self.code_root = code_root
        kwargs.setdefault("use_cache", False)
        super().__init__(**kwargs)

    def to_arbor_dict(self) -> dict:
        d = {name: getattr(self, name) for name in _ARBOR_FIELDS}
        d["gradient_checkpointing"] = False
        # entropy_model の重みは model.safetensors に同梱されているので
        # 外部 checkpoint パスからは読まない
        d["entropy_model_ckpt"] = None
        return d


def _resolve_code_root(config: ArborConfig) -> Path:
    candidates: list[Path] = []
    name_or_path = getattr(config, "_name_or_path", None)
    if name_or_path:
        p = Path(name_or_path)
        if p.is_dir():
            candidates.append(p)
        else:
            # HF Hub の repo id とみなして snapshot を取得
            # (from_pretrained 済みならキャッシュから即時に返る)
            try:
                from huggingface_hub import snapshot_download

                candidates.append(Path(snapshot_download(name_or_path)))
            except Exception:
                pass
    if config.code_root:
        candidates.append(Path(config.code_root))
    candidates.append(Path(__file__).resolve().parent)
    for c in candidates:
        if (c / "arbor_model" / "arbor.py").exists():
            return c.resolve()
    raise ImportError(
        "Arbor: 同梱コード (arbor_model/) が見つかりません。"
        "モデルディレクトリをローカルパスとして from_pretrained するか、"
        f"config.code_root を設定してください。探索先: {[str(c) for c in candidates]}"
    )


class ArborForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = ArborConfig
    main_input_name = "input_ids"
    supports_gradient_checkpointing = False

    def __init__(self, config: ArborConfig):
        super().__init__(config)
        root = _resolve_code_root(config)
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        # 注意: transformers の check_imports が `from arbor_model import ...` を
        # pip パッケージ要求と誤認するため importlib で動的に import する
        import importlib

        arbor = importlib.import_module("arbor_model.arbor")
        self.model = arbor.build_arbor(config.to_arbor_dict(), load_entropy_weights=False)
        self.post_init()  # transformers が要求する内部属性 (tied weights 等) を設定

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        **kwargs,
    ) -> CausalLMOutput:
        if attention_mask is None:
            attention_mask = input_ids != self.model.cfg.pad_token_id
        if attention_mask.shape != input_ids.shape or not bool(
            ((attention_mask == 0) | (attention_mask == 1)).all()
        ):
            raise ValueError("attention_mask must be a binary tensor matching input_ids")
        mask = attention_mask.bool()
        # Remove edge padding so absolute/patch positions and entropy context
        # match a single unpadded request, including left-padded batches.
        rows = []
        for row, valid in zip(input_ids, mask):
            positions = torch.nonzero(valid).flatten()
            if positions.numel() == 0:
                rows.append(self.model.head.weight.new_zeros((1, row.numel(), self.model.cfg.vocab_size))
                            + self.model.head.weight.sum() * 0)
                continue
            start, end = int(positions[0]), int(positions[-1]) + 1
            if end - start != positions.numel():
                raise ValueError("attention_mask holes are unsupported; use contiguous left/right padding")
            values = self.model(row[None, start:end]).logits
            rows.append(torch.nn.functional.pad(values, (0, 0, start, row.numel() - end)))
        logits = torch.cat(rows, dim=0)
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1].flatten(0, 1).float()
            shift_labels = labels[:, 1:].clone()
            shift_labels.masked_fill_(~(mask[:, :-1] & mask[:, 1:]), -100)
            shift_labels = shift_labels.flatten()
            if not bool((shift_labels != -100).any()):
                return CausalLMOutput(loss=logits.sum() * 0, logits=logits)
            loss = torch.nn.functional.cross_entropy(
                shift_logits, shift_labels, ignore_index=-100
            )
        return CausalLMOutput(loss=loss, logits=logits)

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        # KV cache 無し: 常に全系列を渡す
        return {"input_ids": input_ids, "attention_mask": kwargs.get("attention_mask")}

    def can_generate(self) -> bool:
        return True

    def _reset_rope_buffers(self) -> None:
        """RoPE の cos/sin (非永続バッファ) を再計算する.

        transformers の meta-device 初期化では state dict に無い非永続バッファが
        未初期化のまま残ることがある。ロード完了後に必ず計算し直し、dtype は
        学習時 (model.to(bf16) で揃う) と同じくパラメータに合わせる。
        """
        dtype = next(self.parameters()).dtype
        for m in self.modules():
            if hasattr(m, "cos") and hasattr(m, "reset_parameters"):
                device = m.cos.device
                m.reset_parameters()
                m.cos = m.cos.to(device=device, dtype=dtype)
                m.sin = m.sin.to(device=device, dtype=dtype)

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        model = super().from_pretrained(*args, **kwargs)
        model._reset_rope_buffers()
        return model
