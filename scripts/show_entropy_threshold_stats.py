#!/usr/bin/env python3
"""BLT Entropy Patching の抽象化・動的計算配分と実行フレームの統計を実データで観測する.

BLT (Pagnoni et al. 2024) における Entropy Patching の目的は patch 長の分散を抑えることではなく、
予測エントロピー H(x_t | x_<t) に基づく「抽象化」と「動的計算配分」である:
  - 予測しやすい領域 (低エントロピー) は長い patch にまとめて Global 計算を節約する
  - 予測しにくい領域 (高エントロピー) に境界を置き、短い patch で Global 計算を集中させる

したがって本スクリプトは次の 2 系統を明確に分けて表示する (config は書き換えない):
  1. 抽象化・動的計算配分 (BLT の本来の目的):
     - 境界位置の予測エントロピー H_bnd vs patch 内部の予測エントロピー H_in (境界への不確実性分離)
     - 1 patch あたりの累積エントロピー H/patch (bits: 1 latent patch が担う情報量)
     - Global 計算密度 (patches / 1KB) と平均 B/patch
     - ソース(ドメイン)別の H/byte・B/patch・patches/1KB・H_bnd/H_in (ドメイン情報密度に応じた動的配分)
  2. 実行フレーム観測 (計算機都合の予算であり、境界規則の目的関数ではない):
     - seq_patches 個の patch が張る系列 byte 数の分布、max_bytes 超過率 (over_frame)、
       単一 patch が物理枠 max_bytes を超える率 (patch_over_frame)、
       byte_buckets を踏まえた実効 PAD 率 (bucket_pad)

注意: patch 長の分散や均一性を最適化目標にしない。最終的な閾値・構成の選定は本体モデルの
held-out BPB・下流品質・同一計算予算で判断する。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import torch
import yaml
from safetensors.torch import load_file as safe_load

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_LN2 = math.log(2.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/arbor.yaml"), help="既定は本走")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--thresholds", type=float, nargs="+", default=None,
                        help="表示する閾値 (既定: entropy_char は 1〜3 を 0.25 刻み + config の値)")
    parser.add_argument("--batches", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--json", type=Path, default=None, help="統計を JSON ファイルへ保存")
    return parser.parse_args()


def resolve_weights(checkpoint: Path) -> Path:
    from src.checkpoint_paths import resolve_checkpoint_reference

    path = resolve_checkpoint_reference(checkpoint.expanduser())
    if path.is_dir():
        path = path / "model.safetensors"
    if not path.is_file():
        raise FileNotFoundError(f"model.safetensors not found: {path}")
    return path


def load_entropy_model(
    entropy_cfg: dict, max_bytes: int, checkpoint: Path, device: torch.device, char_rest: bool = False,
):
    from src.model.arbor import CHAR_REST_HEAD_FILE, ByteLM

    entropy_cfg = dict(entropy_cfg)
    entropy_cfg.setdefault("max_bytes", max_bytes)
    entropy_cfg["char_rest_head"] = char_rest
    # 41M Entropy LM は FP32 重み保持 + 推論時 BF16 autocast (PROC-04)
    model = ByteLM(entropy_cfg).to(device=device, dtype=torch.float32).eval()
    state = safe_load(str(resolve_weights(checkpoint)), device="cpu")
    stripped = {key.removeprefix("_orig_mod."): value for key, value in state.items()}
    if any(key.startswith("entropy_model.") for key in stripped):
        normalized = {
            key.removeprefix("entropy_model."): value
            for key, value in stripped.items()
            if key.startswith("entropy_model.")
        }
    else:
        normalized = stripped
    if char_rest and not any(k.startswith("char_rest.") for k in normalized):
        head_file = resolve_weights(checkpoint).parent / CHAR_REST_HEAD_FILE
        if not head_file.is_file():
            raise FileNotFoundError(f"entropy_char_rest=true だが {head_file} が無い (scripts/train_char_rest_head.py)")
        normalized.update({f"char_rest.{k}": v for k, v in safe_load(str(head_file), device="cpu").items()})
    model.load_state_dict(normalized, strict=True)
    return model


class CachedEntropy:
    """閾値を変えても packer が ByteLM に渡す入力は同じ順に同じなので、1 回目の結果を使い回す."""

    def __init__(self, fn):
        self.fn, self.cache, self.calls = fn, [], 0

    def rewind(self) -> None:
        self.calls = 0

    def __call__(self, x: torch.Tensor, lengths: list, states: list):
        self.calls += 1
        if self.calls > len(self.cache):
            ent, rest, new_states = self.fn(x, lengths, states)
            self.cache.append((ent, rest))
            return ent, rest, new_states
        return (*self.cache[self.calls - 1], [None] * len(states))


def pack_rows(packer, batches: list[dict], rows: int) -> list[dict]:
    packer.set_source(iter(batches))
    out = []
    try:
        while True:
            out.append(packer.next_batch(rows))
    except StopIteration:
        pass
    packer.flush()
    return out + list(packer.drain(rows))


def collect_lane_entropies(
    batches: list[dict],
    entropy_fn,
    *,
    pad_token_id: int,
    chunk_len: int,
    device: torch.device,
) -> dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]]:
    """Run ByteLMStream once per source lane and return aligned (ids, ent, rest) on CPU.

    ``ent[t]`` is the predicted next-byte entropy H(x_{t+1} | x_{<=t}) in nats,
    so the predictive entropy for byte ``p >= 1`` is ``ent[p - 1]``.
    """
    states: dict[int, Any] = {}
    lane_ids: dict[int, list[torch.Tensor]] = {}
    lane_ent: dict[int, list[torch.Tensor]] = {}
    lane_rest: dict[int, list[torch.Tensor]] = {}
    has_rest = False

    for batch in batches:
        ids = batch["input_ids"]
        source_ids = batch.get("source_id")
        rows: list[tuple[int, torch.Tensor]] = []
        for r in range(ids.size(0)):
            chunk = ids[r][ids[r] != pad_token_id].cpu()
            if chunk.numel():
                rows.append((int(source_ids[r]) if source_ids is not None else 0, chunk))
        if not rows:
            continue
        groups: dict[int, list[int]] = {}
        for r, (key, _) in enumerate(rows):
            groups.setdefault(key, []).append(r)
            states.setdefault(key, None)

        x = torch.full((len(rows), chunk_len), pad_token_id, dtype=torch.long)
        for r, (_, chunk) in enumerate(rows):
            x[r, : chunk.numel()] = chunk
        x_dev = x.to(device, non_blocking=True)

        for wave in range(max(len(m) for m in groups.values())):
            keys = [key for key, m in groups.items() if len(m) > wave]
            idx = [groups[key][wave] for key in keys]
            lengths = [rows[i][1].numel() for i in idx]
            ent, rest, new_states = entropy_fn(x_dev[idx], lengths, [states[key] for key in keys])
            ent_cpu = ent.detach().float().cpu()
            rest_cpu = None if rest is None else rest.detach().float().cpu()
            if rest_cpu is not None:
                has_rest = True
            for pos, (key, n) in enumerate(zip(keys, lengths)):
                states[key] = new_states[pos]
                lane_ids.setdefault(key, []).append(rows[idx[pos]][1])
                lane_ent.setdefault(key, []).append(ent_cpu[pos, :n])
                if rest_cpu is not None:
                    lane_rest.setdefault(key, []).append(rest_cpu[pos, :n])

    out: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = {}
    for key in sorted(lane_ids):
        out[key] = (
            torch.cat(lane_ids[key], dim=0),
            torch.cat(lane_ent[key], dim=0),
            torch.cat(lane_rest[key], dim=0) if has_rest and key in lane_rest else None,
        )
    return out


def abstraction_stats(
    lane_data: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]],
    *,
    mode: str,
    threshold: float,
    min_len: int,
    max_len: int | None,
    eos_token_id: int,
    frame: int,
    source_names: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Compute BLT abstraction and dynamic compute-allocation metrics overall and per source.

    - ``h_boundary_nats``: mean predictive entropy H(x_p | x_<p) at non-forced patch boundaries.
    - ``h_inside_nats``: mean predictive entropy H(x_p | x_<p) at interior bytes of patches.
    - ``h_contrast_nats``: ``h_boundary_nats - h_inside_nats`` (positive = cuts at high uncertainty).
    - ``h_boundary_share``: fraction of total predictive entropy falling on patch starts.
    - ``h_per_patch_bits``: mean/p50/p90 cumulative predictive entropy abstracted per patch (bits).
    - ``patches_per_kb``: Global Transformer calls per 1,000 bytes (dynamic compute density).
    - ``patch_over_frame``: fraction of individual patches exceeding physical ``frame`` (max_bytes).
    """
    from src.model.arbor import patch_candidates, soft_patch_len, walk_patch_starts

    soft_len = soft_patch_len(mode, max_len)
    all_lengths: list[torch.Tensor] = []
    all_patch_h: list[torch.Tensor] = []
    bnd_sum = bnd_cnt = in_sum = in_cnt = 0.0
    total_h_sum = total_h_cnt = 0.0
    doc_bnd_cnt = 0
    by_source: dict[str, dict[str, Any]] = {}

    for key, (ids, ent, rest) in lane_data.items():
        if ids.numel() < 2:
            continue
        seq = ids[None]
        seq_ent = ent[None]
        seq_rest = None if rest is None else rest[None]
        raw, force, char_start = patch_candidates(
            seq, mode, seq_ent, seq_rest, threshold, eos_token_id,
        )
        starts = walk_patch_starts(raw, force, char_start, min_len, max_len, soft_len)[0]
        pos = torch.nonzero(starts).flatten()
        lens = torch.diff(pos, append=pos.new_tensor([ids.numel()]))

        # Predictive entropy for byte p >= 1 is ent[p - 1] = H(x_p | x_<p).
        # Exclude p = 0 (no prior ByteLM context) and EOS-forced document starts
        # when measuring non-forced boundary contrast.
        h_byte = ent[:-1].double()
        is_start = starts[1:]
        is_doc_start = ids[:-1] == eos_token_id
        non_forced_bnd = is_start & ~is_doc_start
        inside = ~is_start

        s_bnd_sum = float(h_byte[non_forced_bnd].sum().item())
        s_bnd_cnt = int(non_forced_bnd.sum().item())
        s_in_sum = float(h_byte[inside].sum().item())
        s_in_cnt = int(inside.sum().item())
        s_doc_cnt = int((is_start & is_doc_start).sum().item())
        s_total_sum = float(h_byte.sum().item())
        s_total_cnt = int(h_byte.numel())

        # Cumulative entropy per patch (nats): sum of H(x_p | x_<p) for bytes p in patch (p >= 1).
        h_padded = torch.cat((torch.zeros(1, dtype=torch.float64), h_byte))
        patch_id = starts.long().cumsum(0) - 1
        patch_h = torch.zeros(lens.numel(), dtype=torch.float64)
        patch_h.scatter_add_(0, patch_id, h_padded)

        all_lengths.append(lens.float())
        all_patch_h.append(patch_h)
        bnd_sum += s_bnd_sum
        bnd_cnt += s_bnd_cnt
        in_sum += s_in_sum
        in_cnt += s_in_cnt
        doc_bnd_cnt += s_doc_cnt
        total_h_sum += s_total_sum
        total_h_cnt += s_total_cnt

        s_lens_f = lens.float()
        sq = torch.quantile(s_lens_f, torch.tensor([0.5, 0.9]))
        s_bnd_mean = s_bnd_sum / s_bnd_cnt if s_bnd_cnt else float("nan")
        s_in_mean = s_in_sum / s_in_cnt if s_in_cnt else float("nan")
        s_bpp = float(s_lens_f.mean().item())
        name = (source_names or {}).get(key, f"source_{key}")
        by_source[name] = {
            "bytes": int(ids.numel()),
            "patches": int(lens.numel()),
            "bytes_per_patch": s_bpp,
            "patches_per_kb": 1000.0 / s_bpp if s_bpp > 0 else 0.0,
            "h_per_byte_bits": (s_total_sum / s_total_cnt / _LN2) if s_total_cnt else 0.0,
            "h_per_patch_bits": float(patch_h.mean().item()) / _LN2,
            "h_boundary_nats": s_bnd_mean,
            "h_inside_nats": s_in_mean,
            "h_contrast_nats": (
                s_bnd_mean - s_in_mean if s_bnd_cnt and s_in_cnt else float("nan")
            ),
            "len_p50": float(sq[0].item()),
            "len_p90": float(sq[1].item()),
            "len_max": float(s_lens_f.max().item()),
        }

    if not all_lengths:
        return {
            "bytes": 0, "patches": 0, "bytes_per_patch": 0.0, "patches_per_kb": 0.0,
            "h_per_byte_bits": 0.0, "h_per_patch_bits": 0.0, "h_per_patch_p50_bits": 0.0,
            "h_per_patch_p90_bits": 0.0, "h_boundary_nats": float("nan"),
            "h_inside_nats": float("nan"), "h_contrast_nats": float("nan"),
            "h_boundary_share": 0.0, "doc_boundaries": 0, "non_forced_boundaries": 0,
            "patch_over_frame": 0.0, "by_source": by_source,
        }

    cat_lens = torch.cat(all_lengths)
    cat_ph_bits = torch.cat(all_patch_h) / _LN2
    ph_q = torch.quantile(cat_ph_bits, torch.tensor([0.5, 0.9], dtype=torch.float64))
    h_bnd = bnd_sum / bnd_cnt if bnd_cnt else float("nan")
    h_in = in_sum / in_cnt if in_cnt else float("nan")
    bpp = float(cat_lens.mean().item())
    return {
        "bytes": int(cat_lens.sum().item()),
        "patches": int(cat_lens.numel()),
        "bytes_per_patch": bpp,
        "patches_per_kb": 1000.0 / bpp if bpp > 0 else 0.0,
        "h_per_byte_bits": (total_h_sum / total_h_cnt / _LN2) if total_h_cnt else 0.0,
        "h_per_patch_bits": float(cat_ph_bits.mean().item()),
        "h_per_patch_p50_bits": float(ph_q[0].item()),
        "h_per_patch_p90_bits": float(ph_q[1].item()),
        "h_boundary_nats": h_bnd,
        "h_inside_nats": h_in,
        "h_contrast_nats": (h_bnd - h_in) if bnd_cnt and in_cnt else float("nan"),
        "h_boundary_share": (bnd_sum / total_h_sum) if total_h_sum > 0 else 0.0,
        "doc_boundaries": int(doc_bnd_cnt),
        "non_forced_boundaries": int(bnd_cnt),
        "patch_over_frame": float((cat_lens > frame).float().mean().item()),
        "by_source": by_source,
    }


def _bucket_pad_ratio(row_bytes: torch.Tensor, frame: int, byte_buckets: list[int] | None) -> float:
    buckets = sorted(int(b) for b in (byte_buckets or [frame]))
    clamped = row_bytes.clamp(max=buckets[-1])
    chosen = torch.empty_like(clamped)
    for i, val in enumerate(clamped.tolist()):
        chosen[i] = next((b for b in buckets if b >= val), buckets[-1])
    total_frame = float(chosen.sum().item())
    return 1.0 - float(clamped.sum().item()) / total_frame if total_frame > 0 else 0.0


def stats(
    batches: list[dict],
    seq_patches: int,
    soft_len: int | None,
    frame: int,
    *,
    byte_buckets: list[int] | None = None,
) -> dict:
    lengths, row_bytes = [], []
    for b in batches:
        for r in range(b["input_ids"].size(0)):
            n = int(b["n_bytes"][r])
            pos = torch.nonzero(b["patch_starts"][r, :n]).flatten()
            lengths.append(torch.diff(pos, append=pos.new_tensor([n])))
            if int(b["n_patches"][r]) == seq_patches:
                row_bytes.append(n)
    lengths = torch.cat(lengths).float()
    rb = torch.tensor(row_bytes, dtype=torch.float32) if row_bytes else torch.zeros(1)
    q = torch.quantile(lengths, lengths.new_tensor([0.1, 0.5, 0.9, 0.99]))
    qr = torch.quantile(rb, rb.new_tensor([0.5, 0.9, 0.99]))
    capped = lengths >= soft_len if soft_len is not None else torch.zeros_like(lengths, dtype=torch.bool)
    return {
        "bytes_per_patch": float(lengths.mean()),
        "len_p10": float(q[0]), "len_p50": float(q[1]), "len_p90": float(q[2]), "len_p99": float(q[3]),
        "len_max": float(lengths.max()),
        "capped_patches": float(capped.float().mean()),
        "capped_bytes": float(lengths[capped].sum() / lengths.sum()),
        "rows": len(row_bytes),
        "row_p50": float(qr[0]), "row_p90": float(qr[1]), "row_p99": float(qr[2]), "row_max": float(rb.max()),
        "over_frame": float((rb > frame).float().mean()),
        "patch_over_frame": float((lengths > frame).float().mean()),
        "frame_pad": float(1 - rb.clamp(max=frame).mean() / frame),
        "bucket_pad": _bucket_pad_ratio(rb, frame, byte_buckets),
    }


def _fmt_opt(val: float, fmt: str = ".2f") -> str:
    return "n/a" if math.isnan(val) else format(val, fmt)


def main() -> int:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    mode = cfg["model"].get("patching_mode")
    if mode not in ("entropy", "entropy_char"):
        raise SystemExit("the config must use model.patching_mode: entropy | entropy_char")

    from src.data.byte_dataset import build_byte_dataloader
    from src.data.patch_packer import ByteLMStream, PatchPacker
    from src.model.arbor import ArborConfig, patch_len_bounds
    from src.train.train import resolve_config_for_run

    resolved = resolve_config_for_run(cfg, args.config, allow_saved_inline=True)
    model_cfg = resolved["model"]
    arbor_cfg = ArborConfig.from_dict(model_cfg)
    checkpoint = args.checkpoint or Path(model_cfg["entropy_model_ckpt"])
    min_len, max_len = patch_len_bounds(arbor_cfg)
    soft_len = None if max_len is None else max_len - 3 if mode == "entropy_char" else max_len

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lm = load_entropy_model(model_cfg["entropy_model"], arbor_cfg.max_bytes, checkpoint, device,
                            arbor_cfg.entropy_char_rest)

    data_cfg = dict(cfg["data"])
    data_cfg.update(micro_batch_size=args.batch_size, num_workers=0, contiguous=True)
    source_names = {
        idx: str(s.get("id") or s.get("name") or s.get("path") or f"source_{idx}")
        for idx, s in enumerate(data_cfg.get("sources") or [])
    }
    iterator = iter(build_byte_dataloader(data_cfg, split="train"))
    chunks = []
    for i in range(args.batches):
        chunks.append(next(iterator))
        if (i + 1) % 16 == 0:
            print(f"[stats] chunk batch {i + 1}/{args.batches}", flush=True)
    chunk_len = int(data_cfg["context_length"])

    if args.thresholds:
        thresholds = sorted(args.thresholds)
    elif mode == "entropy_char":
        thresholds = sorted({1 + x * 0.25 for x in range(9)} | {float(arbor_cfg.entropy_threshold)})
    else:
        thresholds = sorted({0.5 + x * 0.25 for x in range(9)} | {float(arbor_cfg.entropy_threshold)})

    frame, seq_patches = arbor_cfg.max_bytes, arbor_cfg.seq_patches
    byte_buckets = cfg.get("speed", {}).get("byte_buckets")
    use_autocast = device.type == "cuda"
    compute_dtype = torch.bfloat16 if use_autocast else torch.float32
    stream_fn = ByteLMStream(lm, device, compute_dtype, use_autocast, compile_entropy=False)
    lane_data = collect_lane_entropies(
        chunks, stream_fn, pad_token_id=arbor_cfg.pad_token_id, chunk_len=chunk_len, device=device,
    )

    entropy = None
    records: list[dict[str, Any]] = []
    print(f"[stats] {args.config} / ByteLM {checkpoint}")
    print(f"[stats] {len(chunks) * args.batch_size} chunk x {chunk_len} byte, mode={mode}, "
          f"min_patch_len={min_len}, max_patch_len={max_len}, "
          f"config の閾値={arbor_cfg.entropy_threshold}, seq_patches={seq_patches}, "
          f"max_bytes={frame}, byte_buckets={byte_buckets}")
    print("\n=== 1. 抽象化・動的計算配分 (BLT の目的: 境界での不確実性分離と情報量配分) ===")
    print(f"{'閾値':>7} {'B/patch':>8} {'patch/KB':>9} {'H_bnd':>7} {'H_in':>7} {'ΔH':>7} "
          f"{'境界H比':>7} {'H/patch(b)':>10} {'長さ p10/50/90/99/最大':>23}")
    for threshold in thresholds:
        abs_st = abstraction_stats(
            lane_data,
            mode=mode,
            threshold=threshold,
            min_len=min_len,
            max_len=max_len,
            eos_token_id=arbor_cfg.eos_token_id,
            frame=frame,
            source_names=source_names,
        )
        # 枠で切らずに seq_patches の系列 byte 数を測る (実行フレーム観測用)
        packer = PatchPacker(arbor_cfg, lm, chunk_len=chunk_len, device=device, threshold=threshold,
                             compute_dtype=compute_dtype, use_autocast=use_autocast,
                             max_bytes=seq_patches * max_len if max_len else 16 * frame)
        if entropy is None:
            entropy = CachedEntropy(packer.entropy_fn)
        entropy.rewind()
        packer.entropy_fn = entropy
        frame_st = stats(
            pack_rows(packer, chunks, args.batch_size), seq_patches, soft_len, frame,
            byte_buckets=byte_buckets,
        )
        lens = "/".join(f"{frame_st[k]:.0f}" for k in ("len_p10", "len_p50", "len_p90", "len_p99", "len_max"))
        print(
            f"{threshold:7.3f} {abs_st['bytes_per_patch']:8.2f} {abs_st['patches_per_kb']:9.1f} "
            f"{_fmt_opt(abs_st['h_boundary_nats']):>7} {_fmt_opt(abs_st['h_inside_nats']):>7} "
            f"{_fmt_opt(abs_st['h_contrast_nats'], '+.2f'):>7} {abs_st['h_boundary_share']:7.1%} "
            f"{abs_st['h_per_patch_bits']:10.2f} {lens:>23}"
        )
        records.append({"threshold": threshold, "abstraction": abs_st, "execution_frame": frame_st})

    print("\n=== 2. 実行フレーム観測 (計算機都合の枠であり、境界規則の目的関数ではない) ===")
    print(f"{'閾値':>7} {'系列数':>6} {'系列 byte p50/p90/p99/最大':>27} {'枠超え':>7} "
          f"{'単patch超':>9} {'固定枠PAD':>9} {'bucketPAD':>9}")
    for rec in records:
        st = rec["execution_frame"]
        rows_s = f"{st['row_p50']:.0f}/{st['row_p90']:.0f}/{st['row_p99']:.0f}/{st['row_max']:.0f}"
        print(
            f"{rec['threshold']:7.3f} {st['rows']:6d} {rows_s:>27} {st['over_frame']:7.1%} "
            f"{st['patch_over_frame']:9.3%} {st['frame_pad']:9.1%} {st['bucket_pad']:9.1%}"
        )

    # ドメイン(ソース)別の動的計算配分を config 閾値で表示
    target_rec = min(records, key=lambda r: abs(r["threshold"] - float(arbor_cfg.entropy_threshold)))
    by_src = target_rec["abstraction"]["by_source"]
    if by_src:
        print(f"\n=== 3. ソース別 動的計算配分 (threshold={target_rec['threshold']:.3f}) ===")
        print(f"{'source':<18} {'bytes':>9} {'H/B(bits)':>10} {'B/patch':>8} {'patch/KB':>9} "
              f"{'H_bnd':>7} {'H_in':>7} {'H/patch(b)':>10} {'len p50/90/max':>16}")
        for name, sst in sorted(by_src.items(), key=lambda kv: -kv[1]["bytes"]):
            slens = f"{sst['len_p50']:.0f}/{sst['len_p90']:.0f}/{sst['len_max']:.0f}"
            print(
                f"{name:<18} {sst['bytes']:9d} {sst['h_per_byte_bits']:10.3f} "
                f"{sst['bytes_per_patch']:8.2f} {sst['patches_per_kb']:9.1f} "
                f"{_fmt_opt(sst['h_boundary_nats']):>7} {_fmt_opt(sst['h_inside_nats']):>7} "
                f"{sst['h_per_patch_bits']:10.2f} {slens:>16}"
            )

    print("\n[note] H_bnd / H_in は非強制境界と patch 内部の予測エントロピー (nats)。"
          "ΔH = H_bnd - H_in が大きいほど高不確実性位置に境界が集まっている。")
    print("[note] patch 長の分散や均一性は目的関数ではない。最終的な閾値は本体 BPB・下流品質・同一計算予算で選定する。")

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({
            "config": str(args.config),
            "checkpoint": str(checkpoint),
            "mode": mode,
            "seq_patches": seq_patches,
            "max_bytes": frame,
            "byte_buckets": byte_buckets,
            "records": records,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[stats] wrote {args.json}")
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)
