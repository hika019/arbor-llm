"""Held-out Entropy LM evaluation with continuous source-lane context and precision comparison.

Never reads test unless --split test is explicitly supplied. Does not select models.
"""
from __future__ import annotations

import argparse
import copy
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
import yaml
from safetensors.torch import load_file

from scripts.prepare_entropy_research import digest
from src.eval.entropy_research import (PredictionAccumulator, DistributionComparison,
                                      paired_document_bpb_ci, utf8_annotations,
                                      prediction_statistics, distribution_statistics,
                                      CalibrationAccumulator, raw_conditional_statistics,
                                      EVALUATION_VERSION, CALIBRATION_DEFINITIONS)
from src.model.arbor import ByteLM
from src.checkpoint_paths import resolve_checkpoint_reference


class Stream:
    def __init__(self, lm, device, bf16):
        self.lm, self.device, self.bf16 = lm, device, bf16
        self.w = lm.attention_window
        attn = lm.layers[0].attn
        self.k = torch.zeros(len(lm.layers), 1, attn.n_kv_heads, self.w, attn.head_dim,
                             device=device, dtype=torch.bfloat16 if bf16 else torch.float32)
        self.v = torch.zeros_like(self.k)
        self.valid = 0

    def __call__(self, ids):
        mask = torch.arange(self.w, device=self.device)[None] >= self.w-self.valid
        amp = torch.autocast(self.device.type, dtype=torch.bfloat16) if self.bf16 else nullcontext()
        with torch.no_grad(), amp:
            logits, self.k, self.v = self.lm.logits_stream(ids, self.k, self.v, mask,
                                                         torch.tensor([ids.size(1)], device=self.device))
        self.valid = min(self.w, self.valid+ids.size(1))
        return logits


def lane(folder, split):
    import pyarrow.parquet as pq
    manifest = json.loads((folder / "manifest.json").read_text())
    ids, document_ids = [1], [-1]
    categories = None
    lows, highs = [-1], [-1]
    category_parts = {}
    documents = []
    for file in manifest["files"]:
        if file["split"] != split:
            continue
        path = folder / file["path"]
        if digest(path) != file["sha256"]:
            raise ValueError(f"Snapshot changed: {path}")
        for batch in pq.ParquetFile(path).iter_batches(columns=["text"], batch_size=256):
            for text in batch.column(0).to_pylist():
                raw = text.encode("utf-8")
                masks, low, high = utf8_annotations(text)
                document = len(documents)
                documents.append(hashlib.sha256(raw).hexdigest())
                ids.extend(b+4 for b in raw)
                ids.append(2)
                document_ids.extend([document]*(len(raw)+1))
                lows.extend(low.tolist()+[-1])
                highs.extend(high.tolist()+[-1])
                for key, mask in masks.items():
                    category_parts.setdefault(key, [np.zeros(1, bool)]).extend((mask, np.zeros(1, bool)))
    if not documents:
        raise ValueError(f"No documents in {folder}/{split}")
    categories = {key: np.concatenate(parts)[1:] for key, parts in category_parts.items()}
    categories["eos_before4"] = np.zeros(len(ids)-1, bool)
    categories["eos_after4"] = np.zeros(len(ids)-1, bool)
    for position in np.flatnonzero(np.asarray(ids[1:]) == 2):
        categories["eos_before4"][max(0, position-4):position] = True
        categories["eos_after4"][position+1:position+5] = True
    return (torch.tensor(ids, dtype=torch.long), np.array(document_ids[1:]), categories,
            np.array(lows[1:]), np.array(highs[1:]), documents)


def restore(checkpoint, device):
    checkpoint = resolve_checkpoint_reference(checkpoint)
    cfg = yaml.safe_load((checkpoint / "config.yaml").read_text())
    if cfg["model"].get("arch") != "byte_lm":
        raise ValueError("Requires a ByteLM checkpoint")
    lm = ByteLM(cfg["model"]).to(device=device, dtype=torch.float32).eval()
    lm.load_state_dict(load_file(str(checkpoint / "model.safetensors"), device=str(device)), strict=True)
    return lm, dict(checkpoint=str(checkpoint), weight_sha256=digest(checkpoint / "model.safetensors"),
                    config=cfg, metadata=json.loads((checkpoint / "meta.json").read_text()))


def previous_milestone(checkpoint):
    checkpoint = resolve_checkpoint_reference(checkpoint)
    current = json.loads((checkpoint / "meta.json").read_text()).get("global_step")
    if current is None:
        return None
    candidates = []
    for path in checkpoint.parent.glob("step_*"):
        if not path.name.removeprefix("step_").isdigit():
            continue
        metadata_file = path / "meta.json"
        if not metadata_file.is_file():
            continue
        metadata = json.loads(metadata_file.read_text())
        if metadata.get("global_step", current) < current and metadata.get("extra", {}).get("raw_byte_milestones_at_step"):
            candidates.append((metadata["global_step"], path))
    return max(candidates, key=lambda item: item[0], default=(0, None))[1]


@torch.no_grad()
def audit_execution(lm, tokens, device):
    length = min(1024, len(tokens)-1)
    x = tokens[:length][None].to(device)
    y = tokens[1:length+1][None].to(device)
    y = y.masked_fill(x == 2, -100)
    forced = (x == 1) | (x == 2)
    result = dict(input_tokens=length, source="first fixed held-out source prefix; same logical history in every path", precision={})
    for bf16 in (False, True):
        amp = torch.autocast(device.type, dtype=torch.bfloat16) if bf16 else nullcontext()
        with amp:
            full = lm(x).logits
        comparisons = {}
        for chunk in (64, 1):
            stream = Stream(lm, device, bf16)
            logits = torch.cat([stream(x[:, start:start+chunk]) for start in range(0, length, chunk)], 1)
            comparison = DistributionComparison()
            comparison.update(full, logits, y, forced)
            comparisons[f"chunk_{chunk}"] = comparison.finalize() | dict(max_logits_abs_error=float((full.float()-logits.float()).abs().max()))
        result["precision"]["bf16_compute" if bf16 else "fp32_compute"] = comparisons
    cut = max(1, length//2)
    changed = x.clone()
    changed[:, cut:] = (changed[:, cut:]+1) % 260
    a, b = lm(x).logits[:, :cut], lm(changed).logits[:, :cut]
    result["causality"] = dict(prefix_tokens=cut, max_past_logits_abs_error=float((a-b).abs().max()),
                               past_logits_bitwise_equal=bool(torch.equal(a, b)))
    return result


def evaluate(args):
    started = time.perf_counter()
    if args.output.exists():
        raise FileExistsError(args.output)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    lm, provenance = restore(args.checkpoint, device)
    stored_bf16 = copy.deepcopy(lm).to(dtype=torch.bfloat16)
    compare_path = args.compare or previous_milestone(args.checkpoint)
    other, other_provenance = restore(compare_path, device) if compare_path else (None, None)
    data = json.loads((args.snapshot / "data_manifest.json").read_text())
    if data["status"] != "ready":
        raise ValueError("All source snapshots must be complete for full evaluation")
    result = dict(status="running", evaluation_version=EVALUATION_VERSION,
        calibration_definitions=CALIBRATION_DEFINITIONS, split=args.split, checkpoint=provenance,
        torch=torch.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        fp32_reference_allow_tf32=False,
        compare_checkpoint=other_provenance, data_manifest_sha256=digest(args.snapshot / "data_manifest.json"),
        comparison_policy="Explicit --compare, otherwise previous durable raw-byte milestone in this run; never a future checkpoint",
        context_policy="source-lane continuous KV; EOS observed without resetting ByteLM; EOS-to-document labels masked",
        entropy_distribution="260-way; units nats; raw BPB excludes IDs 0..3 and -100",
        primary_precision="FP32 parameters, BF16 compute; storage comparison additionally measures BF16 frozen parameters as used by an all-BF16 Arbor",
        evaluation_chunk_size=args.chunk, aggregation="one bulk device-to-host statistics transfer per chunk; CPU float64 sufficient-statistic sums",
        domains={}, started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        git_sha=__import__('subprocess').check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        source_sha256={str(p.relative_to(ROOT)): digest(p) for p in [Path(__file__).resolve(), ROOT/'src/eval/entropy_research.py', ROOT/'src/model/arbor.py']})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    total = PredictionAccumulator()
    total_calibration = CalibrationAccumulator()
    physical_limit = getattr(args, "physical_max_bytes", 8192)
    for source in data["sources"]:
        index = source["index"]
        label = f"source_{index:02d}"
        print(f"Evaluating {label} ({args.split})", flush=True)
        tokens, doc_ids, masks, low, high, docs = lane(args.snapshot / label, args.split)
        if not result.get("execution_audit"):
            result["execution_audit"] = audit_execution(lm, tokens, device)
        original = source.get("original", {})
        if any(s in original.get("path", "").lower() for s in ("code", "mermaid")):
            masks["source_code_domain"] = np.ones(len(tokens)-1, bool)
        labels = tokens[1:].clone()
        labels[tokens[:-1] == 2] = -100
        streams = [Stream(lm, device, True), Stream(lm, device, False), Stream(stored_bf16, device, True)]
        if other:
            streams.append(Stream(other, device, True))
        scores = PredictionAccumulator()
        calibration = CalibrationAccumulator()
        by_category = {name: PredictionAccumulator() for name in masks}
        precision, storage_precision, checkpoint = DistributionComparison(), DistributionComparison(), DistributionComparison()
        nll_by_doc, count_by_doc = np.zeros(len(docs)), np.zeros(len(docs))
        other_nll_by_doc = np.zeros(len(docs))
        entropy_parts = []
        continuation_mass = continuation_count = objective_nll = objective_count = 0
        t0 = time.perf_counter()
        for start in range(0, len(labels), args.chunk):
            stop = min(start+args.chunk, len(labels))
            x = tokens[start:stop][None].to(device)
            y = labels[start:stop][None].to(device)
            logits = [stream(x) for stream in streams]
            primary, logp = prediction_statistics(logits[0], y)
            logps = [logp] + [value.float().reshape(-1, 260).log_softmax(-1) for value in logits[1:]]
            comparisons = [distribution_statistics(logps[1], logps[0], y),
                           distribution_statistics(logps[0], logps[2], y)]
            if other:
                comparisons.append(distribution_statistics(logps[0], logps[3], y))
            target = labels[start:stop].numpy()
            raw = (target >= 4) & (target < 260)
            known = (low[start:stop] >= 0) & raw
            mass = torch.zeros(stop-start, device=device)
            if known.any():
                cumulative = logp.exp().cumsum(-1)
                lo = torch.as_tensor(low[start:stop], device=device).clamp_min(0)+4
                hi = torch.as_tensor(high[start:stop], device=device).clamp_min(0)+4
                mass = (cumulative.gather(1, hi[:, None])-cumulative.gather(1, (lo-1)[:, None])).squeeze(1)
            # Every category reuses the same per-token primitives. This avoids
            # repeated softmax, boolean CUDA indexing and per-scalar .item syncs.
            conditional = raw_conditional_statistics(logp, y)
            packed = torch.cat([primary.double(), *comparisons, conditional.double(), mass[None].double()]).cpu().numpy()
            primary_cpu = packed[:5]
            calibration.update_numpy(primary_cpu, packed[-3:-1], target)
            total_calibration.update_numpy(primary_cpu, packed[-3:-1], target)
            forced = ((tokens[start:stop] == 1) | (tokens[start:stop] == 2)).numpy()
            scores.update_numpy(primary_cpu, target)
            total.update_numpy(primary_cpu, target)
            precision.update_numpy(packed[5:10], target, forced)
            storage_precision.update_numpy(packed[10:15], target, forced)
            if other:
                checkpoint.update_numpy(packed[15:20], target, forced)
            for name, accumulator in by_category.items():
                accumulator.update_numpy(primary_cpu, target, masks[name][start:stop])
            entropy_parts.append(primary_cpu[0].astype(np.float32, copy=True))
            valid = target != -100
            losses = primary_cpu[1]
            objective_nll += float(losses[valid].sum(dtype=np.float64))
            objective_count += int(valid.sum())
            selected_doc = doc_ids[start:stop][raw]
            nll_by_doc += np.bincount(selected_doc, weights=losses[raw], minlength=len(docs))
            count_by_doc += np.bincount(selected_doc, minlength=len(docs))
            if other:
                other_nll_by_doc += np.bincount(selected_doc, weights=packed[19, raw], minlength=len(docs))
            if known.any():
                continuation_mass += float(packed[-1, known].sum(dtype=np.float64))
                continuation_count += int(known.sum())
        h = np.concatenate(entropy_parts)
        force = ((tokens[:-1] == 1) | (tokens[:-1] == 2)).numpy()
        boundaries = (h > 2.) | force
        boundaries[0] = True
        positions = np.flatnonzero(boundaries)
        lengths = np.diff(np.r_[positions, len(h)])
        raw_lengths = np.add.reduceat(((tokens[1:] >= 4) & (tokens[1:] < 260)).numpy().astype(np.int64), positions)
        valid_docs = count_by_doc > 0
        domain = dict(source=original, metrics=scores.finalize(), calibration=calibration.finalize(),
            categories={k: a.finalize() for k, a in by_category.items()},
            precision_comparison=precision.finalize(), checkpoint_comparison=checkpoint.finalize() if other else None,
            storage_precision_comparison=storage_precision.finalize(),
            objective=dict(nll=objective_nll, count=objective_count, nll_mean=objective_nll/objective_count),
            continuation_prefix_support=dict(count=continuation_count,
                mean_probability_mass=continuation_mass/continuation_count if continuation_count else None),
            documents=[dict(sha256=doc, raw_count=int(count), nll=float(nll), compare_nll=float(other_nll_by_doc[i]) if other else None)
                       for i, (doc, count, nll) in enumerate(zip(docs, count_by_doc, nll_by_doc))],
            bpb_ci=paired_document_bpb_ci(np.zeros(valid_docs.sum()), nll_by_doc[valid_docs], count_by_doc[valid_docs], repeats=args.bootstrap),
            elapsed_seconds=time.perf_counter()-t0, raw_target_goal_met=scores.sums["count"] >= 1_000_000,
            patch_stats=dict(length_unit="tokens including EOS, BOS excluded; no physical max_bytes cut applied",
                count=len(lengths), mean=float(lengths.mean()), median=float(np.median(lengths)), std=float(lengths.std()),
                maximum=int(lengths.max()), single_token_fraction=float((lengths == 1).mean()),
                quantiles=dict(zip(("p1", "p5", "p25", "p75", "p95", "p99"), np.quantile(lengths, [.01, .05, .25, .75, .95, .99]).tolist())),
                forced_count=int(force.sum()), entropy_only_count=int((boundaries & ~force).sum()),
                utf8_internal_count=int((boundaries & (low >= 0)).sum()),
                utf8_internal_boundary_fraction=float((boundaries & (low >= 0)).sum()/boundaries.sum()),
                forced_boundary_fraction=float(force.sum()/boundaries.sum()),
                raw_byte_lengths=dict(mean=float(raw_lengths.mean()), median=float(np.median(raw_lengths)),
                    std=float(raw_lengths.std()), maximum=int(raw_lengths.max()),
                    single_byte_fraction=float((raw_lengths == 1).mean()),
                    quantiles=dict(zip(("p1", "p5", "p25", "p75", "p95", "p99"),
                        np.quantile(raw_lengths, [.01, .05, .25, .75, .95, .99]).tolist()))),
                physical_patch_limit_bytes=physical_limit,
                physical_max_bytes_cuts_required=int(sum((int(n)-1)//physical_limit for n in lengths))))
        cuts = domain["patch_stats"]["physical_max_bytes_cuts_required"]
        domain["patch_stats"]["physical_cut_fraction_after_guard"] = cuts/(len(lengths)+cuts)
        if other:
            domain["paired_checkpoint_delta_bpb_ci"] = paired_document_bpb_ci(nll_by_doc[valid_docs], other_nll_by_doc[valid_docs],
                                                                             count_by_doc[valid_docs], repeats=args.bootstrap)
        result["domains"][label] = domain
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    heldout_identity = [(domain, [(d["sha256"], d["raw_count"]) for d in domain_result["documents"]])
                        for domain, domain_result in result["domains"].items()]
    result.update(status="complete", aggregate=total.finalize(), calibration=total_calibration.finalize(),
                  elapsed_wall_seconds=time.perf_counter()-started,
                  heldout_identity_sha256=hashlib.sha256(json.dumps(heldout_identity, separators=(",", ":")).encode()).hexdigest())
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result["aggregate"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--compare", type=Path)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    p.add_argument("--device", default="cuda")
    p.add_argument("--chunk", type=int, default=8192)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--physical-max-bytes", type=int, default=8192, help="Arbor physical patch cap; distinct from ByteLM RoPE capacity")
    args = p.parse_args()
    if args.chunk <= 0 or args.bootstrap <= 0 or args.physical_max_bytes <= 0:
        p.error("chunk, bootstrap and physical cap must be positive")
    with torch.no_grad():
        evaluate(args)
