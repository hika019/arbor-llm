"""Retry entropy_char calibration on a frozen Arbor stage-0 snapshot (run with -m)."""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
import traceback

import numpy as np
import pyarrow.parquet as pq
import torch
import yaml

from scripts.show_entropy_threshold_stats import (
    CachedEntropy, collect_lane_entropies, load_entropy_model, pack_rows,
)
from src.data.patch_packer import ByteLMStream, PatchPacker
from src.eval.probes import ids_from_text
from src.model.arbor import BYTE_OFFSET, ArborConfig, compute_patch_starts
from src.train.train import resolve_config_for_run

THRESHOLDS = tuple(i / 4 for i in range(13))
EXAMPLES = ("日本の四季には春、夏、秋、冬があります。", "The quick brown fox jumps over the lazy dog.")
WEIGHT_SHA = "0b5a045a02190c2cc0f9a2bb45618db876d231214be69213faaa1f0715584756"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, value):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def prepare_batches(texts, index, chunk_len, eos, pad):
    """Encode only text, then append one EOS per document and right-pad the final chunk."""
    tokens = []
    expected = []
    for text in texts:
        tokens.extend(ids_from_text(text))
        tokens.append(eos)
        # Independently reproduce the training byte convention, widening before addition.
        raw = torch.frombuffer(bytearray(text.encode("utf-8")), dtype=torch.uint8)
        expected.extend((raw.long() + BYTE_OFFSET, torch.tensor([eos])))
    reference = torch.cat(expected)
    batches = []
    for chunk in torch.tensor(tokens, dtype=torch.long).split(chunk_len):
        x = torch.full((1, chunk_len), pad, dtype=torch.long)
        x[0, :len(chunk)] = chunk
        batches.append(dict(input_ids=x, source_id=torch.tensor([index])))
    actual = torch.cat([b["input_ids"].flatten() for b in batches])
    actual = actual[actual != pad]
    if not torch.equal(actual, reference) or int((actual == eos).sum()) != len(texts):
        raise ValueError(f"source {index}: calibration ID or EOS mismatch")
    return batches, reference


def load_snapshot(previous):
    run = read_json(previous / "run.json")
    files = {Path(item["path"]): item["sha256"] for item in run["outputs"]}
    if len(files) != 42 or sum(path.is_relative_to(previous / "data") for path in files) != 25:
        raise ValueError("Incomplete attempt_002 output inventory")
    for path, digest in files.items():
        if sha(path) != digest:
            raise ValueError(f"Snapshot SHA-256 mismatch: {path}")
    inputs = {item["path"]: item["sha256"] for item in run["inputs"]}
    if sha("configs/entropy_lm.yaml") != inputs["configs/entropy_lm.yaml"]:
        raise ValueError("Entropy configuration changed since attempt_002")
    manifest = read_json(previous / "data/manifest.json")
    config = yaml.safe_load((previous / "configs/calibration.yaml").read_text())
    config["entropy_lm_config"] = str(Path("configs/entropy_lm.yaml").resolve())
    model = config["model"]
    if (model["patching_mode"], model["min_patch_len"], model["max_patch_len"],
            model["entropy_char_rest"]) != ("entropy_char", 1, None, False):
        raise ValueError("Expected unbounded entropy_char without a rest head")
    checkpoint = Path(model["entropy_model_ckpt"])
    if checkpoint.name == "model.safetensors":
        checkpoint = checkpoint.parent
    model["entropy_model_ckpt"] = str(checkpoint)
    if sha(checkpoint / "model.safetensors") != WEIGHT_SHA:
        raise ValueError("Unexpected frozen entropy model")
    data = config["data"]
    sources = data["sources"]
    if len({s["id"] for s in sources}) != 8 or not math.isclose(
        sum(s["weight_bytes"] for s in sources), 1.0
    ):
        raise ValueError("Expected eight distinct sources with weights summing to one")
    prepared = {}
    for i, (src, item) in enumerate(zip(sources, manifest["sources"], strict=True)):
        name = src["id"]
        path = previous / "data" / name / "calibration.parquet"
        if (path not in files or path.resolve() != Path(src["data_files"]).resolve()
                or name != item["spec"]["id"] or src["weight_bytes"] != item["spec"]["weight_bytes"]):
            raise ValueError(f"Calibration source mismatch: {name}")
        texts = pq.read_table(path, columns=["text"])["text"].to_pylist()
        batches, reference = prepare_batches(
            texts, i, data["context_length"], data["eos_token_id"], data["pad_token_id"]
        )
        if len(reference) - len(texts) != item["bytes"]["calibration"]:
            raise ValueError(f"Raw byte count mismatch: {name}")
        prepared[name] = (batches, reference)
    return config, prepared, len(files)


def boundaries(ids, ent, threshold, eos):
    starts = compute_patch_starts(
        ids[None], "entropy_char", 1, None, threshold=threshold,
        entropy_values=ent[None], eos_token_id=eos,
    )[0]
    raw = ids - BYTE_OFFSET
    if (starts & (raw >= 0x80) & (raw < 0xC0)).any():
        raise ValueError("Patch starts inside a UTF-8 code point")
    return starts.nonzero().flatten().tolist() + [len(ids)]


def render_example(text, stream, device, eos):
    ids = torch.tensor([ids_from_text(text)], device=device)
    ent, _, _ = stream(ids, [ids.numel()], [None])
    if not torch.isfinite(ent).all():
        raise ValueError("Nonfinite example entropy")
    raw = text.encode("utf-8")
    for threshold in THRESHOLDS:
        pos = boundaries(ids[0].cpu(), ent[0].cpu(), threshold, eos)
        parts = [raw[a:b].decode("utf-8") for a, b in zip(pos, pos[1:])]
        if "".join(parts) != text:
            raise ValueError("Example failed UTF-8 round trip")
        yield f"threshold={threshold:.2f} " + "|".join(parts)


def record(name, threshold, raw_bytes, lengths, weights, used, capacity, frame):
    # Effective patch counts can be fractional for the target-byte-weighted mixture.
    patches = float(weights.sum())
    order = np.argsort(lengths)
    cdf = np.cumsum(weights[order])
    quantiles = lengths[order[np.searchsorted(cdf, np.array([.5, .9, .99]) * cdf[-1])]]
    return dict(
        threshold=threshold, source=name, bytes=raw_bytes, patches=patches,
        bytes_per_patch=raw_bytes / patches, patch_length_p50=int(quantiles[0]),
        patch_length_p90=int(quantiles[1]), patch_length_p99=int(quantiles[2]),
        patch_length_max=int(lengths.max()), intra_character_boundaries=0,
        single_patch_over_8192=float(weights[lengths > frame].sum()),
        execution_pad_ratio=1 - used / capacity, execution_used_tokens=used,
        execution_capacity=capacity, length_units="stream tokens including EOS; bytes exclude EOS",
    )


def measure(config, prepared, stream, device, audit):
    cfg = ArborConfig.from_dict(config["model"])
    chunk_len = config["data"]["context_length"]
    buckets = config["speed"]["byte_buckets"]
    sources = config["data"]["sources"]
    total = sum(int((ids >= BYTE_OFFSET).sum()) for _, ids in prepared.values())
    caches = {}
    lanes = {}
    for i, src in enumerate(sources):
        name = src["id"]
        batches, reference = prepared[name]
        cache = CachedEntropy(stream)
        ids, ent, _ = collect_lane_entropies(
            batches, cache, pad_token_id=cfg.pad_token_id, chunk_len=chunk_len, device=device,
        )[i]
        if not torch.equal(ids, reference) or not torch.isfinite(ent).all():
            raise ValueError(f"Invalid lane IDs or entropy: {name}")
        audit["sources"][name]["lane_sha256"] = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
        caches[name] = cache
        lanes[name] = (ids, ent)

    for threshold in THRESHOLDS:
        lengths, weights = [], []
        used_total = capacity_total = 0.0
        for src in sources:
            name = src["id"]
            ids, ent = lanes[name]
            raw_bytes = int((ids >= BYTE_OFFSET).sum())
            lens = np.diff(boundaries(ids, ent, threshold, cfg.eos_token_id))
            cache = caches[name]
            cache.rewind()
            packer = PatchPacker(cfg, None, chunk_len=chunk_len, device=device,
                                 threshold=threshold, byte_buckets=buckets, entropy_fn=cache)
            rows = pack_rows(packer, prepared[name][0], 1)
            packed = torch.cat([row["input_ids"][0, :int(row["n_bytes"][0])] for row in rows])
            if not torch.equal(packed, ids):
                raise ValueError(f"Packed ID mismatch: {name} at {threshold}")
            capacity = sum(row["input_ids"].numel() for row in rows)
            entry = record(name, threshold, raw_bytes, lens, np.ones(len(lens)),
                           len(ids), capacity, cfg.max_bytes)
            entry.update(execution_rows=len(rows), execution_patches=sum(
                int(row["n_patches"].sum()) for row in rows))
            yield entry
            scale = total * src["weight_bytes"] / raw_bytes
            lengths.append(lens)
            weights.append(np.full(len(lens), scale))
            used_total += len(ids) * scale
            capacity_total += capacity * scale
        yield record("target_weighted_all", threshold, total, np.concatenate(lengths),
                     np.concatenate(weights), used_total, capacity_total, cfg.max_bytes)
        print(f"Measured threshold {threshold:.2f}", flush=True)


def calibrate(output, config, prepared, audit):
    device = torch.device("cuda")
    configs = output / "configs"
    configs.mkdir()
    config["checkpoint"]["dir"] = str((output / "checkpoints").resolve())
    path = configs / "calibration.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    resolved = resolve_config_for_run(config, path)
    (configs / "resolved.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")
    model = resolved["model"]
    lm = load_entropy_model(model["entropy_model"], model["max_bytes"],
                            Path(model["entropy_model_ckpt"]), device).requires_grad_(False)
    audit["parameters"] = sum(p.numel() for p in lm.parameters())
    if audit["parameters"] != 41_697_024 or lm.training or any(p.requires_grad for p in lm.parameters()):
        raise ValueError("Unexpected entropy model state")
    stream = ByteLMStream(lm, device, torch.bfloat16, True, False)
    examples = [line for text in EXAMPLES for line in render_example(text, stream, device, 2)]
    (output / "examples.txt").write_text("\n".join(examples) + "\n", encoding="utf-8")
    expected = {(t, name) for t in THRESHOLDS for name in [*prepared, "target_weighted_all"]}
    with (output / "calibration.jsonl").open("x", encoding="utf-8") as f:
        for row in measure(resolved, prepared, stream, device, audit):
            expected.remove((row["threshold"], row["source"]))
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
            audit["calibration_records"] += 1
    if expected or len(examples) != len(EXAMPLES) * len(THRESHOLDS):
        raise ValueError("Incomplete calibration grid or examples")
    audit["examples"] = len(examples)


def check_inputs(previous, audit):
    config, prepared, count = load_snapshot(previous)
    audit["verified_files"] = count
    prior = read_json(previous / "integrity.json")["calibration"]["input_encoding"]
    expected = {item["source"]: item["expected_sha256"] for item in prior}
    for name, (_, ids) in prepared.items():
        digest = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
        if digest != expected[name]:
            raise ValueError(f"ID mismatch with independent prior audit: {name}")
        audit["sources"][name] = dict(
            tokens=len(ids), eos=int((ids == config["data"]["eos_token_id"]).sum()),
            expected_sha256=digest,
        )
    return config, prepared


def retry(root, previous, output, audit):
    handoff_path = root / "HANDOFF.json"
    handoff = read_json(handoff_path)
    stage = handoff["stages"]["0"]
    if stage.get("valid_attempt_path") or handoff["completed_stages"]:
        raise ValueError("Stage 0 already completed")
    command = shlex.join(["python", "-m", "scripts.retry_arbor_calibration", *sys.argv[1:]])
    run = dict(experiment_id=root.name, stage=0, start_time=dt.datetime.now(dt.UTC).isoformat(),
               head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               command=command, previous_run=str(previous / "run.json"),
               previous_sha256=sha(previous / "run.json"), script_sha256=sha(__file__),
               weight_sha256=WEIGHT_SHA, python=sys.version, torch=torch.__version__,
               cuda=torch.version.cuda, status="running")
    output.mkdir(exist_ok=False)
    save_json(output / "run.json", run)
    try:
        with (output / "stdout.log").open("w") as out, (output / "stderr.log").open("w") as err, \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            (output / "commands.sh").write_text("source scripts/env.sh\n" + command + "\n")
            config, prepared = check_inputs(previous, audit)
            run["gpu"] = torch.cuda.get_device_name()
            torch.manual_seed(config["seed"])
            calibrate(output, config, prepared, audit)
        run.update(status="complete", failure_reason=None)
    except BaseException as exc:
        run.update(status="failed", failure_reason=repr(exc))
        with (output / "stderr.log").open("a") as err:
            traceback.print_exc(file=err)
        raise
    finally:
        status = run["status"]
        audit.update(status=status, optimizer_steps=0, proc08_ab_executed=False)
        save_json(output / "integrity.json", audit)
        run["end_time"] = dt.datetime.now(dt.UTC).isoformat()
        run["outputs"] = [dict(path=str(p), sha256=sha(p)) for p in sorted(output.rglob("*"))
                          if p.is_file() and p.name != "run.json"]
        save_json(output / "run.json", run)
        stage["attempts"].append(dict(path=str(output), status=status, reason=run["failure_reason"]))
        stage.update(status=status, latest_attempt_path=str(output), data_path=str(previous / "data"))
        if status == "complete":
            stage["valid_attempt_path"] = str(output)
            handoff["completed_stages"].append(0)
        required = [previous / "data" / name for name in
                    ("manifest.json", "overlap.json", "pairs.jsonl", "documents.jsonl")]
        required.extend(output / name for name in
                        ("run.json", "integrity.json", "calibration.jsonl", "examples.txt",
                         "configs/calibration.yaml", "configs/resolved.yaml"))
        handoff.update(status=status, required_files=list(map(str, required)),
                       missing=[str(p) for p in required if not p.is_file()],
                       completed_measurement_records=audit["calibration_records"],
                       stop_reason=run["failure_reason"] or "Calibration complete; awaiting analysis.",
                       next_required_instruction="Review results before selecting a threshold."
                       if status == "complete" else "Review failure before retrying.")
        save_json(handoff_path, handoff)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Experiment directory relative to repository root")
    parser.add_argument("--run", action="store_true", help="Create a new attempt and run on CUDA")
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = args.root.resolve().relative_to(Path.cwd())
    folder = root / "00_prepare"
    previous = folder / "attempt_002"
    audit = dict(sources={}, calibration_records=0)
    if not args.run:
        check_inputs(previous, audit)
        print(json.dumps(audit, indent=2))
        return
    # Serialize attempt allocation and the read/replace cycle for this experiment's HANDOFF.
    import fcntl

    with (folder / ".calibration.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        number = max(int(p.name.split("_")[-1]) for p in folder.glob("attempt_[0-9]*") if p.is_dir())
        output = folder / f"attempt_{number + 1:03d}"
        print(f"Calibration output: {output}", flush=True)
        retry(root, previous, output, audit)


if __name__ == "__main__":
    main()
