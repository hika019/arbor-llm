"""One fixed-only pilot. Default is read-only with respect to experiment artifacts."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback

import pyarrow.parquet as pq
import torch
import yaml

from scripts.proc08_measure import DOMAINS, MODULES, KEYS, Observer, check_model, diagnose
from scripts.retry_arbor_calibration import WEIGHT_SHA, check_inputs, read_json, save_json, sha
from src.train import train

ROOT = Path("logs/arbor_100m/20261209_001")
PREV = ROOT / "00_prepare/attempt_002"
CAL = ROOT / "00_prepare/attempt_003"
OUT = ROOT / "01_proc08/attempt_002"
HANDOFF = ROOT / "HANDOFF.json"
STEPS = (100, 200)
EXPECTED = dict(steps=200, validation=12, gradients=200, interventions=480)


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def prepare():
    audit = {"sources": {}}
    cfg, _ = check_inputs(PREV, audit)
    h = read_json(HANDOFF)
    require(h["stages"]["0"]["valid_attempt_path"] == str(CAL), "Unexpected stage 0")
    run = read_json(CAL / "run.json")
    require(
        run["status"] == "complete" and run["previous_sha256"] == sha(PREV / "run.json"),
        "Calibration provenance",
    )
    for item in run["outputs"]:
        require(sha(item["path"]) == item["sha256"], item["path"])
    integrity = read_json(CAL / "integrity.json")
    require(
        integrity["status"] == "complete"
        and integrity["examples"] == 26
        and len(rows(CAL / "calibration.jsonl")) == 117
        and sum(s["tokens"] for s in audit["sources"].values()) == 713030,
        "Calibration incomplete",
    )
    for name, info in audit["sources"].items():
        require(integrity["sources"][name]["lane_sha256"] == info["expected_sha256"], name)
    cfg["checkpoint"]["dir"] = str((CAL / "checkpoints").resolve())
    require(cfg == yaml.safe_load((CAL / "configs/calibration.yaml").read_text()), "Config drift")
    cfg["run_name"] = "arbor_100m_proc08_fixed_s42"
    cfg["model"]["entropy_threshold"] = 0.75
    cfg["speed"]["device"] = "cuda"
    cfg["logging"]["log_every_steps"] = 1
    cfg["checkpoint"].update(dir=str((OUT / "checkpoints").resolve()), save_every_steps=100, async_save=False)
    cfg["sampling"]["enabled"] = cfg["probes"]["enabled"] = False
    cfg["data"].update(repeat_on_exhaustion=False, byte_offset=4)
    data = PREV / "data"
    for source in cfg["data"]["sources"]:
        source.update(
            data_files=str((data / source["id"] / "train.parquet").resolve()), max_epochs=1, split="train"
        )
    cfg["validation"]["domains"] = {
        d: dict(
            source="parquet",
            split="validation",
            skip_samples=0,
            max_epochs=1,
            data_files={"validation": str((data / d / "validation.parquet").resolve())},
        )
        for d in DOMAINS
    }
    docs, seen = {}, set()
    index = {(r["source"], r["split"], r["order"]): r for r in rows(data / "documents.jsonl")}
    audit["splits"] = {}
    for item in read_json(data / "manifest.json")["sources"]:
        name = item["spec"]["id"]
        for split, size in item["bytes"].items():
            if not size:
                continue
            path = data / name / f"{split}.parquet"
            texts = pq.read_table(path, columns=["text"])["text"].to_pylist()
            total = 0
            for i, text in enumerate(texts):
                raw = text.encode()
                digest = hashlib.sha256(raw).hexdigest()
                record = index.pop((name, split, i))
                key = f"{name}:{digest}"
                require(
                    digest not in seen
                    and record["document_id"] == key
                    and len(raw) == record["bytes"]
                    and digest == record["sha256"],
                    key,
                )
                seen.add(digest)
                total += len(raw)
                if split == "validation":
                    docs[key] = raw
            require(total == size, str(path))
            audit["splits"][str(path)] = dict(bytes=total, documents=len(texts), sha256=sha(path))
    pairs = rows(data / "pairs.jsonl")
    require(
        not index
        and Counter(p["domain"] for p in pairs) == {d: 8 for d in DOMAINS}
        and len({p["pair_id"] for p in pairs}) == 40,
        "Pair inventory",
    )
    for p in pairs:
        a, b = p["documents"]
        require(
            a != b
            and p["input_bytes"] == 2048
            and p["window"] == 512
            and all(k.startswith(p["domain"] + ":") and len(docs[k]) >= 2049 for k in (a, b)),
            p,
        )
    audit.update(
        documents=len(seen),
        pairs=len(pairs),
        weight_sha256=WEIGHT_SHA,
        pairs_sha256=sha(data / "pairs.jsonl"),
        calibration_sha256=sha(CAL / "run.json"),
    )
    return cfg, pairs, docs, audit


def preflight(cfg):
    from src.data.byte_dataset import build_byte_dataloader
    from src.model.arbor import build_arbor

    resolved = train.resolve_config_for_run(cfg, OUT / "configs/train.yaml")
    resolved = train.adapt_config_for_device(resolved, torch.device("cuda"))
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "BF16 CUDA required")
    model = build_arbor(resolved["model"])
    print("parameters", check_model(model))
    loader = build_byte_dataloader(dict(cfg["data"], contiguous=True, micro_batch_size=1))
    require(next(iter(loader))["input_ids"].shape == (1, 8192), "Training loader")
    for domain, spec in cfg["validation"]["domains"].items():
        loader = build_byte_dataloader(
            dict(
                spec,
                contiguous=True,
                context_length=8192,
                packing="document",
                num_workers=0,
                micro_batch_size=2,
            ),
            split="validation",
        )
        count = 0
        for batch in loader:
            count += 1
            require(count <= 64, domain)
        require(count > 0, domain)
        print(domain, count, "batches")


def checkpoint(step):
    return OUT / "checkpoints" / f"step_{step:010d}"


def worker():
    (OUT / "training.started").touch(exist_ok=False)
    sys.argv = ["src.train.train", "--config", str(OUT / "configs/train.yaml")]
    try:
        rc = train.main(observer=Observer(OUT))
    except BaseException:
        traceback.print_exc()
        rc = 1
    # Same shutdown as the standard trainer, avoiding abandoned Arrow stream retries.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)


def verify(out, pairs):
    tables = {name: rows(out / f"{name}.jsonl") for name in EXPECTED}
    require({k: len(v) for k, v in tables.items()} == EXPECTED, "Measurement counts")
    for i, r in enumerate(tables["steps"], 1):
        require(
            r["step"] == i
            and set(r["sha256"]) == set(KEYS)
            and all(
                math.isfinite(r[key]) for key in ("loss", "preclip_norm", "lr", "seconds", "bytes_per_second")
            ),
            f"step {i}",
        )
        prev = tables["steps"][i - 2] if i > 1 else {}
        require(
            all(r[k] > prev.get(k, 0) for k in ("consumed_bytes", "raw_byte_targets"))
            and all(len(s) == 64 for s in r["sha256"].values()),
            f"step inputs {i}",
        )
    validation = tables["validation"]
    for step in STEPS:
        domains = [r for r in validation if r["step"] == step and r["domain"] in DOMAINS]
        mean = next(r for r in validation if r["step"] == step and r["domain"] == "mean")
        require(
            all(len(r["sha256"]) == 64 for r in domains)
            and math.isclose(sum(r["nll"] for r in domains), mean["nll"])
            and sum(r["raw_byte_count"] for r in domains) == mean["raw_byte_count"]
            and math.isclose(sum(r["bpb"] for r in domains) / len(DOMAINS), mean["macro_bpb"]),
            f"validation aggregate {step}",
        )
    for d in (*DOMAINS, "mean"):
        group = [r for r in validation if r["domain"] == d]
        require(
            [r["step"] for r in group] == list(STEPS)
            and len({(r.get("sha256"), r["raw_byte_count"]) for r in group}) == 1
            and all(math.isclose(r["nll"] / r["raw_byte_count"] / math.log(2), r["bpb"]) for r in group),
            f"validation {d}",
        )
    first = {d: next(p["pair_id"] for p in pairs if p["domain"] == d) for d in DOMAINS}
    require(
        {
            (r["step"], r["domain"], r["pair_id"], r["module"])
            for r in tables["gradients"]
            if r["finite"] and not r["missing_parameters"]
        }
        == {(s, d, first[d], m) for s in STEPS for d in DOMAINS for m in MODULES},
        "Gradient coverage",
    )
    for p in pairs:
        group = [r for r in tables["interventions"] if r["pair_id"] == p["pair_id"]]
        require(
            {(r["step"], r["condition"], r["start"]) for r in group}
            == {(s, c, i) for s in STEPS for c in ("normal", "zero", "swap") for i in (0, 512)}
            and len({r["sha256"] for r in group}) == 1
            and all(len({r["raw_byte_count"] for r in group if r["start"] == i}) == 1 for i in (0, 512))
            and all(
                r["documents"] == p["documents"]
                and math.isfinite(r["nll"])
                and (math.isfinite(r["bpb"]) if r["raw_byte_count"] else r["reason"])
                for r in group
            ),
            p["pair_id"],
        )


def finish(run, error):
    h = read_json(HANDOFF)
    old = h["stages"]["1"]
    history = old.get("attempts", []) if old["attempt_path"] == str(OUT) else [old]
    counts = {k: len(rows(OUT / f"{k}.jsonl")) for k in EXPECTED}
    files = ["configs/train.yaml", "configs/resolved.yaml", "initial.json"]
    files += [f"{k}.jsonl" for k in counts]
    ckpts = [str(checkpoint(s)) for s in STEPS if (checkpoint(s) / "model.safetensors").is_file()]
    missing = [f for f in files if not (OUT / f).is_file()]
    missing += [str(checkpoint(s).relative_to(OUT)) for s in STEPS if str(checkpoint(s)) not in ckpts]
    incomplete = [k for k in counts if counts[k] != EXPECTED[k]]
    status = "partial" if error or missing or incomplete else "complete"
    stage = dict(
        status=status,
        attempt_path=str(OUT),
        attempts=history,
        variant="proc08_fixed_only",
        threshold=0.75,
        completed_steps=counts["steps"],
        checkpoints=ckpts,
        counts=counts,
        missing=missing,
        incomplete=incomplete,
        stop_reason=error,
        outputs=[str(OUT / f) for f in files + ["run.json", "integrity.json"]],
    )
    save_json(
        OUT / "integrity.json", dict(stage, reloaded=run["reloaded"], checks_passed=status == "complete")
    )
    run.update(
        status=status,
        ended=datetime.now(timezone.utc).isoformat(),
        error=error,
        exit_code=int(status != "complete"),
        outputs={f: sha(OUT / f) for f in files if (OUT / f).is_file()},
    )
    save_json(OUT / "run.json", run)
    h["stages"]["1"] = stage
    h.update(
        status=status,
        completed_optimizer_steps=counts["steps"],
        stop_reason=error,
        completed_stages=[0, 1] if status == "complete" else [0],
        no_threshold_selected=False,
        missing=[str(OUT / f) for f in missing],
        resumable_checkpoint=ckpts[-1] if ckpts else None,
        next_required_instruction="Return to analysis chat. Do not start further training.",
    )
    save_json(HANDOFF, h)
    print(status, counts, error)
    return run["exit_code"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--diagnose-only", action="store_true")
    args = parser.parse_args()
    cfg, pairs, docs, audit = prepare()
    print("verified", audit["verified_files"], "documents", audit["documents"], "pairs", len(pairs))
    if not args.run and not args.diagnose_only:
        preflight(cfg)
        print("CHECK OK (no training)")
        return 0
    h = read_json(HANDOFF)
    if args.run:
        require(
            h["completed_stages"] == [0]
            and h["completed_optimizer_steps"] == 0
            and h["stages"]["1"]["attempt_path"].endswith("/attempt_001"),
            "Unexpected prior run",
        )
        preflight(cfg)
        OUT.mkdir(exist_ok=False)
        (OUT / "configs").mkdir()
        (OUT / "configs/train.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        command = "python -m scripts.run_proc08 --run"
        (OUT / "commands.sh").write_text("source scripts/env.sh\n" + command + "\n")
        run = dict(
            started=datetime.now(timezone.utc).isoformat(),
            command=command,
            inputs=audit,
            head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            code={
                f: sha(f)
                for f in (
                    "scripts/run_proc08.py",
                    "scripts/proc08_measure.py",
                    "src/train/train.py",
                    "src/model/arbor.py",
                )
            },
            seed=42,
            gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,
            cuda=torch.version.cuda,
            python=sys.version,
            reloaded={},
            status="running",
            diagnostic_attention="sdpa",
            diagnostic_precision="bf16 autocast",
        )
        save_json(OUT / "run.json", run)
    else:
        run = read_json(OUT / "run.json")
        require(
            run["status"] == "partial"
            and run["inputs"] == audit
            and len(rows(OUT / "steps.jsonl")) == 200
            and len(rows(OUT / "validation.jsonl")) == 12,
            "Diagnostic retry requires completed training and validation",
        )
    error = None
    try:
        if args.run:
            with (OUT / "stdout.log").open("w") as stdout, (OUT / "stderr.log").open("w") as stderr:
                env = dict(os.environ)
                env.pop("CHECKPOINT_DIR", None)
                subprocess.run(
                    [sys.executable, "-u", "-c", "from scripts.run_proc08 import worker; worker()"],
                    stdout=stdout,
                    stderr=stderr,
                    env=env,
                    check=True,
                )
        expected = read_json(OUT / "initial.json")["entropy"]["weight_sha256"]
        tmp = Path(tempfile.mkdtemp(prefix="diagnostics_", dir=OUT))
        run["diagnostic_path"] = str(tmp)
        for step in STEPS:
            ckpt = checkpoint(step)
            digest = diagnose(ckpt, step, pairs, docs, tmp, expected)
            run["reloaded"][str(step)] = dict(
                entropy_sha256=digest, model_sha256=sha(ckpt / "model.safetensors")
            )
        for name in ("gradients.jsonl", "interventions.jsonl"):
            (tmp / name).replace(OUT / name)
        tmp.rmdir()
        run["diagnostic_path"] = str(OUT)
        verify(OUT, pairs)
    except (Exception, KeyboardInterrupt) as exc:
        error = repr(exc)
        with (OUT / "stderr.log").open("a") as log:
            traceback.print_exc(file=log)
    return finish(run, error)


if __name__ == "__main__":
    raise SystemExit(main())
