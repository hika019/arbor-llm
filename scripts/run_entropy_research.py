"""Generate and run the controlled five-model Phase 1 using immutable snapshots.

Stages stop on cumulative raw targets while retaining the 200k-step WSD schedule.
Later quality stages require new unique data; this script never repeats a snapshot.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import signal
import shutil
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_entropy_research import digest
from src.eval.entropy_research import EVALUATION_VERSION
RUNNER_SOURCE = Path(__file__).read_bytes()
RUNNER_SHA256 = hashlib.sha256(RUNNER_SOURCE).hexdigest()


def archive_run_sources(folder, record, config):
    archive = folder / "executed_source.zip"
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as stream:
        for relative, expected in record["source_sha256"].items():
            content = (ROOT / relative).read_bytes()
            if hashlib.sha256(content).hexdigest() != expected:
                raise RuntimeError("Source changed while sealing this run")
            stream.writestr(relative, content)
        content = config.read_bytes()
        if hashlib.sha256(content).hexdigest() != record["config_sha256"]:
            raise RuntimeError("Configuration changed while sealing this run")
        stream.writestr("config.input.yaml", content)
        stream.writestr("scripts/run_entropy_research.py", RUNNER_SOURCE)
    record["source_archive_sha256"] = digest(archive)


def prepare(snapshot, output):
    import yaml
    data = json.loads((snapshot / "data_manifest.json").read_text())
    if data["status"] != "ready" or data["blockers"]:
        raise ValueError("Every original source must have a successful disjoint snapshot")
    if data["unique_train_bytes"] < 1_050_000_000:
        raise ValueError("Insufficient unique train bytes for the 1GB Phase 1 target budget")
    cfg = yaml.safe_load((ROOT / "configs/entropy_lm.yaml").read_text())
    if len(cfg["data"]["sources"]) != len(data["sources"]):
        raise ValueError("Original source set changed")
    output.mkdir(parents=True, exist_ok=False)
    sources = []
    for source in data["sources"]:
        index = source["index"]
        folder = snapshot / f"source_{index:02d}"
        manifest = folder / "manifest.json"
        actual = json.loads(manifest.read_text())
        files = {}
        for f in actual["files"]:
            path = folder / f["path"]
            if digest(path) != f["sha256"]:
                raise ValueError(f"Changed snapshot: {path}")
            files.setdefault(f["split"], []).append(str(path))
        original = source["original"]
        sources.append(dict(id=f"source_{index:02d}", path="parquet", data_files=files,
            weight=original.get("weight_bytes", original.get("weight", 1)),
            local_manifest=str(manifest), local_manifest_sha256=digest(manifest), max_epochs=1))
    cfg["data"].update(sources=sources, resume_mode="exact", repeat_on_exhaustion=False, seed=4)
    cfg["speed"].update(device="cuda", micro_batch_size=4, grad_accum_steps=8, torch_compile=True,
                        precision="bf16", param_dtype="fp32", cuda_prefetch=True)
    cfg["optim"].update(total_steps=200000, warmup_steps=1000, lr=4e-4)
    cfg["optim"].pop("total_bytes", None)
    cfg["checkpoint"].update(raw_byte_milestones=[100_000_000, 300_000_000, 500_000_000, 1_000_000_000,
        3_000_000_000, 6_000_000_000, 13_107_200_000, 26_214_400_000, 52_428_800_000],
        keep_last_k=2, save_every_steps=1500, async_save=False)
    # The research evaluator scores the entire fixed validation snapshot after
    # each milestone; training's EMA "best" is never used for candidate selection.
    cfg["validation"]["enabled"] = False
    baseline = output / "baseline.yaml"
    baseline.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    subprocess.run([sys.executable, str(ROOT / "scripts/make_entropy_size_configs.py"),
                    "--baseline", str(baseline), "--output-dir", str(output / "configs")], check=True)
    for path in (output / "configs").glob("*.yaml"):
        generated = yaml.safe_load(path.read_text())
        generated["checkpoint"]["dir"] = str(output / "runs" / path.stem)
        path.write_text(yaml.safe_dump(generated, allow_unicode=True, sort_keys=False))
    (output / "protocol.json").write_text(json.dumps(dict(snapshot=str(snapshot),
        snapshot_manifest_sha256=digest(snapshot / "data_manifest.json"), phase1_raw_targets=1_000_000_000,
        schedule_total_steps=200000, effective_batch=32, seed=4, data_seed=4,
        gpu_time_estimate="Phase 1 five candidates: order of 8 GPU hours plus held-out evaluation, not a measured prediction",
        storage_budget_bytes=30_000_000_000, quality_selection="validation only; never EMA train loss or test",
        note="Small exhausted sources are capped at one unique pass; actual ratios must be reported"), indent=2))


def evaluate_saved_stage(folder, snapshot):
    for checkpoint in sorted(folder.glob("step_*")):
        if not checkpoint.name.removeprefix("step_").isdigit():
            continue
        metadata = json.loads((checkpoint / "meta.json").read_text())
        if not metadata.get("extra", {}).get("raw_byte_milestones_at_step"):
            continue
        evaluation = folder / f"{checkpoint.name}.validation.v2.json"
        if evaluation.exists():
            result = json.loads(evaluation.read_text())
            if result.get("evaluation_version") != EVALUATION_VERSION:
                raise ValueError("Evaluation metric version differs")
            if result.get("status") != "complete" or result.get("split") != "validation":
                raise RuntimeError(f"Preserve/archive the incomplete evaluation before retrying: {evaluation}")
            if result["checkpoint"]["weight_sha256"] != digest(checkpoint / "model.safetensors"):
                raise ValueError("Existing evaluation checkpoint hash differs")
            if result["data_manifest_sha256"] != digest(snapshot / "data_manifest.json"):
                raise ValueError("Existing evaluation data hash differs")
            for source, fingerprint in result["source_sha256"].items():
                if digest(ROOT / source) != fingerprint:
                    raise ValueError("Existing evaluation uses another implementation; preserve and rerun explicitly")
            continue
        command = [sys.executable, "-u", str(ROOT / "scripts/evaluate_entropy_research.py"),
            "--checkpoint", str(checkpoint), "--snapshot", str(snapshot), "--output", str(evaluation)]
        # First milestone in a new data stage still has a real earlier reference.
        record_path = folder / "run_manifest.json"
        if record_path.exists():
            record = json.loads(record_path.read_text())
            previous = record.get("deliberate_data_stage_transition", {}).get("previous")
            from scripts.evaluate_entropy_research import previous_milestone
            if previous and previous_milestone(checkpoint) is None:
                command += ["--compare", previous]
        subprocess.run(command, cwd=ROOT, check=True)
    inference = folder / "inference_cost.json"
    if inference.exists():
        result = json.loads(inference.read_text())
        if result["checkpoint"]["weight_sha256"] != digest(folder / "latest/model.safetensors"):
            raise ValueError("Existing inference measurement uses different weights")
    else:
        subprocess.run([sys.executable, "-u", str(ROOT / "scripts/bench_entropy_inference.py"),
            "--checkpoint", str(folder / "latest"), "--snapshot", str(snapshot), "--output", str(inference)], cwd=ROOT, check=True)


def continue_completed_training(output, snapshot, models, raw_targets, resume_runs, timeout_hours):
    from scripts.make_entropy_size_configs import SIZES
    remaining = []
    for label in SIZES:
        if models and label not in models:
            continue
        folder = output / "runs" / label
        if not (folder / "training_stdout.log").exists():
            remaining.append(label)
            continue
        path = folder / "run_manifest.json"
        record = json.loads(path.read_text())
        if record["status"] not in ("trained", "stage_evaluated"):
            raise RuntimeError(f"Training is incomplete; inspect before resuming: {path}")
        if record["config_sha256"] != digest(output / "configs" / f"{label}.yaml"):
            raise ValueError("Saved training configuration changed")
        metadata = json.loads((folder / "latest/meta.json").read_text())
        if metadata["extra"]["consumed_raw_byte_targets"] < raw_targets:
            raise ValueError("Saved model has not reached this stage budget")
        if digest(folder / "latest/model.safetensors") != record["checkpoint_sha256"]:
            raise ValueError("Saved training weights changed")
        evaluate_saved_stage(folder, snapshot)
        record.update(status="stage_evaluated", evaluation_driver_sha256=RUNNER_SHA256)
        path.write_text(json.dumps(record, indent=2)+"\n")
    if remaining:
        run(output, snapshot, remaining, raw_targets, resume_runs, timeout_hours)


def resume_paused_training(output, snapshot, label, raw_targets, timeout_hours):
    """Resume the same exact loader/state, preserving the original run evidence."""
    import yaml
    folder = output / "runs" / label
    config = output / "configs" / f"{label}.yaml"
    manifest = folder / "run_manifest.json"
    record = json.loads(manifest.read_text())
    if record["status"] != "paused_by_user":
        raise ValueError("Explicit resume requires paused_by_user status")
    if digest(config) != record["config_sha256"]:
        raise ValueError("Paused configuration changed")
    if digest(folder / "latest/model.safetensors") != record["checkpoint_sha256"]:
        raise ValueError("Paused weights changed")
    before = json.loads((folder / "latest/meta.json").read_text())
    if before["extra"]["consumed_raw_byte_targets"] >= raw_targets:
        raise ValueError("Paused run already reached requested stage")
    session = folder / time.strftime("resume_%Y%m%dT%H%M%SZ", time.gmtime())
    session.mkdir(exist_ok=False)
    shutil.copyfile(manifest, session / "previous_run_manifest.json")
    # The ordinary keep_last_k policy may prune step53 later. Preserve the
    # pre-existing paused checkpoint outside the active run's pruning namespace.
    shutil.copytree((folder / "latest").resolve(), session / "paused_checkpoint")
    provenance = dict(config_sha256=digest(config), source_sha256={str(p.relative_to(ROOT)): digest(p)
        for p in sorted(ROOT.glob("src/**/*.py"))}, resumed_global_step=before["global_step"],
        resumed_raw_targets=before["extra"]["consumed_raw_byte_targets"],
        previous_checkpoint_sha256=record["checkpoint_sha256"],
        state_policy="restore model, optimizer, scheduler, RNG and exact dataloader/prefetch state; no LR rebase",
        git_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        git_status=subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True))
    archive_run_sources(session, provenance, config)
    command = [sys.executable, "-u", "-m", "src.train.train", "--config", str(config),
               "--resume", str(folder / "latest"), "--stop-after-raw-bytes", str(raw_targets)]
    provenance["command"] = command
    (session / "provenance.json").write_text(json.dumps(provenance, indent=2)+"\n")
    record.update(status="running", resume_session=str(session))
    manifest.write_text(json.dumps(record, indent=2)+"\n")
    started = time.monotonic()
    with (session / "training_stdout.log").open("x") as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        try:
            code = process.wait(timeout=timeout_hours*3600)
        except subprocess.TimeoutExpired:
            process.send_signal(signal.SIGTERM)
            try:
                process.wait(timeout=120)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            code = 124
    provenance.update(exit_code=code, active_elapsed_seconds=time.monotonic()-started)
    (session / "provenance.json").write_text(json.dumps(provenance, indent=2)+"\n")
    record.update(status="trained" if code == 0 else "failed", exit_code=code,
                  resume_active_elapsed_seconds=provenance["active_elapsed_seconds"])
    manifest.write_text(json.dumps(record, indent=2)+"\n")
    if code:
        raise RuntimeError(f"Resume failed; inspect {session}")
    metadata = json.loads((folder / "latest/meta.json").read_text())
    consumed = metadata["extra"]["consumed_raw_byte_targets"]
    if consumed < raw_targets:
        raise RuntimeError("Resumed training ended before raw-byte budget")
    counts = metadata["extra"]["source_raw_counters"]
    total_input = sum(row[0] for row in counts)
    data = json.loads((snapshot / "data_manifest.json").read_text())
    record.update(consumed_raw_byte_targets=consumed,
                  checkpoint_sha256=digest(folder / "latest/model.safetensors"),
                  source_accounting=[dict(index=s["index"], consumed_input_raw_bytes=counts[i][0],
                      valid_raw_byte_targets=counts[i][1], available_unique_train_bytes=s["raw_bytes"]["train"],
                      consumed_fraction_of_unique_snapshot=counts[i][0]/s["raw_bytes"]["train"],
                      actual_input_byte_ratio=counts[i][0]/total_input, maximum_source_epochs=1)
                      for i, s in enumerate(data["sources"])])
    manifest.write_text(json.dumps(record, indent=2)+"\n")


def run(output, snapshot, models, raw_targets=1_000_000_000, resume_runs=None, timeout_hours=8):
    from scripts.make_entropy_size_configs import SIZES
    import yaml
    if resume_runs is None:
        audit_output = output / "exact_resume_control"
        if not audit_output.exists():
            subprocess.run([sys.executable, "-u", str(ROOT / "scripts/audit_entropy_exact_resume.py"),
                "--config", str(output / "configs/baseline_83m.yaml"), "--output", str(audit_output)], cwd=ROOT, check=True)
        elif not (audit_output / "comparison.json").is_file() or not json.loads((audit_output / "comparison.json").read_text())["scope_verified"]:
            raise RuntimeError("Existing exact-resume control is incomplete or failed; inspect before launching quality training")
    for label in SIZES:
        if models and label not in models:
            continue
        if shutil.disk_usage(output).free < 10_000_000_000:
            raise RuntimeError("Less than 10GB free before the next model; refusing unbounded checkpoint growth")
        config = output / "configs" / f"{label}.yaml"
        cfg = yaml.safe_load(config.read_text())
        folder = Path(cfg["checkpoint"]["dir"])
        folder.mkdir(parents=True, exist_ok=True)
        log = folder / "training_stdout.log"
        if log.exists():
            raise FileExistsError(f"Use an explicit reviewed resume after inspecting: {log}")
        record = dict(status="running", model=label, started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            config_sha256=digest(config), source_sha256={str(p.relative_to(ROOT)): digest(p)
                for p in sorted(ROOT.glob("src/**/*.py"))}, git_sha=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            git_status=subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True))
        manifest = folder / "run_manifest.json"
        manifest.write_text(json.dumps(record, indent=2))
        command = [sys.executable, "-u", "-m", "src.train.train", "--config", str(config),
                   "--stop-after-raw-bytes", str(raw_targets)]
        before_counts = [[0, 0] for _ in cfg["data"]["sources"]]
        if resume_runs:
            previous = resume_runs / "runs" / label / "latest"
            previous_meta = json.loads((previous / "meta.json").read_text())
            if previous_meta["extra"]["consumed_raw_byte_targets"] >= raw_targets:
                raise ValueError("New stage budget must exceed the previous cumulative raw count")
            before_counts = previous_meta["extra"]["source_raw_counters"]
            command += ["--resume", str(previous)]
            record["deliberate_data_stage_transition"] = dict(previous=str(previous),
                previous_weight_sha256=digest(previous / "model.safetensors"),
                loader="reset onto new unique snapshot; optimizer/scheduler/raw counts preserved",
                exact_resume_claim=False)
        record["command"] = command
        record.update(raw_target_budget=raw_targets, timeout_hours=timeout_hours,
                      runner_sha256=RUNNER_SHA256)
        archive_run_sources(folder, record, config)
        manifest.write_text(json.dumps(record, indent=2))
        print(f"Training {label}: {raw_targets} cumulative raw targets; WSD remains on 200k-step horizon", flush=True)
        started = time.monotonic()
        with log.open("x") as stream:
            process = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            # Evaluate only durable milestones, after each training process has
            # relinquished the GPU. Every milestone is protected from pruning.
            try:
                code = process.wait(timeout=timeout_hours*3600)
            except subprocess.TimeoutExpired:
                record["timeout"] = True
                process.send_signal(signal.SIGTERM)
                try:
                    process.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                code = 124
        record.update(status="trained" if code == 0 else "failed", exit_code=code,
                      elapsed_seconds=time.monotonic()-started)
        manifest.write_text(json.dumps(record, indent=2))
        if code:
            raise RuntimeError(f"Training failed; inspect {log}")
        latest = folder / "latest"
        metadata = json.loads((latest / "meta.json").read_text())
        if metadata["extra"]["consumed_raw_byte_targets"] < raw_targets:
            raise RuntimeError("Training ended before the requested raw-byte budget; do not mark stage complete")
        record.update(consumed_raw_byte_targets=metadata["extra"]["consumed_raw_byte_targets"],
                      checkpoint_sha256=digest(latest / "model.safetensors"))
        snapshot_manifest = json.loads((snapshot / "data_manifest.json").read_text())
        counts = metadata["extra"]["source_raw_counters"]
        stage_counts = [[value-base for value, base in zip(row, before)] for row, before in zip(counts, before_counts)]
        consumed_input_total = sum(row[0] for row in stage_counts)
        record["source_accounting"] = [dict(index=s["index"],
            consumed_input_raw_bytes=stage_counts[i][0], valid_raw_byte_targets=stage_counts[i][1],
            available_unique_train_bytes=s["raw_bytes"]["train"],
            consumed_fraction_of_unique_snapshot=stage_counts[i][0]/s["raw_bytes"]["train"] if s["raw_bytes"]["train"] else None,
            actual_input_byte_ratio=stage_counts[i][0]/consumed_input_total,
            snapshot_duplicate_documents=s["duplicates"], snapshot_rows_read=s["rows_read"],
            maximum_source_epochs=1) for i, s in enumerate(snapshot_manifest["sources"])]
        manifest.write_text(json.dumps(record, indent=2))
        evaluate_saved_stage(folder, snapshot)
        record["status"] = "stage_evaluated"
        manifest.write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "continue", "resume-phase1"])
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--raw-targets", type=int, default=1_000_000_000)
    parser.add_argument("--resume-runs", type=Path)
    parser.add_argument("--timeout-hours", type=float, default=8)
    args = parser.parse_args()
    if args.raw_targets <= 0 or args.timeout_hours <= 0:
        parser.error("raw targets and timeout must be positive")
    snapshot, output = args.snapshot.resolve(), args.output.resolve()
    if args.action == "prepare":
        prepare(snapshot, output)
    elif args.action == "resume-phase1":
        resume_paused_training(output, snapshot, "medium_38m", args.raw_targets, args.timeout_hours)
        continue_completed_training(output, snapshot, args.models, args.raw_targets, None, args.timeout_hours)
    elif args.action == "continue":
        continue_completed_training(output, snapshot, args.models, args.raw_targets,
            args.resume_runs.resolve() if args.resume_runs else None, args.timeout_hours)
    else:
        run(output, snapshot, args.models, args.raw_targets,
            args.resume_runs.resolve() if args.resume_runs else None, args.timeout_hours)
