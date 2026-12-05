"""Bounded WSL/CUDA ByteLM batch benchmark using the production trainer.

Recycles an existing local parquet corpus for execution measurements only.
No quality claims, checkpoint writes, dataset downloads or dependency changes.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CASES = ((4, 2), (8, 1), (8, 2), (8, 4), (4, 8))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def summarize(rows, warmup_steps, measured_steps):
    # Only complete intervals wholly after warmup belong to steady state.
    steady = [r for r in rows if r["step"] - r["interval_steps"] >= warmup_steps]
    count = sum(r["interval_steps"] for r in steady)
    seconds = sum(r["interval_seconds"] for r in steady)
    raw_targets = sum(r["raw_byte_targets"] for r in steady)
    return dict(steady_steps=count, complete=count >= measured_steps,
                steady_seconds=seconds, raw_byte_targets=raw_targets,
                valid_raw_bytes_s=raw_targets / seconds if seconds else None,
                optimizer_step_wall_ms=1000 * seconds / count if count else None,
                peak_allocated_bytes=max((r["cuda_peak_allocated_bytes"] or 0 for r in rows), default=0),
                peak_reserved_bytes=max((r["cuda_peak_reserved_bytes"] or 0 for r in rows), default=0))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--corpus", type=Path, required=True, help="Existing directory containing train.parquet")
    p.add_argument("--baseline", type=Path, default=ROOT / "configs/entropy_lm.yaml")
    p.add_argument("--cases", nargs="+", choices=[f"mb{m}_ga{a}" for m, a in CASES],
                   help="Run selected conditions in canonical order (default: all five)")
    p.add_argument("--warmup-steps", type=int, default=20)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--timeout-seconds", type=int, default=1800, help="Per condition wall time cap")
    args = p.parse_args()
    cases = [(m, a) for m, a in CASES if args.cases is None or f"mb{m}_ga{a}" in args.cases]
    if args.steps < 100 or args.warmup_steps < 10 or args.warmup_steps % 10 or args.steps % 10:
        p.error("Require >=100 measured steps and >=10 warmup steps, both multiples of 10")
    if args.timeout_seconds <= 0:
        p.error("timeout must be positive")
    import torch
    import triton
    import yaml
    from src.model.arbor import ByteLM

    if sys.platform != "linux" or not torch.cuda.is_available():
        raise RuntimeError("Use the existing WSL2 CUDA environment")
    corpus = args.corpus.resolve()
    parquet = corpus / "train.parquet"
    if not parquet.is_file():
        raise FileNotFoundError(parquet)
    # Exclusive output prevents overwriting any prior experiment.
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    baseline = yaml.safe_load(args.baseline.read_text(encoding="utf-8"))
    with torch.device("meta"):
        model = ByteLM(baseline["model"])
    parameters = sum(p.numel() for p in model.parameters())
    git = lambda *a: subprocess.check_output(["git", *a], cwd=ROOT, text=True).strip()
    environment = dict(git_sha=git("rev-parse", "HEAD"), git_status=git("status", "--short"),
        python=sys.version, torch=torch.__version__, cuda=torch.version.cuda, triton=triton.__version__,
        gpu=torch.cuda.get_device_name(), parameters=parameters, seed=baseline["seed"],
        source_sha256={str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
                       for f in sorted([*ROOT.glob("src/**/*.py"), Path(__file__).resolve(), args.baseline.resolve()])},
        gpu_initial=subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu",
                                            "--format=csv"], text=True),
        memory_utilization_definition="NVML utilization.memory is memory-controller busy time, not achieved bandwidth",
        compile_definition="first-step wall time includes lazy compilation/autotuning and execution; not isolated compiler time",
        limit_seconds_per_case=args.timeout_seconds, max_suite_seconds=len(cases) * args.timeout_seconds,
        storage_estimate="<100 MB configs/logs/telemetry; no checkpoints",
        environment={k: v for k, v in os.environ.items() if k.startswith(("TORCHINDUCTOR_", "PYTORCH_"))})
    write_json(out / "environment.json", environment)
    write_json(out / "data_manifest.json", dict(purpose="execution benchmark only; repeated small corpus, never quality comparison",
        corpus=str(corpus), train_sha256=hashlib.sha256(parquet.read_bytes()).hexdigest(),
        upstream_manifest=str(corpus.parent / "data_manifest.json"), packing="document", context_length=8192))
    results = dict(status="running", cases=[], caveats=[
        "Fixed 20-step warmup does not establish absence of later recompilation; inspect stdout.",
        "GPU telemetry is device-wide and includes desktop activity; RSS is trainer process only.",
        "Shared WDDM memory spill and achieved memory bandwidth are not measured by nvidia-smi.",
        "Peak CUDA memory includes warmup; first-step wall time is not isolated compilation time."])
    write_json(out / "benchmark_results.json", results)
    for micro, accum in cases:
        label = f"mb{micro}_ga{accum}"
        case = out / label
        case.mkdir()
        cfg = copy.deepcopy(baseline)
        cfg.update(run_name=f"entropy_benchmark_{label}",
                   data=dict(source=str(corpus), split="train", streaming=True, packing="document",
                             eos_token_id=2, pad_token_id=3, shuffle_buffer=0, context_length=8192,
                             num_workers=0, pin_memory=True), validation=dict(enabled=False), sampling=dict(enabled=False))
        cfg["speed"].update(device="cuda", micro_batch_size=micro, grad_accum_steps=accum,
                            precision="bf16", param_dtype="fp32", torch_compile=True, cuda_prefetch=True)
        cfg["checkpoint"]["dir"] = str(case / "checkpoints_disabled")
        cfg["logging"].update(log_every_steps=10, throughput_window=10, steady_after_steps=args.warmup_steps)
        config = case / "config.yaml"
        config.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        record = dict(label=label, micro_batch=micro, grad_accum=accum, effective_batch=micro*accum,
                      config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(), started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        results["cases"].append(record)
        write_json(out / "benchmark_results.json", results)
        command = [sys.executable, "-u", "-m", "src.train.train", "--config", str(config),
                   "--benchmark-steps", str(args.warmup_steps + args.steps)]
        record["command"] = command
        print(f"Starting {label}", flush=True)
        started = time.monotonic()
        samples = []
        with (case / "stdout.log").open("x") as log, (case / "telemetry.jsonl").open("x") as telemetry:
            proc = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            while proc.poll() is None:
                elapsed = time.monotonic() - started
                if elapsed > args.timeout_seconds:
                    record["timeout"] = True
                    proc.kill()
                    break
                sample = dict(elapsed_seconds=elapsed, unix_time=time.time())
                try:
                    fields = ["utilization.gpu", "utilization.memory", "memory.used"]
                    values = subprocess.check_output(["nvidia-smi", "--query-gpu=" + ",".join(fields),
                        "--format=csv,noheader,nounits"], text=True, timeout=5).strip().splitlines()[0].split(",")
                    sample.update(dict(zip(fields, values)))
                    status = Path(f"/proc/{proc.pid}/status").read_text()
                    for name in ("VmRSS", "VmHWM", "VmSwap"):
                        found = re.search(rf"^{name}:\s+(\d+) kB", status, re.M)
                        sample[name + "_bytes"] = int(found[1])*1024 if found else None
                except (OSError, subprocess.SubprocessError) as exc:
                    sample["error"] = str(exc)
                telemetry.write(json.dumps(sample) + "\n")
                telemetry.flush()
                samples.append(sample)
                time.sleep(1)
            proc.wait()
        record.update(exit_code=proc.returncode, elapsed_seconds=time.monotonic() - started)
        stdout = (case / "stdout.log").read_text(errors="replace")
        metrics = re.search(r"benchmark_metrics=(.+)", stdout)
        rows = []
        if metrics:
            metrics_path = ROOT / metrics[1].strip()
            rows = [json.loads(line) for line in metrics_path.read_text().splitlines()]
            (case / "metrics.jsonl").write_text(metrics_path.read_text())
        record.update(summarize(rows, args.warmup_steps, args.steps))
        first = re.search(r"初回 step 完了 \(([\d.]+)s\)", stdout)
        record["first_step_wall_seconds"] = float(first[1]) if first else None
        record["oom"] = "out of memory" in stdout.lower()
        record["cpu_peak_rss_bytes"] = max((s.get("VmHWM_bytes") or 0 for s in samples), default=0)
        record["cpu_peak_swap_bytes"] = max((s.get("VmSwap_bytes") or 0 for s in samples), default=0)
        record["complete"] = record["complete"] and proc.returncode == 0
        write_json(out / "benchmark_results.json", results)
        print(json.dumps(record), flush=True)
    results["status"] = "completed" if all(c["complete"] for c in results["cases"]) else "incomplete"
    write_json(out / "benchmark_results.json", results)
    return 0 if results["status"] == "completed" else 1


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    raise SystemExit(main())
