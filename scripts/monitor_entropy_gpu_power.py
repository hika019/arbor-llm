"""Bounded, device-wide power/clock telemetry alongside an active batch suite."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time


def main(args):
    fields = ["power.draw", "power.limit", "utilization.gpu", "utilization.memory",
              "clocks.sm", "clocks.mem", "pstate", "temperature.gpu"]
    deadline = time.monotonic()+args.max_seconds
    with args.output.open("x") as stream:
        while time.monotonic() < deadline:
            sample = dict(utc=datetime.now(timezone.utc).isoformat(), scope="device-wide NVML",
                          units="W, W, %, %, MHz, MHz, P-state, Celsius")
            status = None
            try:
                results = json.loads(args.benchmark.read_text())
                status = results["status"]
                sample.update(case=results["cases"][-1]["label"], benchmark_status=status)
            except (OSError, ValueError, IndexError):
                pass
            try:
                values = subprocess.check_output(["nvidia-smi", "--id=0", "--query-gpu="+",".join(fields),
                    "--format=csv,noheader,nounits"], text=True, timeout=5).strip().split(",")
                sample.update({k: v.strip() for k, v in zip(fields, values)})
            except (OSError, subprocess.SubprocessError) as exc:
                sample["error"] = str(exc)
            stream.write(json.dumps(sample)+"\n")
            stream.flush()
            if status in ("completed", "incomplete", "interrupted", "invalidated"):
                break
            time.sleep(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-seconds", type=int, default=1800)
    args = p.parse_args()
    if args.max_seconds <= 0:
        p.error("max-seconds must be positive")
    main(args)
