"""Join measured throughput with supplementary device-wide power and WDDM counters."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import statistics


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def main(args):
    result = json.loads((args.root / "benchmark_results.json").read_text())
    if result["status"] not in ("completed", "incomplete"):
        raise ValueError("Benchmark suite is still running")
    power = rows(args.root / "power_telemetry.jsonl")
    windows = rows(args.root / "windows_gpu_memory.jsonl")
    for record in result["cases"]:
        metrics = rows(args.root / record["label"] / "metrics.jsonl")
        intervals = [(r["time"]-r["interval_seconds"], r["time"]) for r in metrics
                     if r["step"]-r["interval_steps"] >= 20]
        def eligible(sample):
            return sample.get("case") == record["label"] and any(
                lo <= datetime.fromisoformat(sample["utc"]).timestamp() <= hi for lo, hi in intervals)
        selected_power = [s for s in power if eligible(s) and "power.draw" in s]
        selected_memory = [s for s in windows if eligible(s) and s.get("adapters")]
        values = [float(s["power.draw"]) for s in selected_power]
        record["device_power_steady"] = dict(samples=len(values), mean_w=statistics.mean(values) if values else None,
                                             min_w=min(values) if values else None, max_w=max(values) if values else None)
        if values and record.get("valid_raw_bytes_s"):
            record["estimated_device_kwh_per_raw_GB"] = statistics.mean(values)/record["valid_raw_bytes_s"]*1e9/3.6e6
        adapters = [max(s["adapters"], key=lambda a: a["DedicatedUsage"]) for s in selected_memory]
        record["windows_wddm_steady"] = dict(samples=len(adapters),
            mean_shared_bytes=statistics.mean(a["SharedUsage"] for a in adapters) if adapters else None,
            max_shared_bytes=max((a["SharedUsage"] for a in adapters), default=None),
            mean_dedicated_bytes=statistics.mean(a["DedicatedUsage"] for a in adapters) if adapters else None)
    environment = json.loads((args.root / "environment.json").read_text())
    result.update(environment=environment, supplementary_telemetry_scope="Device-wide; not exclusive process energy or achieved VRAM bandwidth",
        energy_definition="Estimate from sampled mean board power / measured valid raw-byte throughput. Includes all GPU users and excludes CPU/system energy.",
        telemetry_coverage="Supplementary power/WDDM series began during mb8_ga4; earlier cases have no such measured series",
        data_role="Repeated existing local corpus for execution measurement only, never model quality selection")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps(result["cases"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args())
