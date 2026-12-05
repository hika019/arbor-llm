"""Create disjoint, deduplicated, bounded snapshots of every pinned source.

Uses existing text/conversation rendering. Keeps unavailable sources as blockers.
No corpus is repeated during preparation; small sources report exhausted quotas.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_entropy_research import digest


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def source_snapshot(config, out, index, train_bytes, heldout_bytes):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import yaml
    from src.data.byte_dataset import ByteStreamDataset
    from src.data.eval_split import doc_hash

    source = yaml.safe_load(config.read_text())["data"]["sources"][index]
    folder = out / f"source_{index:02d}"
    folder.mkdir(exist_ok=False)
    record = dict(index=index, original=source, status="running", raw_bytes=dict(train=0, validation=0, test=0),
                  documents=dict(train=0, validation=0, test=0), files=[], duplicates=0,
                  rows_read=0, train_quota=train_bytes, heldout_quota_per_split=heldout_bytes)
    write_json(folder / "manifest.json", record)
    db = sqlite3.connect(out / "document_hashes.sqlite")
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    db.execute("PRAGMA cache_size=-65536")
    db.execute("CREATE TABLE IF NOT EXISTS documents (hash BLOB PRIMARY KEY, source INTEGER, split TEXT, bytes INTEGER)")
    streams, _ = ByteStreamDataset(sources=[source], shuffle_buffer=0)._build_hf_source_streams()
    buffers = {s: [] for s in record["raw_bytes"]}
    buffer_bytes = dict.fromkeys(buffers, 0)
    def flush(split):
        if not buffers[split]:
            return
        target = folder / split
        target.mkdir(exist_ok=True)
        number = sum(f["split"] == split for f in record["files"])
        path = target / f"part-{number:05d}.parquet"
        pq.write_table(pa.table({"text": buffers[split]}), path, compression="zstd")
        record["files"].append(dict(path=str(path.relative_to(folder)), split=split,
                                    sha256=digest(path), size=path.stat().st_size))
        buffers[split].clear()
        buffer_bytes[split] = 0
        db.commit()
        write_json(folder / "manifest.json", record)
    for row in streams[0]:
        record["rows_read"] += 1
        text = row.get("text") or ""
        if not isinstance(text, str) or not text:
            continue
        data = text.encode("utf-8")
        split = next((s for s in ("validation", "test", "train")
                      if record["raw_bytes"][s] < (train_bytes if s == "train" else heldout_bytes)), None)
        if split is None:
            break
        cursor = db.execute("INSERT OR IGNORE INTO documents VALUES (?, ?, ?, ?)",
                            (doc_hash(text), index, split, len(data)))
        if not cursor.rowcount:
            record["duplicates"] += 1
            continue
        buffers[split].append(text)
        buffer_bytes[split] += len(data)
        record["raw_bytes"][split] += len(data)
        record["documents"][split] += 1
        if buffer_bytes[split] >= 4 << 20:
            flush(split)
        if all(record["raw_bytes"][s] >= (train_bytes if s == "train" else heldout_bytes) for s in buffers):
            break
    for split in buffers:
        flush(split)
    db.close()
    record["status"] = "ready" if all(record["documents"].values()) else "insufficient"
    record["source_exhausted_before_train_quota"] = record["raw_bytes"]["train"] < train_bytes
    record["deduplication"] = "exact UTF-8 document BLAKE2b-128 across all sources and splits"
    write_json(folder / "manifest.json", record)
    print(json.dumps(record | {"files": len(record["files"])}, ensure_ascii=False), flush=True)
    return 0 if record["status"] == "ready" else 1


def prepare(args):
    import yaml
    cfg = yaml.safe_load(args.config.read_text())
    pinned_manifest = json.loads((args.config.parent / "data_manifest.json").read_text())
    if pinned_manifest["status"] != "pinned":
        raise ValueError("Every source must be pinned before snapshotting")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    weights = [float(s.get("weight_bytes", s.get("weight", 1))) for s in cfg["data"]["sources"]]
    report = dict(status="running", config=str(args.config.resolve()), config_sha256=digest(args.config),
                  train_budget=args.train_bytes, heldout_bytes_per_source_per_split=args.heldout_bytes,
                  sources=[], blockers=[], max_wall_seconds=len(weights)*args.source_timeout,
                  storage_estimate_bytes=args.train_bytes + 2*len(weights)*args.heldout_bytes,
                  note="one unique pass per source; quotas are not inflated by corpus repetition")
    write_json(out / "data_manifest.json", report)
    for index, weight in enumerate(weights):
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--config", str(args.config.resolve()),
                   "--output", str(out), "--source-index", str(index), "--train-bytes",
                   str(math.ceil(args.train_bytes*weight/sum(weights))), "--heldout-bytes", str(args.heldout_bytes)]
        print(f"Snapshot source {index+1}/{len(weights)}", flush=True)
        with (out / f"source_{index:02d}.log").open("x") as stream:
            try:
                result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=args.source_timeout)
                code = result.returncode
            except subprocess.TimeoutExpired:
                code = "timeout"
        path = out / f"source_{index:02d}" / "manifest.json"
        record = json.loads(path.read_text()) if path.exists() else dict(index=index)
        record["exit_code"] = code
        if code != 0:
            record["status"] = "blocked"
            report["blockers"].append(dict(index=index, log=f"source_{index:02d}.log"))
        report["sources"].append(record)
        write_json(out / "data_manifest.json", report)
    report["status"] = "blocked" if report["blockers"] else "ready"
    report["unique_train_bytes"] = sum(s.get("raw_bytes", {}).get("train", 0) for s in report["sources"])
    write_json(out / "data_manifest.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "sources"}), flush=True)
    return 1 if report["blockers"] else 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--train-bytes", type=int, default=1_200_000_000)
    p.add_argument("--heldout-bytes", type=int, default=1_100_000)
    p.add_argument("--source-timeout", type=int, default=900)
    p.add_argument("--source-index", type=int)
    args = p.parse_args()
    if args.train_bytes <= 0 or args.heldout_bytes <= 0 or args.source_timeout <= 0:
        p.error("budgets and timeout must be positive")
    if args.source_index is None:
        raise SystemExit(prepare(args))
    try:
        code = source_snapshot(args.config, args.output, args.source_index, args.train_bytes, args.heldout_bytes)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)  # All artifacts are closed; avoid remote iterator teardown hang.
    except Exception:
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
