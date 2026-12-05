"""Append new unique documents as a separate immutable research stage.

Earlier snapshots are retained. Held-out files are copied unchanged; the global
deduplication database is continued. Exhausted sources stay explicit and empty.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_entropy_research import digest
from scripts.snapshot_entropy_research import write_json


def extend_source(previous, output, index, quota):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from src.data.byte_dataset import ByteStreamDataset
    from src.data.eval_split import doc_hash

    before = json.loads((previous / f"source_{index:02d}/manifest.json").read_text())
    original = before["original"]
    target = output / f"source_{index:02d}"
    target.mkdir(exist_ok=False)
    record = dict(index=index, original=original, status="running", raw_bytes=dict(train=0,
        validation=before["raw_bytes"]["validation"], test=before["raw_bytes"]["test"]),
        documents=dict(train=0, validation=before["documents"]["validation"], test=before["documents"]["test"]),
        files=[], duplicates=0, rows_read=0, train_quota=quota,
        row_start=before.get("row_end", before["rows_read"]),
        previous_manifest_sha256=digest(previous / f"source_{index:02d}/manifest.json"))
    for file in before["files"]:
        if file["split"] == "train":
            continue
        old = previous / f"source_{index:02d}" / file["path"]
        new = target / file["path"]
        new.parent.mkdir(exist_ok=True)
        if digest(old) != file["sha256"]:
            raise ValueError(f"Held-out file changed: {old}")
        shutil.copy2(old, new)
        record["files"].append(file)
    db = sqlite3.connect(output / "document_hashes.sqlite")
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    db.execute("PRAGMA cache_size=-65536")
    buffer, size = [], 0
    def flush():
        nonlocal size
        if not buffer and any(f["split"] == "train" for f in record["files"]):
            return
        (target / "train").mkdir(exist_ok=True)
        number = sum(f["split"] == "train" for f in record["files"])
        path = target / "train" / f"part-{number:05d}.parquet"
        pq.write_table(pa.table({"text": pa.array(buffer, type=pa.string())}), path, compression="zstd")
        record["files"].append(dict(path=str(path.relative_to(target)), split="train", sha256=digest(path), size=path.stat().st_size))
        buffer.clear()
        size = 0
        db.commit()
        write_json(target / "manifest.json", record)
    source = copy.deepcopy(original)
    source["skip_samples"] = int(original.get("skip_samples", 0))+record["row_start"]
    # No wraparound: an immutable source exhausted in an earlier stage cannot
    # supply new unique rows. A typed empty shard preserves the declared source.
    if not before["source_exhausted_before_train_quota"]:
        streams, _ = ByteStreamDataset(sources=[source], shuffle_buffer=0)._build_hf_source_streams()
        for row in streams[0]:
            record["rows_read"] += 1
            text = row.get("text") or ""
            if not isinstance(text, str) or not text:
                continue
            raw = text.encode("utf-8")
            cursor = db.execute("INSERT OR IGNORE INTO documents VALUES (?, ?, ?, ?)",
                                (doc_hash(text), index, "train", len(raw)))
            if not cursor.rowcount:
                record["duplicates"] += 1
                continue
            buffer.append(text)
            size += len(raw)
            record["raw_bytes"]["train"] += len(raw)
            record["documents"]["train"] += 1
            if size >= 4 << 20:
                flush()
            if record["raw_bytes"]["train"] >= quota:
                break
    flush()
    db.close()
    record.update(status="ready", row_end=record["row_start"]+record["rows_read"],
                  source_exhausted_before_train_quota=record["raw_bytes"]["train"] < quota,
                  deduplication="exact UTF-8 document BLAKE2b-128 across all stages, sources and splits")
    write_json(target / "manifest.json", record)
    print(json.dumps(record | {"files": len(record["files"])}), flush=True)


def main(args):
    before = json.loads((args.previous / "data_manifest.json").read_text())
    if before["status"] != "ready":
        raise ValueError("Previous snapshot is incomplete")
    output = args.output.resolve()
    if shutil.disk_usage(args.previous).free < args.train_bytes + 10_000_000_000:
        raise RuntimeError("Insufficient free space for this new unique-data stage plus 10GB headroom")
    output.mkdir(parents=True, exist_ok=False)
    with sqlite3.connect(args.previous / "document_hashes.sqlite") as old, sqlite3.connect(output / "document_hashes.sqlite") as new:
        old.backup(new)
    report = dict(status="running", previous_snapshot=str(args.previous),
        previous_manifest_sha256=digest(args.previous / "data_manifest.json"), train_budget=args.train_bytes,
        estimated_new_storage_bytes=args.train_bytes+100_000_000,
        maximum_wall_seconds=len(before["sources"])*args.source_timeout,
        sources=[], blockers=[], deliberate_stage_data_change=True,
        resume_policy="retain weights/optimizer/scheduler/raw counters; reset loader onto new unique stage for every candidate",
        exact_resume_scope="Within an immutable stage only; a data-stage transition is not an exact replay of an uninterrupted loader")
    weights = [s["original"].get("weight_bytes", s["original"].get("weight", 1)) for s in before["sources"]]
    write_json(output / "data_manifest.json", report)
    for source, weight in zip(before["sources"], weights):
        index = source["index"]
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--previous", str(args.previous),
            "--output", str(output), "--source-index", str(index), "--train-bytes", str(int(args.train_bytes*weight/sum(weights))+1)]
        print(f"Extending source {index+1}/{len(weights)}", flush=True)
        with (output / f"source_{index:02d}.log").open("x") as stream:
            try:
                code = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=args.source_timeout).returncode
            except subprocess.TimeoutExpired:
                code = "timeout"
        manifest = output / f"source_{index:02d}/manifest.json"
        record = json.loads(manifest.read_text()) if manifest.exists() else dict(index=index)
        record["exit_code"] = code
        if code != 0:
            record["status"] = "blocked"
            report["blockers"].append(index)
        report["sources"].append(record)
        write_json(output / "data_manifest.json", report)
    report.update(status="blocked" if report["blockers"] else "ready",
                  unique_train_bytes=sum(s.get("raw_bytes", {}).get("train", 0) for s in report["sources"]))
    write_json(output / "data_manifest.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-bytes", type=int, required=True, help="New unique bytes, excluding all previous stages")
    parser.add_argument("--source-timeout", type=int, default=1800)
    parser.add_argument("--source-index", type=int)
    args = parser.parse_args()
    if args.train_bytes <= 0 or args.source_timeout <= 0:
        parser.error("budget and timeout must be positive")
    args.previous = args.previous.resolve()
    if args.source_index is None:
        main(args)
    else:
        try:
            extend_source(args.previous, args.output, args.source_index, args.train_bytes)
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)
        except Exception:
            import traceback
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
