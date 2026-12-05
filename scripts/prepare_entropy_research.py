"""Pin all Entropy LM sources and audit availability without changing the mixture.

Run inside the existing WSL environment. Each output directory is exclusive.
Unresolved sources remain explicit blockers; they are never silently removed.
"""
from __future__ import annotations

import argparse
import copy
import glob
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pin(config, out, prepare_local=False):
    import yaml
    from huggingface_hub import HfApi

    out.mkdir(parents=True, exist_ok=False)
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    locked = copy.deepcopy(cfg)
    api = HfApi()
    revisions = {}
    manifest = dict(status="running", started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    git_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                    config_sha256=digest(config), sources=[], blockers=[])
    for index, source in enumerate(locked["data"]["sources"]):
        label = source.get("id") or f"source_{index:02d}"
        record = dict(index=index, id=label, original=copy.deepcopy(source))
        print(f"Pinning {label}: {source['path']} {source.get('name', '')}", flush=True)
        try:
            files = source.get("data_files")
            if files and isinstance(files, str) and files.startswith("hf://datasets/"):
                match = re.fullmatch(r"hf://datasets/([^/]+/[^/@]+)(?:@([^/]+))?/(.+)", files)
                if not match:
                    raise ValueError(f"Unsupported HF data_files URI: {files}")
                repo, revision, suffix = match.groups()
                key = (repo, revision or "main")
                if key not in revisions:
                    revisions[key] = api.dataset_info(repo, revision=revision, timeout=20).sha
                source["data_files"] = f"hf://datasets/{repo}@{revisions[key]}/{suffix}"
                record.update(revision=revisions[key], pinned_data_files=source["data_files"])
            elif files:
                paths = sorted(Path(p).resolve() for p in glob.glob(str(Path(files).expanduser())))
                if not paths and source.get("prepare") and prepare_local:
                    from src.data.prepare import ensure_prepared
                    prepared = out.resolve() / "prepared" / label
                    if prepared.exists() or prepared.with_name(prepared.name + ".tmp").exists():
                        raise FileExistsError(prepared)
                    ensure_prepared(source["prepare"], prepared)
                    paths = sorted(prepared.glob("part-*.parquet"))
                if not paths:
                    raise FileNotFoundError(f"Local data not prepared: {files}; prepare={source.get('prepare')}")
                record["local_files"] = [dict(path=str(p), size=p.stat().st_size, sha256=digest(p)) for p in paths]
                source["data_files"] = [str(p) for p in paths]
                source.pop("prepare", None)
            else:
                key = (source["path"], source.get("revision", "main"))
                if key not in revisions:
                    revisions[key] = api.dataset_info(source["path"], revision=source.get("revision"), timeout=20).sha
                source["revision"] = revisions[key]
                record["revision"] = revisions[key]
            record["status"] = "pinned"
        except Exception as exc:
            record.update(status="blocked", error=f"{type(exc).__name__}: {exc}")
            manifest["blockers"].append(dict(id=label, error=record["error"]))
        manifest["sources"].append(record)
        (out / "data_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        print(record["status"] + (": " + record["error"] if "error" in record else ""), flush=True)
    # Validation sources must reference the same immutable snapshots.
    for domain, spec in locked.get("validation", {}).get("domains", {}).items():
        try:
            key = (spec["source"], spec.get("revision", "main"))
            if key not in revisions:
                revisions[key] = api.dataset_info(spec["source"], revision=spec.get("revision"), timeout=20).sha
            spec["revision"] = revisions[key]
        except Exception as exc:
            manifest["blockers"].append(dict(id="validation:" + domain, error=f"{type(exc).__name__}: {exc}"))
    manifest["status"] = "blocked" if manifest["blockers"] else "pinned"
    manifest["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out / "data_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    (out / "pinned_config.yaml").write_text(yaml.safe_dump(locked, allow_unicode=True, sort_keys=False))
    print(json.dumps(dict(status=manifest["status"], sources=len(manifest["sources"]), blockers=manifest["blockers"]), ensure_ascii=False), flush=True)
    return 1 if manifest["blockers"] else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/entropy_lm.yaml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-local", action="store_true", help="Prepare missing local sources inside the exclusive output")
    args = parser.parse_args()
    raise SystemExit(pin(args.config, args.output, args.prepare_local))
