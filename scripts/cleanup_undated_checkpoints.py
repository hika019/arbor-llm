"""Inventory local checkpoint artifacts; delete undated ones only with --apply.

Only logs/ is scanned, without following symlinks. Dataset tensors, training
logs, environments, source files and external checkpoint mounts are untouched.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil


def has_creation_date(meta):
    value = meta.get("created_at_utc") or meta.get("created_at")
    if not isinstance(value, str):
        return False
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).tzinfo is not None
    except ValueError:
        return False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--apply", action="store_true")
    args = p.parse_args()
    if args.manifest.exists():
        raise FileExistsError(args.manifest)
    root = Path(__file__).resolve().parents[1]
    logs = root / "logs"
    targets = []
    for parent, dirs, files in os.walk(logs, followlinks=False):
        dirs[:] = [d for d in dirs if d not in {"hf", "cache", "venv", "__pycache__"}
                   and not (Path(parent) / d).is_symlink()]
        if "model.safetensors" in files or "optimizer.pt" in files:
            path = Path(parent)
            meta_path = path / "meta.json"
            meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
            if not has_creation_date(meta):
                targets.append((path, meta))
                dirs[:] = []
    # These are legacy model/head checkpoints, not the patch_eval_data dataset.
    for name in ["morph_ent_step_0000067500.pt", "morph_thr.pt"]:
        if (logs / name).is_file():
            targets.append((logs / name, {}))
    result = dict(created_at_utc=datetime.now(timezone.utc).isoformat(), root=str(root),
                  apply=args.apply, criterion="No timezone-qualified creation date in checkpoint metadata; mtime is not evidence",
                  entries=[])
    for path, meta in targets:
        files = [p for p in path.rglob("*") if p.is_file() and not p.is_symlink()] if path.is_dir() else [path]
        result["entries"].append(dict(path=str(path.relative_to(root)), bytes=sum(p.stat().st_size for p in files),
                                      metadata=meta, status="pending" if args.apply else "inventory"))
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    def save():
        args.manifest.write_text(json.dumps(result, indent=2))
    save()  # Write the full, reviewable inventory before the first deletion.
    if args.apply:
        for entry in result["entries"]:
            path = root / entry["path"]
            if path.is_symlink() or not path.resolve().is_relative_to(logs.resolve()):
                raise ValueError(f"Refusing external/symlink target: {path}")
            try:
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink()
                entry["status"] = "deleted"
            except OSError as exc:
                entry.update(status="blocked", error=str(exc))
            save()
        # Remove only references whose checkpoint target was actually deleted.
        for parent, dirs, files in os.walk(logs, followlinks=False):
            dirs[:] = [d for d in dirs if d not in {"hf", "cache", "venv", "__pycache__"}]
            for name in ["latest", "best", "final"]:
                ref = Path(parent) / name
                try:
                    if ref.is_symlink() and not ref.exists():
                        ref.unlink()
                    elif ref.is_file():
                        data = json.loads(ref.read_text())
                        target = data.get("target", "")
                        if data.get("format") == "arbor.checkpoint-reference.v1" and target and not (ref.parent / target).exists():
                            ref.unlink()
                except (OSError, ValueError):
                    pass
    counts = {status: sum(e["status"] == status for e in result["entries"]) for status in {e["status"] for e in result["entries"]}}
    print(json.dumps(dict(counts=counts, bytes=sum(e["bytes"] for e in result["entries"]), manifest=str(args.manifest))))


if __name__ == "__main__":
    main()
