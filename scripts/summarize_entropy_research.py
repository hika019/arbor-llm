"""Publish compact, explicitly partial indexes of measured research artifacts."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

FORMAT = "arbor.entropy_research.index.v1"


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    if path.exists() and read(path).get("format") != FORMAT:
        raise FileExistsError(f"Refusing to replace a non-index artifact: {path}")
    path.write_text(json.dumps(dict(format=FORMAT, **value), ensure_ascii=False, indent=2)+"\n")


def main(root):
    curves_file = root / "training_curves.jsonl"
    owner = root / "evaluation_results.json"
    if curves_file.exists() and (not owner.exists() or read(owner).get("format") != FORMAT):
        raise FileExistsError("Refusing to replace an unowned training curve file")
    stages = []
    for folder in sorted(root.glob("*_data_*")):
        path = folder / "data_manifest.json"
        if path.exists():
            manifest = read(path)
            stages.append(dict(directory=str(folder), status=manifest["status"],
                               unique_train_bytes=manifest.get("unique_train_bytes"),
                               sources=len(manifest["sources"])))
    evaluations, runs, curves = [], [], []
    for manifest_path in sorted(root.glob("*_runs_*/runs/*/run_manifest.json")):
        manifest = read(manifest_path)
        folder = manifest_path.parent
        runs.append(dict(directory=str(folder), model=manifest["model"], status=manifest["status"],
                         consumed_raw_byte_targets=manifest.get("consumed_raw_byte_targets")))
        for file in sorted(folder.glob("step_*.validation*.json")):
            try:
                evaluation = read(file)
            except ValueError:  # The evaluator may be updating this owned progress file.
                continue
            if evaluation.get("status") != "complete":
                continue
            evaluations.append(dict(model=manifest["model"], file=str(file),
                evaluation_version=evaluation.get("evaluation_version", "legacy_unversioned_v1"),
                calibration=evaluation.get("calibration"),
                raw_targets=evaluation["checkpoint"]["metadata"]["extra"]["consumed_raw_byte_targets"],
                heldout_raw_targets=evaluation["aggregate"]["count"],
                bpb=evaluation["aggregate"]["raw_byte_bpb"], ece_h=evaluation["aggregate"]["ece_h"],
                threshold_ece_h=evaluation["aggregate"]["threshold_ece_h"],
                heldout_identity_sha256=evaluation["heldout_identity_sha256"]))
        metrics = folder / "metrics.jsonl"
        if metrics.exists():
            for line in metrics.read_text().splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if "loss" in row:
                    curves.append(dict(model=manifest["model"], run=str(folder), step=row["step"],
                        raw_targets=row.get("consumed_raw_byte_targets"), objective_loss=row["loss"],
                        valid_raw_targets_s=row.get("raw_byte_targets_s"), lr=row["lr"], unix_time=row["time"]))
    now = datetime.now(timezone.utc).isoformat()
    status = "paused_by_user" if any(r["status"] == "paused_by_user" for r in runs) else "research_in_progress"
    write(root / "data_manifest.json", dict(updated_utc=now, status=status, stages=stages,
        distinction="Available unique data is not the same as trained raw targets; held-out pools are reused unchanged across stages"))
    write(root / "evaluation_results.json", dict(updated_utc=now, status=status, runs=runs,
        validation=evaluations, final_selection=None,
        unfinished=["remaining Phase 1 candidates", "Phase 2/conditional Phase 3", "three-seed reproducibility", "Arbor downstream A/B/C", "final selection and version binding"]))
    # This derived table is regenerated from immutable per-run records; originals
    # remain append-only. No test scores enter this index or model selection.
    (root / "training_curves.jsonl").write_text("".join(json.dumps(r)+"\n" for r in curves))
    benchmark = root / "batch_complete_20261205"
    if (benchmark / "benchmark_results.json").exists():
        write(root / "benchmark_results.json", dict(updated_utc=now, measurements=read(benchmark / "benchmark_results.json")))
        write(root / "environment.json", dict(updated_utc=now, benchmark_environment=read(benchmark / "environment.json"),
            per_run_provenance="Each run additionally seals its own code, configuration, checkpoint hashes and dirty state"))
    print(json.dumps(dict(runs=runs, completed_validation_points=len(evaluations), final_selection=None), ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    main(parser.parse_args().root.resolve())
