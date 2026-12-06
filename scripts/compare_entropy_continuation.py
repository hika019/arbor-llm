"""User-directed 19M/41M cumulative 2GB extension; not a final model selection."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_entropy_research import digest
from src.eval.entropy_research import EVALUATION_VERSION, paired_document_bpb_ci

MODELS = ("small_19m", "medium_41m")
BUDGET = 2_000_000_000


def prepare(previous, snapshot, output):
    import yaml
    data = json.loads((snapshot / "data_manifest.json").read_text())
    assert data["status"] == "ready" and not data["blockers"]
    assert len(data["sources"]) == 29 and data["unique_train_bytes"] >= 1_050_000_000
    prepared = {}
    for label in MODELS:
        original = yaml.safe_load((previous / "configs" / f"{label}.yaml").read_text())
        folder = previous / "runs" / label
        record = json.loads((folder / "run_manifest.json").read_text())
        assert record["status"] == "stage_evaluated"
        assert digest(previous / "configs" / f"{label}.yaml") == record["config_sha256"]
        assert digest(folder / "latest/model.safetensors") == record["checkpoint_sha256"]
        meta = json.loads((folder / "latest/meta.json").read_text())
        assert meta["global_step"] == 3820 and meta["extra"]["consumed_raw_byte_targets"] == 1_000_066_592
        cfg = copy.deepcopy(original)
        for index, source in enumerate(cfg["data"]["sources"]):
            assert source["id"] == f"source_{index:02d}"
            manifest = snapshot / source["id"] / "manifest.json"
            current = json.loads(manifest.read_text())
            assert current["status"] == "ready"
            assert current["previous_manifest_sha256"] == source["local_manifest_sha256"]
            old = json.loads(Path(source["local_manifest"]).read_text())
            heldout = lambda value: {(f["split"], f["path"]): f["sha256"] for f in value["files"] if f["split"] != "train"}
            assert heldout(old) == heldout(current)
            files = {}
            for file in current["files"]:
                path = manifest.parent / file["path"]
                assert digest(path) == file["sha256"], f"Snapshot changed: {path}"
                files.setdefault(file["split"], []).append(str(path))
            source.update(data_files=files, local_manifest=str(manifest), local_manifest_sha256=digest(manifest))
        cfg["checkpoint"]["dir"] = str(output / "runs" / label)
        cfg["checkpoint"]["raw_byte_milestones"] = sorted(set(cfg["checkpoint"]["raw_byte_milestones"] + [BUDGET]))
        assert cfg["model"] == original["model"] and cfg["optim"] == original["optim"]
        assert cfg["speed"] == original["speed"]
        assert cfg["speed"]["micro_batch_size"] == 4 and cfg["speed"]["grad_accum_steps"] == 8
        prepared[label] = cfg
    assert prepared[MODELS[0]]["data"] == prepared[MODELS[1]]["data"]
    assert prepared[MODELS[0]]["optim"] == prepared[MODELS[1]]["optim"]
    output.mkdir(parents=True, exist_ok=False)
    (output / "configs").mkdir()
    for label, cfg in prepared.items():
        (output / "configs" / f"{label}.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    (output / "protocol.json").write_text(json.dumps(dict(
        models=MODELS, cumulative_valid_raw_target_budget=BUDGET, previous_runs=str(previous),
        snapshot=str(snapshot), snapshot_sha256=digest(snapshot / "data_manifest.json"),
        schedule="unchanged 200k-step WSD; no decay reset or LR rebase", effective_batch=32,
        transition="new unique snapshot; reset loader only; optimizer/scheduler/RNG/cumulative counts restored",
        exact_resume_claim=False, evaluation_version=EVALUATION_VERSION,
        purpose="explicit user-directed 2GB comparison; does not select Phase 2/final candidates",
        other_models="remain paused/completed; do not restart 83M",
        gpu_time_estimate="roughly 1-2 GPU hours including full evaluation; per-model training cap 4 hours",
        additional_storage_estimate_bytes=5_000_000_000), indent=2)+"\n")


def paired(a, b):
    docs = lambda value: {(domain, d["sha256"]): d for domain, stats in value["domains"].items()
                         for d in stats["documents"] if d["raw_count"] > 0}
    left, right = docs(a), docs(b)
    assert left.keys() == right.keys()
    assert all(left[k]["raw_count"] == right[k]["raw_count"] for k in left)
    return paired_document_bpb_ci([left[k]["nll"] for k in left], [right[k]["nll"] for k in left],
                                  [left[k]["raw_count"] for k in left])


def report(previous, output, destination):
    result = dict(status="complete", purpose="two-model 2GB comparison, no final model selection", models={})
    endpoints = {}
    for label in MODELS:
        old_files = sorted((previous / "runs" / label).glob("step_*.validation.v2.json"))
        new_files = sorted((output / "runs" / label).glob("step_*.validation.v2.json"))
        old = json.loads(old_files[-1].read_text())
        assert new_files
        new = json.loads(new_files[-1].read_text())
        for evaluation in (old, new):
            assert evaluation["status"] == "complete" and evaluation["split"] == "validation"
            assert evaluation["evaluation_version"] == EVALUATION_VERSION
            assert len(evaluation["domains"]) == 29
        assert new["checkpoint"]["metadata"]["extra"]["consumed_raw_byte_targets"] >= BUDGET
        assert old["heldout_identity_sha256"] == new["heldout_identity_sha256"]
        assert new["compare_checkpoint"]["weight_sha256"] == old["checkpoint"]["weight_sha256"]
        record = json.loads((output / "runs" / label / "run_manifest.json").read_text())
        assert record["status"] == "stage_evaluated"
        cost = json.loads((output / "runs" / label / "inference_cost.json").read_text())
        result["models"][label] = dict(
            raw_targets=new["checkpoint"]["metadata"]["extra"]["consumed_raw_byte_targets"],
            step=new["checkpoint"]["metadata"]["global_step"],
            one_gb_bpb=old["aggregate"]["raw_byte_bpb"], two_gb_bpb=new["aggregate"]["raw_byte_bpb"],
            calibration=new["calibration"],
            max_domain_ece={name:max(d["calibration"][name]["ece_h"] for d in new["domains"].values()) for name in new["calibration"]},
            insufficient_threshold_domains={name:[key for key,d in new["domains"].items() if not d["calibration"][name]["threshold_sufficient"]] for name in new["calibration"]},
            paired_bpb_delta_2gb_minus_1gb=paired(old, new),
            checkpoint_sha256=new["checkpoint"]["weight_sha256"], training_seconds_additional_stage=record["elapsed_seconds"],
            inference_measurements=cost["measurements"], source_accounting=record["source_accounting"],
            one_gb_evaluation=str(old_files[-1]), two_gb_evaluation=str(new_files[-1]))
        endpoints[label] = new
    assert endpoints[MODELS[0]]["heldout_identity_sha256"] == endpoints[MODELS[1]]["heldout_identity_sha256"]
    result["paired_bpb_delta_41m_minus_19m"] = paired(endpoints[MODELS[0]], endpoints[MODELS[1]])
    result["caveat"] = "Single seed and two models only; no final selection, no downstream or multi-seed claim. Intervals cover heldout document sampling, not training-seed variance."
    assert not destination.exists()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps(dict(status="complete", report=str(destination), comparison=result["paired_bpb_delta_41m_minus_19m"])), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "run", "report"])
    p.add_argument("--previous", type=Path, required=True)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    previous, snapshot, output = args.previous.resolve(), args.snapshot.resolve(), args.output.resolve()
    if args.action == "prepare":
        prepare(previous, snapshot, output)
    elif args.action == "run":
        from scripts.run_entropy_research import run
        run(output, snapshot, list(MODELS), BUDGET, previous, timeout_hours=4)
        report(previous, output, args.report.resolve())
    else:
        report(previous, output, args.report.resolve())
