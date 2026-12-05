"""Provisional Phase 2 shortlist from completed validation curves and measured cost.

This is not final model selection. Test results and patch-length targets are
never inputs. Preserve quality, recent improvement and measured cost tradeoffs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.make_entropy_size_configs import SIZES
from src.eval.entropy_research import paired_document_bpb_ci, EVALUATION_VERSION


def shortlist(records):
    if len(records) < 2:
        raise ValueError("Need at least two candidates")
    front = [r for r in records if not any(
        other["bpb"] <= r["bpb"] and other["decode_ms"] <= r["decode_ms"] and
        (other["bpb"] < r["bpb"] or other["decode_ms"] < r["decode_ms"])
        for other in records)]
    quality = min(records, key=lambda r: r["bpb"])
    growth = max(records, key=lambda r: r["tail_bpb_improvement"])
    calibration_ready = [r for r in front if r.get("calibration_targets_met", False)]
    cost = min(calibration_ready or front, key=lambda r: (r["decode_ms"], r["bpb"]))
    chosen, reasons = [], {}
    for record, reason in ((quality, "lowest held-out raw-byte BPB"),
                           (growth, "largest observed 500MB-to-1GB BPB improvement"),
                           (cost, "lowest measured decode cost on the Pareto front, preferring candidates meeting provisional calibration targets")):
        label = record["model"]
        reasons.setdefault(label, []).append(reason)
        if label not in chosen:
            chosen.append(label)
    if len(chosen) < 2:
        alternative = min((r for r in records if r["model"] not in chosen), key=lambda r: r["bpb"])
        chosen.append(alternative["model"])
        reasons[alternative["model"]] = ["second quality candidate retained for further learning"]
    return dict(selected=chosen, reasons=reasons, pareto_front=[r["model"] for r in front],
                decision="provisional extra-learning shortlist; no final model or boundary ground truth selected")


def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    candidates, endpoints = [], {}
    common_data_hash = None
    for label in SIZES:
        folder = args.runs / "runs" / label
        curves = []
        for path in folder.glob("step_*.validation.v2.json"):
            evaluation = json.loads(path.read_text())
            if evaluation.get("evaluation_version") != EVALUATION_VERSION:
                raise ValueError("Selection requires the common v2 evaluation protocol")
            if evaluation.get("status") != "complete" or evaluation.get("split") != "validation":
                raise ValueError(f"Selection requires complete validation, never test: {path}")
            fingerprint = evaluation["heldout_identity_sha256"]
            if common_data_hash is None:
                common_data_hash = fingerprint
            if fingerprint != common_data_hash:
                raise ValueError("Candidate evaluation data differs")
            count = evaluation["checkpoint"]["metadata"]["extra"]["consumed_raw_byte_targets"]
            curves.append((count, evaluation))
        curves.sort(key=lambda pair: pair[0])
        if not curves or curves[-1][0] < 1_000_000_000:
            raise ValueError(f"Incomplete 1GB Phase 1: {label}")
        earlier = min(curves, key=lambda pair: abs(pair[0]-500_000_000))
        endpoint = curves[-1][1]
        endpoints[label] = endpoint
        cost = json.loads((folder / "inference_cost.json").read_text())
        calibration = endpoint["calibration"]["patching"]
        domain_ece_max = max(d["calibration"]["patching"]["ece_h"] for d in endpoint["domains"].values())
        # Require matched-support calibration as well as the legacy patching diagnostic.
        calibration_ready = all(
            values["ece_h"] <= .1 and values["threshold_sufficient"]
            and values["threshold_ece_h"] is not None and values["threshold_ece_h"] <= .1
            and max(d["calibration"][name]["ece_h"] for d in endpoint["domains"].values()) <= .2
            for name, values in endpoint["calibration"].items())
        candidates.append(dict(model=label, raw_targets=curves[-1][0],
            bpb=endpoint["aggregate"]["raw_byte_bpb"], parameters=cost["parameters"],
            ece_h=calibration["ece_h"], threshold_ece_h=calibration["threshold_ece_h"],
            threshold_sufficient=calibration["threshold_sufficient"], major_domain_ece_max=domain_ece_max,
            calibration_targets_met=calibration_ready,
            calibration=endpoint["calibration"], evaluation_version=EVALUATION_VERSION,
            decode_ms=cost["measurements"]["incremental_decode"]["mean_wall_ms"],
            tail_bpb_improvement=earlier[1]["aggregate"]["raw_byte_bpb"]-endpoint["aggregate"]["raw_byte_bpb"],
            learning_curve=[dict(raw_targets=n, bpb=e["aggregate"]["raw_byte_bpb"]) for n, e in curves]))
    decision = shortlist(candidates)
    reference = min(candidates, key=lambda r: r["bpb"])["model"]
    def paired_docs(evaluation):
        return {(domain, d["sha256"]): d for domain, result in evaluation["domains"].items()
                for d in result["documents"] if d["raw_count"] > 0}
    ref = paired_docs(endpoints[reference])
    for record in candidates:
        docs = paired_docs(endpoints[record["model"]])
        if ref.keys() != docs.keys() or any(ref[k]["raw_count"] != docs[k]["raw_count"] for k in ref):
            raise ValueError("Paired document identity or target counts differ")
        record["paired_bpb_delta_vs_best95"] = paired_document_bpb_ci(
            [ref[k]["nll"] for k in ref], [docs[k]["nll"] for k in ref], [ref[k]["raw_count"] for k in ref])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(decision | dict(candidates=candidates,
        heldout_identity_sha256=common_data_hash, reference=reference,
        next_stage_raw_targets=[3_000_000_000, 6_000_000_000, 13_107_200_000],
        caveat="Single seed Phase 1; shortlist is a predeclared engineering heuristic. Final selection requires calibration, convergence, three seeds and Arbor downstream noninferiority."), indent=2)+"\n")
    print(json.dumps(decision), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args())
