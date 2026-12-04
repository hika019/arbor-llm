"""Select a non-83M pilot by measured validation BPB, never patch uniformity."""
import copy
import json
from pathlib import Path

import yaml

root = Path("/workspace/logs/research_mixture_20261204")
measured = []
for label in ["small_19m", "medium_38m", "medium_41m", "large_55m"]:
    path = root / label / "latest/meta.json"
    if path.is_file():
        meta = json.loads(path.read_text())
        if meta["global_step"] == 100:
            measured.append((meta["extra"]["validation"]["mean_bpb"], label))
if not measured:
    raise RuntimeError("No measured 100-step candidates; refusing arbitrary selection")
bpb, selected = min(measured)
cfg = copy.deepcopy(yaml.safe_load((root / "arbor_baseline.yaml").read_text()))
cfg["run_name"] = "arbor_entropy_candidate"
cfg["entropy_lm_config"] = str(root / "entropy_configs" / f"{selected}.yaml")
cfg["model"]["entropy_model_ckpt"] = str(root / selected / "latest")
cfg["checkpoint"]["dir"] = str(root / "arbor_entropy_candidate")
with (root / "arbor_entropy_candidate.yaml").open("x") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
with (root / "entropy_selection.json").open("x") as f:
    json.dump(dict(selected=selected, validation_bpb=bpb, candidates=measured,
        criterion="minimum measured validation BPB among non-83M pilots; patch count/length not used",
        limitation="Validation used for selection; this is exploratory, not an independent final test."), f, indent=2)
print(selected, bpb)
