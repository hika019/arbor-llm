"""Snapshot bounded, disjoint documents from every production Arbor source.

This is a short-pilot subset, not a substitute for the full training corpus.
Original byte weights and text filters are retained; revisions/hashes recorded.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import pyarrow as pa
    import pyarrow.parquet as pq
    import yaml
    from huggingface_hub import HfApi
    from src.data.byte_dataset import _load_hf_streaming
    from src.data.eval_split import doc_hash
    from src.data.text_filter import evaluate_text_filter, resolve_text_filter_config

    output = ROOT / "logs/research_mixture_20261204"
    output.mkdir(exist_ok=False)
    production = yaml.safe_load((ROOT / "configs/arbor.yaml").read_text())
    manifest = dict(source_config="configs/arbor.yaml", sources=[], blocked=[])
    sources, domains = [], {}
    seen = set()
    for source in production["data"]["sources"]:
        label = source["id"]
        print(f"Preparing {label}", flush=True)
        try:
            revision = HfApi().dataset_info(source["path"], timeout=30).sha
            spec = source | {"revision": revision}
            ds = _load_hf_streaming(source["path"], source.get("name"), "train", spec)
            filtered = resolve_text_filter_config(source.get("text_filter"))
            texts = {"train": [], "validation": []}
            sizes = {k: 0 for k in texts}
            rejected = 0
            for i, row in enumerate(ds):
                text = row.get(source.get("text_column", "text")) or ""
                if not text or doc_hash(text) in seen:
                    continue
                decision = evaluate_text_filter(text, filtered)
                if not decision.accepted:
                    rejected += 1
                    if i > 10000:
                        raise RuntimeError("More than 10000 rows without a sufficient accepted subset")
                    continue
                seen.add(doc_hash(text))
                split = "train" if sizes["train"] < 262144 else "validation"
                texts[split].append(text)
                sizes[split] += len(text.encode())
                if sizes["validation"] >= 32768:
                    break
            if min(sizes.values()) < 1024:
                raise RuntimeError(f"Insufficient source bytes: {sizes}")
            folder = output / label
            folder.mkdir()
            files = {}
            for split, rows in texts.items():
                path = folder / f"{split}.parquet"
                pq.write_table(pa.table({"text": rows}), path)
                files[split] = dict(documents=len(rows), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                   document_hashes=[doc_hash(t).hex() for t in rows])
            manifest["sources"].append(dict(original=source, revision=revision, bytes=sizes,
                                             rejected_documents=rejected, files=files))
            sources.append(dict(id=label, path=str(folder), weight_bytes=source["weight_bytes"]))
            domains[label] = dict(source=str(folder), split="validation")
            print(f"{label}: {sizes}, revision={revision}", flush=True)
        except Exception as exc:
            manifest["blocked"].append(dict(id=label, error=repr(exc)))
            print(f"Blocked {label}: {exc}", flush=True)
        (output / "data_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    if manifest["blocked"]:
        raise RuntimeError("Incomplete production mixture: see data_manifest.json; do not silently renormalize")
    reference = ROOT / "logs/research_20261204"
    entropy = yaml.safe_load((reference / "entropy_configs/baseline_83m.yaml").read_text())
    data = copy.deepcopy(entropy["data"])
    data.pop("source")
    data["sources"] = sources
    val = entropy["validation"] | {"domains": domains}
    entropy.update(data=data, validation=val)
    entropy["checkpoint"]["dir"] = str(output / "entropy_83m")
    (output / "entropy_83m.yaml").write_text(yaml.safe_dump(entropy, sort_keys=False))
    for label in ["arbor_baseline", "arbor_local_bf16", "arbor_static"]:
        cfg = yaml.safe_load((reference / f"{label}.yaml").read_text())
        cfg.update(data=copy.deepcopy(data), validation=val, entropy_lm_config=str(output / "entropy_83m.yaml"))
        cfg["model"]["entropy_model_ckpt"] = str(output / "entropy_83m/latest")
        cfg["checkpoint"]["dir"] = str(output / label)
        (output / f"{label}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    # As in src.train.train: all outputs are synchronously closed above. An
    # abandoned remote parquet stream can otherwise block interpreter teardown.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
