"""Short, isolated real-data pilots; run inside the existing CUDA environment.

prepare snapshots a bounded stream of the production English source. run wraps
the production trainer without replacing its forward/backward/optimizer paths.
All outputs are exclusive to --output; never point it at an existing run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RUNNER_SOURCE = Path(__file__).read_bytes()
sys.path.insert(0, str(ROOT))


def prepare(out: Path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import yaml
    from huggingface_hub import HfApi
    from src.data.byte_dataset import _load_hf_streaming
    from src.data.eval_split import doc_hash

    corpus = out / "corpus"
    corpus.mkdir(exist_ok=False)
    repo = "HuggingFaceFW/fineweb-edu"
    revision = HfApi().dataset_info(repo, timeout=30).sha
    stream = _load_hf_streaming(repo, None, "train", {"revision": revision})
    groups = {"train": [], "validation": []}
    seen = set()
    counts = {k: 0 for k in groups}
    for row in stream:
        text = row.get("text") or ""
        digest = doc_hash(text).hex()
        if not text or digest in seen:
            continue
        seen.add(digest)
        split = "train" if counts["train"] < 2**21 else "validation"
        groups[split].append(text)
        counts[split] += len(text.encode("utf-8"))
        if counts["validation"] >= 2**16:
            break
    manifest = {"source": repo, "revision": revision, "bytes": counts, "splits": {}}
    for split, texts in groups.items():
        path = corpus / f"{split}.parquet"
        pq.write_table(pa.table({"text": texts}), path)
        manifest["splits"][split] = {"documents": len(texts), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                      "document_hashes": [doc_hash(t).hex() for t in texts]}
    (out / "data_manifest.json").write_text(json.dumps(manifest, indent=2))
    data = dict(source=str(corpus), split="train", streaming=True, packing="document",
                eos_token_id=2, pad_token_id=3, shuffle_buffer=0, context_length=1024,
                num_workers=0, pin_memory=True, resume_mode="best_effort")
    validation = dict(enabled=True, torch_compile=False, max_batches=4, micro_batch_size=1,
                      domains={"english": dict(source=str(corpus), split="validation")})
    baseline = yaml.safe_load((ROOT / "configs/entropy_lm.yaml").read_text())
    baseline.update(seed=42, data=data, validation=validation, sampling={"enabled": False},
                    logging={"log_every_steps": 10, "throughput_window": 10, "byte_kind_metrics": True})
    baseline["optim"].update(total_steps=100, warmup_steps=10)
    baseline["speed"].update(device="cuda", micro_batch_size=1, grad_accum_steps=1,
                             cpu_prefetch_depth=0, cuda_prefetch=False, compile_mode="default")
    baseline["checkpoint"].update(dir=str(out / "entropy_base"), save_every_steps=50, keep_last_k=2)
    base_path = out / "entropy_base.yaml"
    base_path.write_text(yaml.safe_dump(baseline, sort_keys=False))
    subprocess.run([sys.executable, "scripts/make_entropy_size_configs.py", "--baseline", str(base_path),
                    "--output-dir", str(out / "entropy_configs")], check=True)
    for path in (out / "entropy_configs").glob("*.yaml"):
        cfg = yaml.safe_load(path.read_text())
        cfg["checkpoint"]["dir"] = str(out / path.stem)
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    # The production 1B architecture and compiled packed training backend remain.
    # Context/batch/budget are bounded for a short pilot, not a scaling result.
    base = yaml.safe_load((ROOT / "configs/arbor.yaml").read_text())
    base.update(seed=42, data=data, validation=validation, sampling={"enabled": True,
                "prompts": ["The most important thing"], "max_new_bytes": 32,
                "temperature": 0.8, "top_p": 0.95, "seed": 42, "use_cache": True},
                probes={"enabled": False}, logging=baseline["logging"])
    base["entropy_lm_config"] = str(out / "entropy_configs/baseline_83m.yaml")
    base["model"].update(max_bytes=1024, seq_patches=1024,
        entropy_model_ckpt=str(out / "baseline_83m/latest"))
    base["optim"].pop("total_bytes")
    base["optim"].update(total_steps=100, warmup_steps=10)
    base["speed"].update(device="cuda", micro_batch_size=1, grad_accum_steps=1,
        grad_accum_lr_scaling="none", byte_buckets=[1024], cpu_prefetch_depth=0,
        cuda_prefetch=False, entropy_prefetch_mode="synchronous")
    base["checkpoint"].update(save_every_steps=50, keep_last_k=2, async_save=False)
    import copy
    for label, overrides in {"arbor_baseline": {}, "arbor_local_bf16": {"local_bitnet": False},
                              "arbor_static": {"patching_mode": "static"}}.items():
        cfg = copy.deepcopy(base)
        cfg["run_name"] = label
        cfg["model"].update(overrides)
        cfg["checkpoint"]["dir"] = str(out / label)
        (out / f"{label}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(json.dumps(manifest | {"splits": {k: v["documents"] for k, v in manifest["splits"].items()}}, indent=2))


def run(config: Path, resume: str | None = None, record_batches: bool = False):
    import torch
    from torch.optim.optimizer import register_optimizer_step_post_hook
    import yaml
    import src.train.train as trainer

    cfg = yaml.safe_load(config.read_text())
    out = Path(cfg["checkpoint"]["dir"])
    out.mkdir(parents=True, exist_ok=True)
    if resume is None and (out / "metrics.jsonl").exists():
        raise FileExistsError(f"Refusing to restart over existing training results: {out}")
    # Append-only sidecar also survives an interrupted trainer.
    path = out / "gradient_updates.jsonl"
    if record_batches:
        import src.data.byte_dataset as byte_data
        original_loader = byte_data.build_byte_dataloader
        class RecordingLoader:
            def __init__(self, loader):
                self.loader = loader
            def __getattr__(self, name):
                return getattr(self.loader, name)
            def __iter__(self):
                for batch in self.loader:
                    record = {name: dict(shape=list(value.shape), dtype=str(value.dtype),
                                         sha256=hashlib.sha256(value.cpu().contiguous().numpy().tobytes()).hexdigest())
                              for name, value in batch.items() if isinstance(value, torch.Tensor)}
                    with (out / "batches.jsonl").open("a") as f:
                        f.write(json.dumps(record) + "\n")
                    yield batch
        def recording_loader(*args, **kwargs):
            loader = original_loader(*args, **kwargs)
            return RecordingLoader(loader) if kwargs.get("split") == "train" else loader
        byte_data.build_byte_dataloader = recording_loader
    original = trainer.scale_and_clip_grads_
    step = 0
    if resume is not None and (Path(resume) / "meta.json").is_file():
        step = json.loads((Path(resume) / "meta.json").read_text())["global_step"]
    names = {}
    original_optimizer = trainer.build_optimizer
    def capture_names(params, optim_cfg, model=None):
        if model is not None:
            names.update({id(p): name for name, p in model.named_parameters()})
        return original_optimizer(params, optim_cfg, model=model)
    trainer.build_optimizer = capture_names

    def observe(params, scale, max_norm):
        nonlocal step
        params = list(params)
        step += 1
        active = [p for p in params if p.grad is not None]
        norms = torch.stack([p.grad.detach().float().norm() for p in active]) * scale
        norm = float(norms.norm())
        named_norms = dict(zip((names.get(id(p), str(i)) for i, p in enumerate(active)), norms.cpu().tolist()))
        original(params, scale, max_norm)
        # Representative update across every parameter group, including Global
        # and Local; bounded samples avoid a duplicate full model allocation.
        tracked = [(p, p.detach().flatten()[:64].clone()) for p in params if p.grad is not None]
        # The actual update is observed by a global optimizer post-step hook.
        def after(optimizer, args, kwargs):
            changes = torch.stack([(p.detach().flatten()[:64].float() - old.float()).norm() for p, old in tracked]).cpu().tolist()
            record = dict(step=step, grad_norm=norm, finite=bool(torch.isfinite(torch.tensor(norm))),
                          learning_rates=[group["lr"] for group in optimizer.param_groups],
                          parameter_grad_norms=named_norms,
                          sampled_update_l2=sum(x*x for x in changes)**0.5,
                          sampled_parameters_changed=sum(x > 0 for x in changes),
                          peak_allocated=torch.cuda.max_memory_allocated(),
                          peak_reserved=torch.cuda.max_memory_reserved())
            with path.open("a") as f:
                f.write(json.dumps(record) + "\n")
            handle.remove()
        handle = register_optimizer_step_post_hook(after)

    trainer.scale_and_clip_grads_ = observe
    started = time.time()
    manifest = dict(command=sys.argv, config=str(config), resume=resume, git_sha=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(), torch=torch.__version__,
        gpu=torch.cuda.get_device_name(), started=started,
        cuda=torch.version.cuda, deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        record_batches=record_batches,
        script_sha256=hashlib.sha256(RUNNER_SOURCE).hexdigest(),
        config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
        python_prefix=sys.prefix, python_base_prefix=sys.base_prefix,
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in [ROOT / "src/train/train.py", ROOT / "src/model/arbor.py", ROOT / "src/train/optim.py",
                                 ROOT / "src/data/byte_dataset.py"]})
    manifest_path = out / ("pilot_manifest.json" if resume is None else f"resume_{int(started)}.json")
    source_path = out / ("runner_source.py" if resume is None else f"resume_source_{int(started)}.py")
    with source_path.open("xb") as f:
        f.write(RUNNER_SOURCE)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    sys.argv = ["src.train.train", "--config", str(config)]
    if resume is not None:
        sys.argv += ["--resume", resume]
    try:
        code = trainer.main()
        manifest["exit_code"] = code
    except BaseException as exc:
        manifest["error"] = repr(exc)
        raise
    finally:
        manifest["elapsed_seconds"] = time.time() - started
        manifest_path.write_text(json.dumps(manifest, indent=2))


def evaluate(checkpoint: Path, output: Path):
    """Strict checkpoint restore, held-out intervention, and real generation."""
    import types
    import torch
    import yaml
    import pyarrow.parquet as pq
    from src.infer.generate import load_inference_model, generate_text
    from src.eval.metrics import byte_metrics
    from src.data.byte_dataset import build_byte_dataloader
    from src.data.patch_packer import PatchPacker
    from src.train.train import evaluate_validation
    from src.checkpoint_paths import resolve_checkpoint_reference

    checkpoint = resolve_checkpoint_reference(checkpoint)
    cfg = yaml.safe_load((checkpoint / "config.yaml").read_text())
    dtype = torch.float32 if cfg["speed"].get("param_dtype") == "fp32" else torch.bfloat16
    model = load_inference_model(checkpoint, cfg, torch.device("cuda"), dtype=dtype)
    source = cfg["data"].get("source")
    if source is None:
        source = next(s["path"] for s in cfg["data"]["sources"] if s["id"] == "fineweb_edu_en")
    texts = pq.read_table(Path(source) / "validation.parquet")["text"].to_pylist()
    result = {"checkpoint": str(checkpoint.resolve()), "restored_strict": True, "isolated_document_metrics": {}}
    arbor = cfg["model"].get("arch", "arbor") == "arbor"
    loaders = {}
    for domain, spec in cfg["validation"]["domains"].items():
        data = dict(spec)
        for key in ["context_length", "packing", "byte_offset", "eos_token_id", "pad_token_id"]:
            if key in cfg["data"]:
                data.setdefault(key, cfg["data"][key])
        data.update(num_workers=0, shuffle_buffer=0, micro_batch_size=cfg["validation"]["micro_batch_size"],
                    seed=cfg["seed"]+10000, contiguous=arbor, pin_memory=True)
        loaders[domain] = build_byte_dataloader(data, split="validation")
    def packer():
        return PatchPacker(model.cfg, model.entropy_model, chunk_len=cfg["data"]["context_length"],
            device=torch.device("cuda"), compute_dtype=torch.bfloat16, use_autocast=True,
            compile_entropy=False, byte_buckets=cfg["speed"].get("byte_buckets"))
    restored = evaluate_validation(model, loaders, torch.device("cuda"), torch.bfloat16, True,
        cfg["validation"]["max_batches"], packer_factory=packer if arbor else None)
    saved = json.loads((checkpoint / "meta.json").read_text())["extra"]["validation"]
    if saved["mean_raw_byte_count"] != restored["mean_raw_byte_count"]:
        raise RuntimeError("Restored evaluation raw target count differs from saved validation")
    result["restored_validation"] = restored
    result["restored_minus_saved_bpb"] = restored["mean_bpb"] - saved["mean_bpb"]
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        # Two independent validation documents; all treatments score identical bytes.
        ids = torch.full((2, 1024), 3, dtype=torch.long, device="cuda")
        for i, text in enumerate(texts[:2]):
            tokens = [1] + [b + 4 for b in text.encode()[:1022]] + [2]
            ids[i, :len(tokens)] = torch.tensor(tokens, device="cuda")
        x, labels = ids[:, :-1], ids[:, 1:].clone()
        labels[(labels == 3) | (labels == 1)] = -100
        normal = model(x).logits.float()
        result["isolated_document_metrics"]["normal"] = byte_metrics(normal, labels, inputs=x)
        if cfg["model"].get("arch", "arbor") == "arbor":
            original_global = model._run_global
            for mode in ["zero", "swapped_series"]:
                def changed(self, patches, attn_mask, patch_doc, mode=mode):
                    output = original_global(patches, attn_mask, patch_doc)
                    return torch.zeros_like(output) if mode == "zero" else output.flip(0)
                model._run_global = types.MethodType(changed, model)
                logits = model(x).logits.float()
                result["isolated_document_metrics"][mode] = byte_metrics(logits, labels, inputs=x)
                result["isolated_document_metrics"][mode]["logits_relative_l2"] = float((logits-normal).norm()/normal.norm())
            model._run_global = original_global
            changed_x = x.clone()
            changed_x[:, 1:512] = x.flip(0)[:, 1:512]
            altered = model(changed_x).logits.float()
            suffix_labels = labels[:, -64:]
            result["remote_prefix"] = {
                "normal_suffix": byte_metrics(normal[:, -64:], suffix_labels),
                "changed_suffix": byte_metrics(altered[:, -64:], suffix_labels),
                "probability_l1": float((normal[:, -64:].softmax(-1)-altered[:, -64:].softmax(-1)).abs().sum(-1).mean()),
                "local_attention_window": cfg["model"].get("local_attn_window"),
                "note": "All-history Local attention also sees the changed prefix; this is not a Global-only attribution."}
        generated = generate_text(model, "The most important thing", device=torch.device("cuda"),
                                  max_new_bytes=64, temperature=0.8, top_p=0.95, seed=42)
        result["generated_text"] = generated
        task_path = output.parent / "hellaswag_16.json"
        if task_path.exists():
            task = json.loads(task_path.read_text())
            scored = []
            for row in task["rows"]:
                prefix = list(row["ctx"].encode())[-511:]
                losses = []
                for ending in row["endings"]:
                    target = list((" " + ending).encode())[:511]
                    tokens = [1] + [b + 4 for b in prefix + target]
                    inputs = torch.tensor([tokens[:-1]], device="cuda")
                    targets = torch.tensor([tokens[1:]], device="cuda")
                    targets[:, :len(prefix)] = -100
                    logits = model(inputs).logits.float()
                    losses.append(float(torch.nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-100)))
                prediction = min(range(4), key=losses.__getitem__)
                scored.append(dict(ind=row.get("ind"), label=int(row["label"]), prediction=prediction, mean_byte_nll=losses))
            result["downstream"] = dict(dataset=task["dataset"], revision=task["revision"],
                split="validation", count=len(scored), scoring="mean NLL per UTF-8 completion byte; last 511 prompt bytes and first 511 ending bytes",
                accuracy=sum(r["label"] == r["prediction"] for r in scored)/len(scored),
                note="First 16 examples only; exploratory diagnostic, not a full benchmark.", rows=scored)
    with output.open("x") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


def prepare_task(out: Path):
    from huggingface_hub import HfApi
    from datasets import load_dataset
    repo = "Rowan/hellaswag"
    revision = HfApi().dataset_info(repo, timeout=30).sha
    ds = load_dataset(repo, revision=revision, split="validation", streaming=True)
    import itertools
    rows = list(itertools.islice(ds, 16))
    with (out / "hellaswag_16.json").open("x") as f:
        json.dump(dict(dataset=repo, revision=revision, rows=rows), f, indent=2)
    print(f"saved {len(rows)} HellaSwag validation examples at {revision}")


def audit_sizes(root: Path):
    import torch
    import yaml
    from safetensors.torch import load_file
    from src.model.arbor import ByteLM
    from scripts.audit_entropy_context import audit
    from src.checkpoint_paths import resolve_checkpoint_reference

    torch.set_num_threads(1)
    for label in ["entropy_83m", "small_19m", "medium_38m", "medium_41m", "large_55m"]:
        checkpoint = resolve_checkpoint_reference(root / label / "latest")
        cfg = yaml.safe_load((checkpoint / "config.yaml").read_text())
        result = {"checkpoint": str(checkpoint.resolve()), "threshold": 2.0, "precision": {}}
        for dtype in [torch.float32, torch.bfloat16]:
            with torch.device("cuda"):
                lm = ByteLM(cfg["model"])
            lm.load_state_dict(load_file(str(checkpoint / "model.safetensors")), strict=True)
            lm = lm.to(dtype=dtype).eval()
            result["precision"][str(dtype)] = audit(lm, threshold=2.0)
            del lm
        with (root / f"{label}.entropy_audit.json").open("x") as f:
            json.dump(result, f, indent=2)
        print(f"audited {label}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "prepare-task", "run", "evaluate", "audit-sizes"])
    p.add_argument("--output", type=Path, default=ROOT / "logs/research_20261204")
    p.add_argument("--config", type=Path)
    p.add_argument("--resume")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--record-batches", action="store_true")
    args = p.parse_args()
    if args.action == "prepare":
        prepare(args.output.resolve())
    elif args.action == "prepare-task":
        prepare_task(args.output.resolve())
    elif args.action == "run":
        if args.config is None:
            p.error("run requires --config")
        run(args.config.resolve(), args.resume, record_batches=args.record_batches)
    elif args.action == "audit-sizes":
        audit_sizes(args.output.resolve())
    else:
        evaluate(args.checkpoint.resolve(), args.output.resolve())
