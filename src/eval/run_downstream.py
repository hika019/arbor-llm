"""下流タスク評価: checkpoint を並べて多肢選択タスクの正解率/margin を比較する.

val bpb では測れない「知識の正確さ」を測るためのエントリポイント。
モデル形状は checkpoint 同梱の config.yaml から読むので、base/CPT を同じ
コマンドで比較できる。

実行:
    source scripts/env.sh
    python -m src.eval.run_downstream \
      --ckpt checkpoints/arbor2_1b_8k_filter/latest \
      --ckpt checkpoints/arbor2_1b_8k_cpt/latest \
      --tasks jcommonsenseqa --num-fewshot 3 --limit 200
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.checkpoint_paths import resolve_checkpoint_reference  # noqa: E402
from src.eval.cloze import CLOZE_TASKS, evaluate_cloze  # noqa: E402
from src.eval.multiple_choice import evaluate_mc, selftest  # noqa: E402
from src.eval.tasks import TASKS, format_fewshot_prefix, sample_fewshot  # noqa: E402
from src.model.arbor import build_arbor, build_byte_lm  # noqa: E402


def _resolve_eval_dtype(requested: str, cfg: dict, device: torch.device) -> torch.dtype:
    name = requested.lower()
    if name == "auto":
        if device.type != "cuda":
            return torch.float32
        name = str(cfg.get("speed", {}).get("precision", "bf16")).lower()
    table = {
        "bf16": torch.bfloat16, "bfloat16": torch.bfloat16,
        "fp16": torch.float16, "float16": torch.float16,
        "fp32": torch.float32, "float32": torch.float32,
    }
    if name not in table:
        raise ValueError(f"unknown dtype: {requested!r} (choices: auto | bf16 | fp16 | fp32)")
    return table[name]


def _load_model(ckpt_dir: Path, device: torch.device, requested_dtype: str = "auto"):
    """checkpoint ディレクトリ (step_XXXX または latest symlink/pointer) からモデルを復元."""
    from safetensors.torch import load_file

    ckpt_dir = resolve_checkpoint_reference(ckpt_dir)
    cfg = yaml.safe_load((ckpt_dir / "config.yaml").read_text(encoding="utf-8"))
    meta = json.loads((ckpt_dir / "meta.json").read_text(encoding="utf-8"))
    dtype = _resolve_eval_dtype(requested_dtype, cfg, device)

    arch = cfg["model"].get("arch", "arbor")
    with torch.device(device):  # 初期値は checkpoint で上書きするので device 上で直接作る
        if arch == "byte_lm":
            model = build_byte_lm(cfg["model"])
        else:
            model = build_arbor(cfg["model"], load_entropy_weights=False)
    model = model.to(dtype=dtype)
    weights = load_file(str(ckpt_dir / "model.safetensors"), device=str(device))
    if any(k.startswith("_orig_mod.") for k in weights):
        weights = {k.removeprefix("_orig_mod."): v for k, v in weights.items()}
    model.load_state_dict(weights, strict=True)
    model.eval()
    return model, meta, int(cfg["model"].get("patch_size", 8)), dtype


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", action="append", required=True, type=Path,
                   help="checkpoint ディレクトリ。複数指定で横並び比較")
    p.add_argument("--tasks", default="jcommonsenseqa", help="カンマ区切り")
    p.add_argument("--num-fewshot", type=int, default=None,
                   help="全タスク共通で上書き。未指定ならタスク既定 (JCQA 3 / 他 0 = lm-eval 準拠)")
    p.add_argument("--limit", type=int, default=None, help="評価問題数の上限 (試走用)")
    p.add_argument("--batch-size", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", default="auto", help="auto | bf16 | fp16 | fp32")
    p.add_argument("--selftest", action="store_true",
                   help="バッチ右 pad が採点値を変えないか実測して終了")
    p.add_argument("--out", type=Path, default=None, help="結果 JSON の出力先")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    task_names = [t.strip() for t in args.tasks.split(",") if t.strip()]
    for name in task_names:
        if name not in TASKS and name not in CLOZE_TASKS:
            raise SystemExit(
                f"unknown task: {name} (available: {', '.join([*TASKS, *CLOZE_TASKS])})"
            )

    # データは checkpoint 間で共有 (同じ問題・同じ few-shot 例で比較する)
    prepared = {}
    for name in task_names:
        if name in CLOZE_TASKS:
            eval_docs = CLOZE_TASKS[name].load()
            if args.limit:
                eval_docs = eval_docs[: args.limit]
            prepared[name] = (eval_docs, None)
            print(f"[data] {name}: eval={len(eval_docs)}問 (cloze: greedy 完全一致)")
            continue
        task = TASKS[name]
        eval_docs = task.load(task.eval_split)
        k = task.num_fewshot if args.num_fewshot is None else args.num_fewshot
        shots = sample_fewshot(task.load(task.fewshot_split), k, args.seed) if k > 0 else []
        if args.limit:
            eval_docs = eval_docs[: args.limit]
        prepared[name] = (eval_docs, format_fewshot_prefix(shots))
        print(f"[data] {name}: eval={len(eval_docs)}問 fewshot={len(shots)}例")

    results: dict[str, dict] = {}
    for ckpt in args.ckpt:
        model, meta, patch_size, dtype = _load_model(ckpt, device, args.dtype)
        base_tag = f"{ckpt.parent.name}@{meta['global_step']}"
        tag = base_tag
        suffix = 2
        while tag in results:
            tag = f"{base_tag}#{suffix}"
            suffix += 1
        print(f"\n[ckpt] {tag}  ({ckpt}) dtype={dtype}")

        if args.selftest:
            mc_tasks = [name for name in task_names if name in TASKS]
            if not mc_tasks:
                raise SystemExit("--selftest requires at least one multiple-choice task")
            docs, prefix = prepared[mc_tasks[0]]
            st = selftest(model, docs[:40], prefix, device=device, dtype=dtype,
                          batch_size=args.batch_size, patch_size=patch_size)
            print(f"  順序不変性 (バッチ構成を変える)   : {st['order_gap_nats']:.2e} nats"
                  "  ← 0 なら比較が成立")
            print(f"  形状ノイズ (batch_size を +1)     : {st['shape_gap_nats']:.3f} nats"
                  f"  / margin が {st['margin_shape_noise']:+.4f} 動く")
            print(f"    margin: b={args.batch_size} → {st['margin_at_b']:+.4f} / "
                  f"b={args.batch_size + 1} → {st['margin_at_b_plus_1']:+.4f}")
            print(f"    acc   : b={args.batch_size} → {st['acc_at_b']:.3f} / "
                  f"b={args.batch_size + 1} → {st['acc_at_b_plus_1']:.3f}")
            print("  → checkpoint 間の差がこの形状ノイズより小さければ判定不能")
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
            continue

        results[tag] = {}
        for name in task_names:
            docs, prefix = prepared[name]
            if name in CLOZE_TASKS:
                m = evaluate_cloze(model, docs, device=device, dtype=dtype,
                                   batch_size=args.batch_size, patch_size=patch_size)
                results[tag][name] = m
                print(f"  {name}: acc={m['acc']:.3f} target_bpb={m['target_bpb']:.4f} (n={m['n']})")
                continue
            m = evaluate_mc(model, docs, prefix, device=device, dtype=dtype,
                            batch_size=args.batch_size, patch_size=patch_size)
            results[tag][name] = m
            print(f"  {name}: acc={m['acc']:.3f} acc_norm={m['acc_norm']:.3f} "
                  f"margin_mean={m['margin_mean']:+.4f} margin={m['margin']:+.4f} "
                  f"gold_bpb={m['gold_bpb']:.4f} (n={m['n']})")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if args.selftest:
        return 0

    if len(results) > 1:
        print("\n=== 比較 (margin_mean: 偶然=0, 正が良い / gold_bpb は低いほど良い) ===")
        for name in task_names:
            print(f"--- {name}")
            for tag, r in results.items():
                m = r[name]
                if name in CLOZE_TASKS:
                    print(f"  {tag:>28}  acc={m['acc']:.3f}  target_bpb={m['target_bpb']:.4f}")
                    continue
                print(f"  {tag:>28}  acc={m['acc']:.3f}  acc_norm={m['acc_norm']:.3f}  "
                      f"margin_mean={m['margin_mean']:+.4f}  margin={m['margin']:+.4f}  "
                      f"gold_bpb={m['gold_bpb']:.4f}")

    if args.out:
        args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[out] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
