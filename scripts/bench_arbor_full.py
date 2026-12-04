"""Full configured Arbor workload; random weights measure execution, never quality.

Explicit prepacked irregular starts isolate cross-attention and GPU competition.
They are synthetic benchmark inputs, not replacement entropy patching rules.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import yaml
from src.model.arbor import ArborConfig, ArborModel
from src.data.patch_packer import ByteLMStream
from src.train.train import resolve_entropy_lm_reference


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=Path('configs/arbor.yaml'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--bytes', type=int, default=8192)
    p.add_argument('--repeats', type=int, default=10)
    p.add_argument('--entropy-chunk', type=int, default=1024)
    p.add_argument('--deterministic', action='store_true',
                   help='Diagnostic deterministic reductions; not a production speed default')
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    if args.deterministic:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    cfg = resolve_entropy_lm_reference(yaml.safe_load(args.config.read_text()), args.config)
    effective = dict(cfg['model'], global_attn_impl='sdpa')
    with torch.device('cuda'):
        model = ArborModel(ArborConfig.from_dict(effective)).to(torch.bfloat16)
    # Eager STE is the existing mathematical reference, not a new architecture.
    model.train()
    lm = model.entropy_model.eval()
    for param in lm.parameters():
        param.requires_grad_(False)
    ids = torch.randint(4, 260, (1, args.bytes), device='cuda')
    count = min(model.cfg.seq_patches, args.bytes)
    # Distinct irregular positive lengths; fixed across all paired measurements.
    weights = torch.rand(count, generator=torch.Generator().manual_seed(19), dtype=torch.float64) + .1
    lengths = 1 + ((args.bytes - count) * weights / weights.sum()).long()
    lengths[-1] += args.bytes - int(lengths.sum())
    starts = torch.zeros_like(ids, dtype=torch.bool)
    starts[0, torch.cat((torch.zeros(1, dtype=torch.long), lengths.cumsum(0)[:-1])).cuda()] = True
    labels = ids.roll(-1, 1)
    results = dict(config=str(args.config), config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
                   gpu=torch.cuda.get_device_name(), torch=torch.__version__, dtype='bfloat16',
                   weights='random, fixed seed42; no trained-quality evaluation',
                   parameters=model.num_parameters(), bytes=args.bytes, processed_bytes=args.bytes,
                   valid_target_bytes=args.bytes, patches=count, batch=1,
                   patch_lengths=lengths.tolist(), global_attention='sdpa (explicit execution override)',
                   bitlinear='existing eager STE reference; no optimizer, no production compile/autotune',
                   deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                   cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
                   competition='separate host worker and CUDA stream, as in PrefetchedPacker; includes host submission contention',
                   warmups=1, repeats=args.repeats, entropy_chunk=args.entropy_chunk, measurements={})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    def save():
        args.output.write_text(json.dumps(results, indent=2))
    def main_step():
        model.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = model(ids, patch_starts=starts)
            loss = torch.nn.functional.cross_entropy(out.logits.float().flatten(0, 1), labels.flatten())
        loss.backward()
        return loss.detach()
    entropy = ByteLMStream(lm, torch.device('cuda'), torch.bfloat16, True, False)
    def sidecar():
        states = [None]
        for start in range(0, args.bytes, args.entropy_chunk):
            chunk = ids[:, start:start + args.entropy_chunk]
            _, _, states = entropy(chunk, [chunk.size(1)], states)
    side_stream = torch.cuda.Stream()
    def measure(name, fn):
        torch.cuda.synchronize()
        fn()
        torch.cuda.synchronize()
        times, events = [], []
        torch.cuda.reset_peak_memory_stats()
        for _ in range(args.repeats):
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start = time.perf_counter()
            a.record()
            fn()
            b.record()
            b.synchronize()
            times.append((time.perf_counter() - start)*1000)
            events.append(a.elapsed_time(b))
        value = dict(wall_ms=times, event_ms=events, median_wall_ms=statistics.median(times),
                     median_event_ms=statistics.median(events), peak_allocated_bytes=torch.cuda.max_memory_allocated())
        results['measurements'][name] = value
        save()
        print(name, json.dumps(value), flush=True)
    save()
    try:
        # Whole-model loss and representative cross-projection gradients,
        # separately from timed execution. No optimizer update between cases.
        model.cfg.cross_attn_impl = 'reference'
        loss_reference = main_step().float().item()
        probes = {n: p.grad.detach().float().clone() for n,p in model.named_parameters()
                  if n.startswith('encoder_cross_attn.0.') and p.grad is not None}
        loss_repeat = main_step().float().item()
        repeat_gradients = {n: dict(max_abs=float((p.grad.float()-probes[n]).abs().max()),
                                    relative_l2=float((p.grad.float()-probes[n]).norm()/probes[n].norm().clamp_min(1e-12)))
                            for n,p in model.named_parameters() if n in probes}
        model.cfg.cross_attn_impl = 'chunked'
        loss_chunked = main_step().float().item()
        results['full_model_parity'] = dict(loss_reference=loss_reference, loss_chunked=loss_chunked,
            loss_repeat_reference=loss_repeat, repeat_reference_gradients=repeat_gradients,
            gradients={n: dict(max_abs=float((p.grad.float()-probes[n]).abs().max()),
                              relative_l2=float((p.grad.float()-probes[n]).norm()/probes[n].norm().clamp_min(1e-12)))
                       for n,p in model.named_parameters() if n in probes})
        del probes
        for impl in ('reference', 'chunked'):
            model.cfg.cross_attn_impl = impl
            measure('full_forward_backward_' + impl, main_step)
        model.cfg.cross_attn_impl = 'reference'
        model.zero_grad(set_to_none=True)
        measure('entropy_alone', sidecar)
        def serial():
            sidecar()
            main_step()
        def overlap():
            side_stream.wait_stream(torch.cuda.current_stream())
            failures = []
            def worker():
                try:
                    with torch.cuda.stream(side_stream):
                        sidecar()
                except BaseException as exc:
                    failures.append(exc)
            thread = threading.Thread(target=worker)
            thread.start()
            a,b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            main_step()
            b.record()
            thread.join()
            if failures:
                raise failures[0]
            overlap_events.append((a,b))
            torch.cuda.current_stream().wait_stream(side_stream)
        measure('equal_work_serial', serial)
        overlap_events = []
        measure('equal_work_overlap', overlap)
        results['measurements']['equal_work_overlap']['main_step_event_ms'] = [a.elapsed_time(b) for a,b in overlap_events[1:]]
        results['status'] = 'measured'
    except Exception as exc:
        results['status'] = 'failed'
        results['failure'] = repr(exc)
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
