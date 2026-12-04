"""Staged native inference: packed weights/CUDA primitives, Python model scheduler."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.infer.packed import load_packed
from src.infer.generate import generate_stream


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--prompt', required=True)
    p.add_argument('--max-new-bytes', type=int, default=200)
    p.add_argument('--temperature', type=float, default=.8)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    model = load_packed(args.model)
    for text in generate_stream(model, args.prompt, max_new_bytes=args.max_new_bytes,
                                temperature=args.temperature, seed=args.seed, top_p=1.,
                                use_cache=True, global_cache='paged', native_ssd=True,
                                sampling_backend='native', context_policy='extend'):
        print(text, end='', flush=True)
    print()


if __name__ == '__main__':
    main()
