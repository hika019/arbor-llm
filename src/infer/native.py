"""Inference-only C++23/CUDA backend. No shadow or persistent dense weights.

The standalone core builds with CMake; this optional bridge supplies tensors for
reference parity tests and the staged Python/native integration.
"""
from functools import lru_cache
import os
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def backend():
    if not torch.cuda.is_available():
        raise RuntimeError("native inference requires CUDA; no implicit CPU fallback")
    from torch.utils.cpp_extension import CUDA_HOME, load
    root = Path(__file__).resolve().parents[2] / "arbor-engine"
    build = Path(os.environ.get("ARBOR_NATIVE_BUILD_DIR", root.parent / ".torch_extensions/native"))
    build.mkdir(parents=True, exist_ok=True)
    flags = []
    if CUDA_HOME:
        home = Path(CUDA_HOME)
        for lib in (home / "lib", home / "lib64"):
            files = sorted(lib.glob("libcudart.so.*"))
            if files and not (lib / "libcudart.so").exists():
                links = build / "cuda_link"
                links.mkdir(exist_ok=True)
                link = links / "libcudart.so"
                if not link.exists():
                    link.symlink_to(files[0].resolve())
                flags.append(f"-L{links}")
                break
    return load(name="arbor_native_v1", sources=[str(root / "src" / name)
                for name in ("bindings.cpp", "runtime.cpp", "kernels.cu")],
                extra_include_paths=[str(root / "include")], build_directory=str(build),
                extra_cflags=["-O3", "-std=c++23"], extra_cuda_cflags=["-O3", "-std=c++20"],
                extra_ldflags=flags)


def ssd_update(q, k, v, decay, state):
    return backend().ssd_update(q.float().contiguous(), k.float().contiguous(), v.float().contiguous(),
                                decay.float().contiguous(), state)


def sample(logits, counters, *, seed=0, temperature=1.0, allowed=None):
    x = logits.float().contiguous()
    if allowed is None:
        allowed = torch.ones_like(x, dtype=torch.bool)
    return backend().sample(x, allowed.contiguous(), counters, seed, temperature)
