"""Run the GPU review checks and benchmarks in an existing CUDA environment.

No package replacement is performed. --install-toolchain is for a disposable
Debian container only; it installs host compilers for the existing CUDA toolkit.
"""
import argparse
import hashlib
import json
import os
import platform
import runpy
import shutil
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--install-toolchain", action="store_true")
    parser.add_argument("--phase", choices=("all", "benchmarks", "compiled", "prefill", "tests"), default="all")
    parser.add_argument("--isolated-cuda13", action="store_true",
                        help="Use isolated NVVM13.0 when an existing nvcc13.0/NVVM13.4 mix cannot build")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    sys.path.insert(0, str(root))
    args.results.mkdir(parents=True, exist_ok=True)
    if args.install_toolchain and not shutil.which("g++"):
        print("Installing compilers in the disposable container", flush=True)
        subprocess.run(["apt-get", "update", "-qq"], check=True)
        subprocess.run(["apt-get", "install", "-y", "--no-install-recommends", "g++", "ninja-build"], check=True)
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    if args.isolated_cuda13:
        # nvcc's pip dependencies have no matching-version constraints. The
        # existing env has NVVM/CRT13.4 beside nvcc13.0, so isolate the whole
        # compiler/header stack rather than mutating the project environment.
        target = args.results / "toolkit13.0"
        overlay = target / "nvidia/cu13"
        if not (overlay / ".coherent-toolkit").exists():
            subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--target", str(target),
                            "nvidia-cuda-nvcc==13.0.88", "nvidia-nvvm==13.0.88",
                            "nvidia-cuda-crt==13.0.88", "nvidia-cuda-runtime==13.0.96",
                            "nvidia-cuda-cccl==13.0.85", "--index-url", "https://pypi.org/simple"], check=True)
            (overlay / ".coherent-toolkit").write_text("nvcc/nvvm/crt13.0.88 runtime13.0.96 cccl13.0.85")
        os.environ["CUDA_HOME"] = str(overlay)
        # Runtime wheels carry only the versioned library; the extension
        # linker's -lcudart additionally needs the development-name symlink.
        cudart = overlay / "lib/libcudart.so"
        if not cudart.exists():
            cudart.symlink_to("libcudart.so.13")
        print(f"Isolated toolkit: {overlay} (original environment is read-only)", flush=True)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device is required; refusing CPU fallback")
    props = torch.cuda.get_device_properties(0)
    manifest = dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                     cuda_home=os.environ.get("CUDA_HOME"), isolated_nvvm_13_0=args.isolated_cuda13,
                     gpu=props.name, capability=torch.cuda.get_device_capability(), total_vram=props.total_memory,
                     source_sha256={str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in [root / "src/model/arbor.py", root / "src/train/train.py",
                                              root / "src/data/patch_packer.py", root / "src/data/byte_dataset.py"]})
    print(json.dumps(manifest, indent=2), flush=True)
    env_name = "environment.json" if args.phase == "all" else f"environment_{args.phase}.json"
    (args.results / env_name).write_text(json.dumps(manifest, indent=2))
    jobs = [
        ("bench_cross_attention.py", ["--device", "cuda", "--dtype", "bf16", "--bytes", "8192",
                                      "--hidden", "768", "--heads", "12", "--patches", "512", "--repeats", "30"], "cross_attention_bf16.json"),
        ("bench_cross_attention.py", ["--device", "cuda", "--dtype", "fp32", "--bytes", "8192",
                                      "--hidden", "768", "--heads", "12", "--patches", "512", "--repeats", "20"], "cross_attention_fp32.json"),
        ("bench_cross_attention.py", ["--device", "cuda", "--dtype", "bf16", "--bytes", "8192",
                                      "--hidden", "768", "--heads", "12", "--patches", "512", "--repeats", "30", "--compile"], "cross_attention_compiled_bf16.json"),
        ("bench_prefill.py", ["--device", "cuda", "--dtype", "bf16", "--bytes", "256", "--repeats", "10"], "prefill_256_bf16.json"),
        ("bench_prefill.py", ["--device", "cuda", "--dtype", "bf16", "--bytes", "1024", "--repeats", "5"], "prefill_1024_bf16.json"),
    ]
    if args.phase == "tests":
        jobs = []
    elif args.phase == "compiled":
        jobs = [job for job in jobs if "compiled" in job[2]]
    elif args.phase == "prefill":
        jobs = [job for job in jobs if "prefill" in job[2]]
    for script, extra, name in jobs:
        print(f"Running {name}", flush=True)
        sys.argv = [script, *extra, "--output", str(args.results / name)]
        runpy.run_path(str(root / "scripts" / script), run_name="__main__")
    if args.phase in ("benchmarks", "compiled"):
        return
    import pytest
    print("Running GPU and related regression tests", flush=True)
    start = time.perf_counter()
    code = pytest.main([
        "tests/test_gpu_review.py", "tests/test_review_contracts.py", "tests/test_review_regressions.py",
        "tests/test_arbor.py", "tests/test_patch_packer.py", "tests/test_train.py", "tests/test_generate.py",
        "tests/test_byte_dataset.py", "tests/test_eval_split.py", "tests/test_hf_tokenizer.py", "tests/test_checkpoint.py",
        "-q", "-p", "no:cacheprovider", "--ignore=checkpoints", "--ignore=.venv", "--ignore=.venv-review",
        f"--junitxml={args.results / 'pytest.xml'}",
    ])
    (args.results / "tests.json").write_text(json.dumps(dict(exit_code=int(code), seconds=time.perf_counter() - start)))
    raise SystemExit(code)


if __name__ == "__main__":
    main()
