#!/usr/bin/env bash
# Reuse existing dependencies from a dedicated venv; do not replace packages.
set -euo pipefail
cd /workspace
export PATH="/workspace/logs/research_20261204/venv/bin:/workspace/.python/py313/bin:$PATH"
export PYTHONUNBUFFERED=1
export PYTHONPATH=/workspace
export HF_HOME=/workspace/logs/research_20261204/hf
export TORCHINDUCTOR_CACHE_DIR=/workspace/logs/research_20261204/inductor
export TRITON_CACHE_DIR=/workspace/logs/research_20261204/triton
export TORCHINDUCTOR_COMPILE_THREADS=2
export ARBOR_TORCH_EXTENSIONS_DIR=/workspace/logs/research_20261204/extensions
export XDG_CACHE_HOME=/workspace/logs/research_20261204/cache
# The shared checkout uses Windows CRLF conversion. Normalize for Git's
# read-only status reporting inside Linux; do not modify repository config.
export GIT_CONFIG_COUNT=1
export GIT_CONFIG_KEY_0=core.autocrlf
export GIT_CONFIG_VALUE_0=true
exec /workspace/logs/research_20261204/venv/bin/python scripts/run_research_pilot.py "$@"
