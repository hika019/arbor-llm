#!/usr/bin/env bash
# .venv 用の環境変数. source して使う:
#   source scripts/env.sh
# 効果:
#   - .venv を有効化
#   - 既存の CUDA toolchain と inductor 設定 (env_common.sh)
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

ARBOR_PY_INCLUDE="$("${PROJECT_DIR}/.venv/bin/python" -c 'import sysconfig; print(sysconfig.get_path("include"))')"
# shellcheck source=scripts/env_common.sh
source "${PROJECT_DIR}/scripts/env_common.sh" "${PROJECT_DIR}/.venv/bin/python"

if [[ -f "${PROJECT_DIR}/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "${PROJECT_DIR}/.venv/bin/activate"
fi

echo "[env] venv 有効化済み. gcc=$(gcc --version | head -1)"
echo "[env] python=$(python -c 'import sys;print(sys.version.split()[0])' 2>/dev/null) torch=$(python -c 'import torch;print(torch.__version__)' 2>/dev/null || echo '(未導入)')"
