#!/usr/bin/env bash
# env.sh から読み込む toolchain + inductor 設定。
# 単体では source しない。呼び出し側が ARBOR_PY_INCLUDE (Python.h のあるディレクトリ)
# を設定してから source する。
_ENVC_PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
_ENVC_MAMBA_ENV="${HOME}/.mamba/envs/arbor-build"
# 第1引数は呼び出し側が選んだPython。PATH変更前に確定する。
_ENVC_PYTHON="${1:-$(command -v python || command -v python3)}"

# pip版CUDA Toolkitは通常の /usr/local/cuda に無いため明示的に検出する。
# resolve()で.venvがシンボリックリンクの場合も実体のパスを使用する。
if [[ -z "${CUDA_HOME:-}" && -n "${_ENVC_PYTHON}" ]]; then
  _ENVC_CUDA_HOME="$("${_ENVC_PYTHON}" -c \
    'import pathlib, sysconfig; print((pathlib.Path(sysconfig.get_path("purelib")) / "nvidia/cu13").resolve())' \
    2>/dev/null)"
  if [[ -x "${_ENVC_CUDA_HOME}/bin/nvcc" ]]; then
    export CUDA_HOME="${_ENVC_CUDA_HOME}"
  fi
fi
if [[ -n "${CUDA_HOME:-}" && -x "${CUDA_HOME}/bin/nvcc" ]]; then
  export PATH="${CUDA_HOME}/bin:${PATH}"
fi

if [[ -d "${_ENVC_MAMBA_ENV}/bin" ]]; then
  # micromamba の gcc/g++ を通す。これが無いと inductor はエラーを出さずに
  # eager へフォールバックし、BitNet では step が ~12 倍になる。
  export PATH="${_ENVC_MAMBA_ENV}/bin:${PATH}"
  export CC="${_ENVC_MAMBA_ENV}/bin/gcc"
  export CXX="${_ENVC_MAMBA_ENV}/bin/g++"
  # Python.h を triton/JIT が探せるよう include path を補う。multiarch ヘッダを
  # 相対 include するケースがあるため /usr/include も必要 (無いと新しい compile
  # グラフ形状が出る度に triton launcher のビルドが失敗する)。
  export C_INCLUDE_PATH="${ARBOR_PY_INCLUDE:-}:/usr/include:${C_INCLUDE_PATH:-}"
  export CPLUS_INCLUDE_PATH="${ARBOR_PY_INCLUDE:-}:/usr/include:${CPLUS_INCLUDE_PATH:-}"
fi

# CUDA caching allocator を expandable segments 化し VRAM 断片化を抑止.
# CUDA 初期化前 = torch import 前に効かせる必要があるので shell 側で設定.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# 1B モデルの初回 compile は host RAM の peak が大きいため WSL 既定では控えめに。
# 潤沢な RAM の環境では source 前に上書きしてよい。
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-6}"
export TORCHINDUCTOR_FX_GRAPH_CACHE="${TORCHINDUCTOR_FX_GRAPH_CACHE:-1}"
export ARBOR_ARROW_THREADS="${ARBOR_ARROW_THREADS:-8}"
export PYTHONPATH="${_ENVC_PROJECT_DIR}:${PYTHONPATH:-}"
# stdout をファイルにリダイレクトする本番 run 向け: block buffering だと print が
# 溜まるまでログに出ず監視しづらいので常に unbuffered にする。
export PYTHONUNBUFFERED=1

unset _ENVC_PROJECT_DIR _ENVC_MAMBA_ENV _ENVC_PYTHON _ENVC_CUDA_HOME
