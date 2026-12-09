export PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -n "${CONDA_EXE:-}" ]; then
    source "$(dirname "$(dirname "$CONDA_EXE")")/etc/profile.d/conda.sh"
    conda activate "${AIGI_ENV:-aigi}"
fi
export HF_HOME="${HF_HOME:-$PROJ/hf_home}"
export TORCH_HOME="${TORCH_HOME:-$PROJ/torch_home}"
export PIP_NO_CACHE_DIR=1
mkdir -p "$PROJ/logs"
cd "$PROJ"
