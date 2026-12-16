#!/usr/bin/env bash
#SBATCH --job-name=term-compiler
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=term-compiler-%j.log
set -euo pipefail
: "${MT_REPO:?Set repository path}"
: "${MT_VENV:?Set Python environment path}"
: "${MODELS_DIR:?Directory containing Gemma-4-31B-it}"
: "${MT_COMPILE_OUTPUT:?Prepared compiler input directory}"
cd "$MT_REPO"
source "$MT_VENV/bin/activate"
# Login and compute nodes may have different /usr/bin/python3 versions.
# Use a portable managed Python matching the installed package ABI when supplied.
MT_PYTHON=${MT_PYTHON:-$MT_VENV/bin/python}
if [[ -n "${MT_SITE_PACKAGES:-}" ]]; then
  export PYTHONPATH="$MT_SITE_PACKAGES${PYTHONPATH:+:$PYTHONPATH}"
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
# A 31B BF16 checkpoint needs ~62 GB for weights alone plus activation/KV overhead.
# Request a suitably large GPU using your cluster's supported resource constraint.
nvidia-smi
srun "$MT_PYTHON" replication/compile_medium.py --output "$MT_COMPILE_OUTPUT" --compiler gemma31b --batch-size 16
