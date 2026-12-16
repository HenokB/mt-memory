#!/usr/bin/env bash
#SBATCH --job-name=mt-memory
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=mt-memory-%j.log
set -euo pipefail
: "${MT_REPO:?Set MT_REPO to the repository on shared storage}"
: "${MT_VENV:?Set MT_VENV to an existing Python environment}"
: "${MT_CONFIG:?Set MT_CONFIG to an absolute experiment config path}"
cd "$MT_REPO"
source "$MT_VENV/bin/activate"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
nvidia-smi
srun python -m memory_mt run "$MT_CONFIG" --shard "${SLURM_ARRAY_TASK_ID:-0}" --nshards "${MT_NSHARDS:-1}"
