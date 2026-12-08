#!/bin/bash
# Optional Fir cluster launcher: 8×1 H100, interac, 1h.
#   TRANSLATOR=qwen4b_it sbatch scripts/request_8x1_interac_1h.sh
#SBATCH --job-name=mtmem8x1
#SBATCH --account=def-davlan
#SBATCH --qos=interac
#SBATCH --array=0-7
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/henok24/mt-memory/logs/%x-%A_%a.out
#SBATCH --error=/scratch/henok24/mt-memory/logs/%x-%A_%a.err

set -euo pipefail
ROOT=/scratch/henok24/mt-memory
TRANSLATOR=${TRANSLATOR:-qwen4b_it}
CONDITIONS=${CONDITIONS:-A_flores8 C_terms_gemma31b HCM_ensemble}
DATASETS=${DATASETS:-wiki flores}
BATCH_SIZE=${BATCH_SIZE:-8}
SHARD=${SLURM_ARRAY_TASK_ID}

module --force purge
module load StdEnv/2023 python/3.12 gcc arrow/23.0.1 cuda/12.6
source /scratch/henok24/venvs/fir_tpsy_sft/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$ROOT"
mkdir -p logs

# shellcheck disable=SC2086
python -u code/hcm_run.py \
  --translator "$TRANSLATOR" --split full --datasets $DATASETS \
  --shard_idx "$SHARD" --num_shards 8 --batch_size "$BATCH_SIZE" --skip_existing \
  --conditions $CONDITIONS
