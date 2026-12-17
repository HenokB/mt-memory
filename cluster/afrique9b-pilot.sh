#!/usr/bin/env bash
#SBATCH --job-name=afrique9b-pilot
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=afrique9b-pilot-%j.log
set -euo pipefail
: "${MT_REPO:?Set repository path}"
: "${MT_PYTHON:?Set generation Python executable}"
: "${MODELS_DIR:?Set checkpoint directory}"
: "${MT_OUTPUT_ROOT:?Set a fresh absolute output directory}"
cd "$MT_REPO"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
# Batch size one keeps source-derived output budgets and padding independent of
# condition-specific batch membership. Prompts/cleaner remain upstream versions.
for model in afriqwen9b_base afriqwen9b_it_v1; do
  srun "$MT_PYTHON" replication/evaluate_medium.py generate \
    --translator "$model" --split pilot --batch-size 1 --raw-trace \
    --output-root "$MT_OUTPUT_ROOT" \
    --conditions A_zero A_clean A_flores8 B_gated C_terms_gemma31b HCM_gemma31b
done
# Pilot outputs require inspection before submitting full runs. No full-run
# dependency is automatically released by this script.
