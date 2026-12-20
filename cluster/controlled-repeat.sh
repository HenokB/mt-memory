#!/usr/bin/env bash
#SBATCH --job-name=controlled-repeat
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=controlled-repeat-%j.log
# Controlled repeat for the medium-resource extension (REVIEW.md, "Identical-prompt controls").
# Batch size 1 removes condition-dependent batch membership, padding and output budgets.
# Existing outputs are NOT touched: a fresh output root is required.
# Usage: MODELS="qwen4b_base afriqwen4b_base" SPLIT=pilot sbatch cluster/controlled-repeat.sh
set -euo pipefail
: "${MT_REPO:?Set repository path}"
: "${MT_PYTHON:?Set generation Python executable}"
: "${MODELS_DIR:?Set checkpoint directory}"
: "${MT_OUTPUT_ROOT:?Set a fresh absolute output directory}"
MODELS="${MODELS:-qwen4b_base qwen4b_it afriqwen4b_base afriqwen4b_it}"
SPLIT="${SPLIT:-pilot}"
[ ! -e "$MT_OUTPUT_ROOT" ] || { echo "Output root exists; choose a fresh one"; exit 1; }
cd "$MT_REPO"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
for model in $MODELS; do
  srun "$MT_PYTHON" replication/evaluate_medium.py generate \
    --translator "$model" --split "$SPLIT" --batch-size 1 --raw-trace \
    --output-root "$MT_OUTPUT_ROOT" \
    --conditions A_zero A_clean A_flores8 B_gated C_terms_gemma31b HCM_gemma31b
done
# Scoring (COMET/GlotLID) runs afterwards in the metrics environment:
#   score_medium.py --split $SPLIT --output-root $MT_OUTPUT_ROOT
# then: python replication/check_invariance.py --root $MT_OUTPUT_ROOT
