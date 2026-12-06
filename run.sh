#!/usr/bin/env bash
# Reproduce the full pipeline: executes every notebook in order (outputs are saved in place).
# Usage:  bash run.sh
set -euo pipefail
cd "$(dirname "$0")"

for f in catalog.json train_gold.json test_queries.json category_taxonomy.txt; do
  [[ -e "${BDA_DATA_DIR:-data}/$f" ]] || { echo "missing ${BDA_DATA_DIR:-data}/$f (see data/README.md)"; exit 1; }
done

NOTEBOOKS=(
  01_data_and_validation.ipynb
  02_lexical_retrieval.ipynb
  03_training_reviews.ipynb
  04_dense_zero_shot.ipynb
  05_finetune_biencoder.ipynb   # needs a CUDA GPU (see README: SageMaker)
  06_biencoder_scaled.ipynb     # needs a CUDA GPU
  07_cross_encoder_rerank.ipynb # needs a CUDA GPU, reads the stage-1 candidates of 06
)

for nb in "${NOTEBOOKS[@]}"; do
  echo "=== running $nb"
  jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 "$nb"
done

echo "Submissions written to submissions/<experiment>/${STUDENT_ID:-2026952126}_final.csv"
