#!/usr/bin/env bash
# Run GPU notebooks one after the other on a SageMaker notebook instance (e.g. overnight).
# If all of them succeed, the instance is stopped so it is not billed while idle (files in
# ~/SageMaker are kept). If one fails, the instance keeps running so the error can be inspected.
#
# Usage, in a terminal inside the repository, after `source activate pytorch`:
#   nohup bash sagemaker_run.sh 06_biencoder_scaled.ipynb 07_cross_encoder_rerank.ipynb > gpu.log 2>&1 &
# Progress: grep "===" gpu.log      Keep the instance running afterwards: STOP_INSTANCE=0 nohup bash ...
set -u
cd "$(dirname "$0")"
KERNEL="${KERNEL:-bda}"

# A notebook instance keeps only ~/SageMaker across stop/start: pip packages and the Jupyter
# kernel are gone after every restart, so (re)install them if needed.
if ! python -c "import torch, transformers, Stemmer, lightgbm, nbconvert, ipykernel" 2>/dev/null; then
  echo "=== $(date '+%F %T') installing requirements"
  pip install -q -r requirements.txt || { echo "=== pip install FAILED"; exit 1; }
fi
if ! jupyter kernelspec list 2>/dev/null | awk '{print $1}' | grep -qx "$KERNEL"; then
  echo "=== $(date '+%F %T') registering Jupyter kernel $KERNEL"
  python -m ipykernel install --user --name "$KERNEL" --display-name "BDA project" \
    || { echo "=== kernel registration FAILED"; exit 1; }
fi

ok=1
for nb in "$@"; do
  echo "=== $(date '+%F %T') start $nb"
  if ! jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 \
       --ExecutePreprocessor.kernel_name="$KERNEL" "$nb"; then
    echo "=== $(date '+%F %T') FAILED $nb (later notebooks skipped, instance keeps running)"
    ok=0
    break
  fi
  echo "=== $(date '+%F %T') done $nb"
done

META=/opt/ml/metadata/resource-metadata.json  # only exists on SageMaker notebook instances
if [[ "$ok" == 1 && "${STOP_INSTANCE:-1}" == 1 && -f "$META" ]]; then
  name=$(python -c "import json; print(json.load(open('$META'))['ResourceName'])")
  echo "=== $(date '+%F %T') stopping notebook instance $name"
  aws sagemaker stop-notebook-instance --notebook-instance-name "$name" \
    || echo "=== could not stop the instance automatically: stop it in the SageMaker console"
fi
