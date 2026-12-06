#!/usr/bin/env bash
# Run GPU notebooks one after the other on a SageMaker notebook instance (e.g. overnight),
# then stop the instance so it is not billed while idle. Files in ~/SageMaker are kept.
#
# Usage, in a terminal inside the repository, after `source activate pytorch`:
#   nohup bash sagemaker_run.sh 06_biencoder_scaled.ipynb 07_cross_encoder_rerank.ipynb > gpu.log 2>&1 &
# Progress: grep "===" gpu.log      Keep the instance running afterwards: STOP_INSTANCE=0 nohup bash ...
set -u
cd "$(dirname "$0")"

for nb in "$@"; do
  echo "=== $(date '+%F %T') start $nb"
  if ! jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 \
       --ExecutePreprocessor.kernel_name="${KERNEL:-bda}" "$nb"; then
    echo "=== $(date '+%F %T') FAILED $nb (later notebooks skipped)"
    break
  fi
  echo "=== $(date '+%F %T') done $nb"
done

META=/opt/ml/metadata/resource-metadata.json  # only exists on SageMaker notebook instances
if [[ "${STOP_INSTANCE:-1}" == 1 && -f "$META" ]]; then
  name=$(python -c "import json; print(json.load(open('$META'))['ResourceName'])")
  echo "=== $(date '+%F %T') stopping notebook instance $name"
  aws sagemaker stop-notebook-instance --notebook-instance-name "$name" \
    || echo "=== could not stop the instance automatically: stop it in the SageMaker console"
fi
