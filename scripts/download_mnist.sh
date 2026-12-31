#!/usr/bin/env bash
# Downloads the four MNIST IDX files into dnn/data/.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${SCRIPT_DIR}/../data"
BASE_URL="https://storage.googleapis.com/cvdf-datasets/mnist"

mkdir -p "${DATA_DIR}"

files=(
  train-images-idx3-ubyte
  train-labels-idx1-ubyte
  t10k-images-idx3-ubyte
  t10k-labels-idx1-ubyte
)

for name in "${files[@]}"; do
  if [[ -f "${DATA_DIR}/${name}" ]]; then
    echo "already present: ${name}"
    continue
  fi
  echo "downloading: ${name}.gz"
  curl -fsSL --retry 3 -o "${DATA_DIR}/${name}.gz" "${BASE_URL}/${name}.gz"
  gunzip -f "${DATA_DIR}/${name}.gz"
done

echo "MNIST files are in ${DATA_DIR}"
