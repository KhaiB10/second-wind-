#!/usr/bin/env bash
# Build the benchmark and run it on every NVIDIA card in the machine, one at a time.
# usage: bench/run.sh [extra options for attn_bench, e.g. --tokens 1024]
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p build results
nvcc -O3 -std=c++14 -gencode=arch=compute_61,code=sm_61 -Wno-deprecated-declarations -o build/attn_bench attn_bench.cu
nvidia-smi --query-gpu=uuid,name,memory.used --format=csv,noheader,nounits | while IFS=, read -r uuid name used; do
  name=$(echo "$name" | xargs); used=$(echo "$used" | xargs)
  if [ "$used" -gt 1500 ]; then
    echo "SKIPPED $name: ${used} MiB already in use. A busy card gives false numbers; free it and run again."
    continue
  fi
  CUDA_VISIBLE_DEVICES="$uuid" ./build/attn_bench --json "results/$(echo "$name" | tr ' ' '-').json" "$@" </dev/null
done
