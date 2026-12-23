#!/bin/bash
set -e
export BACKEND=${BACKEND:-cuda}
./build/bin/mlperf_resnet50 \
    --data-dir=${BERT_DATA_DIR:-/data/bert} \
    --batch-size=${BS:-64} \
    --epochs=${EPOCHS:-3} \
    --lr=1e-4 \
    --target-accuracy=0.72
