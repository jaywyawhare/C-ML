#!/bin/bash
set -e
export BACKEND=${BACKEND:-cuda}
./build/bin/mlperf_resnet50 \
    --data-dir=${IMAGENET_DIR:-/data/imagenet} \
    --batch-size=${BS:-256} \
    --epochs=${EPOCHS:-90} \
    --lr=0.1 \
    --momentum=0.9 \
    --weight-decay=1e-4 \
    --target-accuracy=0.759
