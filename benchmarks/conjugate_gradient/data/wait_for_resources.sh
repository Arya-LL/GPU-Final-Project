#!/bin/bash

SCRIPT="./run_exp.sh"

echo "Waiting for GPU load to fall below 10%..."

while true; do
    UTIL=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits \
           | awk '{sum+=$1} END {print sum}')
    if [ "$UTIL" -lt 10 ]; then
        echo "GPUs appear idle. Running script..."
        bash "$SCRIPT"
        exit 0
    fi
    sleep 5
done

