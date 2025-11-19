#!/usr/bin/bash

FLAGS=(-Xptxas -v -arch=compute_70 -code=sm_70) # For cims server(cuda3)

SINGLE_SRC="cg_single_gpu.cu"
SINGLE_OUT="cg_single_gpu"

MULTI_SRC="cg_multi_gpu.cu"
MULTI_OUT="cg_multi_gpu"

NUM_BODIES=$1
NUM_ITERS=$2
NUM_DEVICES=$3

if [ -z "$NUM_DEVICES" ]; then
	NUM_DEVICES=1
fi

if [ "$NUM_DEVICES" -eq 1 ]; then
	nvcc "${FLAGS[@]}" -o $SINGLE_OUT $SINGLE_SRC -lm || exit 1
	time ./$SINGLE_OUT "$NUM_BODIES" "$NUM_ITERS"
else
	nvcc "${FLAGS[@]}" -o $MULTI_OUT $MULTI_SRC -lm || exit 1
	time ./$MULTI_OUT "$NUM_BODIES" "$NUM_ITERS" "$NUM_DEVICES"
fi

