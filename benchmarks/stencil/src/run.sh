#!/usr/bin/bash

FLAGS=(-Xptxas -v -arch=compute_70 -code=sm_70) # For cims server(cuda3)

SINGLE_SRC="heatdist.cu"
SINGLE_OUT="heatdist"

MULTI_SRC="multiheatdist.cu"
MULTI_OUT="multiheatdist"

N=$1
NUM_ITERS=$2
NUM_DEVICES=$3
MODE=$4

if [ -z "$NUM_DEVICES" ]; then
	NUM_DEVICES=1
fi

if [ -z "$MODE" ]; then
	MODE=0
fi

if [ "$NUM_DEVICES" -eq 1 ]; then
	nvcc "${FLAGS[@]}" -o $SINGLE_OUT $SINGLE_SRC -lm || exit 1
	time ./$SINGLE_OUT "$N" "$NUM_ITERS" "$MODE"
else
	nvcc "${FLAGS[@]}" -o $MULTI_OUT $MULTI_SRC -lm || exit 1
	time ./$MULTI_OUT "$N" "$NUM_ITERS" "$MODE" "$NUM_DEVICES"
fi

