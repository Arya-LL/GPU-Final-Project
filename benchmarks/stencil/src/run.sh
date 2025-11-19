#!/usr/bin/bash

FLAGS=(-Xptxas -v -arch=compute_70 -code=sm_70) # For cims server(cuda3)

SINGLE_SRC="heatdist_single_gpu.cu"
SINGLE_OUT="heatdist_single_gpu"

MULTI_SRC="heatdist_multi_gpu.cu"
MULTI_OUT="heatdist_multi_gpu"

N=$1
NUM_ITERS=$2
NUM_DEVICES=$3
MODE=$4

# Check for required arguments
if [ -z "$N" ] || [ -z "$NUM_ITERS" ]; then
	echo "Usage: $0 <N> <iterations> [num_devices] [mode]"
	echo "  N: Grid size (N×N matrix, e.g., 1000)"
	echo "  iterations: Number of iterations (e.g., 100 or 150)"
	echo "  num_devices: Number of GPUs (optional, default=1 for single-GPU)"
	echo "  mode: 0 = GPU only, 1 = GPU + CPU verification (optional, default=0)"
	echo ""
	echo "Examples:"
	echo "  $0 1000 100          # Single GPU, 1000×1000 grid, 100 iterations"
	echo "  $0 1000 150          # Single GPU, 1000×1000 grid, 150 iterations"
	echo "  $0 1000 100 2        # Multi-GPU (2 GPUs), mode 0"
	echo "  $0 1000 150 2 1      # Multi-GPU (2 GPUs), 150 iterations, with verification"
	exit 1
fi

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

