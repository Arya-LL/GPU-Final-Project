#!/usr/bin/bash

# Compilation script for multiheatdist2.cu
# For NVIDIA TITAN V (12GB memory per GPU)

FLAGS=(-Xptxas -v -arch=compute_70 -code=sm_70)

SRC="multiheatdist2.cu"
OUT="multiheatdist2"

echo "Compiling multiheatdist2..."
nvcc "${FLAGS[@]}" -o $OUT $SRC -lm

if [ $? -eq 0 ]; then
    echo "✓ Compilation successful!"
    echo "Executable: ./$OUT"
else
    echo "✗ Compilation failed!"
    exit 1
fi

