#!/usr/bin/bash

FLAGS=(-Xptxas -v -arch=compute_70 -code=sm_70) # For cims server(cuda3)

SINGLE_SRC="../src/heatdist_single_gpu.cu"
SINGLE_OUT="../src/heatdist_single_gpu"

MULTI_SRC="../src/heatdist_multi_gpu.cu"
MULTI_OUT="../src/heatdist_multi_gpu"

GRID_SIZES=(1000 5000 10000 15000 20000)
NUM_ITERS=(10 20 50 100 150)

OUTPUT_CSV="results.csv"

if [ ! -f "$SINGLE_SRC" ]; then
    echo "Error: Single-GPU source file not found: $SINGLE_SRC"
    exit 1
fi

if [ ! -f "$MULTI_SRC" ]; then
    echo "Error: Multi-GPU source file not found: $MULTI_SRC"
    exit 1
fi

# Compile the programs
echo "Compiling single-GPU version..."
nvcc "${FLAGS[@]}" -o $SINGLE_OUT $SINGLE_SRC -lm || exit 1
echo "✓ Single-GPU compilation successful"

echo "Compiling multi-GPU version..."
nvcc "${FLAGS[@]}" -o $MULTI_OUT $MULTI_SRC -lm || exit 1
echo "✓ Multi-GPU compilation successful"
echo ""

# Write CSV header
echo "Type,GridSize,Iters,Run,Time" > $OUTPUT_CSV

# Create timestamped log file
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="stencil_${TIMESTAMP}.log"

TIMEFORMAT="%R"

echo "Starting experiments..."
echo "Grid sizes: ${GRID_SIZES[@]}"
echo "Iterations: ${NUM_ITERS[@]}"
echo "Results will be saved to: $OUTPUT_CSV"
echo "Log file: $LOG_FILE"
echo ""

for grid_size in "${GRID_SIZES[@]}"; do
    for iters in "${NUM_ITERS[@]}"; do
        for run in {1..4}; do

            if [[ $run -eq 1 || $run -eq 2 ]]; then
                # Run on GPU 0 in background
                echo "Single GPU (parallel): GridSize=$grid_size, Iters=$iters, Run=$((run * 2 - 1))"
                (
                    gpu0_time=$( { time ./$SINGLE_OUT "$grid_size" "$iters" 0 0 >> "$LOG_FILE" 2>&1; } 2>&1 )
                    if [ $? -eq 0 ] && [ -n "$gpu0_time" ]; then
                        echo "Single,$grid_size,$iters,$((run * 2 - 1)),$gpu0_time" >> $OUTPUT_CSV
                    else
                        echo "ERROR: Single GPU 0 run failed for GridSize=$grid_size, Iters=$iters, Run=$((run * 2 - 1))" >> "$LOG_FILE"
                        echo "Single,$grid_size,$iters,$((run * 2 - 1)),FAILED" >> $OUTPUT_CSV
                    fi
                    echo "" >> "$LOG_FILE"
                ) &
            fi
            if [[ $run -eq 1 || $run -eq 2 ]]; then
                # Run on GPU 1 in background
                echo "Single GPU (parallel): GridSize=$grid_size, Iters=$iters, Run=$((run * 2))"
                (
                    gpu1_time=$( { time ./$SINGLE_OUT "$grid_size" "$iters" 0 1 >> "$LOG_FILE" 2>&1; } 2>&1 )
                    if [ $? -eq 0 ] && [ -n "$gpu1_time" ]; then
                        echo "Single,$grid_size,$iters,$((run * 2)),$gpu1_time" >> $OUTPUT_CSV
                    else
                        echo "ERROR: Single GPU 1 run failed for GridSize=$grid_size, Iters=$iters, Run=$((run * 2))" >> "$LOG_FILE"
                        echo "Single,$grid_size,$iters,$((run * 2)),FAILED" >> $OUTPUT_CSV
                    fi
                    echo "" >> "$LOG_FILE"
                ) &
            fi

            # Wait for both to complete
            wait
            sleep 2

            echo "Multi GPU (2 devices): GridSize=$grid_size, Iters=$iters, Run=$run"
            multi_time=$( { time ./$MULTI_OUT "$grid_size" "$iters" 0 2 >> "$LOG_FILE" 2>&1; } 2>&1 )
            if [ $? -eq 0 ] && [ -n "$multi_time" ]; then
                echo "Multi,$grid_size,$iters,$run,$multi_time" >> $OUTPUT_CSV
            else
                echo "ERROR: Multi-GPU run failed for GridSize=$grid_size, Iters=$iters, Run=$run" >> "$LOG_FILE"
                echo "Multi,$grid_size,$iters,$run,FAILED" >> $OUTPUT_CSV
            fi
            echo "" >> "$LOG_FILE"

        done
    done
done

echo "Experiment completed. Results saved to $OUTPUT_CSV."
echo "Logs saved to $LOG_FILE"

