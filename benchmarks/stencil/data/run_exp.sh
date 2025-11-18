#!/usr/bin/bash

FLAGS=(-Xptxas -v -arch=compute_70 -code=sm_70) # For cims server(cuda3)

SINGLE_SRC="../src/heatdist.cu"
SINGLE_OUT="../src/heatdist"

MULTI_SRC="../src/multiheatdist.cu"
MULTI_OUT="../src/multiheatdist"

GRID_SIZES=(1000 5000 10000 20000 30000)
NUM_ITERS=(10 20 50 100)

OUTPUT_CSV="results.csv"

# Compile the programs
nvcc "${FLAGS[@]}" -o $SINGLE_OUT $SINGLE_SRC -lm || exit 1
nvcc "${FLAGS[@]}" -o $MULTI_OUT $MULTI_SRC -lm || exit 1

# Write CSV header
echo "Type,GridSize,Iters,Run,Time" > $OUTPUT_CSV

# Create timestamped log file
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="stencil_${TIMESTAMP}.log"

TIMEFORMAT="%R"

for grid_size in "${GRID_SIZES[@]}"; do
    for iters in "${NUM_ITERS[@]}"; do
        for run in {1..4}; do

            if [[ $run -eq 1 || $run -eq 2 ]]; then
                # Run on GPU 0 in background
                echo "Single GPU (parallel): GridSize=$grid_size, Iters=$iters, Run=$((run * 2 - 1))"
                (
                    gpu0_time=$( { time ./$SINGLE_OUT "$grid_size" "$iters" 0 0 >> "$LOG_FILE" 2>&1; } 2>&1 )
                    echo "Single,$grid_size,$iters,$((run * 2 - 1)),$gpu0_time" >> $OUTPUT_CSV
                    echo "" >> "$LOG_FILE"
                ) &
            fi
            if [[ $run -eq 1 || $run -eq 2 ]]; then
                # Run on GPU 1 in background
                echo "Single GPU (parallel): GridSize=$grid_size, Iters=$iters, Run=$((run * 2))"
                (
                    gpu1_time=$( { time ./$SINGLE_OUT "$grid_size" "$iters" 0 1 >> "$LOG_FILE" 2>&1; } 2>&1 )
                    echo "Single,$grid_size,$iters,$((run * 2)),$gpu1_time" >> $OUTPUT_CSV
                    echo "" >> "$LOG_FILE"
                ) &
            fi

            # Wait for both to complete
            wait

            echo "Multi GPU (2 devices): GridSize=$grid_size, Iters=$iters, Run=$run"
            multi_time=$( { time ./$MULTI_OUT "$grid_size" "$iters" 0 2 >> "$LOG_FILE" 2>&1; } 2>&1 )
            echo "Multi,$grid_size,$iters,$run,$multi_time" >> $OUTPUT_CSV
            echo "" >> "$LOG_FILE"

        done
    done
done

echo "Experiment completed. Results saved to $OUTPUT_CSV."
echo "Logs saved to $LOG_FILE"

