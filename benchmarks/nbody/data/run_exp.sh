#!/usr/bin/bash

FLAGS=(-Xptxas -v -arch=compute_70 -code=sm_70) # For cims server(cuda3)

SINGLE_SRC="../src/nbody_single_gpu.cu"
SINGLE_OUT="../src/nbody_single_gpu"

MULTI_SRC="../src/nbody_multi_gpu.cu"
MULTI_OUT="../src/nbody_multi_gpu"

NUM_BODIES=(10000 100000 1000000)
NUM_ITERS=(10 20 50)

OUTPUT_CSV="results.csv"

# Compile the programs
nvcc "${FLAGS[@]}" -o $SINGLE_OUT $SINGLE_SRC -lm || exit 1
nvcc "${FLAGS[@]}" -o $MULTI_OUT $MULTI_SRC -lm || exit 1

# Write CSV header
echo "Type,Bodies,Iters,Run,Time" > $OUTPUT_CSV

# Create timestamped log file
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="nbody_${TIMESTAMP}.log"

TIMEFORMAT="%R"


for bodies in "${NUM_BODIES[@]}"; do
    for iters in "${NUM_ITERS[@]}"; do
        for run in {1..4}; do

            if [[ $run -eq 1 || $run -eq 2 ]]; then
                # Run on GPU 0 in background
                echo "Single GPU (parallel): Bodies=$bodies, Iters=$iters, Run=$((run * 2 - 1))"
                (
                    gpu0_time=$( { time ./$SINGLE_OUT "$bodies" "$iters" 0 >> "$LOG_FILE" 2>&1; } 2>&1 )
                    echo "Single,$bodies,$iters,$((run * 2 - 1)),$gpu0_time" >> $OUTPUT_CSV
                    echo "" >> "$LOG_FILE"
                ) &
            fi
            if [[ $run -eq 1 || $run -eq 2 ]]; then
                # Run on GPU 1 in background
                echo "Single GPU (parallel): Bodies=$bodies, Iters=$iters, Run=$((run * 2))"
                (
                    gpu1_time=$( { time ./$SINGLE_OUT "$bodies" "$iters" 1 >> "$LOG_FILE" 2>&1; } 2>&1 )
                    echo "Single,$bodies,$iters,$((run * 2)),$gpu1_time" >> $OUTPUT_CSV
                    echo "" >> "$LOG_FILE"

                ) &
            fi

            # Wait for both to complete
            wait

            echo "Multi GPU (2 devices): Bodies=$bodies, Iters=$iters, Run=$run"
            multi_time=$( { time ./$MULTI_OUT "$bodies" "$iters" 2 >> "$LOG_FILE" 2>&1; } 2>&1 )
            echo "Multi,$bodies,$iters,$run,$multi_time" >> $OUTPUT_CSV
            echo "" >> "$LOG_FILE"

        done
    done
done

echo "Experiment completed. Results saved to $OUTPUT_CSV."
echo "Logs saved to $LOG_FILE"

