#!/usr/bin/bash

FLAGS=(-Xptxas -v -arch=compute_70 -code=sm_70) # For cims server(cuda3)

SINGLE_SRC="../src/heatdist.cu"
SINGLE_OUT="../src/heatdist"

MULTI_SRC="../src/multiheatdist.cu"
MULTI_OUT="../src/multiheatdist"

GRID_SIZES=(1000 5000 10000 20000 30000)
NUM_ITERS=(10 20 50 100 150)

OUTPUT_CSV="results.csv"

# Check if source files exist
if [ ! -f "$SINGLE_SRC" ]; then
    echo "Error: Single-GPU source file not found: $SINGLE_SRC"
    exit 1
fi

if [ ! -f "$MULTI_SRC" ]; then
    echo "Error: Multi-GPU source file not found: $MULTI_SRC"
    exit 1
fi

# Compile the programs
echo "=========================================="
echo "Compiling programs..."
echo "=========================================="
nvcc "${FLAGS[@]}" -o $SINGLE_OUT $SINGLE_SRC -lm || exit 1
echo "✓ Single-GPU compilation successful"
nvcc "${FLAGS[@]}" -o $MULTI_OUT $MULTI_SRC -lm || exit 1
echo "✓ Multi-GPU compilation successful"
echo ""

# Write CSV header
echo "Type,GridSize,Iters,Run,Time" > $OUTPUT_CSV

# Create timestamped log file
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="stencil_${TIMESTAMP}.log"

TIMEFORMAT="%R"

echo "=========================================="
echo "Starting Performance Experiments"
echo "=========================================="
echo "Grid sizes: ${GRID_SIZES[@]}"
echo "Iterations: ${NUM_ITERS[@]}"
echo "Results will be saved to: $OUTPUT_CSV"
echo "Log file: $LOG_FILE"
echo ""

# Arrays to store results for summary
declare -a summary_grids
declare -a summary_iters
declare -a summary_single_avg
declare -a summary_multi_avg
declare -a summary_speedup

summary_idx=0

for grid_size in "${GRID_SIZES[@]}"; do
    for iters in "${NUM_ITERS[@]}"; do
        echo "=========================================="
        echo "Testing: GridSize=${grid_size}×${grid_size}, Iterations=${iters}"
        echo "=========================================="
        
        single_times=()
        multi_times=()
        
        for run in {1..4}; do
            echo ""
            echo "--- Run $run ---"

            if [[ $run -eq 1 || $run -eq 2 ]]; then
                # Run on GPU 0 in background
                echo "  [Single GPU 0] Running..."
                (
                    gpu0_time=$( { time ./$SINGLE_OUT "$grid_size" "$iters" 0 0 >> "$LOG_FILE" 2>&1; } 2>&1 )
                    exit_code=$?
                    if [ $exit_code -eq 0 ] && [ -n "$gpu0_time" ]; then
                        echo "Single,$grid_size,$iters,$((run * 2 - 1)),$gpu0_time" >> $OUTPUT_CSV
                        echo "$gpu0_time" > /tmp/gpu0_time_${grid_size}_${iters}_${run}
                    else
                        echo "ERROR: Single GPU 0 run failed for GridSize=$grid_size, Iters=$iters, Run=$((run * 2 - 1))" >> "$LOG_FILE"
                        echo "Single,$grid_size,$iters,$((run * 2 - 1)),FAILED" >> $OUTPUT_CSV
                        echo "FAILED" > /tmp/gpu0_time_${grid_size}_${iters}_${run}
                    fi
                    echo "" >> "$LOG_FILE"
                ) &
                GPU0_PID=$!
            fi
            if [[ $run -eq 1 || $run -eq 2 ]]; then
                # Run on GPU 1 in background
                echo "  [Single GPU 1] Running..."
                (
                    gpu1_time=$( { time ./$SINGLE_OUT "$grid_size" "$iters" 0 1 >> "$LOG_FILE" 2>&1; } 2>&1 )
                    exit_code=$?
                    if [ $exit_code -eq 0 ] && [ -n "$gpu1_time" ]; then
                        echo "Single,$grid_size,$iters,$((run * 2)),$gpu1_time" >> $OUTPUT_CSV
                        echo "$gpu1_time" > /tmp/gpu1_time_${grid_size}_${iters}_${run}
                    else
                        echo "ERROR: Single GPU 1 run failed for GridSize=$grid_size, Iters=$iters, Run=$((run * 2))" >> "$LOG_FILE"
                        echo "Single,$grid_size,$iters,$((run * 2)),FAILED" >> $OUTPUT_CSV
                        echo "FAILED" > /tmp/gpu1_time_${grid_size}_${iters}_${run}
                    fi
                    echo "" >> "$LOG_FILE"
                ) &
                GPU1_PID=$!
            fi

            # Wait for both to complete
            wait $GPU0_PID 2>/dev/null
            wait $GPU1_PID 2>/dev/null
            
            if [[ $run -eq 1 || $run -eq 2 ]]; then
                if [ -f /tmp/gpu0_time_${grid_size}_${iters}_${run} ]; then
                    gpu0_time=$(cat /tmp/gpu0_time_${grid_size}_${iters}_${run})
                    if [ "$gpu0_time" != "FAILED" ]; then
                        single_times+=($gpu0_time)
                        echo "  [Single GPU 0] Time: ${gpu0_time}s"
                    else
                        echo "  [Single GPU 0] FAILED"
                    fi
                    rm -f /tmp/gpu0_time_${grid_size}_${iters}_${run}
                fi
                if [ -f /tmp/gpu1_time_${grid_size}_${iters}_${run} ]; then
                    gpu1_time=$(cat /tmp/gpu1_time_${grid_size}_${iters}_${run})
                    if [ "$gpu1_time" != "FAILED" ]; then
                        single_times+=($gpu1_time)
                        echo "  [Single GPU 1] Time: ${gpu1_time}s"
                    else
                        echo "  [Single GPU 1] FAILED"
                    fi
                    rm -f /tmp/gpu1_time_${grid_size}_${iters}_${run}
                fi
            fi

            echo "  [Multi GPU (2 devices)] Running..."
            multi_time=$( { time ./$MULTI_OUT "$grid_size" "$iters" 0 2 >> "$LOG_FILE" 2>&1; } 2>&1 )
            exit_code=$?
            if [ $exit_code -eq 0 ] && [ -n "$multi_time" ]; then
                echo "Multi,$grid_size,$iters,$run,$multi_time" >> $OUTPUT_CSV
                multi_times+=($multi_time)
                echo "  [Multi GPU (2 devices)] Time: ${multi_time}s"
            else
                echo "ERROR: Multi-GPU run failed for GridSize=$grid_size, Iters=$iters, Run=$run" >> "$LOG_FILE"
                echo "Multi,$grid_size,$iters,$run,FAILED" >> $OUTPUT_CSV
                echo "  [Multi GPU (2 devices)] FAILED"
            fi
            echo "" >> "$LOG_FILE"
            
            # Calculate and display speedup for this run (if we have single GPU times)
            if [ ${#single_times[@]} -gt 0 ]; then
                # Calculate average of single GPU times so far
                single_sum_temp=0
                for t in "${single_times[@]}"; do
                    single_sum_temp=$(echo "scale=4; $single_sum_temp + $t" | bc 2>/dev/null)
                done
                single_avg_temp=$(echo "scale=4; $single_sum_temp / ${#single_times[@]}" | bc 2>/dev/null)
                if [ -n "$single_avg_temp" ] && [ -n "$multi_time" ]; then
                    speedup=$(echo "scale=2; $single_avg_temp / $multi_time" | bc 2>/dev/null)
                    if [ -n "$speedup" ]; then
                        echo "  → Speedup (vs avg single): ${speedup}×"
                    fi
                fi
            fi
        done
        
        # Calculate averages for this configuration
        if [ ${#single_times[@]} -gt 0 ] && [ ${#multi_times[@]} -gt 0 ]; then
            single_sum=0
            single_count=0
            for t in "${single_times[@]}"; do
                single_sum=$(echo "scale=4; $single_sum + $t" | bc 2>/dev/null)
                single_count=$((single_count + 1))
            done
            single_avg=$(echo "scale=4; $single_sum / $single_count" | bc 2>/dev/null)
            
            multi_sum=0
            multi_count=0
            for t in "${multi_times[@]}"; do
                multi_sum=$(echo "scale=4; $multi_sum + $t" | bc 2>/dev/null)
                multi_count=$((multi_count + 1))
            done
            multi_avg=$(echo "scale=4; $multi_sum / $multi_count" | bc 2>/dev/null)
            
            if [ -n "$single_avg" ] && [ -n "$multi_avg" ]; then
                speedup_avg=$(echo "scale=2; $single_avg / $multi_avg" | bc 2>/dev/null)
                efficiency=$(echo "scale=1; $speedup_avg / 2 * 100" | bc 2>/dev/null)
                
                echo ""
                echo "  Summary for GridSize=${grid_size}×${grid_size}, Iterations=${iters}:"
                echo "  ─────────────────────────────────────────────"
                echo "  Single GPU (avg): ${single_avg}s"
                echo "  Multi-GPU (avg):  ${multi_avg}s"
                echo "  Speedup:           ${speedup_avg}×"
                echo "  Efficiency:        ${efficiency}%"
                echo ""
                
                # Store for final summary
                summary_grids[$summary_idx]=$grid_size
                summary_iters[$summary_idx]=$iters
                summary_single_avg[$summary_idx]=$single_avg
                summary_multi_avg[$summary_idx]=$multi_avg
                summary_speedup[$summary_idx]=$speedup_avg
                summary_idx=$((summary_idx + 1))
            fi
        fi
        
        echo ""
    done
done

# Print final summary table
echo ""
echo "=========================================="
echo "FINAL SUMMARY"
echo "=========================================="
printf "%-12s %-10s %-15s %-15s %-10s %-12s\n" "Grid Size" "Iters" "Single GPU" "Multi-GPU" "Speedup" "Efficiency"
printf "%-12s %-10s %-15s %-15s %-10s %-12s\n" "----------" "-----" "----------" "---------" "-------" "----------"

for i in $(seq 0 $((summary_idx - 1))); do
    efficiency_val=$(echo "scale=1; ${summary_speedup[$i]} / 2 * 100" | bc 2>/dev/null)
    printf "%-12s %-10s %-15s %-15s %-10s %-12s\n" \
        "${summary_grids[$i]}×${summary_grids[$i]}" \
        "${summary_iters[$i]}" \
        "${summary_single_avg[$i]}s" \
        "${summary_multi_avg[$i]}s" \
        "${summary_speedup[$i]}×" \
        "${efficiency_val}%"
done

echo ""
echo "=========================================="
echo "Experiment completed!"
echo "=========================================="
echo "Results saved to: $OUTPUT_CSV"
echo "Logs saved to: $LOG_FILE"
echo ""

