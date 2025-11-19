#!/usr/bin/bash

FLAGS=(-Xptxas -v -arch=compute_70 -code=sm_70)

SINGLE_SRC="heatdist_single_gpu.cu"
SINGLE_OUT="heatdist_single_gpu"

MULTI_SRC="heatdist_multi_gpu.cu"
MULTI_OUT="heatdist_multi_gpu"

GRID_SIZES=(1000 5000 10000 15000 20000)
ITERATIONS=100
NUM_GPUS=2

OUTPUT_CSV="comparison_results.csv"

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="comparison_${TIMESTAMP}.log"

echo "=============================================" | tee -a "$LOG_FILE"
echo "Single-GPU vs Multi-GPU Performance Comparison" | tee -a "$LOG_FILE"
echo "=============================================" | tee -a "$LOG_FILE"
echo "Timestamp: $(date)" | tee -a "$LOG_FILE"
echo "Hardware: 2× NVIDIA TITAN V (12GB each)" | tee -a "$LOG_FILE"
echo "Grid sizes: ${GRID_SIZES[@]}" | tee -a "$LOG_FILE"
echo "Iterations: $ITERATIONS" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

echo "[1/3] Compiling single-GPU version..." | tee -a "$LOG_FILE"
nvcc "${FLAGS[@]}" -o $SINGLE_OUT $SINGLE_SRC -lm
if [ $? -ne 0 ]; then
    echo "ERROR: Single-GPU compilation failed!" | tee -a "$LOG_FILE"
    exit 1
fi
echo "✓ Single-GPU compilation successful" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

echo "[2/3] Compiling multi-GPU version..." | tee -a "$LOG_FILE"
nvcc "${FLAGS[@]}" -o $MULTI_OUT $MULTI_SRC -lm
if [ $? -ne 0 ]; then
    echo "ERROR: Multi-GPU compilation failed!" | tee -a "$LOG_FILE"
    exit 1
fi
echo "✓ Multi-GPU compilation successful" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

echo "GridSize,Iterations,Type,Device,Time,Speedup" > $OUTPUT_CSV

echo "[3/3] Running performance comparison tests..." | tee -a "$LOG_FILE"
echo "=============================================" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

for N in "${GRID_SIZES[@]}"; do
    echo "=============================================" | tee -a "$LOG_FILE"
    echo "Testing N=${N}×${N} ($(echo "$N * $N / 1000000" | bc) million cells)" | tee -a "$LOG_FILE"
    echo "=============================================" | tee -a "$LOG_FILE"
    
    MEMORY_MB=$(echo "scale=2; $N * $N * 4 * 2 / 1024 / 1024" | bc)
    echo "Memory per GPU: ~${MEMORY_MB} MB" | tee -a "$LOG_FILE"
    echo "" | tee -a "$LOG_FILE"
    
    echo "[1/2] Single GPU..." | tee -a "$LOG_FILE"
    sleep 2
    set +e
    output=$(./$SINGLE_OUT "$N" "$ITERATIONS" 0 2>&1)
    exit_code=$?
    set -e
    
    if [ $exit_code -eq 0 ]; then
        echo "$output" >> "$LOG_FILE"
        single_time=$(echo "$output" | grep "Time taken" | awk '{print $4}')
        echo "  Time: ${single_time}s" | tee -a "$LOG_FILE"
        echo "$N,$ITERATIONS,Single,1GPU,$single_time,1.00" >> $OUTPUT_CSV
    else
        echo "  FAILED: Single GPU test crashed (exit code: $exit_code)" | tee -a "$LOG_FILE"
        echo "$output" >> "$LOG_FILE"
        echo "$N,$ITERATIONS,Single,1GPU,FAILED,N/A" >> $OUTPUT_CSV
        single_time="999999"
    fi
    
    single_time2=$single_time
    avg_single=$single_time
    
    echo "[2/2] Multi-GPU (2 devices)..." | tee -a "$LOG_FILE"
    sleep 2
    set +e
    output=$(./$MULTI_OUT "$N" "$ITERATIONS" 0 $NUM_GPUS 2>&1)
    exit_code=$?
    set -e
    
    if [ $exit_code -eq 0 ]; then
        echo "$output" >> "$LOG_FILE"
        multi_time=$(echo "$output" | grep "Multi-GPU time taken" | awk '{print $5}')
        echo "  Time: ${multi_time}s" | tee -a "$LOG_FILE"
        
        if [ "$single_time" != "999999" ] && [ "$single_time2" != "999999" ]; then
            speedup=$(echo "scale=2; $avg_single / $multi_time" | bc)
            efficiency=$(echo "scale=1; $speedup / $NUM_GPUS * 100" | bc)
        else
            speedup="N/A"
            efficiency="N/A"
        fi
        
        echo "$N,$ITERATIONS,Multi,2GPUs,$multi_time,$speedup" >> $OUTPUT_CSV
    else
        echo "  FAILED: Multi-GPU test crashed (exit code: $exit_code)" | tee -a "$LOG_FILE"
        echo "$output" >> "$LOG_FILE"
        echo "$N,$ITERATIONS,Multi,2GPUs,FAILED,N/A" >> $OUTPUT_CSV
        multi_time="FAILED"
        speedup="N/A"
        efficiency="N/A"
    fi
    
    echo "" | tee -a "$LOG_FILE"
    echo "Summary for N=${N}:" | tee -a "$LOG_FILE"
    echo "  Single GPU (avg): ${avg_single}s" | tee -a "$LOG_FILE"
    echo "  Multi-GPU (2×):   ${multi_time}s" | tee -a "$LOG_FILE"
    echo "  Speedup:          ${speedup}×" | tee -a "$LOG_FILE"
    echo "  Efficiency:       ${efficiency}%" | tee -a "$LOG_FILE"
    echo "" | tee -a "$LOG_FILE"
    echo "-------------------------------------------" | tee -a "$LOG_FILE"
    echo "" | tee -a "$LOG_FILE"
    
    sleep 3
done

echo "=============================================" | tee -a "$LOG_FILE"
echo "All tests completed!" | tee -a "$LOG_FILE"
echo "=============================================" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"
echo "Results summary:" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

printf "%-10s %-15s %-15s %-10s %-12s\n" "Grid Size" "Single GPU" "Multi-GPU" "Speedup" "Efficiency" | tee -a "$LOG_FILE"
printf "%-10s %-15s %-15s %-10s %-12s\n" "----------" "----------" "---------" "-------" "----------" | tee -a "$LOG_FILE"

for N in "${GRID_SIZES[@]}"; do
    single_avg=$(grep "^$N,.*,Single," $OUTPUT_CSV | awk -F',' '{sum+=$5; count++} END {printf "%.2f", sum/count}')
    multi=$(grep "^$N,.*,Multi," $OUTPUT_CSV | awk -F',' '{print $5}')
    speedup=$(grep "^$N,.*,Multi," $OUTPUT_CSV | awk -F',' '{print $6}')
    efficiency=$(echo "scale=1; $speedup / $NUM_GPUS * 100" | bc)
    
    printf "%-10s %-15s %-15s %-10s %-12s\n" "${N}×${N}" "${single_avg}s" "${multi}s" "${speedup}×" "${efficiency}%" | tee -a "$LOG_FILE"
done

echo "" | tee -a "$LOG_FILE"
echo "Detailed results saved to: $OUTPUT_CSV" | tee -a "$LOG_FILE"
echo "Full log saved to: $LOG_FILE" | tee -a "$LOG_FILE"
echo "=============================================" | tee -a "$LOG_FILE"

