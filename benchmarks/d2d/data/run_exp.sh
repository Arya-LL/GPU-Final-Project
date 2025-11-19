#!/usr/bin/bash

FLAGS=(-Xptxas -v -arch=compute_70 -code=sm_70) # For cims server(cuda3)

SINGLE_SRC="../src/d2d_single_gpu.cu"
SINGLE_OUT="../src/d2d_single_gpu"

MULTI_SRC="../src/d2d_multi_gpu.cu"
MULTI_OUT="../src/d2d_multi_gpu"

NUM_LENGTHS=(64 128 256 512 768)
NUM_ITERS=(10 20 50)

OUTPUT_CSV="results.csv"

# Compile the programs
nvcc "${FLAGS[@]}" -o $SINGLE_OUT $SINGLE_SRC -lm || exit 1
nvcc "${FLAGS[@]}" -o $MULTI_OUT $MULTI_SRC -lm || exit 1

# Write CSV header
echo "Type,Lengths,Iters,Run,Time" >$OUTPUT_CSV

# Create timestamped log file
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="cg_${TIMESTAMP}.log"

TIMEFORMAT="%R"

for lengths in "${NUM_LENGTHS[@]}"; do
	for iters in "${NUM_ITERS[@]}"; do
		for run in {1..4}; do

			if [[ $run -eq 1 || $run -eq 2 ]]; then
				# Run on GPU 0 in background
				echo "Single GPU (parallel): Lengths=$lengths, Iters=$iters, Run=$((run * 2 - 1))"
				(
					gpu0_time=$({ time ./$SINGLE_OUT "$lengths" "$iters" 2 0 >>"$LOG_FILE" 2>&1; } 2>&1)
					echo "Single,$lengths,$iters,$((run * 2 - 1)),$gpu0_time" >>$OUTPUT_CSV
					echo "" >>"$LOG_FILE"
				) &
			fi
			if [[ $run -eq 1 || $run -eq 2 ]]; then
				# Run on GPU 1 in background
				echo "Single GPU (parallel): Lengths=$lengths, Iters=$iters, Run=$((run * 2))"
				(
					gpu1_time=$({ time ./$SINGLE_OUT "$lengths" "$iters" 2 1 >>"$LOG_FILE" 2>&1; } 2>&1)
					echo "Single,$lengths,$iters,$((run * 2)),$gpu1_time" >>$OUTPUT_CSV
					echo "" >>"$LOG_FILE"

				) &
			fi

			# Wait for both to complete
			wait

			echo "Multi GPU (2 devices): Lengths=$lengths, Iters=$iters, Run=$run"
			multi_time=$({ time ./$MULTI_OUT "$lengths" "$iters" 2 >>"$LOG_FILE" 2>&1; } 2>&1)
			echo "Multi,$lengths,$iters,$run,$multi_time" >>$OUTPUT_CSV
			echo "" >>"$LOG_FILE"

		done
	done
done

echo "Experiment completed. Results saved to $OUTPUT_CSV."
echo "Logs saved to $LOG_FILE"
