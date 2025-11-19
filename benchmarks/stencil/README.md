# 2D Heat Distribution Stencil Benchmark

## Overview

This benchmark implements a **2D Heat Distribution** solver using the **Jacobi iteration method** (stencil computation) on CUDA GPUs. The problem simulates heat diffusion across a 2D grid, where each point's temperature is updated based on the average of its four neighbors (up, down, left, right).

## Problem Description

### Mathematical Formulation

The benchmark solves the 2D heat equation using iterative Jacobi method:

```
u_new[i,j] = (u[i-1,j] + u[i+1,j] + u[i,j-1] + u[i,j+1]) / 4.0
```

This is a **5-point stencil** operation where each grid point is updated as the average of its four neighbors.

### Boundary Conditions

- **Top boundary**: 120.0°C
- **Bottom boundary**: 130.0°C  
- **Left boundary**: 70.0°C
- **Right boundary**: 70.0°C
- **Interior points**: Start at 0.0°C and evolve through iterations

## Implementation

### Single-GPU Version (`heatdist_single_gpu.cu`)

- Processes the entire N×N grid on a single GPU
- Uses shared memory tiling for efficient memory access
- Implements the same stencil kernel as the multi-GPU version

**Usage:**
```bash
./heatdist_single_gpu <N> <iterations> <mode> [device_id]
```
- `N`: Grid size (N×N matrix)
- `iterations`: Number of Jacobi iterations
- `mode`: 0 = GPU only, 1 = GPU + CPU verification
- `device_id`: Optional GPU device ID (defaults to 0)

### Multi-GPU Version (`heatdist_multi_gpu.cu`)

- **Domain Decomposition**: Partitions the N×N grid by rows across multiple GPUs
- **Halo Exchange**: Each GPU exchanges boundary rows with neighboring GPUs
- **P2P Communication**: Uses peer-to-peer (device-to-device) transfers when available for faster communication
- **Fallback**: Uses host-mediated transfers when P2P is not supported

**Key Features:**
- Row-based partitioning for efficient halo exchange
- Automatic P2P detection and enablement
- Overlapped computation and communication
- Supports any number of GPUs

**Usage:**
```bash
./heatdist_multi_gpu <N> <iterations> <mode> [num_gpus]
```
- `N`: Grid size (N×N matrix)
- `iterations`: Number of Jacobi iterations
- `mode`: 0 = Multi-GPU only, 1 = Multi-GPU + CPU verification
- `num_gpus`: Optional number of GPUs (defaults to all available)

## Directory Structure

```
stencil/
├── src/
│   ├── common.h                      # Common definitions (THREADS_PER_BLOCK)
│   ├── heatdist_single_gpu.cu        # Single-GPU implementation
│   ├── heatdist_multi_gpu.cu         # Multi-GPU implementation
│   ├── heatdist_multi_gpu_bkup.cu    # Backup of multi-GPU version
│   ├── heatdist_multi_gpu_optimized.cu # Optimized multi-GPU version
│   ├── run.sh                        # Quick compile and run script
│   └── run_comparison.sh             # Comprehensive comparison script
├── data/
│   ├── run_exp.sh                    # Automated experiment runner
│   ├── run_verbose.sh                # Verbose experiment runner with summaries
│   ├── analysis.py                   # Performance analysis and visualization
│   └── results.csv                   # Experiment results (generated)
└── README.md                         # This file
```

## Compilation

### Manual Compilation

For NVIDIA TITAN V (Volta architecture):
```bash
nvcc -Xptxas -v -arch=compute_70 -code=sm_70 heatdist_single_gpu.cu -o heatdist_single_gpu -lm
nvcc -Xptxas -v -arch=compute_70 -code=sm_70 heatdist_multi_gpu.cu -o heatdist_multi_gpu -lm
```

### Using run.sh

```bash
cd src
chmod +x run.sh
./run.sh <N> <iterations> <num_gpus> [mode]
```

**Examples:**
```bash
# Single GPU, 1000×1000 grid, 100 iterations
./run.sh 1000 100 1 0

# Multi-GPU (2 GPUs), 5000×5000 grid, 100 iterations, with verification
./run.sh 5000 100 2 1
```

## Running Experiments

### Automated Experiment Suite

The `data/run_exp.sh` script runs comprehensive experiments:

```bash
cd data
chmod +x run_exp.sh
./run_exp.sh
```

**What it does:**
- Tests grid sizes: 1000, 5000, 10000, 15000, 20000
- Tests iterations: 10, 20, 50, 100, 150
- Runs single-GPU tests on GPU 0 and GPU 1 in parallel
- Runs multi-GPU tests with 2 GPUs
- Saves results to `results.csv`
- Creates timestamped log files

### Performance Analysis

After running experiments, analyze the results:

```bash
cd data
python analysis.py
```

**Output:**
- Average execution times
- Speedup calculations (Single vs Multi-GPU)
- GFLOPS performance metrics
- PDF charts:
  - `stencil_speedup_{iters}_iters.pdf` - Speedup visualization
  - `gflops_comparison_{iters}_iters.pdf` - Performance comparison

## Algorithm Details

### Stencil Computation

Each iteration updates interior points using:
```cuda
new_value = (up + down + left + right) / 4.0
```

### Multi-GPU Communication

1. **Halo Exchange**: After each iteration, GPUs exchange boundary rows
   - GPU `i` sends its bottom row → GPU `i+1`'s top halo
   - GPU `i+1` sends its top row → GPU `i`'s bottom halo

2. **P2P Transfer** (when available):
   ```cuda
   cudaMemcpyPeer(dest, dest_gpu, src, src_gpu, size)
   ```
   - Direct device-to-device transfer (fastest)

3. **Host-Mediated Transfer** (fallback):
   - Device → Host → Device (slower but works everywhere)

### Memory Layout

- **Row-major order**: `grid[i][j] = grid[i * N + j]`
- **Partitioning**: Each GPU gets a contiguous set of rows
- **Halo buffers**: Separate buffers for top and bottom boundary rows

## Performance Characteristics

### Computational Complexity
- **Operations per iteration**: O(N²)
- **Total operations**: O(N² × iterations)
- **Memory access**: 5 reads + 1 write per interior point per iteration

### Communication Overhead
- **Halo size**: N elements per GPU boundary
- **Communication frequency**: Once per iteration
- **P2P bandwidth**: ~25-50 GB/s (depending on GPU topology)
- **Host-mediated bandwidth**: ~10-15 GB/s (PCIe limited)

### Scaling Considerations
- **Strong scaling**: Fixed problem size, increasing GPUs
- **Weak scaling**: Problem size per GPU fixed, total size increases
- **Communication-to-computation ratio**: Higher for smaller grids

## Example Output

```
Multi-GPU Heat Distribution Simulation
Using 2 GPU(s) for computation
Grid size: 5000×5000
Iterations: 100
Multi-GPU version:
Using P2P (device-to-device) access between GPUs
Multi-GPU Heat Distribution
Time elapsed for 100 iterations with 5000×5000 grid on 2 GPUs: 0.234 seconds
```

## Verification

Run with mode `1` to verify correctness:
```bash
./heatdist_multi_gpu 1000 100 1 2
```

This will:
1. Run the multi-GPU version
2. Run a sequential CPU version
3. Compare results with tolerance 1e-5
4. Report verification status

## Hardware Requirements

- **Tested on**: NVIDIA TITAN V (12GB, Volta architecture)
- **CUDA**: Version 12.6+
- **Multiple GPUs**: Required for multi-GPU testing
- **P2P Support**: Recommended for optimal performance (not required)

## Notes

- The benchmark uses **mode 0** (GPU only) for performance testing
- **Mode 1** includes CPU verification but is slower
- Grid sizes up to 20000×20000 are tested (scaled for 12GB GPUs)
- The implementation follows the same naming scheme as nbody benchmark (`*_single_gpu.cu` and `*_multi_gpu.cu`)

## References

- Similar to heat distribution problems in computational fluid dynamics
- Uses Jacobi iteration method for solving partial differential equations
- Multi-GPU implementation follows domain decomposition principles

