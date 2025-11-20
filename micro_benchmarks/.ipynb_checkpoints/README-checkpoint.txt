Microbenchmarks Suite
=====================

This directory contains standalone CUDA microbenchmarks used to extract
hardware-level performance parameters for our analytical GPU model.
Each benchmark isolates one component of GPU execution—compute, memory,
communication, or synchronization—and reports a measurable latency or
bandwidth value.

Compile and runv nvcc <file-name>.cu -o fileprog

1. Compute Benchmark
   Files: compute_bench.cu, compute_benchprog
   Measures: Effective FLOP/s from a tight FMA loop.
   Used for: Estimating compute throughput for kernel models.

2. DRAM Bandwidth Benchmark
   Files: dram_bw_bench.cu, dram_bw_benchprog
   Measures: Peak achievable global memory bandwidth.
   Used for: Memory-bound kernel performance modeling.

3. DRAM Latency Benchmark
   Files: dram_latency_bench.cu, dram_latency_benchprog
   Measures: Global memory latency via pointer-chasing.
   Used for: Latency-bound behavior in analytical models.

4. PCIe / Communication Benchmark
   Files: comm_bench.cu, comm_benchprog
   Measures: Host-device transfer latency and bandwidth.
   Used for: Modeling multi-GPU or CPU-GPU communication overhead.

5. Block-Level Synchronization Benchmark
   Files: sync_block_bench.cu, sync_block_benchprog
   Measures: Cost of __syncthreads() inside a block.
   Used for: Kernel internal synchronization overhead.

6. Inter-GPU Synchronization Benchmark
   Files: sync_inter_bench.cu, sync_inter_benchprog
   Measures: Cost of cudaDeviceSynchronize() and inter-GPU sync.
   Used for: Multi-GPU synchronization timing.

7. Device Info Utility
   Files: deviceinfo.cu, deviceinfo
   Prints: SM count, memory specs, clock rates, PCIe info.