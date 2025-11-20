// sync_block_bench.cu
#include <cuda_runtime.h>
#include <stdio.h>

// Meaures the cost of _syncthreads() inside a single GPU- provides intra-block barrier latency
// NOTE: When we run kernels all threads must reach this point, and warps are stalled
//       until they all arive. 

__global__ void sync_bench_kernel(int iters) {
    // assume blockDim.x is reasonably large to mimic real usage
    for (int i = 0; i < iters; ++i) {
        __syncthreads();
    }
}

int main() {
    const int iters = 100000;
    const int blockSize = 256;
    const int gridSize = 1;   // one block is enough to measure

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    sync_bench_kernel<<<gridSize, blockSize>>>(iters);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);

    double t_sync_block = (ms * 1e-3) / iters; // seconds per __syncthreads

    printf("Total time: %f ms, t_sync_block ≈ %.3e s\n", ms, t_sync_block);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return 0;
}

