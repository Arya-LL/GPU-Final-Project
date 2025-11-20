// sync_inter_fixed.cu

#include <cuda_runtime.h>
#include <stdio.h>

// Meaures the time it for GPUs to finish their local work and sync on the GPU side
// t_sync,inter = GPU1 Finish + GPU2 Finish + GPU sync

__global__ void tiny_kernel() {
    __syncthreads();   // ensures the kernel truly exists
}

int main() {
    cudaSetDevice(0);
    cudaFree(0);
    cudaSetDevice(1);
    cudaFree(0);

    const int iters = 20000;

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    for (int i = 0; i < iters; ++i) {
        // GPU 0
        cudaSetDevice(0);
        tiny_kernel<<<1, 128>>>();

        // GPU 1
        cudaSetDevice(1);
        tiny_kernel<<<1, 128>>>();

        // The inter-GPU barrier (THIS is what we measure)
        cudaSetDevice(0);
        cudaDeviceSynchronize();
        cudaSetDevice(1);
        cudaDeviceSynchronize();
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);

    double t_sync_inter = (ms * 1e-3) / iters;

    printf("Total time: %.6f ms\n", ms);
    printf("t_sync_inter ≈ %.3e seconds per iter\n", t_sync_inter);

    return 0;
}

