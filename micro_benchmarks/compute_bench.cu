#include <stdio.h>
#include <cuda.h>

// Computes computation latency
// Fused Multiply Add (FMA)
__global__ void compute_kernel(float *a) {
    float x = 1.0f;
    #pragma unroll 100
    for (int i = 0; i < 100000; i++) {
        // 2 FLOPs per iteration (FMA = multiply + add)
        x = x * 1.000001f + 0.000001f;
    }
    a[threadIdx.x] = x;
}

int main() {
    float *d_a;
    cudaMalloc(&d_a, 1024 * sizeof(float));

    // Warmup
    compute_kernel<<<1, 1024>>>(d_a);

    // Timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    compute_kernel<<<1, 1024>>>(d_a);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);

    long long flops = 1024LL * 100000LL * 2LL; // threads * loop * 2 FLOPs
    double gflops = (double)flops / (ms * 1e6);

    printf("Compute kernel time: %.6f ms\n", ms);
    printf("Measured throughput: %.2f GFLOP/s\n", gflops);

    cudaFree(d_a);
    return 0;
}

