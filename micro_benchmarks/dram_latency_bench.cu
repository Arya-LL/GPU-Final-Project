#include <stdio.h>
#include <cuda.h>

// DRAM latency
//

__global__ void latency_kernel(float *a, int iters) {
    int idx = threadIdx.x;
    float x = 0;
    for (int i = 0; i < iters; i++) {
        x = a[(int)x];  // dependent load = true latency
    }
    a[idx] = x;
}

int main() {
    const int N = 4096;
    float *d_a;
    cudaMalloc(&d_a, N * sizeof(float));
    cudaMemset(d_a, 0, N * sizeof(float));

    int iters = 1000000;

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    latency_kernel<<<1, 1>>>(d_a, iters);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);

    double ns = (ms * 1e6) / iters;

    printf("DRAM latency ≈ %.2f ns\n", ns);

    cudaFree(d_a);
    return 0;
}

