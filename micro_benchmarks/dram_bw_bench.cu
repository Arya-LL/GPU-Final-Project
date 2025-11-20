#include <stdio.h>
#include <cuda.h>

// Use STREAM-like copy kernel to test bandwidth
// t = bytes_per_iter / BW

__global__ void bw_copy(float *out, float *in, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) out[idx] = in[idx];
}

int main() {
    const int N = 1 << 26; // 64M floats = 256MB
    size_t bytes = N * sizeof(float);

    float *d_in, *d_out;
    cudaMalloc(&d_in,  bytes);
    cudaMalloc(&d_out, bytes);

    cudaMemset(d_in,  1, bytes);
    cudaMemset(d_out, 0, bytes);

    dim3 block(256);
    dim3 grid( (N + block.x - 1) / block.x );

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    bw_copy<<<grid, block>>>(d_out, d_in, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);

    double bw = (double)bytes / (ms * 1e6); // GB/s

    printf("DRAM copy time: %.6f ms\n", ms);
    printf("Measured DRAM bandwidth: %.2f GB/s\n", bw);

    cudaFree(d_in);
    cudaFree(d_out);
    return 0;
}


