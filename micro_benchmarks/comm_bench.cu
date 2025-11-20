#include <stdio.h>
#include <cuda.h>

// Fixed latency for tiny transfers
// Bandwidth for large transfers

int main() {
    int dev0 = 0, dev1 = 1;
    cudaSetDevice(dev0);

    const size_t small = 4;        // 4 bytes
    const size_t big   = 1<<28;    // 256MB

    void *d0_small, *d1_small, *d0_big, *d1_big;
    cudaSetDevice(dev0); cudaMalloc(&d0_small, small); cudaMalloc(&d0_big, big);
    cudaSetDevice(dev1); cudaMalloc(&d1_small, small); cudaMalloc(&d1_big, big);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // ---- LATENCY TEST ----
    cudaEventRecord(start);
    cudaMemcpyPeerAsync(d1_small, dev1, d0_small, dev0, small);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms_small;
    cudaEventElapsedTime(&ms_small, start, stop);

    // ---- BANDWIDTH TEST ----
    cudaEventRecord(start);
    cudaMemcpyPeerAsync(d1_big, dev1, d0_big, dev0, big);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms_big;
    cudaEventElapsedTime(&ms_big, start, stop);

    double bw = (double)big / (ms_big * 1e6); // GB/s

    printf("PCIe/NVLink latency: %.3f microseconds\n", ms_small * 1000);
    printf("PCIe/NVLink bandwidth: %.2f GB/s\n", bw);

    return 0;
}

