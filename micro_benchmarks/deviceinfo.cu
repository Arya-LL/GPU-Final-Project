#include <stdio.h>
#include <cuda_runtime.h>

// nvcc deviceinfo.cu -o deviceinfo
// ./deviceinfo

int main() {
    cudaDeviceProp p;
    cudaGetDeviceProperties(&p, 0);

    printf("=============== CUDA DEVICE INFO (Titan V) ===============\n");

    printf("Name: %s\n", p.name);
    printf("Compute Capability:       %d.%d\n", p.major, p.minor);

    // Global Memory
    printf("Total Global Memory:      %zu MB\n",
           p.totalGlobalMem / (1024 * 1024));  // bytes → MB

    printf("Memory Clock Rate:        %d kHz\n", p.memoryClockRate);
    printf("Memory Bus Width:         %d bits\n", p.memoryBusWidth);

    // Peak DRAM Bandwidth (GB/s)
    double peakBW = 2.0 * p.memoryClockRate * (p.memoryBusWidth / 8) / 1e6;
    printf("Peak DRAM Bandwidth:      %.2f GB/s\n", peakBW);

    // SM / Warp / Threads
    printf("SM Count:                 %d\n", p.multiProcessorCount);
    printf("Max Threads per Block:    %d\n", p.maxThreadsPerBlock);
    printf("Max Threads per SM:       %d\n", p.maxThreadsPerMultiProcessor);
    printf("Warp Size:                %d\n", p.warpSize);

    // Cache sizes
    printf("L2 Cache Size:            %d bytes\n", p.l2CacheSize);
    printf("L1 Cache Size:            (not exposed by CUDA runtime)\n");

    // Shared memory
    printf("Shared Memory per SM:     %zu bytes\n",
           p.sharedMemPerMultiprocessor);
    printf("Shared Memory per Block:  %zu bytes\n",
           p.sharedMemPerBlock);

    // PCIe info
    printf("PCI Bus ID:               %d\n", p.pciBusID);
    printf("PCI Device ID:            %d\n", p.pciDeviceID);
    printf("PCI Domain ID:            %d\n", p.pciDomainID);

    // ECC + addressing
    printf("ECC Enabled:              %s\n", p.ECCEnabled ? "Yes" : "No");
    printf("Unified Addressing:       %s\n",
           p.unifiedAddressing ? "Yes" : "No");

    printf("Async Engines:            %d\n", p.asyncEngineCount);

    // === Peak FLOPs (Titan V is Volta GPU) ===
    // Volta GV100: 64 FP32 CUDA cores per SM
    int coresPerSM = 64;

    // clockRate = SM clock in kHz → convert to MHz
    double smClockMHz = p.clockRate / 1000.0;

    // TFLOP/s: SMs * cores/SM * clock * 2 operations per cycle
    double peakFLOPS_TF = (double)p.multiProcessorCount *
                          coresPerSM *
                          smClockMHz * 2.0 / 1e6;

    printf("Peak FP32 Compute:        %.2f TFLOP/s\n", peakFLOPS_TF);

    printf("==========================================================\n");

    return 0;
}
