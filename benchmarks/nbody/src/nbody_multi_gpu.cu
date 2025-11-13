#include <cuda.h>
#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>
#include "common.h"

__constant__ float EPS2 = EPS * EPS;

__device__ float3 body_body_interaction(float4 b_i, float4 b_j, float3 a_i);

__device__ float3 tile_calc(float4 pos, float3 acc);

__global__ void calc_forces(void *x_d, void *acc_d, int N, int offset, int local_N);

__global__ void update_positions(float4 *x_d, float4 *vel_d, const float4 *acc_d, int N, float dt);

static void cudaCheck(const cudaError_t err, const char *file, const int line) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error in %s:%d: %s\n", file, line, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
}

#define CUDA_CHECK(call) cudaCheck(call, __FILE__, __LINE__)


int main(int argc, char *argv[]) {
    if (argc < 3 || argc > 4) {
        printf("Usage: %s N iters [num_gpus]\n", argv[0]);
        printf("N: Number of bodies (N > 0)\n");
        printf("iters: Number of iterations (iters > 0)\n");
        printf("num_gpus: Number of GPUs to use (optional, uses all available if not specified)\n");
        return 1;
    }

    const int N = atoi(argv[1]);
    if (N <= 0) {
        printf("Number of bodies must be greater than 0.\n");
        return 1;
    }
    const int num_iterations = atoi(argv[2]);
    if (num_iterations <= 0) {
        printf("Number of iterations must be greater than 0.\n");
        return 1;
    }

    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));

    int num_gpus = device_count;
    if (argc == 4) {
        num_gpus = atoi(argv[3]);
        if (num_gpus <= 0) {
            printf("Number of GPUs must be greater than 0.\n");
            return 1;
        }
        if (num_gpus > device_count) {
            printf("Requested %d GPUs but only %d available. Using %d GPUs.\n",
                   num_gpus, device_count, device_count);
            num_gpus = device_count;
        }
    }

    printf("Multi-GPU N-Body Simulation\n");
    printf("Using %d GPU(s) for computation\n", num_gpus);

    const size_t size_bytes = N * sizeof(float4);

    auto x_h = (float4 *) malloc(size_bytes);
    auto acc_h = (float4 *) calloc(N, sizeof(float4));
    auto vel_h = (float4 *) calloc(N, sizeof(float4));

    if (!x_h || !acc_h || !vel_h) {
        printf("Host alloc fail\n");
        exit(1);
    }

    for (int i = 0; i < N; i++) {
        x_h[i] = {
            rand() / (float) RAND_MAX,
            rand() / (float) RAND_MAX,
            rand() / (float) RAND_MAX,
            1.0f / N
        };
    }


    // Calculate partition sizes
    const auto gpu_offsets = (int *) malloc((num_gpus + 1) * sizeof(int));
    for (int g = 0; g <= num_gpus; g++) {
        gpu_offsets[g] = (g * N) / num_gpus;
    }

    // Per-GPU device arrays
    auto **x_d_all = (float4 **) malloc(num_gpus * sizeof(float4 *));
    auto **vel_d = (float4 **) malloc(num_gpus * sizeof(float4 *));
    auto **acc_d = (float4 **) malloc(num_gpus * sizeof(float4 *));
    auto *streams = (cudaStream_t *) malloc(num_gpus * sizeof(cudaStream_t));

    // Allocate and initialize per-GPU data
    for (int g = 0; g < num_gpus; g++) {
        CUDA_CHECK(cudaSetDevice(g));

        const int local_N = gpu_offsets[g + 1] - gpu_offsets[g];
        const size_t local_bytes = local_N * sizeof(float4);

        CUDA_CHECK(cudaMalloc(&x_d_all[g], size_bytes)); // Full position array on each GPU
        CUDA_CHECK(cudaMalloc(&vel_d[g], local_bytes));
        CUDA_CHECK(cudaMalloc(&acc_d[g], local_bytes));

        CUDA_CHECK(cudaMemcpy(x_d_all[g], x_h, size_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(vel_d[g], &vel_h[gpu_offsets[g]], local_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(acc_d[g], &acc_h[gpu_offsets[g]], local_bytes, cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaStreamCreate(&streams[g]));
    }

    // Check/enable peer to peer access
    if (num_gpus > 1) {
        bool use_p2p = true;
        for (int i = 0; i < num_gpus; i++) {
            for (int j = 0; j < num_gpus; j++) {
                if (i != j) {
                    int can_access = 0;
                    CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access, i, j));
                    if (!can_access) {
                        use_p2p = false;
                        break;
                    }
                }
            }
            if (!use_p2p) break;
        }

        if (use_p2p) {
            for (int i = 0; i < num_gpus; i++) {
                CUDA_CHECK(cudaSetDevice(i));
                for (int j = 0; j < num_gpus; j++) {
                    if (i != j) {
                        CUDA_CHECK(cudaDeviceEnablePeerAccess(j, 0));
                    }
                }
            }
            printf("Using P2P access between GPUs\n");
        } else {
            printf("P2P not available, using host-mediated transfers\n");
        }
    }

    const clock_t start = clock();

    for (int iter = 0; iter < num_iterations; iter++) {
        // Each GPU computes forces for its subset
        for (int g = 0; g < num_gpus; g++) {
            CUDA_CHECK(cudaSetDevice(g));

            const int local_N = gpu_offsets[g + 1] - gpu_offsets[g];
            int threads = THREADS_PER_BLOCK;
            int blocks = (local_N + threads - 1) / threads;
            size_t sharedMem = THREADS_PER_BLOCK * sizeof(float4);

            calc_forces<<<blocks, threads, sharedMem, streams[g]>>>(
                x_d_all[g], acc_d[g], N, gpu_offsets[g], local_N);
            CUDA_CHECK(cudaGetLastError());
        }

        // Update positions on each GPU
        for (int g = 0; g < num_gpus; g++) {
            CUDA_CHECK(cudaSetDevice(g));

            const int local_N = gpu_offsets[g + 1] - gpu_offsets[g];
            int threads = THREADS_PER_BLOCK;
            int blocks = (local_N + threads - 1) / threads;

            update_positions<<<blocks, threads, 0, streams[g]>>>(
                x_d_all[g] + gpu_offsets[g], vel_d[g], acc_d[g], local_N, TIME_STEP);
            CUDA_CHECK(cudaGetLastError());
        }

        // Synchronize updated positions
        for (int g = 0; g < num_gpus; g++) {
            CUDA_CHECK(cudaSetDevice(g));
            const int local_N = gpu_offsets[g + 1] - gpu_offsets[g];

            for (int peer = 0; peer < num_gpus; peer++) {
                if (peer != g) {
                    CUDA_CHECK(cudaMemcpyPeerAsync(
                        x_d_all[peer] + gpu_offsets[g], // Destination
                        peer, // Destination device
                        x_d_all[g] + gpu_offsets[g], // Source
                        g, // Source device
                        local_N * sizeof(float4),
                        streams[g]
                    ));
                }
            }
        }
    }

    for (int g = 0; g < num_gpus; g++) {
        CUDA_CHECK(cudaSetDevice(g));
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    const clock_t end = clock();

    // Get final results
    for (int g = 0; g < num_gpus; g++) {
        CUDA_CHECK(cudaSetDevice(g));
        const int local_N = gpu_offsets[g + 1] - gpu_offsets[g];
        const size_t local_bytes = local_N * sizeof(float4);
        CUDA_CHECK(cudaMemcpy(&x_h[gpu_offsets[g]], x_d_all[g] + gpu_offsets[g],
            local_bytes, cudaMemcpyDeviceToHost));
    }

    printf("Time elapsed for %d iterations with %d bodies on %d GPUs: %.3f seconds\n",
           num_iterations, N, num_gpus, (double) (end - start) / CLOCKS_PER_SEC);


    // Cleanup
    for (int g = 0; g < num_gpus; g++) {
        CUDA_CHECK(cudaSetDevice(g));
        CUDA_CHECK(cudaFree(x_d_all[g]));
        CUDA_CHECK(cudaFree(vel_d[g]));
        CUDA_CHECK(cudaFree(acc_d[g]));
        CUDA_CHECK(cudaStreamDestroy(streams[g]));
    }

    free(x_h);
    free(acc_h);
    free(vel_h);
    free(x_d_all);
    free(vel_d);
    free(acc_d);
    free(streams);
    free(gpu_offsets);

    return 0;
}


__device__ float3 body_body_interaction(const float4 b_i, const float4 b_j, float3 a_i) {
    float3 r;

    r.x = b_j.x - b_i.x;
    r.y = b_j.y - b_i.y;
    r.z = b_j.z - b_i.z;

    float magSqr = r.x * r.x + r.y * r.y + r.z * r.z;
    magSqr += EPS2;

    const float invMagCube = 1.0f / sqrtf(magSqr * magSqr * magSqr);

    const float s = b_j.w * invMagCube;

    a_i.x += r.x * s;
    a_i.y += r.y * s;
    a_i.z += r.z * s;

    return a_i;
}

__device__ float3 tile_calc(const float4 pos, float3 acc) {
    extern __shared__ float4 pos_s[];

#pragma unroll(4)
    for (int i = 0; i < blockDim.x; i++) {
        acc = body_body_interaction(pos, pos_s[i], acc);
    }

    return acc;
}

__global__ void calc_forces(void *x_d, void *acc_d, int N, int offset, int local_N) {
    int i, tile;
    extern __shared__ float4 pos_s[];

    const auto * __restrict__ x_glob = (float4 *) x_d;
    auto *a_glob = (float4 *) acc_d;

    const int local_tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int global_tid = offset + local_tid;
    const float4 pos = (global_tid < N) ? x_glob[global_tid] : (float4){0.0f, 0.0f, 0.0f, 0.0f};

    float3 acc = {0.0f, 0.0f, 0.0f};

    for (i = 0, tile = 0; i < N; i += blockDim.x, tile++) {
        int idx = tile * blockDim.x + threadIdx.x;
        if (idx < N) {
            pos_s[threadIdx.x] = x_glob[idx];
        } else {
            pos_s[threadIdx.x] = (float4){0.0f, 0.0f, 0.0f, 0.0f};
        }

        __syncthreads();
        acc = tile_calc(pos, acc);
        __syncthreads();
    }

    if (local_tid < local_N) {
        const float4 acc4 = {acc.x, acc.y, acc.z, 0.0f};
        a_glob[local_tid] = acc4;
    }
}


__global__ void update_positions(float4 *x_d, float4 *vel_d, const float4 *acc_d, const int N, const float dt) {
    if (const int tid = blockIdx.x * blockDim.x + threadIdx.x; tid < N) {
        float3 v = {vel_d[tid].x, vel_d[tid].y, vel_d[tid].z};
        const float3 a = {acc_d[tid].x, acc_d[tid].y, acc_d[tid].z};

        v.x += a.x * dt;
        v.y += a.y * dt;
        v.z += a.z * dt;

        vel_d[tid].x = v.x;
        vel_d[tid].y = v.y;
        vel_d[tid].z = v.z;
        vel_d[tid].w = 0.0f;

        x_d[tid].x += v.x * dt;
        x_d[tid].y += v.y * dt;
        x_d[tid].z += v.z * dt;
    }
}
