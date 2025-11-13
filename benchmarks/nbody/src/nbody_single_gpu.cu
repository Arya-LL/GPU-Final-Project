#include <cuda.h>
#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <time.h>
#include "common.h"

__constant__ float EPS2 = EPS * EPS;

__device__ float3 body_body_interaction(float4 b_i, float4 b_j, float3 a_i);

__device__ float3 tile_calc(float4 pos, float3 acc);

__global__ void calc_forces(void *x_d, void *acc_d, int N);

__global__ void update_positions(float4 *x_d, float4 *vel_d, const float4 *acc_d, int N, float dt);

__device__ float3 body_body_interaction(float4 b_i, float4 b_j, float3 a_i);

__global__ void calc_forces(void *x_d, void *acc_d, int N);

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
        printf("Usage: %s N iters [device]\n", argv[0]);
        printf("N: Number of bodies (N > 0)\n");
        printf("iters: Number of iterations (iters > 0)\n");
        printf("device: GPU device to use (optional, default=0)\n");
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

    int device = 0; // Default to device 0
    if (argc == 4) {
        device = atoi(argv[3]);
        if (device < 0) {
            printf("Device ID must be non-negative.\n");
            return 1;
        }
    }
    CUDA_CHECK(cudaSetDevice(device));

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


    float4 *x_d, *acc_d, *vel_d;

    CUDA_CHECK(cudaMalloc((void **) &x_d, size_bytes));
    CUDA_CHECK(cudaMalloc((void **) &acc_d, size_bytes));
    CUDA_CHECK(cudaMalloc((void **) &vel_d, size_bytes));

    CUDA_CHECK(cudaMemcpy(x_d, x_h, size_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(acc_d, acc_h, size_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(vel_d, vel_h, size_bytes, cudaMemcpyHostToDevice));

    int threads = THREADS_PER_BLOCK;
    int blocks = (N + threads - 1) / threads;

    dim3 grid(blocks, 1, 1), block(threads, 1, 1);
    size_t sharedMem = THREADS_PER_BLOCK * sizeof(float4);

    const clock_t start = clock();

    for (int iter = 0; iter < num_iterations; iter++) {
        calc_forces<<<grid, block, sharedMem>>>(x_d, acc_d, N);
        CUDA_CHECK(cudaGetLastError());

        update_positions<<<blocks, threads>>>(x_d, vel_d, acc_d, N, TIME_STEP);
        CUDA_CHECK(cudaGetLastError());
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    const clock_t end = clock();

    CUDA_CHECK(cudaMemcpy(x_h, x_d, size_bytes, cudaMemcpyDeviceToHost));

    printf("Single GPU N-Body Simulation\n");
    printf("Time elapsed for %d iterations with %d bodies: %.3f seconds\n",
           num_iterations, N, (double) (end - start) / CLOCKS_PER_SEC);


    free(x_h);
    free(acc_h);
    free(vel_h);
    CUDA_CHECK(cudaFree(x_d));
    CUDA_CHECK(cudaFree(acc_d));
    CUDA_CHECK(cudaFree(vel_d));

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

__global__ void calc_forces(void *x_d, void *acc_d, int N) {
    int i, tile;
    extern __shared__ float4 pos_s[];

    const auto * __restrict__ x_glob = (float4 *) x_d;
    auto *a_glob = (float4 *) acc_d;

    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const float4 pos = (tid < N) ? x_glob[tid] : (float4){0.0f, 0.0f, 0.0f, 0.0f};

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

    if (tid < N) {
        const float4 acc4 = {acc.x, acc.y, acc.z, 0.0f};
        a_glob[tid] = acc4;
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
