#include "common.h"
#include <cstdlib>
#include <cuda.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static void cudaCheck(const cudaError_t err, const char *file, const int line) {
  if (err != cudaSuccess) {
    fprintf(stderr, "CUDA error in %s:%d: %s\n", file, line,
            cudaGetErrorString(err));
    exit(EXIT_FAILURE);
  }
}

#define CUDA_CHECK(call) cudaCheck(call, __FILE__, __LINE__)

__global__ void spMV(const float *__restrict__ p,
                     const float *__restrict__ front_layer,
                     const float *__restrict__ back_layer,
                     float *__restrict__ Ap, float *__restrict__ partial_pAp,
                     int N, int Nxy, int N3, int global_start, int global_end,
                     int offset, int local_N);

__global__ void update_xr(float *__restrict__ x, float *__restrict__ r,
                          const float *__restrict__ p,
                          const float *__restrict__ Ap,
                          float *__restrict__ partial_rTr, float alpha,
                          int local_N);

__global__ void update_p(float *p, const float *r, float beta, int local_N);

__global__ void dot_partial_device(const float *__restrict__ u,
                                   const float *__restrict__ v,
                                   float *__restrict__ partial, int local_N);

static float dot_partial(const float *u, const float *v, float *partial_h,
                         float *partial_d, int local_N, int blocks,
                         int threads);

int main(int argc, char *argv[]) {
  if (argc < 3 || argc > 4) {
    printf("Usage: %s N iters [num_gpus]\n", argv[0]);
    printf("N: Size of square grid in one of the three dimensions (N > 0)\n");
    printf("iters: Number of iterations (iters > 0)\n");
    printf("device: GPU device to use (optional, default=0)\n");
    return 1;
  }

  const int N = atoi(argv[1]);
  if (N <= 0) {
    printf("1D size must be positive.\n");
    return 1;
  }
  long long N3_l = 1ll * N * N * N;
  if (N3_l > INT_MAX) {
    printf("Grid too large: N^3 exceeds INT_MAX.\n");
    return 1;
  }
  int N3 = (int)N3_l;
  int Nxy = N * N;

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

  const size_t size_bytes = N3 * sizeof(float);

  auto x_h = (float *)malloc(size_bytes);
  auto r_h = (float *)malloc(size_bytes);
  auto p_h = (float *)malloc(size_bytes);

  if (!x_h || !r_h || !p_h) {
    printf("Host alloc fail\n");
    exit(1);
  }

  for (int i = 0; i < N3; i++) {
    x_h[i] = 0;
    r_h[i] = 1;
    p_h[i] = 1;
  }

  // Calculate partition sizes
  int *k_start = (int *)malloc(num_gpus * sizeof(int));
  int *k_end = (int *)malloc(num_gpus * sizeof(int));
  int *local_N = (int *)malloc(num_gpus * sizeof(int));

  for (int g = 0; g < num_gpus; g++) {
    k_start[g] = (g * N) / num_gpus;
    k_end[g] = ((g + 1) * N) / num_gpus - 1;
    int local_k = k_end[g] - k_start[g] + 1;
    local_N[g] = local_k * Nxy;
  }

  // Per-GPU device arrays
  float **x_d = (float **)malloc(num_gpus * sizeof(float *));
  float **r_d = (float **)malloc(num_gpus * sizeof(float *));
  float **p_d = (float **)malloc(num_gpus * sizeof(float *));
  float **Ap_d = (float **)malloc(num_gpus * sizeof(float *));
  float **partial_d = (float **)malloc(num_gpus * sizeof(float *));
  float **partial_h = (float **)malloc(num_gpus * sizeof(float *));
  int *blocks = (int *)malloc(num_gpus * sizeof(int));

  // For Halo
  float **front_layer_d = (float **)malloc(num_gpus * sizeof(float *));
  float **back_layer_d = (float **)malloc(num_gpus * sizeof(float *));

  const int threads = THREADS_PER_BLOCK;
  // Allocate and initialize per-GPU data
  for (int g = 0; g < num_gpus; g++) {
    CUDA_CHECK(cudaSetDevice(g));

    const size_t local_bytes = local_N[g] * sizeof(float);
    CUDA_CHECK(cudaMalloc((void **)&x_d[g], local_bytes));
    CUDA_CHECK(cudaMalloc((void **)&r_d[g], local_bytes));
    CUDA_CHECK(cudaMalloc((void **)&p_d[g], local_bytes));
    CUDA_CHECK(cudaMalloc((void **)&Ap_d[g], local_bytes));

    size_t global_offset = (size_t)k_start[g] * Nxy;
    CUDA_CHECK(cudaMemcpy(x_d[g], &x_h[global_offset], local_bytes,
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(r_d[g], &r_h[global_offset], local_bytes,
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(p_d[g], &p_h[global_offset], local_bytes,
                          cudaMemcpyHostToDevice));

    blocks[g] = (local_N[g] + threads - 1) / threads;
    CUDA_CHECK(cudaMalloc((void **)&partial_d[g], blocks[g] * sizeof(float)));
    partial_h[g] = (float *)malloc(blocks[g] * sizeof(float));
    if (!partial_h[g]) {
      printf("Host allocation failed for partial_h on GPU %d.\n", g);
      return 1;
    }

    CUDA_CHECK(cudaMalloc((void **)&front_layer_d[g], Nxy * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&back_layer_d[g], Nxy * sizeof(float)));
  }

  // peer to peer access
  for (int g = 0; g < num_gpus; g++) {
    CUDA_CHECK(cudaSetDevice(g));
    for (int h = 0; h < num_gpus; h++) {
      if (g == h)
        continue;
      int canAccessPeer = 0;
      CUDA_CHECK(cudaDeviceCanAccessPeer(&canAccessPeer, g, h));
      if (canAccessPeer) {
        cudaError_t err = cudaDeviceEnablePeerAccess(h, 0);
        if (err != cudaErrorPeerAccessAlreadyEnabled) {
          CUDA_CHECK(err);
        } else {
          cudaGetLastError();
        }
      }
    }
  }

  size_t sharedMem = THREADS_PER_BLOCK * sizeof(float);
  size_t plane_bytes = (size_t)Nxy * sizeof(float);

  // initializing residual
  float rTr = 0;
  for (int g = 0; g < num_gpus; g++) {
    CUDA_CHECK(cudaSetDevice(g));
    rTr += dot_partial(r_d[g], r_d[g], partial_h[g], partial_d[g], local_N[g],
                       blocks[g], threads);
  }

  const clock_t start = clock();

  for (int iter = 0; iter < num_iterations; iter++) {
    for (int g = 0; g < num_gpus; g++) {
      CUDA_CHECK(cudaSetDevice(g));
      // sending borders of halos
      if (g == 0) {
        CUDA_CHECK(cudaMemset(front_layer_d[g], 0, plane_bytes));
      }
      if (g == num_gpus - 1) {
        CUDA_CHECK(cudaMemset(back_layer_d[g], 0, plane_bytes));
      }
      if (g > 0) {
        CUDA_CHECK(cudaMemcpyPeer(front_layer_d[g], g,
                                  p_d[g - 1] + (local_N[g - 1] - Nxy), g - 1,
                                  plane_bytes));
      }
      if (g < num_gpus - 1) {
        CUDA_CHECK(
            cudaMemcpyPeer(back_layer_d[g], g, p_d[g + 1], g + 1, plane_bytes));
      }
    }

    float pAp = 0;
    for (int g = 0; g < num_gpus; g++) {
      CUDA_CHECK(cudaSetDevice(g));
      // applying stencil
      int offset = k_start[g] * Nxy;
      spMV<<<blocks[g], threads, sharedMem>>>(
          p_d[g], front_layer_d[g], back_layer_d[g], Ap_d[g], partial_d[g], N,
          Nxy, N3, k_start[g], k_end[g], offset, local_N[g]);
      CUDA_CHECK(cudaGetLastError());
    }

    for (int g = 0; g < num_gpus; g++) {
      CUDA_CHECK(cudaSetDevice(g));
      CUDA_CHECK(cudaMemcpy(partial_h[g], partial_d[g],
                            blocks[g] * sizeof(float), cudaMemcpyDeviceToHost));
      for (int i = 0; i < blocks[g]; i++) {
        pAp += partial_h[g][i];
      }
    }

    float alpha = rTr / pAp;

    for (int g = 0; g < num_gpus; g++) {
      CUDA_CHECK(cudaSetDevice(g));
      update_xr<<<blocks[g], threads, sharedMem>>>(
          x_d[g], r_d[g], p_d[g], Ap_d[g], partial_d[g], alpha, local_N[g]);
      CUDA_CHECK(cudaGetLastError());
    }

    float rTr_new = 0;
    for (int g = 0; g < num_gpus; g++) {
      CUDA_CHECK(cudaSetDevice(g));
      CUDA_CHECK(cudaMemcpy(partial_h[g], partial_d[g],
                            blocks[g] * sizeof(float), cudaMemcpyDeviceToHost));
      for (int i = 0; i < blocks[g]; i++) {
        rTr_new += partial_h[g][i];
      }
    }

    float beta = rTr_new / rTr;
    rTr = rTr_new;

    for (int g = 0; g < num_gpus; g++) {
      CUDA_CHECK(cudaSetDevice(g));
      update_p<<<blocks[g], threads>>>(p_d[g], r_d[g], beta, local_N[g]);
      CUDA_CHECK(cudaGetLastError());
    }
  }

  for (int g = 0; g < num_gpus; g++) {
    CUDA_CHECK(cudaSetDevice(g));
    CUDA_CHECK(cudaDeviceSynchronize());
  }

  const clock_t end = clock();

  for (int g = 0; g < num_gpus; g++) {
    CUDA_CHECK(cudaSetDevice(g));
    size_t local_size_bytes = (size_t)local_N[g] * sizeof(float);
    size_t global_offset = (size_t)k_start[g] * Nxy;
    CUDA_CHECK(cudaMemcpy(&x_h[global_offset], x_d[g], local_size_bytes,
                          cudaMemcpyDeviceToHost));
  }

  printf("Multi GPU Gradient Descent Simulation");
  printf("Time elapsed for %d iterations with %d cubed size 3D stencil: %.3f "
         "seconds\n",
         num_iterations, N, (double)(end - start) / CLOCKS_PER_SEC);

  for (int g = 0; g < num_gpus; g++) {
    CUDA_CHECK(cudaSetDevice(g));
    CUDA_CHECK(cudaFree(x_d[g]));
    CUDA_CHECK(cudaFree(r_d[g]));
    CUDA_CHECK(cudaFree(p_d[g]));
    CUDA_CHECK(cudaFree(Ap_d[g]));
    CUDA_CHECK(cudaFree(partial_d[g]));
    CUDA_CHECK(cudaFree(front_layer_d[g]));
    CUDA_CHECK(cudaFree(back_layer_d[g]));
    free(partial_h[g]);
  }

  free(x_d);
  free(r_d);
  free(p_d);
  free(Ap_d);
  free(partial_d);
  free(partial_h);
  free(x_h);
  free(r_h);
  free(p_h);
  free(k_start);
  free(k_end);
  free(local_N);
  free(front_layer_d);
  free(back_layer_d);
  free(blocks);

  return 0;
}

__global__ void spMV(const float *__restrict__ p,
                     const float *__restrict__ front_layer,
                     const float *__restrict__ back_layer,
                     float *__restrict__ Ap, float *__restrict__ partial_pAp,
                     int N, int Nxy, int N3, int global_start, int global_end,
                     int offset, int local_N) {
  extern __shared__ float cache[];

  const int local_tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int lane = threadIdx.x;

  float local_sum = 0;

  if (local_tid < local_N) {
    const int global_idx = offset + local_tid;
    int k = global_idx / Nxy;
    int rem = global_idx - k * Nxy;
    int j = rem / N;
    int i = rem - j * N;

    float center = p[local_tid];

    auto fetch_local = [&](int gidx) -> float {
      if (gidx < 0 || gidx >= N3)
        return 0.0f;
      int loc = gidx - offset;
      if (loc < 0 || loc >= local_N)
        return 0.0f;
      return p[loc];
    };

    float left = (i > 0) ? fetch_local(global_idx - 1) : 0;
    float right = (i < N - 1) ? fetch_local(global_idx + 1) : 0;

    float up = (j > 0) ? fetch_local(global_idx - N) : 0;
    float down = (j < N - 1) ? fetch_local(global_idx + N) : 0;

    float front = 0;
    float back = 0;

    if (k > 0) {
      front = (k - 1 >= global_start) ? fetch_local(global_idx - Nxy)
                                      : front_layer[j * N + i];
    }
    if (k < N - 1) {
      back = (k + 1 <= global_end) ? fetch_local(global_idx + Nxy)
                                   : back_layer[j * N + i];
    }
    float Ap_val = 6.0f * center - left - right - down - up - back - front;

    Ap[local_tid] = Ap_val;
    local_sum = center * Ap_val;
  }

  cache[lane] = local_sum;
  __syncthreads();

  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (lane < s) {
      cache[lane] += cache[lane + s];
    }
    __syncthreads();
  }

  if (lane == 0) {
    partial_pAp[blockIdx.x] = cache[0];
  }
}

__global__ void update_xr(float *__restrict__ x, float *__restrict__ r,
                          const float *__restrict__ p,
                          const float *__restrict__ Ap,
                          float *__restrict__ partial_rTr, float alpha,
                          int local_N) {
  extern __shared__ float cache[];

  int local_tid = blockIdx.x * blockDim.x + threadIdx.x;
  int lane = threadIdx.x;

  float local_sum = 0;

  if (local_tid < local_N) {
    float xi = x[local_tid];
    float ri = r[local_tid];
    float pi = p[local_tid];
    float Api = Ap[local_tid];

    xi += alpha * pi;
    ri -= alpha * Api;

    x[local_tid] = xi;
    r[local_tid] = ri;

    local_sum = ri * ri;
  }

  cache[lane] = local_sum;
  __syncthreads();

  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (lane < s) {
      cache[lane] += cache[lane + s];
    }
    __syncthreads();
  }

  if (lane == 0) {
    partial_rTr[blockIdx.x] = cache[0];
  }
}

__global__ void update_p(float *p, const float *r, float beta, int local_N) {
  int local_tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (local_tid < local_N) {
    p[local_tid] = r[local_tid] + beta * p[local_tid];
  }
}

__global__ void dot_partial_device(const float *__restrict__ u,
                                   const float *__restrict__ v,
                                   float *__restrict__ partial, int local_N) {
  extern __shared__ float cache[];

  int local_tid = blockIdx.x * blockDim.x + threadIdx.x;
  int lane = threadIdx.x;

  float sum = 0.0f;

  if (local_tid < local_N) {
    sum = u[local_tid] * v[local_tid];
  }

  cache[lane] = sum;
  __syncthreads();

  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (lane < s) {
      cache[lane] += cache[lane + s];
    }
    __syncthreads();
  }

  if (lane == 0) {
    partial[blockIdx.x] = cache[0];
  }
}

static float dot_partial(const float *u, const float *v, float *partial_h,
                         float *partial_d, int local_N, int blocks,
                         int threads) {
  size_t shmem = threads * sizeof(float);
  dot_partial_device<<<blocks, threads, shmem>>>(u, v, partial_d, local_N);
  CUDA_CHECK(cudaGetLastError());

  CUDA_CHECK(cudaMemcpy(partial_h, partial_d, blocks * sizeof(float),
                        cudaMemcpyDeviceToHost));

  float sum = 0.0f;
  for (int i = 0; i < blocks; i++) {
    sum += partial_h[i];
  }
  return sum;
}
