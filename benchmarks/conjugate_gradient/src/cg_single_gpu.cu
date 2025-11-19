#include "common.h"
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

__global__ void spMV(const float *__restrict__ p, float *__restrict__ Ap,
                     float *__restrict__ partial_pAp, int N, int N3);

__global__ void update_xr(float *__restrict__ x, float *__restrict__ r,
                          const float *__restrict__ p,
                          const float *__restrict__ Ap,
                          float *__restrict__ partial_rTr, float alpha, int N);

__global__ void update_p(float *p, const float *r, float beta, int N);

__global__ void dot_partial_device(const float *__restrict__ u,
                                   const float *__restrict__ v,
                                   float *__restrict__ partial, int N);

static float dot_partial(const float *u, const float *v, float *partial_h,
                         float *partial_d, int N, int blocks, int threads);

int main(int argc, char *argv[]) {
  if (argc < 3 || argc > 4) {
    printf("Usage: %s N iters [device]\n", argv[0]);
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
  long long N3_l = N * N * N;
  if (N3_l > INT_MAX) {
    printf("Grid too large: N^3 exceeds INT_MAX.\n");
    return 1;
  }
  int N3 = (int)N3_l;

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

  const size_t size_bytes = N3 * sizeof(float);

  auto x_h = (float *)malloc(size_bytes);
  auto b_h = (float *)malloc(size_bytes);
  auto r_h = (float *)malloc(size_bytes);
  auto p_h = (float *)malloc(size_bytes);

  if (!x_h || !b_h || !r_h || !p_h) {
    printf("Host alloc fail\n");
    exit(1);
  }

  for (int i = 0; i < N3; i++) {
    x_h[i] = 0;
    b_h[i] = 1;
    r_h[i] = 1;
    p_h[i] = 1;
  }

  float *x_d, *b_d, *r_d, *p_d, *Ap_d;

  CUDA_CHECK(cudaMalloc((void **)&x_d, size_bytes));
  CUDA_CHECK(cudaMalloc((void **)&b_d, size_bytes));
  CUDA_CHECK(cudaMalloc((void **)&r_d, size_bytes));
  CUDA_CHECK(cudaMalloc((void **)&p_d, size_bytes));
  CUDA_CHECK(cudaMalloc((void **)&Ap_d, size_bytes));

  CUDA_CHECK(cudaMemcpy(x_d, x_h, size_bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(b_d, b_h, size_bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(r_d, r_h, size_bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(p_d, p_h, size_bytes, cudaMemcpyHostToDevice));

  int threads = THREADS_PER_BLOCK;
  int blocks = (N3 + threads - 1) / threads;

  dim3 grid(blocks, 1, 1), block(threads, 1, 1);
  size_t sharedMem = THREADS_PER_BLOCK * sizeof(float);

  // initializing partial sum
  float *partial_d;
  auto partial_h = (float *)malloc(blocks * sizeof(float));
  if (!partial_h) {
    printf("Host allocation failed for partial sums.\n");
    return 1;
  }
  CUDA_CHECK(cudaMalloc((void **)&partial_d, blocks * sizeof(float)));

  // initializing residual
  float rTr = dot_partial(r_d, r_d, partial_h, partial_d, N3, blocks, threads);

  const clock_t start = clock();

  for (int iter = 0; iter < num_iterations; iter++) {
    // applying stencil
    spMV<<<blocks, threads, sharedMem>>>(p_d, Ap_d, partial_d, N, N3);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(partial_h, partial_d, blocks * sizeof(float),
                          cudaMemcpyDeviceToHost));
    float pAp = 0.0f;
    for (int i = 0; i < blocks; i++) {
      pAp += partial_h[i];
    }

    float alpha = rTr / pAp;

    update_xr<<<blocks, threads, sharedMem>>>(x_d, r_d, p_d, Ap_d, partial_d,
                                              alpha, N3);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(partial_h, partial_d, blocks * sizeof(float),
                          cudaMemcpyDeviceToHost));
    float rTr_new = 0.0f;
    for (int i = 0; i < blocks; i++) {
      rTr_new += partial_h[i];
    }

    float beta = rTr_new / rTr;
    rTr = rTr_new;

    update_p<<<blocks, threads>>>(p_d, r_d, beta, N3);
    CUDA_CHECK(cudaGetLastError());
  }

  CUDA_CHECK(cudaDeviceSynchronize());
  const clock_t end = clock();

  CUDA_CHECK(cudaMemcpy(x_h, x_d, size_bytes, cudaMemcpyDeviceToHost));

  printf("Single GPU Gradient Descent Simulation");
  printf("Time elapsed for %d iterations with %d cubed size 3D stencil: %.3f "
         "seconds\n",
         num_iterations, N, (double)(end - start) / CLOCKS_PER_SEC);

  free(x_h);
  free(b_h);
  free(r_h);
  free(p_h);
  free(partial_h);

  CUDA_CHECK(cudaFree(x_d));
  CUDA_CHECK(cudaFree(b_d));
  CUDA_CHECK(cudaFree(r_d));
  CUDA_CHECK(cudaFree(p_d));
  CUDA_CHECK(cudaFree(Ap_d));
  CUDA_CHECK(cudaFree(partial_d));

  return 0;
}

__global__ void spMV(const float *__restrict__ p, float *__restrict__ Ap,
                     float *__restrict__ partial_pAp, int N, int N3) {
  extern __shared__ float cache[];

  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int lane = threadIdx.x;

  const int Nxy = N * N;

  float local_sum = 0;

  for (int idx = tid; idx < N3; idx += blockDim.x * gridDim.x) {
    int k = idx / Nxy;
    int rem = idx - k * Nxy;
    int j = rem / N;
    int i = rem - j * N;

    float center = p[idx];

    float left = (i > 0) ? p[idx - 1] : 0;
    float right = (i < N - 1) ? p[idx + 1] : 0;

    float up = (j > 0) ? p[idx - N] : 0;
    float down = (j < N - 1) ? p[idx + N] : 0;

    float front = (k > 0) ? p[idx - Nxy] : 0;
    float back = (k < N - 1) ? p[idx + Nxy] : 0;

    float Ap_val = 6.0f * center - left - right - down - up - back - front;

    Ap[idx] = Ap_val;

    local_sum += center * Ap_val;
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
                          float *__restrict__ partial_rTr, float alpha, int N) {
  extern __shared__ float cache[];

  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int lane = threadIdx.x;

  float local_sum = 0;

  for (int i = tid; i < N; i += blockDim.x * gridDim.x) {
    float xi = x[i];
    float ri = r[i];
    float pi = p[i];
    float Api = Ap[i];

    xi += alpha * pi;
    ri -= alpha * Api;

    x[i] = xi;
    r[i] = ri;

    local_sum += ri * ri;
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

__global__ void update_p(float *p, const float *r, float beta, int N) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < N) {
    p[tid] = r[tid] + beta * p[tid];
  }
}

__global__ void dot_partial_device(const float *__restrict__ u,
                                   const float *__restrict__ v,
                                   float *__restrict__ partial, int N) {
  extern __shared__ float cache[];

  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int lane = threadIdx.x;

  float sum = 0.0f;

  for (int i = tid; i < N; i += blockDim.x * gridDim.x) {
    sum += u[i] * v[i];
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
                         float *partial_d, int N, int blocks, int threads) {
  size_t shmem = threads * sizeof(float);
  dot_partial_device<<<blocks, threads, shmem>>>(u, v, partial_d, N);
  CUDA_CHECK(cudaGetLastError());

  CUDA_CHECK(cudaMemcpy(partial_h, partial_d, blocks * sizeof(float),
                        cudaMemcpyDeviceToHost));

  float sum = 0.0f;
  for (int i = 0; i < blocks; i++) {
    sum += partial_h[i];
  }
  return sum;
}

