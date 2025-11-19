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

__global__ void heat_step(const float *__restrict__ u_old,
                          float *__restrict__ u_new, int N, int N_z,
                          float alpha);

int main(int argc, char *argv[]) {
  if (argc < 4 || argc > 5) {
    printf("Usage: %s N iters [num_gpus]\n", argv[0]);
    printf("N: Size of square grid in one of the three dimensions (N > 0)\n");
    printf("iters: Number of iterations (iters > 0)\n");
    printf("sim_num_gpus: Set problem size based on a number of gpus that "
           "would be used for the Multi-GPU version of this "
           "algorithm(optional, default=number of devices)\n");
    printf("device: GPU device to use (optional, default=0)\n");
    return 1;
  }

  const int N = atoi(argv[1]);
  if (N <= 0) {
    printf("1D size must be positive.\n");
    return 1;
  }
  long long Nxy_l = 1ll * N * N;
  if (Nxy_l > INT_MAX) {
    printf("Grid too large: N^2 exceeds INT_MAX.\n");
    return 1;
  }
  int Nxy = (int)Nxy_l;

  const int num_iterations = atoi(argv[2]);
  if (num_iterations <= 0) {
    printf("Number of iterations must be greater than 0.\n");
    return 1;
  }

  int device_count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&device_count));

  int sim_num_gpus = device_count;
  if (argc == 4) {
    sim_num_gpus = atoi(argv[3]);
    if (sim_num_gpus <= 0) {
      printf("Number of GPUs must be greater than 0.\n");
      return 1;
    }
  }

  int device = 0; // Default to device 0
  if (argc == 5) {
    device = atoi(argv[4]);
    if (device < 0) {
      printf("Device ID must be non-negative.\n");
      return 1;
    }
  }
  CUDA_CHECK(cudaSetDevice(device));

  // plus 2 for boundary layers
  int N_z = (sim_num_gpus + 2);
  long long N3_l = Nxy_l * (long long)N_z;
  if (N3_l > INT_MAX) {
    printf("Grid too large: N^2 * (sim_num_gpus + 2) exceeds INT_MAX.\n");
    return 1;
  }
  int N3 = (int)(N3_l);

  const size_t size_bytes = N3 * sizeof(float);

  auto u_h = (float *)malloc(size_bytes);

  if (!u_h) {
    printf("Host alloc fail\n");
    exit(1);
  }

  for (int k = 0; k < N_z; k++) {
    float z = (float)k / (float)(N_z - 1);
    for (int j = 0; j < N; j++) {
      float y = (float)j / (float)(N - 1);
      for (int i = 0; i < N; i++) {
        float x = (float)i / (float)(N - 1);
        int idx = (k * Nxy) + (j * N) + i;

        if (i == 0 || i == N - 1 || j == 0 || j == N - 1 || k == 0 ||
            k == N_z - 1) {
          u_h[idx] = 0.0f; // Dirichlet boundary
        } else {
          u_h[idx] = sinf(3.1415f * x) * sinf(3.1415f * y) * sinf(3.1415f * z);
        }
      }
    }
  }

  // Per-GPU device arrays
  float *u_old_d = NULL;
  float *u_new_d = NULL;

  // Allocate and initialize data
  CUDA_CHECK(cudaMalloc((void **)&u_old_d, size_bytes));
  CUDA_CHECK(cudaMalloc((void **)&u_new_d, size_bytes));

  cudaMemcpy(u_old_d, u_h, size_bytes, cudaMemcpyHostToDevice);

  const int threads = THREADS_PER_BLOCK;
  int blocks = (N3 + threads - 1) / threads;
  if (blocks <= 0)
    blocks = 1;

  float dx = 1.0f / (float)(N - 1);
  float alpha = 1.0f;
  float dt = 0.05f * dx * dx;
  alpha = alpha * dt / (dx * dx);
  const clock_t start = clock();

  for (int iter = 0; iter < num_iterations; iter++) {
    heat_step<<<blocks, threads>>>(u_old_d, u_new_d, N, N_z, alpha);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    float *tmp = u_old_d;
    u_old_d = u_new_d;
    u_new_d = tmp;
  }

  const clock_t end = clock();

  printf("3D Heat Equation on Single-GPU\n");
  printf(
      "Time elapsed for %d iterations with %d * %d * %d size 3D stencil: %.3f "
      "seconds\n",
      num_iterations, N, N, N_z, (double)(end - start) / CLOCKS_PER_SEC);

  CUDA_CHECK(cudaFree(u_old_d));
  CUDA_CHECK(cudaFree(u_new_d));

  free(u_h);

  return 0;
}

__global__ void heat_step(const float *__restrict__ u_old,
                          float *__restrict__ u_new, int N, int N_z,
                          float alpha) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int Nxy = N * N;
  int N3 = Nxy * N_z;

  for (int idx = tid; idx < N3; idx += blockDim.x * gridDim.x) {
    int k = idx / Nxy;
    int rem = idx % Nxy;
    int i = rem / N;
    int j = rem % N;

    // Dirichlet boundaries on the outer box: u = 0
    if (i == 0 || i == N - 1 || j == 0 || j == N - 1 || k == 0 ||
        k == N_z - 1) {
      u_new[idx] = u_old[idx];
      continue;
    }

    float center = u_old[idx];

    float left = u_old[idx - 1];
    float right = u_old[idx + 1];

    float down = u_old[idx - N];
    float up = u_old[idx + N];

    float back = u_old[idx - Nxy];
    float front = u_old[idx + Nxy];

    u_new[idx] =
        center + alpha * (down + up + left + right + back + front - 6 * center);
  }
}
