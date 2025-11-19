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
                          float *__restrict__ u_new,
                          const float *__restrict__ front_layer,
                          const float *__restrict__ back_layer, int N,
                          bool has_front_halo, bool has_back_halo, float alpha);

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

  // plus 2 for boundary layers
  int N_z = (num_gpus + 2);
  long long N3_l = Nxy_l * (long long)N_z;
  int N3 = (int)(N3_l);

  const size_t size_bytes = N3 * sizeof(float);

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
      } else {
        printf("GPU %d cannot access GPU %d via peer-to-peer; exiting.\n", g,
               h);
        exit(1);
      }
    }
  }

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

  // Calculate partition sizes
  int *k_plane = (int *)malloc(num_gpus * sizeof(int));
  if (!k_plane) {
    printf("Host allocation failed for k_plane.\n");
    return 1;
  }

  for (int g = 0; g < num_gpus; g++) {
    k_plane[g] = g + 1;
  }

  // Per-GPU device arrays
  float **u_old_d = (float **)malloc(num_gpus * sizeof(float *));
  float **u_new_d = (float **)malloc(num_gpus * sizeof(float *));
  float **front_layer_d = (float **)malloc(num_gpus * sizeof(float *));
  float **back_layer_d = (float **)malloc(num_gpus * sizeof(float *));
  int *blocks = (int *)malloc(num_gpus * sizeof(int));

  if (!u_old_d || !u_new_d || !front_layer_d || !back_layer_d || !blocks) {
    printf("Host allocation failed for device pointers.\n");
    return 1;
  }

  const int threads = THREADS_PER_BLOCK;
  const size_t plane_bytes = Nxy * sizeof(float);

  // Allocate and initialize per-GPU data
  for (int g = 0; g < num_gpus; g++) {
    CUDA_CHECK(cudaSetDevice(g));

    CUDA_CHECK(cudaMalloc((void **)&u_old_d[g], plane_bytes));
    CUDA_CHECK(cudaMalloc((void **)&u_new_d[g], plane_bytes));
    CUDA_CHECK(cudaMalloc((void **)&front_layer_d[g], plane_bytes));
    CUDA_CHECK(cudaMalloc((void **)&back_layer_d[g], plane_bytes));

    size_t global_offset = (size_t)k_plane[g] * Nxy;
    CUDA_CHECK(cudaMemcpy(u_old_d[g], &u_h[global_offset], plane_bytes,
                          cudaMemcpyHostToDevice));

    blocks[g] = (Nxy + threads - 1) / threads;
  }

  float dx = 1.0f / (float)(N - 1);
  float alpha = 1.0f;
  float dt = 0.05f * dx * dx;
  alpha = alpha * dt / (dx * dx);
  const clock_t start = clock();

  for (int iter = 0; iter < num_iterations; iter++) {
    for (int g = 0; g < num_gpus; g++) {
      CUDA_CHECK(cudaSetDevice(g));
      if (g > 0) {
        CUDA_CHECK(cudaMemcpyPeer(back_layer_d[g], g, u_old_d[g - 1], g - 1,
                                  plane_bytes));
      }

      if (g < num_gpus - 1) {
        CUDA_CHECK(cudaMemcpyPeer(front_layer_d[g], g, u_old_d[g + 1], g + 1,
                                  plane_bytes));
      }
    }

    for (int g = 0; g < num_gpus; g++) {
      CUDA_CHECK(cudaSetDevice(g));
      bool has_back_halo = (g > 0);             // has GPU g-1 below
      bool has_front_halo = (g < num_gpus - 1); // has GPU g+1 above
      // applying stencil
      heat_step<<<blocks[g], threads>>>(
          u_old_d[g], u_new_d[g], has_front_halo ? front_layer_d[g] : NULL,
          has_back_halo ? back_layer_d[g] : NULL, N, has_front_halo,
          has_back_halo, alpha);
      CUDA_CHECK(cudaGetLastError());
    }

    for (int g = 0; g < num_gpus; ++g) {
      CUDA_CHECK(cudaSetDevice(g));
      CUDA_CHECK(cudaDeviceSynchronize());
      float *tmp = u_old_d[g];
      u_old_d[g] = u_new_d[g];
      u_new_d[g] = tmp;
    }
  }

  const clock_t end = clock();
  for (int g = 0; g < num_gpus; ++g) {
    CUDA_CHECK(cudaSetDevice(g));
    int k = k_plane[g];
    size_t offset = (size_t)k * Nxy;
    CUDA_CHECK(cudaMemcpy(&u_h[offset], u_old_d[g], plane_bytes,
                          cudaMemcpyDeviceToHost));
  }

  printf("3D Heat Equation on Multi-GPU P2P\n");
  printf(
      "Time elapsed for %d iterations with %d * %d * %d size 3D stencil: %.3f "
      "seconds\n",
      num_iterations, N, N, N_z, (double)(end - start) / CLOCKS_PER_SEC);

  for (int g = 0; g < num_gpus; g++) {
    CUDA_CHECK(cudaSetDevice(g));
    CUDA_CHECK(cudaFree(u_old_d[g]));
    CUDA_CHECK(cudaFree(u_new_d[g]));
    CUDA_CHECK(cudaFree(front_layer_d[g]));
    CUDA_CHECK(cudaFree(back_layer_d[g]));
  }

  free(u_old_d);
  free(u_new_d);
  free(u_h);
  free(k_plane);
  free(front_layer_d);
  free(back_layer_d);
  free(blocks);

  return 0;
}

__global__ void heat_step(const float *__restrict__ u_old,
                          float *__restrict__ u_new,
                          const float *__restrict__ front_layer,
                          const float *__restrict__ back_layer, int N,
                          bool has_front_halo, bool has_back_halo,
                          float alpha) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int Nxy = N * N;

  for (int idx = tid; idx < Nxy; idx += blockDim.x * gridDim.x) {
    int i = idx / N;
    int j = idx % N;

    // Dirichlet boundaries on the outer box: u = 0
    if (i == 0 || i == N - 1 || j == 0 || j == N - 1) {
      u_new[idx] = u_old[idx];
      continue;
    }

    float center = u_old[idx];

    float left = u_old[idx - 1];
    float right = u_old[idx + 1];

    float down = u_old[idx - N];
    float up = u_old[idx + N];

    float back = (has_back_halo && back_layer) ? back_layer[idx] : 0.0f;
    float front = (has_front_halo && front_layer) ? front_layer[idx] : 0.0f;

    u_new[idx] =
        center + alpha * (down + up + left + right + back + front - 6 * center);
  }
}
