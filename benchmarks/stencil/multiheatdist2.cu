#include <cuda.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define THREADS_PER_BLOCK 256

static void cudaCheck(const cudaError_t err, const char *file, const int line) {
  if (err != cudaSuccess) {
    fprintf(stderr, "CUDA error in %s:%d: %s\n", file, line,
            cudaGetErrorString(err));
    exit(EXIT_FAILURE);
  }
}

#define CUDA_CHECK(call) cudaCheck(call, __FILE__, __LINE__)

#define index(i, j, N) ((i) * (N) + (j))

// Sequential CPU Jacobi iteration for verification
void seq_jacobi_2d(float *u, const float *b, unsigned int N, unsigned int iterations) {
  float *u_new = (float *)malloc(N * N * sizeof(float));
  if (!u_new) {
    fprintf(stderr, "Cannot allocate u_new array\n");
    exit(1);
  }
  
  for (unsigned int iter = 0; iter < iterations; iter++) {
    for (unsigned int i = 1; i < N - 1; i++) {
      for (unsigned int j = 1; j < N - 1; j++) {
        u_new[index(i, j, N)] = 0.25f * (
          u[index(i - 1, j, N)] + u[index(i + 1, j, N)] +
          u[index(i, j - 1, N)] + u[index(i, j + 1, N)] + b[index(i, j, N)]
        );
      }
    }
    // Swap pointers
    float *tmp = u;
    u = u_new;
    u_new = tmp;
  }
  
  // If odd number of iterations, copy back
  if (iterations % 2 == 1) {
    for (unsigned int i = 0; i < N * N; i++) {
      u_new[i] = u[i];
    }
    float *tmp = u;
    u = u_new;
    u_new = tmp;
  }
  
  free(u_new);
}

// Verification function
int verify_results(float *gpu_result, float *cpu_result, unsigned int N, float tolerance) {
  for (unsigned int i = 0; i < N; i++) {
    for (unsigned int j = 0; j < N; j++) {
      float diff = fabsf(gpu_result[index(i, j, N)] - cpu_result[index(i, j, N)]);
      if (diff > tolerance) {
        printf("Mismatch at [%u,%u]: GPU=%.6f, CPU=%.6f, diff=%.6f\n",
               i, j, gpu_result[index(i, j, N)], cpu_result[index(i, j, N)], diff);
        return 0;
      }
    }
  }
  return 1;
}

// 2D Jacobi kernel with halo handling
__global__ void jacobi_2d_kernel(const float *__restrict__ u_old,
                                 float *__restrict__ u_new,
                                 const float *__restrict__ b,
                                 const float *__restrict__ halo_top,
                                 const float *__restrict__ halo_bottom,
                                 int N, int local_rows, int row_offset,
                                 bool has_top_halo, bool has_bottom_halo) {
  // Each thread processes one element
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int total_elements = local_rows * N;
  
  for (int idx = tid; idx < total_elements; idx += blockDim.x * gridDim.x) {
    int local_i = idx / N;
    int local_j = idx % N;
    int global_i = row_offset + local_i;
    
    // Skip global boundaries and column boundaries
    if (global_i > 0 && global_i < N - 1 && local_j > 0 && local_j < N - 1) {
      // Get neighbors, using halos if needed
      float up, down, left, right;
      
      // Up neighbor
      if (local_i > 0) {
        up = u_old[(local_i - 1) * N + local_j];
      } else if (has_top_halo && halo_top != NULL) {
        up = halo_top[local_j];
      } else {
        up = 0.0f;  // Boundary
      }
      
      // Down neighbor
      if (local_i < local_rows - 1) {
        down = u_old[(local_i + 1) * N + local_j];
      } else if (has_bottom_halo && halo_bottom != NULL) {
        down = halo_bottom[local_j];
      } else {
        down = 0.0f;  // Boundary
      }
      
      // Left and right neighbors (always in local memory)
      left = u_old[local_i * N + (local_j - 1)];
      right = u_old[local_i * N + (local_j + 1)];
      
      u_new[idx] = 0.25f * (up + down + left + right + b[idx]);
    } else if (idx < total_elements) {
      // Copy boundary values unchanged
      u_new[idx] = u_old[idx];
    }
  }
}

// Setup P2P access between GPUs
void setup_p2p_access(int num_gpus, bool *use_p2p) {
  *use_p2p = false;
  if (num_gpus <= 1) {
    return;
  }
  
  *use_p2p = true;
  for (int i = 0; i < num_gpus; i++) {
    for (int j = 0; j < num_gpus; j++) {
      if (i != j) {
        int can_access = 0;
        CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access, i, j));
        if (!can_access) {
          *use_p2p = false;
          break;
        }
      }
    }
    if (!*use_p2p) break;
  }
  
  if (*use_p2p) {
    for (int i = 0; i < num_gpus; i++) {
      CUDA_CHECK(cudaSetDevice(i));
      for (int j = 0; j < num_gpus; j++) {
        if (i != j) {
          cudaError_t err = cudaDeviceEnablePeerAccess(j, 0);
          if (err != cudaErrorPeerAccessAlreadyEnabled) {
            CUDA_CHECK(err);
          }
        }
      }
    }
    printf("Using P2P (device-to-device) access between GPUs\n");
  } else {
    printf("P2P not available, using host-mediated transfers (device-to-host-to-device)\n");
  }
}

// Multi-GPU 2D Jacobi solver
void multi_gpu_jacobi_2d(float *u, const float *b, unsigned int N,
                         unsigned int iterations, int num_gpus) {
  // Calculate row partitioning
  int base_rows = N / num_gpus;
  int extra = N % num_gpus;
  
  int *row_offsets = (int *)malloc((num_gpus + 1) * sizeof(int));
  int *local_rows = (int *)malloc(num_gpus * sizeof(int));
  
  row_offsets[0] = 0;
  for (int g = 0; g < num_gpus; g++) {
    local_rows[g] = base_rows + (g < extra ? 1 : 0);
    row_offsets[g + 1] = row_offsets[g] + local_rows[g];
  }
  
  // Per-GPU device arrays
  float **u_old_d = (float **)malloc(num_gpus * sizeof(float *));
  float **u_new_d = (float **)malloc(num_gpus * sizeof(float *));
  float **b_d = (float **)malloc(num_gpus * sizeof(float *));
  float **halo_top_d = (float **)malloc(num_gpus * sizeof(float *));
  float **halo_bottom_d = (float **)malloc(num_gpus * sizeof(float *));
  
  // Host halo buffers for communication (only used if P2P is not available)
  float *halo_top_h = NULL;
  float *halo_bottom_h = NULL;
  
  const int threads = THREADS_PER_BLOCK;
  
  // Setup P2P access
  bool use_p2p = false;
  setup_p2p_access(num_gpus, &use_p2p);
  
  if (!use_p2p) {
    // Allocate host buffers only if P2P is not available
    halo_top_h = (float *)malloc(num_gpus * N * sizeof(float));
    halo_bottom_h = (float *)malloc(num_gpus * N * sizeof(float));
  }
  
  // Allocate and initialize per-GPU data
  for (int g = 0; g < num_gpus; g++) {
    CUDA_CHECK(cudaSetDevice(g));
    
    int local_N = local_rows[g] * N;
    size_t local_bytes = local_N * sizeof(float);
    
    // Allocate device memory
    CUDA_CHECK(cudaMalloc((void **)&u_old_d[g], local_bytes));
    CUDA_CHECK(cudaMalloc((void **)&u_new_d[g], local_bytes));
    CUDA_CHECK(cudaMalloc((void **)&b_d[g], local_bytes));
    CUDA_CHECK(cudaMalloc((void **)&halo_top_d[g], N * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&halo_bottom_d[g], N * sizeof(float)));
    
    // Copy initial data to device
    for (int i = 0; i < local_rows[g]; i++) {
      int global_i = row_offsets[g] + i;
      CUDA_CHECK(cudaMemcpy(
        u_old_d[g] + i * N,
        u + global_i * N,
        N * sizeof(float),
        cudaMemcpyHostToDevice
      ));
      CUDA_CHECK(cudaMemcpy(
        u_new_d[g] + i * N,
        u + global_i * N,
        N * sizeof(float),
        cudaMemcpyHostToDevice
      ));
      CUDA_CHECK(cudaMemcpy(
        b_d[g] + i * N,
        b + global_i * N,
        N * sizeof(float),
        cudaMemcpyHostToDevice
      ));
    }
  }
  
  const clock_t start = clock();
  
  for (unsigned int iter = 0; iter < iterations; iter++) {
    // Halo exchange between GPUs
    if (use_p2p) {
      // Direct device-to-device (P2P) transfers - MUCH FASTER!
      for (int g = 0; g < num_gpus - 1; g++) {
        float *my_bottom = u_old_d[g] + (local_rows[g] - 1) * N;
        float *next_top = halo_top_d[g + 1];
        CUDA_CHECK(cudaMemcpyPeer(next_top, g + 1, my_bottom, g, N * sizeof(float)));
      }
      
      for (int g = 1; g < num_gpus; g++) {
        float *my_top = u_old_d[g];
        float *prev_bottom = halo_bottom_d[g - 1];
        CUDA_CHECK(cudaMemcpyPeer(prev_bottom, g - 1, my_top, g, N * sizeof(float)));
      }
    } else {
      // Host-mediated transfers (device-to-host-to-device) - SLOWER but works without P2P
      // Send bottom row to next GPU's top halo
      for (int g = 0; g < num_gpus - 1; g++) {
        CUDA_CHECK(cudaSetDevice(g));
        int bottom_row_idx = (local_rows[g] - 1) * N;
        CUDA_CHECK(cudaMemcpy(
          halo_bottom_h + g * N,
          u_old_d[g] + bottom_row_idx,
          N * sizeof(float),
          cudaMemcpyDeviceToHost
        ));
      }
      
      // Send top row to previous GPU's bottom halo
      for (int g = 1; g < num_gpus; g++) {
        CUDA_CHECK(cudaSetDevice(g));
        int top_row_idx = 0;
        CUDA_CHECK(cudaMemcpy(
          halo_top_h + g * N,
          u_old_d[g] + top_row_idx,
          N * sizeof(float),
          cudaMemcpyDeviceToHost
        ));
      }
      
      // Copy halos to devices
      for (int g = 0; g < num_gpus - 1; g++) {
        CUDA_CHECK(cudaSetDevice(g + 1));
        CUDA_CHECK(cudaMemcpy(
          halo_top_d[g + 1],
          halo_bottom_h + g * N,
          N * sizeof(float),
          cudaMemcpyHostToDevice
        ));
      }
      
      for (int g = 1; g < num_gpus; g++) {
        CUDA_CHECK(cudaSetDevice(g - 1));
        CUDA_CHECK(cudaMemcpy(
          halo_bottom_d[g - 1],
          halo_top_h + g * N,
          N * sizeof(float),
          cudaMemcpyHostToDevice
        ));
      }
    }
    
    // Launch Jacobi kernel on each GPU
    for (int g = 0; g < num_gpus; g++) {
      CUDA_CHECK(cudaSetDevice(g));
      
      int local_N = local_rows[g] * N;
      int blocks = (local_N + threads - 1) / threads;
      bool has_top = (g > 0);
      bool has_bottom = (g < num_gpus - 1);
      
      jacobi_2d_kernel<<<blocks, threads>>>(
        u_old_d[g], u_new_d[g], b_d[g],
        has_top ? halo_top_d[g] : NULL,
        has_bottom ? halo_bottom_d[g] : NULL,
        N, local_rows[g], row_offsets[g],
        has_top, has_bottom
      );
      CUDA_CHECK(cudaGetLastError());
    }
    
    // Synchronize all GPUs
    for (int g = 0; g < num_gpus; g++) {
      CUDA_CHECK(cudaSetDevice(g));
      CUDA_CHECK(cudaDeviceSynchronize());
    }
    
    // Swap buffers
    for (int g = 0; g < num_gpus; g++) {
      float *tmp = u_old_d[g];
      u_old_d[g] = u_new_d[g];
      u_new_d[g] = tmp;
    }
  }
  
  // Copy results back to host
  for (int g = 0; g < num_gpus; g++) {
    CUDA_CHECK(cudaSetDevice(g));
    for (int i = 0; i < local_rows[g]; i++) {
      int global_i = row_offsets[g] + i;
      CUDA_CHECK(cudaMemcpy(
        u + global_i * N,
        u_old_d[g] + i * N,
        N * sizeof(float),
        cudaMemcpyDeviceToHost
      ));
    }
  }
  
  // Synchronize all GPUs before timing
  for (int g = 0; g < num_gpus; g++) {
    CUDA_CHECK(cudaSetDevice(g));
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  
  const clock_t end = clock();
  
  printf("Multi-GPU 2D Jacobi Solver\n");
  printf("Time elapsed for %u iterations with %u×%u grid: %.3f seconds\n",
         iterations, N, N, (double)(end - start) / CLOCKS_PER_SEC);
  
  // Cleanup
  for (int g = 0; g < num_gpus; g++) {
    CUDA_CHECK(cudaSetDevice(g));
    CUDA_CHECK(cudaFree(u_old_d[g]));
    CUDA_CHECK(cudaFree(u_new_d[g]));
    CUDA_CHECK(cudaFree(b_d[g]));
    CUDA_CHECK(cudaFree(halo_top_d[g]));
    CUDA_CHECK(cudaFree(halo_bottom_d[g]));
  }
  
  free(u_old_d);
  free(u_new_d);
  free(b_d);
  free(halo_top_d);
  free(halo_bottom_d);
  if (halo_top_h) free(halo_top_h);
  if (halo_bottom_h) free(halo_bottom_h);
  free(row_offsets);
  free(local_rows);
}

int main(int argc, char *argv[]) {
  if (argc < 4 || argc > 5) {
    printf("Usage: %s N iterations mode [num_gpus]\n", argv[0]);
    printf("N: Size of square grid (N > 0)\n");
    printf("iterations: Number of Jacobi iterations (iterations > 0)\n");
    printf("mode: 0 = Multi-GPU only, 1 = Multi-GPU + CPU verification\n");
    printf("num_gpus: Number of GPUs to use (optional, uses all available if not specified)\n");
    return 1;
  }
  
  const unsigned int N = (unsigned int)atoi(argv[1]);
  if (N <= 0) {
    printf("Grid size must be positive.\n");
    return 1;
  }
  
  const unsigned int iterations = (unsigned int)atoi(argv[2]);
  if (iterations <= 0) {
    printf("Number of iterations must be greater than 0.\n");
    return 1;
  }
  
  const int mode = atoi(argv[3]);
  if (mode != 0 && mode != 1) {
    printf("Mode must be 0 or 1.\n");
    return 1;
  }
  
  int device_count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&device_count));
  
  int num_gpus = device_count;
  if (argc == 5) {
    num_gpus = atoi(argv[4]);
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
  
  if (num_gpus <= 0) {
    fprintf(stderr, "No GPUs available!\n");
    exit(1);
  }
  
  printf("2D Jacobi Solver - Multi-GPU Implementation\n");
  printf("Using %d GPU(s) for computation\n", num_gpus);
  printf("Grid size: %u×%u\n", N, N);
  printf("Iterations: %u\n", iterations);
  
  // Allocate and initialize solution and RHS
  float *u = (float *)calloc(N * N, sizeof(float));
  float *b = (float *)malloc(N * N * sizeof(float));
  
  if (!u || !b) {
    fprintf(stderr, "Cannot allocate arrays\n");
    exit(1);
  }
  
  // Initialize RHS (right-hand side)
  for (unsigned int i = 0; i < N * N; i++) {
    b[i] = 1.0f;  // Simple constant RHS
  }
  
  // Initialize boundary conditions
  for (unsigned int i = 0; i < N; i++) {
    u[index(0, i, N)] = 0.0f;        // Top boundary
    u[index(N - 1, i, N)] = 0.0f;    // Bottom boundary
    u[index(i, 0, N)] = 0.0f;        // Left boundary
    u[index(i, N - 1, N)] = 0.0f;    // Right boundary
  }
  
  float *u_cpu = NULL;
  if (mode == 1) {
    u_cpu = (float *)malloc(N * N * sizeof(float));
    if (!u_cpu) {
      fprintf(stderr, "Cannot allocate CPU verification array\n");
      exit(1);
    }
    memcpy(u_cpu, u, N * N * sizeof(float));
  }
  
  switch (mode) {
    case 0:
      printf("Multi-GPU version:\n");
      multi_gpu_jacobi_2d(u, b, N, iterations, num_gpus);
      break;
      
    case 1: {
      printf("Multi-GPU version with CPU verification:\n");
      clock_t start = clock();
      multi_gpu_jacobi_2d(u, b, N, iterations, num_gpus);
      clock_t end = clock();
      double gpu_time = (double)(end - start) / CLOCKS_PER_SEC;
      printf("Multi-GPU time taken = %.3f seconds\n", gpu_time);
      
      start = clock();
      seq_jacobi_2d(u_cpu, b, N, iterations);
      end = clock();
      double cpu_time = (double)(end - start) / CLOCKS_PER_SEC;
      printf("CPU sequential time taken = %.3f seconds\n", cpu_time);
      
      if (verify_results(u, u_cpu, N, 1e-4f)) {
        printf("VERIFICATION PASSED: GPU and CPU results match!\n");
      } else {
        printf("VERIFICATION FAILED: GPU and CPU results differ!\n");
        exit(1);
      }
      free(u_cpu);
      break;
    }
      
    default:
      printf("Invalid mode. Use 0 (Multi-GPU only) or 1 (Multi-GPU + verify)\n");
      exit(1);
  }
  
  free(u);
  free(b);
  
  return 0;
}

