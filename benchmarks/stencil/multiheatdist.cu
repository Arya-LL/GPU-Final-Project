#include <cuda.h>
#include <stdlib.h>
#include <stdio.h>
#include <time.h>
#include <string.h>
#include <math.h>

#define index(i, j, N)  ((i)*(N)) + (j)
#define BLOCK_SIZE 16
#define TILE_SIZE (BLOCK_SIZE + 2)
static void cudaCheck(const cudaError_t err, const char *file, const int line) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error in %s:%d: %s\n", file, line, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
}
#define CUDA_CHECK(call) cudaCheck(call, __FILE__, __LINE__)

void seq_heat_dist(float *, unsigned int, unsigned int);
void multi_gpu_heat_dist(float *, unsigned int, unsigned int, int);
int verify_results(float *gpu_result, float *cpu_result, unsigned int N, float tolerance);
void setup_p2p_access(int num_gpus, bool *use_p2p);
void perform_halo_exchange(float **d_next, int *local_ny, int N, int num_gpus, bool use_p2p, float *halo_temp);
__global__ void heat_dis_util_multi_gpu(float* old_plg, float* new_plg, int nx, int ny, int pitch, int global_N, int global_start_row);

void seq_heat_dist(float * playground, unsigned int N, unsigned int iterations)
{
  int i, j, k;
  int upper = N-1;
  unsigned int num_bytes = N*N*sizeof(float);
  
  float * temp = (float *)calloc(N*N, sizeof(float));
  if( !temp )
  {
   fprintf(stderr, " Cannot allocate temp %u x %u array\n", N, N);
   exit(1);
  }
  
  memcpy((void *)temp, (void *) playground, num_bytes);
  
  for( k = 0; k < iterations; k++)
  {
    for(i = 1; i < upper; i++)
      for(j = 1; j < upper; j++)
	temp[index(i,j,N)] = (playground[index(i-1,j,N)] + 
	                      playground[index(i+1,j,N)] + 
			      playground[index(i,j-1,N)] + 
			      playground[index(i,j+1,N)])/4.0;
    memcpy((void *)playground, (void *) temp, num_bytes);
  }
  
  free(temp);
}

int verify_results(float *gpu_result, float *cpu_result, unsigned int N, float tolerance) {
  for (unsigned int i = 0; i < N; i++) {
    for (unsigned int j = 0; j < N; j++) {
      float diff = fabsf(gpu_result[index(i,j,N)] - cpu_result[index(i,j,N)]);
      if (diff > tolerance) {
        return 0;
      }
    }
  }
  return 1;
}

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
    printf("Using P2P access between GPUs\n");
  } else {
    printf("P2P not available, using host-mediated transfers\n");
  }
}

void perform_halo_exchange(float **d_next, int *local_ny, int N, int num_gpus, bool use_p2p, float *halo_temp) {
  if (num_gpus <= 1) {
    return;
  }
  
  for (int g = 0; g < num_gpus; g++) {
    if (g + 1 < num_gpus) {
      float* my_bottom = d_next[g] + (size_t)(local_ny[g] - 2) * N;
      float* next_top = d_next[g + 1];
      
      if (use_p2p) {
        CUDA_CHECK(cudaMemcpyPeer(next_top, g + 1, my_bottom, g, N * sizeof(float)));
      } else {
        CUDA_CHECK(cudaSetDevice(g));
        CUDA_CHECK(cudaMemcpy(halo_temp, my_bottom, N * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaSetDevice(g + 1));
        CUDA_CHECK(cudaMemcpy(next_top, halo_temp, N * sizeof(float), cudaMemcpyHostToDevice));
      }
    }
    
    if (g - 1 >= 0) {
      float* my_top = d_next[g] + (size_t)1 * N;
      float* prev_bottom = d_next[g - 1] + (size_t)(local_ny[g - 1] - 1) * N;
      
      if (use_p2p) {
        CUDA_CHECK(cudaMemcpyPeer(prev_bottom, g - 1, my_top, g, N * sizeof(float)));
      } else {
        CUDA_CHECK(cudaSetDevice(g));
        CUDA_CHECK(cudaMemcpy(halo_temp, my_top, N * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaSetDevice(g - 1));
        CUDA_CHECK(cudaMemcpy(prev_bottom, halo_temp, N * sizeof(float), cudaMemcpyHostToDevice));
      }
    }
  }
}

__global__ void heat_dis_util_multi_gpu(float* old_plg, float* new_plg, int nx, int ny, int pitch, int global_N, int global_start_row) {
  extern __shared__ float tile[];
  
  int tx = threadIdx.x;
  int ty = threadIdx.y;
  int block_start_i = blockIdx.y * blockDim.y;
  int block_start_j = blockIdx.x * blockDim.x;
  int elements_per_thread = (TILE_SIZE * TILE_SIZE + blockDim.x * blockDim.y - 1) / (blockDim.x * blockDim.y);
  
  for (int load = 0; load < elements_per_thread; load++) {
    int linear_idx = (ty * blockDim.x + tx) * elements_per_thread + load;
    if (linear_idx < TILE_SIZE * TILE_SIZE) {
      int tile_i = linear_idx / TILE_SIZE;
      int tile_j = linear_idx % TILE_SIZE;
      int local_i = block_start_i + tile_i - 1;
      int local_j = block_start_j + tile_j - 1;
      
      if (local_i >= 0 && local_i < ny && local_j >= 0 && local_j < nx) {
        tile[linear_idx] = old_plg[local_i * pitch + local_j];
      } else {
        tile[linear_idx] = 0.0f;
      }
    }
  }
  
  __syncthreads();
  
  int local_i = block_start_i + ty;
  int local_j = block_start_j + tx;
  int global_i = global_start_row + (local_i - 1);
  
  if (local_i > 0 && local_i < ny - 1 && local_j > 0 && local_j < nx - 1 &&
      global_i > 0 && global_i < global_N - 1) {
    int tile_idx = (ty + 1) * TILE_SIZE + (tx + 1);
    float up    = tile[tile_idx - TILE_SIZE];
    float down  = tile[tile_idx + TILE_SIZE];
    float left  = tile[tile_idx - 1];
    float right = tile[tile_idx + 1];
    float new_val = (up + down + left + right) / 4.0f;
    new_plg[local_i * pitch + local_j] = new_val;
  }
}

void multi_gpu_heat_dist(float * playground, unsigned int N, unsigned int iterations, int num_gpus)
{
  int baseRows = N / num_gpus;
  int extra = N % num_gpus;
  
  int *interior_ny = (int *)malloc(num_gpus * sizeof(int));
  int *local_ny = (int *)malloc(num_gpus * sizeof(int));
  int *start_row = (int *)malloc(num_gpus * sizeof(int));
  float **d_curr = (float **)malloc(num_gpus * sizeof(float *));
  float **d_next = (float **)malloc(num_gpus * sizeof(float *));
  
  int rowOffset = 0;
  for (int g = 0; g < num_gpus; g++) {
    interior_ny[g] = baseRows + (g < extra ? 1 : 0);
    start_row[g] = rowOffset;
    rowOffset += interior_ny[g];
    local_ny[g] = interior_ny[g] + 2;
  }
  
  float *top_boundary = (float *)malloc(N * sizeof(float));
  float *bottom_boundary = (float *)malloc(N * sizeof(float));
  for (int j = 0; j < N; j++) {
    top_boundary[j] = 120.0f;
    bottom_boundary[j] = 130.0f;
  }
  
  for (int g = 0; g < num_gpus; g++) {
    CUDA_CHECK(cudaSetDevice(g));
    
    size_t bytes = (size_t)N * local_ny[g] * sizeof(float);
    CUDA_CHECK(cudaMalloc((void **)&d_curr[g], bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_next[g], bytes));
    CUDA_CHECK(cudaMemset(d_curr[g], 0, bytes));
    CUDA_CHECK(cudaMemset(d_next[g], 0, bytes));
    
    for (int local_y = 0; local_y < interior_ny[g]; local_y++) {
      int global_y = start_row[g] + local_y;
      const float* src = &playground[index(global_y, 0, N)];
      float* dst_curr = d_curr[g] + (size_t)(local_y + 1) * N;
      float* dst_next = d_next[g] + (size_t)(local_y + 1) * N;
      CUDA_CHECK(cudaMemcpy(dst_curr, src, N * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dst_next, src, N * sizeof(float), cudaMemcpyHostToDevice));
    }
    
    if (g == 0) {
      CUDA_CHECK(cudaMemcpy(d_curr[g], top_boundary, N * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_next[g], top_boundary, N * sizeof(float), cudaMemcpyHostToDevice));
    }
    
    if (g == num_gpus - 1) {
      float* dst_curr = d_curr[g] + (size_t)(local_ny[g] - 1) * N;
      float* dst_next = d_next[g] + (size_t)(local_ny[g] - 1) * N;
      CUDA_CHECK(cudaMemcpy(dst_curr, bottom_boundary, N * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dst_next, bottom_boundary, N * sizeof(float), cudaMemcpyHostToDevice));
    }
  }
  
  bool use_p2p = false;
  setup_p2p_access(num_gpus, &use_p2p);
  
  dim3 block(BLOCK_SIZE, BLOCK_SIZE);
  size_t sharedMemSize = TILE_SIZE * TILE_SIZE * sizeof(float);
  
  float *halo_temp = NULL;
  if (!use_p2p && num_gpus > 1) {
    halo_temp = (float *)malloc(N * sizeof(float));
  }
  
  for (int itr = 0; itr < iterations; itr++) {
    for (int g = 0; g < num_gpus; g++) {
      CUDA_CHECK(cudaSetDevice(g));
      int ny_interior = local_ny[g] - 2;
      dim3 grid((N + block.x - 1) / block.x, (ny_interior + block.y - 1) / block.y);
      heat_dis_util_multi_gpu<<<grid, block, sharedMemSize>>>(
        d_curr[g], d_next[g], N, local_ny[g], N, N, start_row[g]);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaDeviceSynchronize());
    }
    
    perform_halo_exchange(d_next, local_ny, N, num_gpus, use_p2p, halo_temp);
    
    if (num_gpus > 1) {
      CUDA_CHECK(cudaSetDevice(0));
      CUDA_CHECK(cudaMemcpy(d_next[0], top_boundary, N * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaSetDevice(num_gpus - 1));
      float* dst = d_next[num_gpus - 1] + (size_t)(local_ny[num_gpus - 1] - 1) * N;
      CUDA_CHECK(cudaMemcpy(dst, bottom_boundary, N * sizeof(float), cudaMemcpyHostToDevice));
    }
    
    for (int g = 0; g < num_gpus; g++) {
      float* tmp = d_curr[g];
      d_curr[g] = d_next[g];
      d_next[g] = tmp;
    }
  }
  
  if (halo_temp) {
    free(halo_temp);
  }
  
  for (int g = 0; g < num_gpus; g++) {
    CUDA_CHECK(cudaSetDevice(g));
    for (int local_y = 0; local_y < interior_ny[g]; local_y++) {
      int global_y = start_row[g] + local_y;
      const float* src = d_curr[g] + (size_t)(local_y + 1) * N;
      float* dst = &playground[index(global_y, 0, N)];
      CUDA_CHECK(cudaMemcpy(dst, src, N * sizeof(float), cudaMemcpyDeviceToHost));
    }
  }
  
  for (int g = 0; g < num_gpus; g++) {
    CUDA_CHECK(cudaSetDevice(g));
    CUDA_CHECK(cudaFree(d_curr[g]));
    CUDA_CHECK(cudaFree(d_next[g]));
  }
  
  free(interior_ny);
  free(local_ny);
  free(start_row);
  free(d_curr);
  free(d_next);
  free(top_boundary);
  free(bottom_boundary);
}

int main(int argc, char * argv[])
{
  unsigned int N;
  int type_of_device = 0;
  int iterations = 0;
  int num_gpus = 0;
  int i;
  float * playground; 
  double time_taken;
  clock_t start, end;
  
  if(argc < 4 || argc > 5)
  {
    fprintf(stderr, "usage: multiheatdist num  iterations  mode [num_gpus]\n");
    fprintf(stderr, "num = dimension of the square matrix (50 and up)\n");
    fprintf(stderr, "iterations = number of iterations till stopping (1 and up)\n");
    fprintf(stderr, "mode = 0: Multi-GPU only, 1: Multi-GPU + CPU verification\n");
    fprintf(stderr, "num_gpus = number of GPUs to use (optional, uses all available if not specified)\n");
    exit(1);
  }
  
  type_of_device = atoi(argv[3]);
  N = (unsigned int) atoi(argv[1]);
  iterations = (unsigned int) atoi(argv[2]);
  
  int device_count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&device_count));
  
  if (argc == 5) {
    num_gpus = atoi(argv[4]);
    if (num_gpus <= 0) {
      printf("Number of GPUs must be greater than 0.\n");
      exit(1);
    }
    if (num_gpus > device_count) {
      printf("Requested %d GPUs but only %d available. Using %d GPUs.\n",
             num_gpus, device_count, device_count);
      num_gpus = device_count;
    }
  } else {
    num_gpus = device_count;
  }
  
  if (num_gpus <= 0) {
    fprintf(stderr, "No GPUs available!\n");
    exit(1);
  }
  
  printf("Multi-GPU Heat Distribution Simulation\n");
  printf("Using %d GPU(s) for computation\n", num_gpus);
  
  playground = (float *)calloc(N*N, sizeof(float));
  if( !playground )
  {
   fprintf(stderr, " Cannot allocate the %u x %u array\n", N, N);
   exit(1);
  }
  
  for(i = 0; i < N; i++)
    playground[index(0,i,N)] = 120;
  for(i = 0; i < N; i++)
    playground[index(N-1,i,N)] = 130;
  for(i = 1; i < N-1; i++)
    playground[index(i,0,N)] = 70;
  for(i = 1; i < N-1; i++)
    playground[index(i,N-1,N)] = 70;

  float *playground_cpu = NULL;
  if (type_of_device == 1) {
    playground_cpu = (float *)calloc(N*N, sizeof(float));
    if (!playground_cpu) {
      fprintf(stderr, "Cannot allocate CPU verification array\n");
      exit(1);
    }
    memcpy(playground_cpu, playground, N*N*sizeof(float));
  }

  switch(type_of_device)
  {
	case 0: printf("Multi-GPU version:\n");
			start = clock();
			multi_gpu_heat_dist(playground, N, iterations, num_gpus);
			for (int g = 0; g < num_gpus; g++) {
			  CUDA_CHECK(cudaSetDevice(g));
			  CUDA_CHECK(cudaDeviceSynchronize());
			}
			end = clock();
			time_taken = ((double)(end - start))/ CLOCKS_PER_SEC;
			printf("Multi-GPU time taken = %lf\n", time_taken);
			break;
		
	case 1: printf("Multi-GPU version with CPU verification:\n");
			start = clock();
			multi_gpu_heat_dist(playground, N, iterations, num_gpus);
			for (int g = 0; g < num_gpus; g++) {
			  CUDA_CHECK(cudaSetDevice(g));
			  CUDA_CHECK(cudaDeviceSynchronize());
			}
			end = clock();
			time_taken = ((double)(end - start))/ CLOCKS_PER_SEC;
			printf("Multi-GPU time taken = %lf\n", time_taken);
			
			start = clock();
			seq_heat_dist(playground_cpu, N, iterations);
			end = clock();
			time_taken = ((double)(end - start))/ CLOCKS_PER_SEC;
			printf("CPU sequential time taken = %lf\n", time_taken);
			
			if (verify_results(playground, playground_cpu, N, 1e-5f)) {
			  printf("VERIFICATION PASSED: GPU and CPU results match!\n");
			} else {
			  printf("VERIFICATION FAILED: GPU and CPU results differ!\n");
			  exit(1);
			}
			free(playground_cpu);
			break;

	default: printf("Invalid mode. Use 0 (Multi-GPU only) or 1 (Multi-GPU + verify)\n");
			 exit(1);
  }
  
  free(playground);
  return 0;
}
