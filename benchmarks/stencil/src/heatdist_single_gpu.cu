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
    fprintf(stderr, "CUDA error in %s:%d: %s\n", file, line,
            cudaGetErrorString(err));
    exit(EXIT_FAILURE);
  }
}

#define CUDA_CHECK(call) cudaCheck(call, __FILE__, __LINE__)

void  seq_heat_dist(float *, unsigned int, unsigned int);
void  gpu_heat_dist(float *, unsigned int, unsigned int);
int verify_results(float *gpu_result, float *cpu_result, unsigned int N, float tolerance);

int main(int argc, char * argv[])
{
  unsigned int N;
  int type_of_device = 0;
  int iterations = 0;
  int i;
  float * playground; 
  double time_taken;
  clock_t start, end;
  
  if(argc < 4 || argc > 5)
  {
    fprintf(stderr, "usage: heatdist num  iterations  mode [device_id]\n");
    fprintf(stderr, "num = dimension of the square matrix (50 and up)\n");
    fprintf(stderr, "iterations = number of iterations till stopping (1 and up)\n");
    fprintf(stderr, "mode = 0: GPU only, 1: GPU + CPU verification\n");
    fprintf(stderr, "device_id = GPU device to use (optional, defaults to 0)\n");
    exit(1);
  }
  
  type_of_device = atoi(argv[3]);
  N = (unsigned int) atoi(argv[1]);
  iterations = (unsigned int) atoi(argv[2]);
  
  int device_id = 0;
  if (argc == 5) {
    device_id = atoi(argv[4]);
  }
  CUDA_CHECK(cudaSetDevice(device_id));
  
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
	case 0: printf("Single-GPU Heat Distribution\n");
			start = clock();
			gpu_heat_dist(playground, N, iterations); 
			cudaDeviceSynchronize();
			end = clock();
			break;
		
	case 1: printf("GPU version with CPU verification:\n");
			start = clock();
			gpu_heat_dist(playground, N, iterations); 
			cudaDeviceSynchronize();
			end = clock();
			time_taken = ((double)(end - start))/ CLOCKS_PER_SEC;
			printf("GPU time taken = %lf\n", time_taken);
			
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

	default: printf("Invalid mode. Use 0 (GPU only) or 1 (GPU + verify)\n");
			 exit(1);
  }
  
  if (type_of_device == 0) {
    time_taken = ((double)(end - start))/ CLOCKS_PER_SEC;
    printf("Time elapsed for %u iterations with %u×%u grid: %.3f seconds\n",
           iterations, N, N, time_taken);
  }
  
  free(playground);
  return 0;
}

void  seq_heat_dist(float * playground, unsigned int N, unsigned int iterations)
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

__global__ void heat_dis_util(float* old_plg, float* new_plg, int N) {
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
      int global_i = block_start_i + tile_i - 1;
      int global_j = block_start_j + tile_j - 1;
      
      if (global_i >= 0 && global_i < N && global_j >= 0 && global_j < N) {
        tile[linear_idx] = old_plg[index(global_i, global_j, N)];
      } else {
        tile[linear_idx] = 0.0f;
      }
    }
  }
  
  __syncthreads();
  
  int output_i = block_start_i + ty;
  int output_j = block_start_j + tx;
  
  if (output_i > 0 && output_i < N - 1 && output_j > 0 && output_j < N - 1) {
    int tile_idx = (ty + 1) * TILE_SIZE + (tx + 1);
    float up    = tile[tile_idx - TILE_SIZE];
    float down  = tile[tile_idx + TILE_SIZE];
    float left  = tile[tile_idx - 1];
    float right = tile[tile_idx + 1];
    float new_val = (up + down + left + right) / 4.0f;
    new_plg[index(output_i, output_j, N)] = new_val;
  }
}

void  gpu_heat_dist(float * playground, unsigned int N, unsigned int iterations)
{
  size_t bt = N * N * sizeof(float);
  float *old_plg, *new_plg;
  CUDA_CHECK(cudaMalloc((void **)&old_plg, bt));
  CUDA_CHECK(cudaMalloc((void **)&new_plg, bt));
  CUDA_CHECK(cudaMemcpy(old_plg, playground, bt, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(new_plg, old_plg, bt, cudaMemcpyDeviceToDevice));

  dim3 block(BLOCK_SIZE, BLOCK_SIZE);
  dim3 grid((N + block.x - 1) / block.x, (N + block.y - 1) / block.y);
  size_t sharedMemSize = TILE_SIZE * TILE_SIZE * sizeof(float);

  for (int itr = 0; itr < iterations; itr+=1) {
      heat_dis_util<<<grid, block, sharedMemSize>>>(old_plg, new_plg, (int)N);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaDeviceSynchronize());
      float* tmp = old_plg;
      old_plg = new_plg;
      new_plg = tmp;
  }

  CUDA_CHECK(cudaMemcpy(playground, old_plg, bt, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(old_plg));
  CUDA_CHECK(cudaFree(new_plg));
}
