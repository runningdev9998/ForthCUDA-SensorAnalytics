/*
 * cuda_interface.cu — Implementation of the C-compatible API.
 *
 * Orchestrates four kernel launches to compute mean and standard deviation:
 *   1. reduce_sum_kernel on raw data       → sum   → mean = sum / n
 *   2. square_kernel on raw data           → squared values
 *   3. reduce_sum_kernel on squared data   → sum_sq
 *   4. Host computes: variance = sum_sq/n − mean²; std = sqrt(variance)
 *
 * All device memory is allocated and freed within this single function.
 */

#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>
#include "cuda_interface.h"

/* Kernel declarations (defined in cuda_kernels.cu). */
__global__ void square_kernel(const float* __restrict__ input,
                              float* __restrict__ output, int n);
__global__ void reduce_sum_kernel(const float* __restrict__ input,
                                  float* __restrict__ partial_results, int n);

/* Macro for concise CUDA error checking with goto-based cleanup. */
#define CUDA_CHECK(call, label)                                         \
    do {                                                                \
        cudaError_t err = (call);                                       \
        if (err != cudaSuccess) {                                       \
            fprintf(stderr, "CUDA error at %s:%d — %s\n",              \
                    __FILE__, __LINE__, cudaGetErrorString(err));        \
            goto label;                                                 \
        }                                                               \
    } while (0)

static const int BLOCK_SIZE = 256;

extern "C"
void compute_mean_and_std(const float* h_data, int n,
                          float* out_mean, float* out_std)
{
    *out_mean = 0.0f;
    *out_std  = 0.0f;

    if (n <= 0 || h_data == NULL)
        return;

    float* d_data   = NULL;
    float* d_sq     = NULL;
    float* d_sum    = NULL;

    size_t data_bytes = (size_t)n * sizeof(float);
    size_t smem_bytes = BLOCK_SIZE * sizeof(float);
    int grid_size     = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

    /* --- Allocate device buffers --- */
    CUDA_CHECK(cudaMalloc(&d_data, data_bytes), cleanup);
    CUDA_CHECK(cudaMalloc(&d_sq,   data_bytes), cleanup);
    CUDA_CHECK(cudaMalloc(&d_sum,  sizeof(float)), cleanup);

    /* --- Transfer sensor data to device --- */
    CUDA_CHECK(cudaMemcpy(d_data, h_data, data_bytes,
                          cudaMemcpyHostToDevice), cleanup);

    /* --- Step 1: Reduce raw data to obtain sum → mean --- */
    float h_sum = 0.0f;
    CUDA_CHECK(cudaMemcpy(d_sum, &h_sum, sizeof(float),
                          cudaMemcpyHostToDevice), cleanup);

    reduce_sum_kernel<<<grid_size, BLOCK_SIZE, smem_bytes>>>(
        d_data, d_sum, n);
    CUDA_CHECK(cudaGetLastError(), cleanup);

    CUDA_CHECK(cudaMemcpy(&h_sum, d_sum, sizeof(float),
                          cudaMemcpyDeviceToHost), cleanup);

    float mean = h_sum / (float)n;

    /* --- Step 2: Square every element --- */
    square_kernel<<<grid_size, BLOCK_SIZE>>>(d_data, d_sq, n);
    CUDA_CHECK(cudaGetLastError(), cleanup);

    /* --- Step 3: Reduce squared values to obtain sum of squares --- */
    float h_sum_sq = 0.0f;
    CUDA_CHECK(cudaMemcpy(d_sum, &h_sum_sq, sizeof(float),
                          cudaMemcpyHostToDevice), cleanup);

    reduce_sum_kernel<<<grid_size, BLOCK_SIZE, smem_bytes>>>(
        d_sq, d_sum, n);
    CUDA_CHECK(cudaGetLastError(), cleanup);

    CUDA_CHECK(cudaMemcpy(&h_sum_sq, d_sum, sizeof(float),
                          cudaMemcpyDeviceToHost), cleanup);

    /* --- Step 4: Compute variance and standard deviation on host --- */
    float variance = (h_sum_sq / (float)n) - (mean * mean);
    if (variance < 0.0f) variance = 0.0f;  /* Guard against float rounding */

    *out_mean = mean;
    *out_std  = sqrtf(variance);

cleanup:
    if (d_data) cudaFree(d_data);
    if (d_sq)   cudaFree(d_sq);
    if (d_sum)  cudaFree(d_sum);
}
