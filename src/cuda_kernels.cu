/*
 * cuda_kernels.cu — GPU kernels for sensor batch statistics.
 *
 * Two kernels only:
 *   1. square_kernel   — element-wise squaring (for variance computation)
 *   2. reduce_sum_kernel — parallel reduction to compute the sum of an array
 *
 * Both use grid-stride loops so they handle arbitrary input sizes regardless
 * of grid dimensions.
 */

#include <cuda_runtime.h>

/* Element-wise squaring with coalesced global memory access.
 *
 * Consecutive threads read consecutive floats (coalesced), square them,
 * and write results to the output buffer. The grid-stride loop lets a
 * fixed-size grid process inputs larger than gridDim * blockDim. */
__global__ void square_kernel(const float* __restrict__ input,
                              float* __restrict__ output,
                              int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    for (int i = idx; i < n; i += stride) {
        float val = input[i];
        output[i] = val * val;
    }
}

/* Shared-memory parallel reduction to compute the sum of an array.
 *
 * Algorithm per block:
 *   1. Each thread accumulates a partial sum via grid-stride loop into
 *      shared memory.
 *   2. A tree-based reduction in shared memory collapses the block's
 *      partial sums down to a single value in sdata[0].
 *   3. Thread 0 of each block atomically adds its block result to the
 *      global output.
 *
 * atomicAdd on float is used for code brevity. For very high block counts
 * a two-pass host-side reduction would avoid atomic contention, but for
 * typical sensor batch sizes (≤ tens of millions) this is adequate. */
__global__ void reduce_sum_kernel(const float* __restrict__ input,
                                  float* __restrict__ partial_results,
                                  int n)
{
    extern __shared__ float sdata[];

    int tid    = threadIdx.x;
    int idx    = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    /* Phase 1: grid-stride accumulation into shared memory. */
    float sum = 0.0f;
    for (int i = idx; i < n; i += stride) {
        sum += input[i];
    }
    sdata[tid] = sum;
    __syncthreads();

    /* Phase 2: tree-based reduction within the block.
     * At each step, half the active threads add a neighbour's value.
     * The loop terminates when only thread 0 holds the total. */
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    /* Phase 3: block result → global accumulator. */
    if (tid == 0) {
        atomicAdd(partial_results, sdata[0]);
    }
}
