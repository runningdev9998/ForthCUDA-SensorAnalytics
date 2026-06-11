/*
 * cuda_interface.h — C-compatible API for GPU-accelerated sensor statistics.
 *
 * A single entry point hides all CUDA resource management so that callers
 * (including GForth via FFI) never handle device pointers directly.
 */

#ifndef CUDA_INTERFACE_H
#define CUDA_INTERFACE_H

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Compute the arithmetic mean and population standard deviation of an
 * array of float sensor readings using CUDA.
 *
 * Parameters:
 *   h_data   — host pointer to the input array (n floats)
 *   n        — number of elements (must be > 0)
 *   out_mean — receives the computed mean
 *   out_std  — receives the computed standard deviation
 *
 * All GPU allocation, data transfer, kernel execution, and cleanup are
 * handled internally. On CUDA error the function prints a diagnostic and
 * sets both outputs to 0.0f.
 */
void compute_mean_and_std(const float* h_data, int n,
                          float* out_mean, float* out_std);

#ifdef __cplusplus
}
#endif

#endif /* CUDA_INTERFACE_H */
