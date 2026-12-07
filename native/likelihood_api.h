#pragma once

#include <cstdint>

// Backend boundary. No CUDA or IQ-TREE types cross it.
struct IqGpuOperation {
    int destination;
    int left;       // Negative values encode tips as -(tip + 1).
    int left_matrix;
    int right;
    int right_matrix;
};

struct IqGpuResult {
    double log_likelihood;
    double first;
    double second;
};

extern "C" {
int iqgpu_available();
int iqgpu_runtime_failed();
int iqgpu_take_cuda_failure();  // Read and clear the calling thread's CUDA error flag.
// The last operation evaluates the root across its right-hand edge.
// One caller at a time may use a context, on the CUDA device that created it.
void *iqgpu_create(int states, int categories, int patterns, int tips, int slots, int matrices,
                   const IqGpuOperation *operations, int operation_count,
                   const std::uint64_t *tip_masks, const double *pattern_weights,
                   const double *frequencies, const double *category_weights);
int iqgpu_set_plan(void *context, int slots, const IqGpuOperation *operations, int operation_count);
int iqgpu_set_matrices(void *context, const double *matrices);
int iqgpu_set_matrix(void *context, int index, const double *matrix);
int iqgpu_score(void *context, const double *first, const double *second,
                IqGpuResult *result, double *site_log_likelihoods);
const char *iqgpu_error();
void iqgpu_destroy(void *context);
}
