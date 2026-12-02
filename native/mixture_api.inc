// All partials use IQ-TREE's SIMD-packed layout. Leaf values index by symbol.
#include <cstddef>

struct IqGpuMixtureSide {
    const double *values;
    const double *matrices;
    const std::uint16_t *scale;
    const int *tips;
};

struct IqGpuMixtureThetaLease;

extern "C" {
int iqgpu_mixture_prune(const IqGpuMixtureSide *left, const IqGpuMixtureSide *right,
    const double *inverse, const double *invariant, int patterns, int width, int categories,
    int rates_per_component, int inverse_stride, int state_count, int fused, int safe,
    double floor, int scale_exp, double *output, std::uint16_t *output_scale);
int iqgpu_mixture_root(const double *first, const double *second, const double *coefficients,
    const int *tips, int state_count, int patterns, int width, int categories, int model_states,
    int fused, double *output);
int iqgpu_mixture_sites(const double *theta, const double *coefficients, const double *invariant,
    int patterns, int width, int terms, int fused, double *first, double *curvatures);
void iqgpu_mixture_theta_begin(const void *tree);
void iqgpu_mixture_theta_end(const void *tree);
std::size_t iqgpu_mixture_theta_epoch(const void *tree, bool recompute);
IqGpuMixtureThetaLease *iqgpu_mixture_theta_acquire(std::size_t epoch, const double *theta,
    int patterns, int terms, int packets);
void iqgpu_mixture_theta_release(IqGpuMixtureThetaLease *lease);
int iqgpu_mixture_sites_resident(const double *theta, const double *coefficients, const double *invariant,
    int patterns, int width, int terms, int fused, double *first, double *curvatures,
    IqGpuMixtureThetaLease *lease, int packet, int pattern_offset);
int iqgpu_mixture_likelihood(const double *theta, const double *coefficients, int patterns, int width,
                             int terms, int fused, double *output);
}
