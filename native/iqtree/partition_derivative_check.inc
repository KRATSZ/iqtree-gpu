#include <mutex>

namespace {

struct PartitionDerivativeCheck {
    std::mutex mutex;
    unsigned long evaluations = 0;
    unsigned long differing = 0;
    unsigned long nonfinite = 0;
    double max_gradient = 0;
    double max_curvature = 0;
    double max_scaled_gradient = 0;
    double max_scaled_curvature = 0;

    ~PartitionDerivativeCheck() {
        std::fprintf(stderr, "IQTREE_CUDA_PARTITION_DERIVATIVE_CHECK evaluations=%lu differing=%lu nonfinite=%lu"
            " max_gradient=%.17g max_curvature=%.17g max_scaled_gradient=%.17g max_scaled_curvature=%.17g\n",
            evaluations, differing, nonfinite, max_gradient, max_curvature, max_scaled_gradient, max_scaled_curvature);
    }
};

}  // namespace

bool iqtreeCudaPartitionDerivativeCheckSelected() {
    static const char *setting = std::getenv("IQTREE_CUDA_VERIFY_PARTITION_DERIVATIVES");
    return setting && std::strcmp(setting, "1") == 0;
}

void iqtreeCudaRecordPartitionDerivativeCheck(double gradient, double curvature, const IqGpuResult &gpu) {
    static PartitionDerivativeCheck check;
    std::lock_guard<std::mutex> lock(check.mutex);
    ++check.evaluations;
    if (!std::isfinite(gradient) || !std::isfinite(curvature)
        || !std::isfinite(gpu.first) || !std::isfinite(gpu.second)) {
        ++check.nonfinite;
        return;
    }
    const double gradient_error = std::abs(gradient - gpu.first);
    const double curvature_error = std::abs(curvature - gpu.second);
    check.differing += gradient_error != 0 || curvature_error != 0;
    check.max_gradient = std::max(check.max_gradient, gradient_error);
    check.max_curvature = std::max(check.max_curvature, curvature_error);
    check.max_scaled_gradient = std::max(check.max_scaled_gradient, gradient_error / std::max(1.0, std::abs(gradient)));
    check.max_scaled_curvature = std::max(check.max_scaled_curvature, curvature_error / std::max(1.0, std::abs(curvature)));
}
