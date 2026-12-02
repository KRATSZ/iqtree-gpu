#include "backend_crossover.h"
#include "alignment/superalignment.h"
#include <fstream>
#include <mutex>

bool iqgpu_matches_calibrated_device(const char *name);

namespace {

std::atomic<bool> auto_cuda{false};

std::string host_cpu_model() {
    std::ifstream cpuinfo("/proc/cpuinfo");
    std::string line;
    while (std::getline(cpuinfo, line)) {
        if (line.compare(0, 10, "model name") == 0) {
            auto key_end = line.find(':');
            if (key_end != std::string::npos) {
                auto value = line.find_first_not_of(" \t", key_end + 1);
                if (value != std::string::npos)
                    return line.substr(value);
            }
        }
    }
    return {};
}

std::string calibrated_workload(const Alignment &alignment, const Params &params, iqgpu::Workload &size) {
    size = {alignment.getNSeq(), alignment.getNSite(), 1};
    if (!alignment.isSuperAlignment())
        return params.model_name;
    if (params.partition_type != BRLEN_FIX)
        return {};
    const auto &partitions = static_cast<const SuperAlignment &>(alignment).partitions;
    size[1] = 0;
    size[2] = partitions.size();
    if (partitions.empty())
        return {};
    const auto &model = partitions.front()->model_name;
    for (const auto *part : partitions) {
        if (part->model_name != model)
            return {};
        size[1] += part->getNSite();
    }
    return model;
}

}  // namespace

bool iqtreeCudaAutoSelected() {
    return auto_cuda.load(std::memory_order_relaxed);
}

void iqtreeCudaConfigureAuto(const Alignment *alignment) {
    static const char *backend = std::getenv("IQTREE_LIKELIHOOD_BACKEND");
    static const char *path = std::getenv("IQTREE_CUDA_AUTO_PROFILE");
    if (!path || !*path || (backend && std::strcmp(backend, "auto") != 0) || !alignment)
        return;
    const auto &params = Params::getInstance();
    if (params.partition_file && !alignment->isSuperAlignment())
        return;

    static std::once_flag initialized;
    std::call_once(initialized, [&] {
        iqgpu::Workload size{};
        const auto model = calibrated_workload(*alignment, params, size);
        std::ifstream profile_file(path);
        iqgpu::CrossoverProfile profile;
        const char *reason = "outside calibration";
        if (!iqgpu::read_crossover_profile(profile_file, profile)) {
            reason = "profile unavailable or invalid";
        } else if (profile.threads == params.num_threads && profile.cpu == host_cpu_model()
            && params.numInitTrees == 2 && params.min_iterations == 2
            && params.stop_condition == SC_FIXED_ITERATION && !params.gbo_replicates
            && !params.user_file && params.num_runs == 1) {
            const auto rule = profile.rules.find(model);
            if (rule != profile.rules.end()) {
                reason = "fitted CPU preference or input outside measured range";
                if (rule->second.selects_cuda(size)) {
                    if (iqgpu_matches_calibrated_device(profile.gpu.c_str())) {
                        auto_cuda.store(true, std::memory_order_relaxed);
                        reason = "calibrated GPU preference";
                    } else {
                        reason = "calibrated GPU unavailable";
                    }
                }
            }
        }
        if (std::getenv("IQTREE_CUDA_TRACE")) {
            std::fprintf(stderr,
                "IQTREE_CUDA_AUTO backend=%s taxa=%zu sites=%zu partitions=%zu model=%s reason=%s\n",
                iqtreeCudaAutoSelected() ? "cuda" : "cpu", size[0], size[1], size[2], model.c_str(), reason);
        }
    });
}
