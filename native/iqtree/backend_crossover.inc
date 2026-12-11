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

std::string calibrated_workload(const Alignment &alignment, const Params &params, iqgpu::Workload &size, bool &all_distinct) {
    size = {alignment.getNSeq(), alignment.getNPattern(), 1};
    all_distinct = size[1] == alignment.getNSite();
    if (!alignment.isSuperAlignment())
        return params.model_name;
    if (params.partition_type != BRLEN_FIX)
        return {};
    const auto &partitions = static_cast<const SuperAlignment &>(alignment).partitions;
    size[1] = 0;
    size[2] = partitions.size();
    if (partitions.empty() || !partitions.front())
        return {};
    all_distinct = true;
    const auto &model = partitions.front()->model_name;
    for (const auto *part : partitions) {
        if (!part || part->model_name != model
            || part->getNPattern() > std::numeric_limits<std::size_t>::max() - size[1])
            return {};
        size[1] += part->getNPattern();
        all_distinct = all_distinct && part->getNPattern() == part->getNSite();
    }
    return model;
}

}  // namespace

bool iqtreeCudaAutoSelected() {
    return !iqgpu_runtime_failed() && auto_cuda.load(std::memory_order_relaxed);
}

void iqtreeCudaConfigureAuto(const Alignment *alignment) {
    static const char *backend = std::getenv("IQTREE_LIKELIHOOD_BACKEND");
    static const char *path = std::getenv("IQTREE_CUDA_AUTO_PROFILE");
    if (!path || !*path || (backend && std::strcmp(backend, "auto") != 0) || !alignment
        || iqgpu_runtime_failed()) {
        auto_cuda.store(false, std::memory_order_relaxed);
        return;
    }
    const auto &params = Params::getInstance();
    if (params.partition_file && !alignment->isSuperAlignment()) {
        auto_cuda.store(false, std::memory_order_relaxed);
        return;
    }

    struct Calibration {
        iqgpu::CrossoverProfile profile;
        bool valid;
    };
    static const Calibration calibration = [] {
        std::ifstream profile_file(path);
        Calibration result{};
        result.valid = iqgpu::read_crossover_profile(profile_file, result.profile);
        return result;
    }();
    static const auto cpu = host_cpu_model();
    const auto &profile = calibration.profile;
    iqgpu::Workload size{};
    bool all_distinct = false;
    const auto model = calibrated_workload(*alignment, params, size, all_distinct);
    bool use_cuda = false;
    const char *reason = "outside calibration";
    if (!calibration.valid) {
        reason = "profile unavailable or invalid";
    } else if (!profile.distinct_patterns && !all_distinct) {
        reason = "profile requires distinct pattern calibration";
    } else if (profile.threads == params.num_threads && profile.cpu == cpu && !model.empty()) {
        const auto rule = profile.rules.find(model);
        if (rule != profile.rules.end()) {
            reason = "fitted CPU preference or input outside measured range";
            if (rule->second.selects_cuda(size)
                && shouldUseCudaOffload(size[1], size[0], alignment->num_states, 1, false)) {
                static const bool gpu_matches = iqgpu_matches_calibrated_device(profile.gpu.c_str());
                use_cuda = gpu_matches && !iqgpu_runtime_failed();
                reason = use_cuda ? "calibrated GPU preference" : "calibrated GPU unavailable";
            }
        }
    }
    auto_cuda.store(use_cuda, std::memory_order_relaxed);
    if (cuda_option_enabled("IQTREE_CUDA_TRACE")) {
        static std::mutex report_mutex;
        static iqgpu::Workload previous_size{};
        static std::string previous_model;
        static const char *previous_reason = nullptr;
        std::lock_guard<std::mutex> lock(report_mutex);
        if (size != previous_size || model != previous_model || reason != previous_reason) {
            std::fprintf(stderr,
                "IQTREE_CUDA_AUTO backend=%s taxa=%zu patterns=%zu partitions=%zu model=%s reason=%s\n",
                use_cuda ? "cuda" : "cpu", size[0], size[1], size[2], model.c_str(), reason);
            previous_size = size;
            previous_model = model;
            previous_reason = reason;
        }
    }
}
