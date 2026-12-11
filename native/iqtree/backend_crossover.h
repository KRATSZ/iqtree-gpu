#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <istream>
#include <locale>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>

namespace iqgpu {

using Workload = std::array<std::size_t, 3>; // taxa, distinct patterns, partitions

struct CrossoverRule {
    double intercept = 0;
    double margin = 0;
    std::array<double, 3> slopes{};
    Workload minimum{};
    Workload maximum{};

    bool selects_cuda(const Workload &size) const {
        double prediction = intercept;
        for (std::size_t i = 0; i < size.size(); ++i) {
            if (size[i] < minimum[i] || size[i] > maximum[i])
                return false;
            prediction += slopes[i] * std::log2(double(size[i]));
        }
        return prediction > margin;
    }
};

struct CrossoverProfile {
    std::string cpu;
    std::string gpu;
    int threads = 0;
    bool distinct_patterns = false;
    std::unordered_map<std::string, CrossoverRule> rules;
};

inline bool read_crossover_profile(std::istream &in, CrossoverProfile &result) {
    using std::getline;
    CrossoverProfile profile;
    std::string line;
    if (!getline(in, line) || (line != "IQTREE_CUDA_AUTO_V1" && line != "IQTREE_CUDA_AUTO_V2"))
        return false;
    profile.distinct_patterns = line == "IQTREE_CUDA_AUTO_V2";
    if (!getline(in, profile.cpu) || profile.cpu.empty()
        || !getline(in, profile.gpu) || profile.gpu.empty()
        || !getline(in, line))
        return false;
    std::istringstream thread_line(line);
    if (!(thread_line >> profile.threads) || profile.threads < 1
        || !(thread_line >> std::ws).eof())
        return false;

    while (getline(in, line)) {
        std::istringstream row(line);
        row.imbue(std::locale::classic());
        std::string model;
        CrossoverRule rule;
        if (!(row >> model >> rule.intercept >> rule.margin)
            || !std::isfinite(rule.intercept) || !std::isfinite(rule.margin) || rule.margin < 0)
            return false;
        for (auto &weight : rule.slopes) {
            if (!(row >> weight) || !std::isfinite(weight))
                return false;
        }
        for (std::size_t i = 0; i < rule.minimum.size(); ++i) {
            long long low, high;
            if (!(row >> low >> high) || low < 1 || high < low)
                return false;
            rule.minimum[i] = std::size_t(low);
            rule.maximum[i] = std::size_t(high);
        }
        if (!(row >> std::ws).eof() || !profile.rules.emplace(model, rule).second)
            return false;
    }
    if (!in.eof() || in.bad())
        return false;
    result = std::move(profile);
    return true;
}

}  // namespace iqgpu
