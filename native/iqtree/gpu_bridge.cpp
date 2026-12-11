#include "gpu_bridge.h"
#include "../phylotree.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace {

std::atomic<unsigned long> alignment_epoch{1};

struct Statistics {
    std::atomic<unsigned long> calls{0};
    std::atomic<unsigned long> fallbacks{0};
    bool trace = cuda_option_enabled("IQTREE_CUDA_TRACE");

    ~Statistics() {
        if (trace) {
            std::fprintf(stderr, "IQTREE_CUDA_STATS derivative_calls=%lu fallback_errors=%lu\n",
                         calls.load(), fallbacks.load());
        }
    }
};

Statistics &statistics() {
    static Statistics stats;
    return stats;
}

bool cudaRequested() {
    static const bool requested = [] {
        const char *value = std::getenv("IQTREE_LIKELIHOOD_BACKEND");
        return value && (std::strcmp(value, "cuda") == 0 || std::strcmp(value, "auto") == 0);
    }();
    return requested;
}

bool shouldUseCudaOffload(std::size_t patterns, std::size_t tips, int states, std::size_t categories,
                          bool streamed) {
    constexpr std::size_t default_min_patterns = 1024;
    if (cuda_option_enabled("IQTREE_CUDA_FORCE")) {
        if (patterns < default_min_patterns) {
            static std::atomic<bool> warned{false};
            if (!warned.exchange(true, std::memory_order_relaxed))
                std::fprintf(stderr, "WARNING: IQTREE_CUDA_FORCE=1 with %zu distinct patterns can be extremely slow "
                             "(below %zu). Use IQTREE_LIKELIHOOD_BACKEND=auto without IQTREE_CUDA_FORCE.\n",
                             patterns, default_min_patterns);
        }
        return true;
    }

    static const std::size_t min_patterns = []() -> std::size_t {
        const char *value = std::getenv("IQTREE_CUDA_MIN_PATTERNS");
        if (value && *value >= '0' && *value <= '9') {
            char *end = nullptr;
            errno = 0;
            const auto parsed = std::strtoull(value, &end, 10);
            if (!errno && *end == '\0' && parsed <= std::numeric_limits<std::size_t>::max())
                return parsed;
        }
        return default_min_patterns;
    }();
    static const double min_patterns_per_taxon = [] {
        const char *value = std::getenv("IQTREE_CUDA_MIN_PATTERNS_PER_TAXON");
        if (value) {
            char *end = nullptr;
            errno = 0;
            const double parsed = std::strtod(value, &end);
            if (!errno && end != value && *end == '\0' && std::isfinite(parsed) && !std::signbit(parsed))
                return parsed;
        }
        return 4.0;
    }();

    // Streaming a full tree can read back an FP64 partial for every category,
    // state and internal node. The native branch path keeps these on device.
    const double per_pattern = streamed
        ? double(tips) * states * categories * sizeof(double)
        : double(tips) * sizeof(std::uint64_t) + sizeof(double);
    const double bytes = per_pattern * patterns;
    // Amortize transfers over the number of distinct patterns. A large
    // alignment is still eligible if individual patterns are affordable.
    constexpr double max_bytes_per_pattern = 64.0 * 1024 * 1024;
    if (patterns >= min_patterns && patterns >= min_patterns_per_taxon * tips
        && per_pattern <= max_bytes_per_pattern) {
        const auto &params = Params::getInstance();
        // The single-tree DNA derivative path traverses the tree again for
        // each focal edge. Pattern counts alone cannot amortize that work.
        if (states != 4 || params.partition_file || params.fixed_branch_length == BRLEN_FIX)
            return true;

        auto &stats = statistics();
        if (stats.trace) {
            static std::atomic<bool> reported{false};
            if (!reported.exchange(true, std::memory_order_relaxed))
                std::fprintf(stderr, "IQTREE_CUDA_SKIP_DNA_BRANCH_FIT patterns=%zu taxa=%zu "
                             "(routing to CPU: repeated full-tree offload during DNA branch fitting)\n",
                             patterns, tips);
        }
        return false;
    }

    static std::atomic<bool> reported{false};
    if (!reported.exchange(true, std::memory_order_relaxed)) {
        statistics();
        std::fprintf(stderr, "IQTREE_CUDA_SKIP_SMALL_WORKLOAD patterns=%zu taxa=%zu states=%d categories=%zu "
                     "transfer_bytes=%.0f min_patterns=%zu min_patterns_per_taxon=%.2f "
                     "(routing to CPU; set IQTREE_CUDA_FORCE=1 to override)\n",
                     patterns, tips, states, categories, bytes, min_patterns, min_patterns_per_taxon);
    }
    return false;
}

using Workload = std::array<std::size_t, 4>;

bool finite_values(const std::vector<double> &values) {
    return std::all_of(values.begin(), values.end(), [](double value) { return std::isfinite(value); });
}

bool same_model_values(const std::vector<double> &a, const std::vector<double> &b) {
    return finite_values(a) && a == b;
}

// Allocation and launch failures can be specific to a workload. Keep the
// backoff local to the worker and let other workloads try their own allocations.
struct FailedWorkloads {
    std::array<Workload, 8> entries{};
    std::size_t next = 0;

    bool contains(const Workload &workload) const {
        return std::find(entries.begin(), entries.end(), workload) != entries.end();
    }

    void record(const Workload &workload) {
        if (contains(workload))
            return;
        entries[next] = workload;
        next = (next + 1) % entries.size();
    }
};

thread_local FailedWorkloads failed_workloads;

struct BranchPlan {
    struct Endpoint {
        int buffer;
        int matrix;
    };

    std::vector<IqGpuOperation> operations;
    std::vector<double> lengths;
    std::vector<bool> seen_tips;
    std::vector<int> free_slots;
    int slots = 0;

    explicit BranchPlan(int taxa) : seen_tips(taxa, false) {}

    Endpoint add_branch(int buffer, double length) {
        if (!std::isfinite(length) || length < 0.0) {
            throw std::invalid_argument("Invalid edge length");
        }
        const int matrix = lengths.size();
        lengths.push_back(length);
        return {buffer, matrix};
    }

    int combine(Endpoint left, Endpoint right, bool root = false) {
        int destination = -1;
        if (!root) {
            if (free_slots.empty()) {
                destination = slots++;
            } else {
                destination = free_slots.back();
                free_slots.pop_back();
            }
        }
        operations.push_back({destination, left.buffer, left.matrix, right.buffer, right.matrix});
        for (const int child : {left.buffer, right.buffer}) {
            if (child >= 0) {
                free_slots.push_back(child);
            }
        }
        return destination;
    }

    int traverse(Node *node, Node *parent) {
        struct Frame {
            Node *node;
            Node *parent;
            std::size_t next = 0;
            std::size_t count = 0;
            Endpoint children[2]{};
            double length = 0;
        };
        std::vector<Frame> stack{{node, parent}};
        for (;;) {
            auto &frame = stack.back();
            int result;
            if (frame.node->isLeaf()) {
                const int tip = frame.node->id;
                if (tip < 0 || std::size_t(tip) >= seen_tips.size() || seen_tips[tip])
                    throw std::invalid_argument("Unexpected taxon index");
                seen_tips[tip] = true;
                result = -tip - 1;
            } else {
                const auto &neighbors = frame.node->neighbors;
                while (frame.next < neighbors.size() && neighbors[frame.next]->node == frame.parent)
                    ++frame.next;
                if (frame.next < neighbors.size()) {
                    if (frame.count == 2)
                        throw std::invalid_argument("CUDA branch optimizer requires a bifurcating tree");
                    const auto *child = neighbors[frame.next++];
                    stack.push_back({child->node, frame.node, 0, 0, {}, child->length});
                    continue;
                }
                if (frame.count != 2)
                    throw std::invalid_argument("CUDA branch optimizer requires a bifurcating tree");
                result = combine(frame.children[0], frame.children[1]);
            }
            const double length = frame.length;
            stack.pop_back();
            if (stack.empty())
                return result;
            auto &previous = stack.back();
            previous.children[previous.count++] = add_branch(result, length);
        }
    }

    void set_root(PhyloNeighbor *edge, PhyloNode *dad) {
        const int left_buffer = traverse(dad, edge->node);
        const int right_buffer = traverse(edge->node, dad);
        const auto left = add_branch(left_buffer, 0.0);
        const auto right = add_branch(right_buffer, 0.0);
        combine(left, right, true);
        if (std::find(seen_tips.begin(), seen_tips.end(), false) != seen_tips.end()) {
            throw std::invalid_argument("CUDA tree does not include all alignment taxa");
        }
    }
};

bool same_operation(const IqGpuOperation &a, const IqGpuOperation &b) {
    return a.destination == b.destination && a.left == b.left && a.right == b.right
        && a.left_matrix == b.left_matrix && a.right_matrix == b.right_matrix;
}

struct Context {
    std::unique_ptr<void, decltype(&iqgpu_destroy)> handle{nullptr, iqgpu_destroy};
    const Alignment *alignment = nullptr;
    unsigned long epoch = 0;
    int patterns = 0;
    int tips = 0;
    int states = 0;
    int categories = 0;
    std::vector<IqGpuOperation> operations;
    std::vector<double> lengths, frequencies, Q, rates, mixture;
    std::vector<double> weights;
    std::vector<PML::StateType> pattern_contents;
    std::vector<std::uint64_t> checked_symbols;
    std::unordered_map<double, std::vector<double>> transitions;
    std::vector<double> root_matrix, first, second;

    void check(int status) {
        if (status != 0) {
            throw std::runtime_error(iqgpu_error());
        }
    }

    bool matches_data(Alignment *aln, const std::vector<double> &pi, const std::vector<double> &q,
                      const std::vector<double> &gamma, const std::vector<double> &mix) const {
        if (!handle || alignment != aln
            || aln->getNPattern() != std::size_t(patterns) || aln->getNSeq() != std::size_t(tips)
            || epoch != alignment_epoch.load(std::memory_order_relaxed)
            || !same_model_values(pi, frequencies) || !same_model_values(q, Q)
            || !same_model_values(gamma, rates) || !same_model_values(mix, mixture)) {
            return false;
        }
        for (int p = 0; p < patterns; ++p) {
            const auto &pattern = aln->at(p);
            if (pattern.frequency != weights[p] || pattern.size() != std::size_t(tips)
                || !std::equal(pattern.begin(), pattern.end(), pattern_contents.begin() + std::size_t(p) * tips)) {
                return false;
            }
        }
        return true;
    }

    bool matches_plan(const BranchPlan &plan) const {
        return lengths == plan.lengths && operations.size() == plan.operations.size()
            && std::equal(operations.begin(), operations.end(), plan.operations.begin(), same_operation);
    }

    std::vector<double> transition_matrices(ModelSubst *model, const BranchPlan &plan) {
        const auto matrix_size = std::size_t(categories) * states * states;
        std::vector<double> matrices(matrix_size * plan.lengths.size());
        for (std::size_t edge = 0; edge + 1 < plan.lengths.size(); ++edge) {
            const double length = plan.lengths[edge];
            auto entry = transitions.find(length);
            if (entry == transitions.end()) {
                if (transitions.size() >= 2 * plan.lengths.size()) {
                    transitions.clear();
                }
                std::vector<double> value(matrix_size);
                for (int category = 0; category < categories; ++category) {
                    double *out = value.data() + category * states * states;
                    if (length == 0.0) {
                        for (int state = 0; state < states; ++state) {
                            out[state * states + state] = 1.0;
                        }
                    } else {
                        model->computeTransMatrix(length * rates[category], out);
                    }
                }
                if (!finite_values(value))
                    throw std::invalid_argument("Nonfinite CUDA transition matrix");
                entry = transitions.emplace(length, std::move(value)).first;
            }
            std::copy(entry->second.begin(), entry->second.end(), matrices.data() + edge * matrix_size);
        }
        return matrices;
    }

    void replan(ModelSubst *model, const BranchPlan &plan) {
        const auto matrices = transition_matrices(model, plan);
        check(iqgpu_set_plan(handle.get(), plan.slots, plan.operations.data(), plan.operations.size()));
        check(iqgpu_set_matrices(handle.get(), matrices.data()));
        operations = plan.operations;
        lengths = plan.lengths;
    }

    std::vector<std::uint64_t> symbol_masks(Alignment *aln, ModelSubst *model) const {
        std::vector<double> tip_lh(states);
        std::vector<std::uint64_t> state_masks(std::size_t(aln->STATE_UNKNOWN) + 1);
        for (std::size_t state = 0; state < state_masks.size(); ++state) {
            model->computeTipLikelihood(static_cast<PML::StateType>(state), tip_lh.data());
            for (int entry = 0; entry < states; ++entry) {
                if (tip_lh[entry] == 1.0) {
                    state_masks[state] |= std::uint64_t{1} << entry;
                } else if (tip_lh[entry] != 0.0) {
                    throw std::invalid_argument("CUDA backend requires binary tip state masks");
                }
            }
        }
        return state_masks;
    }

    void prepare(Alignment *aln, ModelSubst *model, const BranchPlan &plan,
                 std::vector<double> pi, std::vector<double> q, std::vector<double> gamma,
                 std::vector<double> mix) {
        handle.reset();
        alignment = aln;
        epoch = alignment_epoch.load(std::memory_order_relaxed);
        patterns = aln->getNPattern();
        tips = aln->getNSeq();
        states = pi.size();
        categories = gamma.size();
        operations = plan.operations;
        lengths = plan.lengths;
        frequencies = std::move(pi);
        Q = std::move(q);
        rates = std::move(gamma);
        mixture = std::move(mix);
        transitions.clear();
        const auto matrix_size = std::size_t(categories) * states * states;
        const auto matrices = transition_matrices(model, plan);
        weights.resize(patterns);
        pattern_contents.resize(std::size_t(patterns) * tips);
        std::vector<std::uint64_t> masks(std::size_t(patterns) * tips);
        const auto state_masks = symbol_masks(aln, model);
        checked_symbols = state_masks;
        for (int p = 0; p < patterns; ++p) {
            const auto &pattern = aln->at(p);
            if (pattern.size() != std::size_t(tips)) {
                throw std::invalid_argument("Unexpected pattern size in CUDA alignment");
            }
            weights[p] = pattern.frequency;
            std::copy(pattern.begin(), pattern.end(), pattern_contents.begin() + std::size_t(p) * tips);
            for (int tip = 0; tip < tips; ++tip) {
                const auto symbol = std::size_t(pattern[tip]);
                if (symbol >= state_masks.size())
                    throw std::invalid_argument("CUDA tip state index out of bounds");
                const auto mask = state_masks[symbol];
                if (!mask) {
                    throw std::invalid_argument("Unsupported symbol in CUDA likelihood");
                }
                masks[std::size_t(tip) * patterns + p] = mask;
            }
        }
        std::unique_ptr<void, decltype(&iqgpu_destroy)> candidate(
            iqgpu_create(states, categories, patterns, tips, plan.slots, lengths.size(),
                         operations.data(), operations.size(), masks.data(), weights.data(),
                         frequencies.data(), mixture.data()), iqgpu_destroy);
        if (!candidate) {
            throw std::runtime_error(iqgpu_error());
        }
        check(iqgpu_set_matrices(candidate.get(), matrices.data()));
        root_matrix.resize(matrix_size);
        first.resize(matrix_size);
        second.resize(matrix_size);
        handle = std::move(candidate);
    }

    IqGpuResult derivatives(ModelSubst *model, double length) {
        const int stride = states * states;
        for (int c = 0; c < categories; ++c) {
            auto *d1 = first.data() + c * stride;
            auto *d2 = second.data() + c * stride;
            model->computeTransDerv(length * rates[c], root_matrix.data() + c * stride, d1, d2);
            for (int entry = 0; entry < stride; ++entry) {
                d1[entry] *= rates[c];
                d2[entry] *= rates[c] * rates[c];
            }
        }
        if (!finite_values(root_matrix) || !finite_values(first) || !finite_values(second))
            throw std::invalid_argument("Nonfinite CUDA root transition matrix or derivatives");
        check(iqgpu_set_matrix(handle.get(), lengths.size() - 1, root_matrix.data()));
        IqGpuResult result{};
        check(iqgpu_score(handle.get(), first.data(), second.data(), &result, nullptr));
        return result;
    }
};

}  // namespace

bool iqtreeCudaWorkloadAllowed(PhyloTree *tree, bool streamed) {
    if (!cudaRequested() || iqgpu_runtime_failed() || !tree || !tree->aln || tree->isMixlen())
        return false;
    auto *aln = tree->aln;
    auto *rate = tree->getRate();
    auto *model = tree->getModel();
    if (!rate || !model || rate->isHeterotachy() || rate->isSiteSpecificRate() || model->isSiteSpecificModel()
        || aln->seq_type == SEQ_MORPH || aln->seq_type == SEQ_POMO || aln->seq_type == SEQ_CODON
        || aln->getNPattern() == 0 || aln->getNSeq() < 3)
        return false;

    const int rates = rate->getNRate(), components = model->getNMixtures();
    if (rates <= 0 || components <= 0 || rates > 1024 || components > 1024)
        return false;
    const auto *factory = tree->getModelFactory();
    const auto categories = factory && factory->fused_mix_rate
        ? std::size_t(rates) : std::size_t(rates) * components;
    if (categories > 1024 || !shouldUseCudaOffload(aln->getNPattern(), aln->getNSeq(),
                                                   aln->num_states, categories, streamed))
        return false;

    double rate_weight = 0, model_weight = 0;
    for (int c = 0; c < rates; ++c) {
        const double value = rate->getRate(c), weight = rate->getProp(c);
        if (!std::isfinite(value) || value < 0 || !std::isfinite(weight) || weight < 0)
            return false;
        rate_weight += weight;
    }
    for (int c = 0; c < components; ++c) {
        const double weight = model->getMixtureWeight(c);
        if (!std::isfinite(weight) || weight < 0)
            return false;
        model_weight += weight;
    }
    return rate_weight > 0 && std::isfinite(rate_weight) && model_weight > 0 && std::isfinite(model_weight);
}

bool iqtreeCudaSelected() {
    if (!cudaRequested() || iqgpu_runtime_failed()) {
        return false;
    }
    static const bool enabled = [] {
        if (!iqgpu_available()) {
            statistics();
            std::fprintf(stderr, "IQTREE_CUDA_FALLBACK %s\n", iqgpu_error());
            return false;
        }
        return true;
    }();
    return enabled && !iqgpu_runtime_failed();
}

void iqtreeCudaInvalidate() {
    if (cudaRequested()) {
        alignment_epoch.fetch_add(1, std::memory_order_relaxed);
    }
}

bool tryIqtreeCudaBranch(PhyloTree &tree, PhyloNeighbor *edge, PhyloNode *dad, IqGpuResult &result) {
    if (!iqtreeCudaWorkloadAllowed(&tree))
        return false;
    if (!cudaRequested() || !edge || !dad || !edge->node
        || tree.rooted || tree.isSuperTree() || tree.isMixlen()) {
        return false;
    }
    const auto &params = Params::getInstance();
    if (params.partition_file && params.partition_type != BRLEN_OPTIMIZE
        && params.partition_type != BRLEN_FIX)
        return false;
    auto *model = tree.getModel();
    auto *rate = tree.getRate();
    auto *aln = tree.aln;
    if (!model || !rate || !aln || !tree.getModelFactory() || tree.getModelFactory()->getASC() != ASC_NONE
        || !model->isReversible() || model->isSiteSpecificModel() || model->getNMixtures() != 1
        || rate->isSiteSpecificRate() || rate->getPInvar() != 0.0) {
        return false;
    }
    const int states = aln->num_states;
    const int categories = rate->getNRate();
    if ((states != 4 && states != 20 && states != 61) || states != model->num_states
        || categories < 1 || categories > 32 || categories != rate->getNDiscreteRate()
        || aln->getNSeq() < 3 || aln->getNPattern() == 0
        || aln->getNSeq() > (std::size_t(std::numeric_limits<int>::max()) + 2) / 2
        || aln->getNPattern() > std::size_t(std::numeric_limits<int>::max())
        || !std::isfinite(edge->length) || edge->length <= 0.0) {
        return false;
    }
    if (!iqtreeCudaSelected()) {
        return false;
    }
    const Workload workload{std::size_t(aln->getNPattern()), std::size_t(aln->getNSeq()),
                                              std::size_t(states), std::size_t(categories)};
    if (failed_workloads.contains(workload)) {
        return false;
    }
    iqgpu_take_cuda_failure();

    thread_local Context context;
    try {
        BranchPlan plan(aln->getNSeq());
        plan.set_root(edge, dad);
        std::vector<double> frequencies(states), q(states * states), gamma(categories), mix(categories);
        model->getStateFrequency(frequencies.data());
        model->getQMatrix(q.data());
        for (int category = 0; category < categories; ++category) {
            gamma[category] = rate->getRate(category);
            mix[category] = rate->getProp(category);
        }
        if (!finite_values(q) || !finite_values(frequencies))
            return false;
        if (!context.matches_data(aln, frequencies, q, gamma, mix)
            || context.checked_symbols != context.symbol_masks(aln, model)
            || context.operations.size() != plan.operations.size()
            || context.lengths.size() != plan.lengths.size()) {
            context.prepare(aln, model, plan, std::move(frequencies), std::move(q),
                            std::move(gamma), std::move(mix));
        } else if (!context.matches_plan(plan)) {
            context.replan(model, plan);
        }
        result = context.derivatives(model, edge->length);
        auto &stats = statistics();
        if (stats.calls.fetch_add(1, std::memory_order_relaxed) == 0) {
            std::fprintf(stderr, "IQTREE_CUDA_ACTIVE FP64 branch likelihood/derivatives (%d states, %d rate categories)\n",
                         states, categories);
        }
        return true;
    } catch (const std::exception &error) {
        context.handle.reset();
        if (iqgpu_take_cuda_failure() || dynamic_cast<const std::bad_alloc *>(&error)
            || dynamic_cast<const std::length_error *>(&error)) {
            failed_workloads.record(workload);
        }
        auto &stats = statistics();
        if (stats.fallbacks.fetch_add(1, std::memory_order_relaxed) == 0) {
            std::fprintf(stderr, "IQTREE_CUDA_FALLBACK %s\n", error.what());
        }
        return false;
    }
}
