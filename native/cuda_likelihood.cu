#include "likelihood_api.h"

#include <cub/block/block_reduce.cuh>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cmath>
#include <cstdlib>
#include <memory>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

constexpr int block_size = 64;
constexpr double scale_threshold = 1e-100;
thread_local std::string last_error;

void check(cudaError_t status, const char *operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

template<class T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
    ~DeviceBuffer() { cudaFree(data_); }

    void allocate(std::size_t count) {
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::length_error("Device buffer size exceeds address space");
        }
        T *new_data = nullptr;
        if (count) {
            check(cudaMalloc(&new_data, count * sizeof(T)), "cudaMalloc");
        }
        cudaFree(data_);
        data_ = new_data;
        count_ = count;
    }

    void upload(const T *source, cudaStream_t stream) {
        if (count_) {
            check(cudaMemcpyAsync(data_, source, count_ * sizeof(T), cudaMemcpyHostToDevice, stream),
                  "upload");
        }
    }

    void upload_slice(std::size_t offset, std::size_t count, const T *source, cudaStream_t stream) {
        if (offset > count_ || count > count_ - offset) {
            throw std::out_of_range("Device buffer slice");
        }
        check(cudaMemcpyAsync(data_ + offset, source, count * sizeof(T), cudaMemcpyHostToDevice, stream),
              "upload matrix");
    }

    void download_async(T *target, cudaStream_t stream) {
        check(cudaMemcpyAsync(target, data_, count_ * sizeof(T), cudaMemcpyDeviceToHost, stream),
              "download partial likelihood result");
    }

    T *get() const { return data_; }

private:
    T *data_ = nullptr;
    std::size_t count_ = 0;
};

class DeviceStream {
public:
    DeviceStream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking), "create stream"); }
    ~DeviceStream() { cudaStreamDestroy(value); }
    DeviceStream(const DeviceStream &) = delete;
    DeviceStream &operator=(const DeviceStream &) = delete;
    cudaStream_t value = nullptr;
};

struct Sum {
    __host__ __device__ IqGpuResult operator()(const IqGpuResult &a, const IqGpuResult &b) const {
        return {a.log_likelihood + b.log_likelihood, a.first + b.first, a.second + b.second};
    }
};

struct DeviceInput {
    int categories;
    int patterns;
    int operation_count;
    const IqGpuOperation *operations;
    const void *tips;
    const double *weights;
    const double *frequencies;
    const double *category_weights;
    const double *matrices;
    const double *first;
    const double *second;
    double *partials;
    double *cached_left;
    double *cached_right;
    double *cached_scale;
    bool reuse_root_sides;
    double *site_log_likelihoods;
    IqGpuResult *blocks;
    const double *dna_tip_pairs;
    const double *dna_tip_pair_scales;
};

template<int states>
__device__ const double *matrix(const DeviceInput &in, int matrix_index, int category) {
    return in.matrices + (std::size_t(matrix_index) * in.categories + category) * states * states;
}

template<int states>
__device__ double *partial(const DeviceInput &in, int slot, int state, int pattern) {
    return in.partials + (std::size_t(slot) * states + state) * in.patterns + pattern;
}

template<int states>
__device__ std::uint64_t tip_mask(const DeviceInput &in, int child, int pattern) {
    using WideMask = typename std::conditional<states == 20, std::uint32_t, std::uint64_t>::type;
    using Mask = typename std::conditional<states == 4, std::uint8_t, WideMask>::type;
    return static_cast<const Mask *>(in.tips)[std::size_t(-1 - child) * in.patterns + pattern];
}

template<int states>
__device__ double transform(const DeviceInput &in, int child, const double *row, int pattern) {
    if (child < 0) {
        auto mask = tip_mask<states>(in, child, pattern);
        double value = 0.0;
        while (mask) {
            const int state = __ffsll(mask) - 1;
            value += row[state];
            mask &= mask - 1;
        }
        return value;
    }
    double value = 0.0;
    #pragma unroll
    for (int state = 0; state < states; ++state) {
        value = fma(row[state], *partial<states>(in, child, state, pattern), value);
    }
    return value;
}

template<int states>
struct LoadedChild {
    std::uint64_t mask;
    bool is_tip;
    int singleton;
    double values[states];

    __device__ LoadedChild(const DeviceInput &in, int child, int pattern) : is_tip(child < 0) {
        mask = is_tip ? tip_mask<states>(in, child, pattern) : 0;
        singleton = (mask && (mask & (mask - 1)) == 0) ? __ffs(static_cast<int>(mask)) - 1 : -1;
        if (child >= 0) {
            #pragma unroll
            for (int state = 0; state < states; ++state) {
                values[state] = *partial<states>(in, child, state, pattern);
            }
        }
    }

    __device__ double dot(const double *row) const {
        double value = 0.0;
        if (is_tip) {
            if (singleton >= 0) {
                return row[singleton];
            }
            auto bits = mask;
            while (bits) {
                value += row[__ffs(static_cast<int>(bits)) - 1];
                bits &= bits - 1;
            }
        } else {
            #pragma unroll
            for (int state = 0; state < states; ++state) {
                value = fma(row[state], values[state], value);
            }
        }
        return value;
    }

    __device__ void transform_rows(const double *matrix, double *output) const {
        if (is_tip && singleton >= 0) {
            #pragma unroll
            for (int i = 0; i < states; ++i) {
                output[i] = matrix[i * states + singleton];
            }
        } else if (is_tip) {
            #pragma unroll
            for (int i = 0; i < states; ++i) {
                double value = 0.0;
                auto bits = mask;
                while (bits) {
                    value += matrix[i * states + __ffs(static_cast<int>(bits)) - 1];
                    bits &= bits - 1;
                }
                output[i] = value;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < states; ++i) {
                double total = 0.0;
                #pragma unroll
                for (int j = 0; j < states; ++j) {
                    total = fma(matrix[i * states + j], values[j], total);
                }
                output[i] = total;
            }
        }
    }
};

__global__ void prepare_dna_tip_pairs(DeviceInput in, double *table, double *scales) {
    const auto combination = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (combination >= std::size_t(in.operation_count - 1) * in.categories * 16) {
        return;
    }
    const int step = combination / (std::size_t(in.categories) * 16);
    const auto &op = in.operations[step];
    if (op.left >= 0 || op.right >= 0) {
        return;
    }
    const int category = (combination / 16) % in.categories;
    const int left_state = (combination / 4) % 4;
    const int right_state = combination % 4;
    const auto *left = matrix<4>(in, op.left_matrix, category);
    const auto *right = matrix<4>(in, op.right_matrix, category);
    double values[4];
    double maximum = 0.0;
    #pragma unroll
    for (int state = 0; state < 4; ++state) {
        values[state] = left[state * 4 + left_state] * right[state * 4 + right_state];
        maximum = fmax(values[state], maximum);
    }
    const bool normalize = maximum > 0.0 && maximum < scale_threshold;
    #pragma unroll
    for (int state = 0; state < 4; ++state) {
        table[combination * 4 + state] = normalize ? values[state] / maximum : values[state];
    }
    scales[combination] = normalize ? log(maximum) : 0.0;
}

template<int states>
__device__ double prune(const DeviceInput &in, const IqGpuOperation &op, int step, int category, int pattern) {
    if (states == 4 && in.dna_tip_pairs && op.left < 0 && op.right < 0) {
        const unsigned left = tip_mask<states>(in, op.left, pattern);
        const unsigned right = tip_mask<states>(in, op.right, pattern);
        if (left && right && (left & (left - 1)) == 0 && (right & (right - 1)) == 0) {
            const auto combination = (std::size_t(step) * in.categories + category) * 16
                + (__ffs(left) - 1) * 4 + __ffs(right) - 1;
            const auto *cached = in.dna_tip_pairs + combination * 4;
            #pragma unroll
            for (int state = 0; state < states; ++state) {
                *partial<states>(in, op.destination, state, pattern) = cached[state];
            }
            return in.dna_tip_pair_scales[combination];
        }
    }
    const double *left = matrix<states>(in, op.left_matrix, category);
    const double *right = matrix<states>(in, op.right_matrix, category);
    double maximum = 0.0;
    if (states == 4) {
        const LoadedChild<states> left_data(in, op.left, pattern);
        const LoadedChild<states> right_data(in, op.right, pattern);
        double left_values[states], right_values[states];
        left_data.transform_rows(left, left_values);
        right_data.transform_rows(right, right_values);
        #pragma unroll
        for (int state = 0; state < states; ++state) {
            const double value = left_values[state] * right_values[state];
            *partial<states>(in, op.destination, state, pattern) = value;
            maximum = fmax(value, maximum);
        }
    } else if (states == 20) {
        const LoadedChild<states> left_data(in, op.left, pattern);
        const LoadedChild<states> right_data(in, op.right, pattern);
        #pragma unroll
        for (int state = 0; state < states; ++state) {
            const double value = left_data.dot(left + state * states)
                               * right_data.dot(right + state * states);
            *partial<states>(in, op.destination, state, pattern) = value;
            maximum = fmax(value, maximum);
        }
    } else {
        for (int state = 0; state < states; ++state) {
            const double value = transform<states>(in, op.left, left + state * states, pattern)
                               * transform<states>(in, op.right, right + state * states, pattern);
            *partial<states>(in, op.destination, state, pattern) = value;
            maximum = fmax(value, maximum);
        }
    }
    if (maximum > 0.0 && maximum < scale_threshold) {
        for (int state = 0; state < states; ++state) {
            *partial<states>(in, op.destination, state, pattern) /= maximum;
        }
        return log(maximum);
    }
    return 0.0;
}

struct CategoryValue {
    IqGpuResult value;
    double log_scale;
};

template<int states, bool derivatives>
__device__ CategoryValue evaluate_category(const DeviceInput &in, int pattern, int category) {
    const auto &root = in.operations[in.operation_count - 1];
    double log_scale = 0.0;
    const auto scale_index = std::size_t(category) * in.patterns + pattern;
    const auto cache_start = std::size_t(category) * states * in.patterns + pattern;
    if (derivatives && in.reuse_root_sides) {
        log_scale = in.cached_scale[scale_index];
    } else {
        for (int step = 0; step < in.operation_count - 1; ++step) {
            log_scale += prune<states>(in, in.operations[step], step, category, pattern);
        }
        if (derivatives) {
            in.cached_scale[scale_index] = log_scale;
        }
    }

    const double *left = matrix<states>(in, root.left_matrix, category);
    const double *right = matrix<states>(in, root.right_matrix, category);
    IqGpuResult unscaled{};
    for (int state = 0; state < states; ++state) {
        const auto cache_index = cache_start + std::size_t(state) * in.patterns;
        double left_value;
        if (derivatives && in.reuse_root_sides) {
            left_value = in.cached_left[cache_index];
        } else {
            left_value = in.frequencies[state]
                       * transform<states>(in, root.left, left + state * states, pattern);
            if (derivatives) {
                in.cached_left[cache_index] = left_value;
                if (root.right >= 0) {
                    in.cached_right[cache_index] = *partial<states>(in, root.right, state, pattern);
                }
            }
        }
        double value;
        double d1 = 0.0, d2 = 0.0;
        if (derivatives && in.reuse_root_sides && root.right >= 0) {
            const int row = (category * states + state) * states;
            value = 0.0;
            #pragma unroll
            for (int entry = 0; entry < states; ++entry) {
                const double rhs = in.cached_right[cache_start + std::size_t(entry) * in.patterns];
                value = fma(right[state * states + entry], rhs, value);
                d1 = fma(in.first[row + entry], rhs, d1);
                d2 = fma(in.second[row + entry], rhs, d2);
            }
        } else {
            value = transform<states>(in, root.right, right + state * states, pattern);
            if (derivatives) {
                const int row = (category * states + state) * states;
                d1 = transform<states>(in, root.right, in.first + row, pattern);
                d2 = transform<states>(in, root.right, in.second + row, pattern);
            }
        }
        unscaled.log_likelihood = fma(left_value, value, unscaled.log_likelihood);
        if (derivatives) {
            unscaled.first = fma(left_value, d1, unscaled.first);
            unscaled.second = fma(left_value, d2, unscaled.second);
        }
    }
    return {unscaled, log_scale};
}

template<int states, bool derivatives>
__device__ IqGpuResult evaluate_pattern(const DeviceInput &in, int pattern) {
    IqGpuResult sum{};
    double reference_scale = -CUDART_INF;
    for (int category = 0; category < in.categories; ++category) {
        const auto value = evaluate_category<states, derivatives>(in, pattern, category);
        const auto &unscaled = value.value;
        const double log_scale = value.log_scale;
        if ((unscaled.log_likelihood == 0.0 && unscaled.first == 0.0 && unscaled.second == 0.0)
            || in.category_weights[category] == 0.0) {
            continue;
        }
        const double next_scale = fmax(reference_scale, log_scale);
        const double previous_weight = exp(reference_scale - next_scale);
        const double weight = in.category_weights[category] * exp(log_scale - next_scale);
        sum.log_likelihood = fma(weight, unscaled.log_likelihood, previous_weight * sum.log_likelihood);
        sum.first = fma(weight, unscaled.first, previous_weight * sum.first);
        sum.second = fma(weight, unscaled.second, previous_weight * sum.second);
        reference_scale = next_scale;
    }
    if (!(sum.log_likelihood > 0.0)) {
        return {CUDART_NAN, CUDART_NAN, CUDART_NAN};
    }
    const double d_log = sum.first / sum.log_likelihood;
    return {reference_scale + log(sum.log_likelihood), d_log,
            sum.second / sum.log_likelihood - d_log * d_log};
}

template<int states, bool derivatives>
__global__ void score_kernel(DeviceInput in) {
    const int pattern = blockIdx.x * blockDim.x + threadIdx.x;
    IqGpuResult value{};
    if (pattern < in.patterns) {
        value = evaluate_pattern<states, derivatives>(in, pattern);
        if (in.site_log_likelihoods) {
            in.site_log_likelihoods[pattern] = value.log_likelihood;
        }
        const double weight = in.weights[pattern];
        value.log_likelihood *= weight;
        value.first *= weight;
        value.second *= weight;
    }
    using Reduction = cub::BlockReduce<IqGpuResult, block_size>;
    __shared__ typename Reduction::TempStorage scratch;
    const auto total = Reduction(scratch).Reduce(value, Sum{});
    if (threadIdx.x == 0) {
        in.blocks[blockIdx.x] = total;
    }
}


struct CategoryScore {
    double partial;
    double log_scale;
};

template<int states>
__global__ void score_categories(DeviceInput in, std::size_t slice, CategoryScore *category_scores) {
    const int pattern = blockIdx.x * blockDim.x + threadIdx.x;
    const int category = blockIdx.y;
    if (pattern >= in.patterns) {
        return;
    }
    in.partials += std::size_t(category) * slice;
    const auto value = evaluate_category<states, false>(in, pattern, category);
    category_scores[std::size_t(category) * in.patterns + pattern] =
        {value.value.log_likelihood, value.log_scale};
}

__global__ void integrate_categories(DeviceInput in, const CategoryScore *category_scores) {
    const int pattern = blockIdx.x * blockDim.x + threadIdx.x;
    double answer = 0.0;
    if (pattern < in.patterns) {
        double maximum_scale = -CUDART_INF;
        double sum = 0.0;
        for (int category = 0; category < in.categories; ++category) {
            const auto &value = category_scores[std::size_t(category) * in.patterns + pattern];
            if (value.partial == 0.0 || in.category_weights[category] == 0.0) {
                continue;
            }
            const double next = fmax(maximum_scale, value.log_scale);
            const double weight = in.category_weights[category] * exp(value.log_scale - next);
            sum = fma(weight, value.partial, sum * exp(maximum_scale - next));
            maximum_scale = next;
        }
        const double logl = sum > 0.0 ? maximum_scale + log(sum) : CUDART_NAN;
        if (in.site_log_likelihoods) {
            in.site_log_likelihoods[pattern] = logl;
        }
        answer = in.weights[pattern] * logl;
    }
    using Reduction = cub::BlockReduce<double, block_size>;
    __shared__ typename Reduction::TempStorage scratch;
    const auto total = Reduction(scratch).Sum(answer);
    if (threadIdx.x == 0) {
        in.blocks[blockIdx.x] = {total, 0.0, 0.0};
    }
}

template<int states>
void launch_parallel(DeviceInput in, int blocks, std::size_t slice,
                     CategoryScore *category_scores, cudaStream_t stream) {
    const dim3 grid(blocks, in.categories);
    score_categories<states><<<grid, block_size, 0, stream>>>(in, slice, category_scores);
    check(cudaGetLastError(), "launch rate category pruning");
    integrate_categories<<<blocks, block_size, 0, stream>>>(in, category_scores);
    check(cudaGetLastError(), "launch rate category reduction");
}

template<int states>
void launch(const DeviceInput &in, int blocks, bool derivatives, cudaStream_t stream) {
    if (derivatives) {
        score_kernel<states, true><<<blocks, block_size, 0, stream>>>(in);
    } else {
        score_kernel<states, false><<<blocks, block_size, 0, stream>>>(in);
    }
    check(cudaGetLastError(), "launch likelihood kernel");
}

struct Context {
    int states;
    int patterns;
    int block_count;
    int focal_matrix;
    int allocated_slots;
    DeviceStream stream;
    DeviceInput in{};
    DeviceBuffer<IqGpuOperation> operations;
    DeviceBuffer<std::uint8_t> dna_tips;
    DeviceBuffer<std::uint32_t> protein_tips;
    DeviceBuffer<std::uint64_t> codon_tips;
    DeviceBuffer<double> weights, frequencies, cat_weights, matrices, first, second, partials, site_lh;
    DeviceBuffer<double> cached_left, cached_right, cached_scale;
    DeviceBuffer<IqGpuResult> blocks;
    DeviceBuffer<CategoryScore> category_scores;
    DeviceBuffer<double> category_scratch, dna_tip_pairs, dna_tip_pair_scales;
    std::vector<IqGpuResult> totals;
    int parallel_slots = 0;
    bool has_matrices = false;
    bool has_derivatives = false;
    bool sides_cached = false;
    bool dna_tip_pairs_current = false;

    Context(int state_count, int categories, int patterns_, int tip_count, int slot_count,
            int matrix_count, const IqGpuOperation *ops, int op_count, const std::uint64_t *tip_masks,
            const double *pattern_weights, const double *pi, const double *mix)
        : states(state_count), patterns(patterns_), block_count((patterns - 1) / block_size + 1),
          allocated_slots(slot_count) {
        if ((states != 4 && states != 20 && states != 61) || categories < 1 || patterns < 1
            || tip_count < 2 || slot_count < 0 || matrix_count < 2 || op_count < 1) {
            throw std::invalid_argument("Invalid likelihood dimensions");
        }
        focal_matrix = ops[op_count - 1].right_matrix;
        operations.allocate(op_count);
        const auto tip_size = std::size_t(tip_count) * patterns;
        weights.allocate(patterns);
        frequencies.allocate(states);
        cat_weights.allocate(categories);
        matrices.allocate(std::size_t(matrix_count) * categories * states * states);
        partials.allocate(std::size_t(slot_count) * states * patterns);
        blocks.allocate(block_count);
        totals.resize(block_count);
        operations.upload(ops, stream.value);
        std::vector<std::uint8_t> compact_dna;
        std::vector<std::uint32_t> compact_protein;
        const void *device_tips;
        if (states == 4) {
            compact_dna.assign(tip_masks, tip_masks + tip_size);
            dna_tips.allocate(tip_size);
            dna_tips.upload(compact_dna.data(), stream.value);
            device_tips = dna_tips.get();
        } else if (states == 20) {
            compact_protein.assign(tip_masks, tip_masks + tip_size);
            protein_tips.allocate(tip_size);
            protein_tips.upload(compact_protein.data(), stream.value);
            device_tips = protein_tips.get();
        } else {
            codon_tips.allocate(tip_size);
            codon_tips.upload(tip_masks, stream.value);
            device_tips = codon_tips.get();
        }
        weights.upload(pattern_weights, stream.value);
        frequencies.upload(pi, stream.value);
        cat_weights.upload(mix, stream.value);
        check(cudaStreamSynchronize(stream.value), "finish likelihood setup");
        in = {categories, patterns, op_count, operations.get(), device_tips, weights.get(),
              frequencies.get(), cat_weights.get(), matrices.get(), nullptr, nullptr,
              partials.get(), nullptr, nullptr, nullptr, false, nullptr, blocks.get(), nullptr, nullptr};
    }

    void set_plan(int slots, const IqGpuOperation *ops, int operation_count) {
        if (slots < 0 || operation_count != in.operation_count || !ops) {
            throw std::invalid_argument("Incompatible replacement tree plan");
        }
        has_matrices = false;
        sides_cached = false;
        dna_tip_pairs_current = false;
        if (slots > allocated_slots) {
            partials.allocate(std::size_t(slots) * states * patterns);
            in.partials = partials.get();
            allocated_slots = slots;
        }
        operations.upload(ops, stream.value);
        check(cudaStreamSynchronize(stream.value), "finish tree plan upload");
        focal_matrix = ops[operation_count - 1].right_matrix;
    }

    void score(const double *d1, const double *d2, IqGpuResult &out, double *site) {
        if (!has_matrices || (d1 == nullptr) != (d2 == nullptr)) {
            throw std::invalid_argument("Likelihood matrices or derivative pair missing");
        }
        const bool derivatives = d1 != nullptr;
        if (states == 4 && in.operation_count > 1 && !dna_tip_pairs_current) {
            const auto combinations = std::size_t(in.operation_count - 1) * in.categories * 16;
            if (!dna_tip_pairs.get()) {
                dna_tip_pair_scales.allocate(combinations);
                dna_tip_pairs.allocate(combinations * 4);
                in.dna_tip_pair_scales = dna_tip_pair_scales.get();
                in.dna_tip_pairs = dna_tip_pairs.get();
            }
            prepare_dna_tip_pairs<<<(combinations + 127) / 128, 128, 0, stream.value>>>(
                in, dna_tip_pairs.get(), dna_tip_pair_scales.get());
            check(cudaGetLastError(), "prepare DNA tip-pair likelihoods");
            dna_tip_pairs_current = true;
        }
        if (derivatives && !has_derivatives) {
            const auto count = std::size_t(in.categories) * states * states;
            first.allocate(count);
            second.allocate(count);
            const auto cache_count = std::size_t(in.categories) * states * patterns;
            cached_left.allocate(cache_count);
            cached_right.allocate(cache_count);
            cached_scale.allocate(std::size_t(in.categories) * patterns);
            in.cached_left = cached_left.get();
            in.cached_right = cached_right.get();
            in.cached_scale = cached_scale.get();
            has_derivatives = true;
        }
        if (derivatives) {
            first.upload(d1, stream.value);
            second.upload(d2, stream.value);
            in.first = first.get();
            in.second = second.get();
        }
        if (site && !site_lh.get()) {
            site_lh.allocate(patterns);
        }
        in.site_log_likelihoods = site ? site_lh.get() : nullptr;
        in.reuse_root_sides = sides_cached;
        if (!derivatives && states != 61 && in.categories > 1 && allocated_slots > 0
            && std::getenv("IQGPU_PARALLEL_CATEGORIES")) {
            if (!category_scores.get()) {
                category_scores.allocate(std::size_t(in.categories) * patterns);
            }
            const auto slice = std::size_t(allocated_slots) * states * patterns;
            if (parallel_slots < allocated_slots) {
                category_scratch.allocate(slice * in.categories);
                parallel_slots = allocated_slots;
            }
            auto parallel_input = in;
            parallel_input.partials = category_scratch.get();
            if (states == 4) {
                launch_parallel<4>(parallel_input, block_count, slice, category_scores.get(), stream.value);
            } else {
                launch_parallel<20>(parallel_input, block_count, slice, category_scores.get(), stream.value);
            }
        } else {
            switch (states) {
            case 4: launch<4>(in, block_count, derivatives, stream.value); break;
            case 20: launch<20>(in, block_count, derivatives, stream.value); break;
            case 61: launch<61>(in, block_count, derivatives, stream.value); break;
            }
        }
        blocks.download_async(totals.data(), stream.value);
        if (site) {
            site_lh.download_async(site, stream.value);
        }
        check(cudaStreamSynchronize(stream.value), "finish likelihood kernel");
        long double likelihood = 0.0L, derivative1 = 0.0L, derivative2 = 0.0L;
        for (const auto &value : totals) {
            likelihood += value.log_likelihood;
            derivative1 += value.first;
            derivative2 += value.second;
        }
        if (!std::isfinite(likelihood) || !std::isfinite(derivative1) || !std::isfinite(derivative2)) {
            throw std::runtime_error("The likelihood or derivative is nonfinite");
        }
        out = {double(likelihood), double(derivative1), double(derivative2)};
        if (derivatives) {
            sides_cached = true;
        }
    }
};

}  // namespace

int iqgpu_available() {
    int devices = 0;
    const auto status = cudaGetDeviceCount(&devices);
    if (status != cudaSuccess) {
        last_error = cudaGetErrorString(status);
        return 0;
    }
    if (devices == 0) {
        last_error = "no visible CUDA device";
    }
    return devices > 0;
}

void *iqgpu_create(int states, int categories, int patterns, int tips, int slots, int matrices,
                   const IqGpuOperation *operations, int operation_count,
                   const std::uint64_t *tip_masks, const double *pattern_weights,
                   const double *frequencies, const double *category_weights) {
    try {
        return new Context(states, categories, patterns, tips, slots, matrices, operations,
                           operation_count, tip_masks, pattern_weights, frequencies, category_weights);
    } catch (const std::exception &error) {
        last_error = error.what();
        return nullptr;
    }
}

int iqgpu_set_plan(void *handle, int slots, const IqGpuOperation *operations, int operation_count) {
    try {
        static_cast<Context *>(handle)->set_plan(slots, operations, operation_count);
        return 0;
    } catch (const std::exception &error) {
        last_error = error.what();
        return -1;
    }
}

int iqgpu_set_matrices(void *handle, const double *matrices) {
    try {
        auto &context = *static_cast<Context *>(handle);
        context.has_matrices = false;
        context.sides_cached = false;
        context.dna_tip_pairs_current = false;
        context.matrices.upload(matrices, context.stream.value);
        check(cudaStreamSynchronize(context.stream.value), "finish matrix upload");
        context.has_matrices = true;
        return 0;
    } catch (const std::exception &error) {
        last_error = error.what();
        return -1;
    }
}


int iqgpu_set_matrix(void *handle, int index, const double *matrix) {
    try {
        auto &context = *static_cast<Context *>(handle);
        if (!context.has_matrices || index < 0) {
            throw std::invalid_argument("No matrix storage for edge update");
        }
        const auto count = std::size_t(context.in.categories) * context.states * context.states;
        if (index != context.focal_matrix) {
            context.sides_cached = false;
            context.dna_tip_pairs_current = false;
        }
        context.matrices.upload_slice(index * count, count, matrix, context.stream.value);
        check(cudaStreamSynchronize(context.stream.value), "finish focal matrix upload");
        return 0;
    } catch (const std::exception &error) {
        last_error = error.what();
        return -1;
    }
}

int iqgpu_score(void *handle, const double *first, const double *second,
                IqGpuResult *result, double *site_log_likelihoods) {
    try {
        static_cast<Context *>(handle)->score(first, second, *result, site_log_likelihoods);
        return 0;
    } catch (const std::exception &error) {
        last_error = error.what();
        return -1;
    }
}

const char *iqgpu_error() { return last_error.c_str(); }
void iqgpu_destroy(void *handle) { delete static_cast<Context *>(handle); }
