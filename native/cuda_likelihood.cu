#include "likelihood_api.h"
#include "likelihood_scaling.h"

#include <cub/block/block_reduce.cuh>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

constexpr int block_size = 64;
thread_local std::string last_error;
thread_local cudaError_t last_cuda_status = cudaSuccess;
std::atomic<bool> runtime_failed{false};
std::mutex stream_creation_mutex;

std::atomic<bool> runtime_unloading{false};

void note_cuda_error(cudaError_t status) {
    if (status == cudaSuccess)
        return;
    last_cuda_status = status;
    if (status == cudaErrorCudartUnloading || status == cudaErrorContextIsDestroyed)
        runtime_unloading.store(true, std::memory_order_relaxed);
    switch (status) {
    case cudaErrorInitializationError:
    case cudaErrorInsufficientDriver:
    case cudaErrorNoDevice:
    case cudaErrorNoKernelImageForDevice:
    case cudaErrorLaunchTimeout:
    case cudaErrorAssert:
    case cudaErrorIllegalAddress:
    case cudaErrorIllegalInstruction:
    case cudaErrorMisalignedAddress:
    case cudaErrorInvalidAddressSpace:
    case cudaErrorInvalidPc:
    case cudaErrorHardwareStackError:
    case cudaErrorECCUncorrectable:
    case cudaErrorLaunchFailure:
    case cudaErrorCudartUnloading:
    case cudaErrorContextIsDestroyed:
    case cudaErrorDeviceUninitialized:
    case cudaErrorSystemNotReady:
    case cudaErrorSystemDriverMismatch:
    case cudaErrorCompatNotSupportedOnDevice:
        runtime_failed.store(true, std::memory_order_relaxed);
        break;
    default:
        break;
    }
}

void cleanup_cuda_error(cudaError_t status) noexcept {
    if (status == cudaErrorCudartUnloading || status == cudaErrorContextIsDestroyed) {
        runtime_unloading.store(true, std::memory_order_relaxed);
        runtime_failed.store(true, std::memory_order_relaxed);
    }
}

void check(cudaError_t status, const char *operation) {
    if (status != cudaSuccess) {
        note_cuda_error(status);
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

bool cuda_runtime_ready() {
    if (!runtime_failed.load(std::memory_order_relaxed))
        return true;
    last_error = "CUDA runtime disabled after an earlier failure";
    return false;
}

bool env_enabled(const char *name) {
    const char *value = std::getenv(name);
    return value && std::strcmp(value, "1") == 0;
}

inline void recover_cuda_error(const std::exception &error) {
    last_error = error.what();
    if (last_cuda_status != cudaSuccess && !runtime_unloading.load(std::memory_order_relaxed))
        note_cuda_error(cudaGetLastError());
    last_cuda_status = cudaSuccess;
}

std::size_t checked_elements(std::initializer_list<std::size_t> dimensions) {
    std::size_t count = 1;
    for (const auto dimension : dimensions) {
        if (dimension && count > std::numeric_limits<std::size_t>::max() / dimension) {
            throw std::length_error("Likelihood dimensions exceed address space");
        }
        count *= dimension;
    }
    return count;
}

template<class T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
    ~DeviceBuffer() { release(); }

    void release() noexcept {
        if (data_ && !runtime_unloading.load(std::memory_order_relaxed))
            cleanup_cuda_error(cudaFree(data_));
        data_ = nullptr;
        count_ = 0;
    }

    void allocate(std::size_t count) {
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::length_error("Device buffer size exceeds address space");
        }
        T *new_data = nullptr;
        if (count) {
            check(cudaMalloc(&new_data, count * sizeof(T)), "cudaMalloc");
        }
        release();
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
    DeviceStream() {
        std::lock_guard<std::mutex> lock(stream_creation_mutex);
        if (runtime_failed.load(std::memory_order_relaxed)) {
            throw std::runtime_error("CUDA runtime disabled after an earlier failure");
        }
        const auto status = cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking);
        if (status != cudaSuccess && status != cudaErrorMemoryAllocation) {
            runtime_failed.store(true, std::memory_order_relaxed);
        }
        check(status, "create stream");
    }
    ~DeviceStream() {
        if (!runtime_unloading.load(std::memory_order_relaxed))
            cleanup_cuda_error(cudaStreamDestroy(value));
    }
    DeviceStream(const DeviceStream &) = delete;
    DeviceStream &operator=(const DeviceStream &) = delete;
    cudaStream_t value = nullptr;
};

}  // namespace

namespace iqgpu {

class SpectralRootAttempt {
public:
    SpectralRootAttempt(int patterns, int categories, int states, int symbols, int stage = 0)
        : dimensions_{patterns, categories, states, symbols, stage} {
        iqgpu_take_cuda_failure();
    }

    ~SpectralRootAttempt() {
        if (last_cuda_status == cudaErrorMemoryAllocation) {
            auto &history = failures();
            if (std::find(history.dimensions.begin(), history.dimensions.end(), dimensions_)
                    == history.dimensions.end()) {
                history.dimensions[history.next] = dimensions_;
                history.next = (history.next + 1) % history.dimensions.size();
            }
        }
        iqgpu_take_cuda_failure();
    }

    bool allowed() const {
        if (runtime_failed.load(std::memory_order_relaxed)) {
            last_error = "CUDA runtime disabled after an earlier failure";
            return false;
        }
        const auto &history = failures().dimensions;
        if (std::find(history.begin(), history.end(), dimensions_) != history.end()) {
            last_error = "CUDA root workspace previously ran out of memory for these dimensions";
            return false;
        }
        return true;
    }

private:
    using Dimensions = std::array<int, 5>;
    struct History {
        std::array<Dimensions, 8> dimensions{};
        std::size_t next = 0;
    };

    static History &failures() {
        thread_local History history;
        return history;
    }

    const Dimensions dimensions_;
};

}  // namespace iqgpu

namespace {

// Keep host buffers live until all enqueued copies finish, including on failure.
class PendingCopies {
public:
    explicit PendingCopies(cudaStream_t stream) : stream_(stream) {}
    ~PendingCopies() {
        if (stream_ && !runtime_unloading.load(std::memory_order_relaxed))
            cleanup_cuda_error(cudaStreamSynchronize(stream_));
    }
    PendingCopies(const PendingCopies &) = delete;
    PendingCopies &operator=(const PendingCopies &) = delete;

    void finish(const char *operation) {
        const auto status = cudaStreamSynchronize(stream_);
        stream_ = nullptr;
        check(status, operation);
    }

private:
    cudaStream_t stream_;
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
    double values[4], right_values[4];
    #pragma unroll
    for (int state = 0; state < 4; ++state) {
        values[state] = left[state * 4 + left_state];
        right_values[state] = right[state * 4 + right_state];
    }
    scales[combination] = iqgpu::scaling::product_vector(values, right_values);
    #pragma unroll
    for (int state = 0; state < 4; ++state)
        table[combination * 4 + state] = values[state];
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
    double left_values[states], right_values[states];
    if (states == 4 || states == 20) {
        const LoadedChild<states> left_data(in, op.left, pattern);
        const LoadedChild<states> right_data(in, op.right, pattern);
        left_data.transform_rows(left, left_values);
        right_data.transform_rows(right, right_values);
    } else {
        for (int state = 0; state < states; ++state) {
            left_values[state] = transform<states>(in, op.left, left + state * states, pattern);
            right_values[state] = transform<states>(in, op.right, right + state * states, pattern);
        }
    }
    const double scale = iqgpu::scaling::product_vector(left_values, right_values);
    for (int state = 0; state < states; ++state)
        *partial<states>(in, op.destination, state, pattern) = left_values[state];
    return scale;
}

template<int states, bool derivatives>
__device__ iqgpu::scaling::Category evaluate_category(const DeviceInput &in, int pattern, int category) {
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
    iqgpu::scaling::Root unscaled;
    for (int state = 0; state < states; ++state) {
        const auto cache_index = cache_start + std::size_t(state) * in.patterns;
        double left_value;
        if (derivatives && in.reuse_root_sides) {
            left_value = in.cached_left[cache_index];
        } else {
            left_value = transform<states>(in, root.left, left + state * states, pattern);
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
            const auto row = (std::size_t(category) * states + state) * states;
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
                const auto row = (std::size_t(category) * states + state) * states;
                d1 = transform<states>(in, root.right, in.first + row, pattern);
                d2 = transform<states>(in, root.right, in.second + row, pattern);
            }
        }
        unscaled.add(in.frequencies[state], left_value, value, d1, d2);
    }
    return {unscaled, log_scale};
}

template<int states, bool derivatives>
__device__ IqGpuResult evaluate_pattern(const DeviceInput &in, int pattern) {
    iqgpu::scaling::Integration sum;
    for (int category = 0; category < in.categories; ++category)
        sum.add(evaluate_category<states, derivatives>(in, pattern, category), in.category_weights[category]);
    return sum.result();
}

using iqgpu::scaling::Product;

template<int states>
__device__ Product extended_transform(const DeviceInput &in, const Product *partials,
                                      int child, const double *row, int pattern) {
    iqgpu::scaling::Dot dot;
    if (child < 0) {
        auto mask = tip_mask<states>(in, child, pattern);
        while (mask) {
            dot.add({1.0, 0}, row[__ffsll(mask) - 1]);
            mask &= mask - 1;
        }
    } else {
        const auto *child_values = partials + (std::size_t(child) * states) * in.patterns + pattern;
        for (int state = 0; state < states; ++state)
            dot.add(child_values[std::size_t(state) * in.patterns], row[state]);
    }
    auto result = iqgpu::scaling::normalized(dot.mantissa);
    result.exponent += dot.exponent;
    return result;
}

template<int states, bool derivatives>
__device__ IqGpuResult evaluate_extended(const DeviceInput &in, Product *partials, int pattern) {
    iqgpu::scaling::Integration total;
    for (int cat = 0; cat < in.categories; ++cat) {
        for (int step = 0; step < in.operation_count - 1; ++step) {
            const auto &op = in.operations[step];
            const auto *left = matrix<states>(in, op.left_matrix, cat);
            const auto *right = matrix<states>(in, op.right_matrix, cat);
            auto *destination = partials + (std::size_t(op.destination) * states) * in.patterns + pattern;
            for (int state = 0; state < states; ++state) {
                const auto value = iqgpu::scaling::multiply(
                    extended_transform<states>(in, partials, op.left, left + state * states, pattern),
                    extended_transform<states>(in, partials, op.right, right + state * states, pattern));
                // Leave headroom for both child exponents and the differences in Dot.
                constexpr int max_exponent = INT_MAX / 8;
                if (!iqgpu::scaling::finite(value.mantissa) || value.exponent < -max_exponent
                    || value.exponent > max_exponent)
                    return {iqgpu::scaling::nan, iqgpu::scaling::nan, iqgpu::scaling::nan};
                destination[std::size_t(state) * in.patterns] = value;
            }
        }
        const auto &op = in.operations[in.operation_count - 1];
        const auto *left = matrix<states>(in, op.left_matrix, cat);
        const auto *right = matrix<states>(in, op.right_matrix, cat);
        iqgpu::scaling::Root root;
        for (int state = 0; state < states; ++state) {
            const auto lhs = extended_transform<states>(in, partials, op.left, left + state * states, pattern);
            const auto rhs = extended_transform<states>(in, partials, op.right, right + state * states, pattern);
            const double frequency = in.frequencies[state];
            root.likelihood.add(iqgpu::scaling::multiply(lhs, rhs), frequency);
            if (derivatives) {
                const auto row = (std::size_t(cat) * states + state) * states;
                const auto d1 = extended_transform<states>(in, partials, op.right, in.first + row, pattern);
                const auto d2 = extended_transform<states>(in, partials, op.right, in.second + row, pattern);
                root.first.add(iqgpu::scaling::multiply(lhs, d1), frequency);
                root.second.add(iqgpu::scaling::multiply(lhs, d2), frequency);
            }
        }
        total.add({root, 0.0}, in.category_weights[cat]);
    }
    return total.result();
}

template<int states, bool derivatives, bool extended = false>
__global__ void score_kernel(DeviceInput in, Product *extended_partials) {
    const int pattern = blockIdx.x * blockDim.x + threadIdx.x;
    IqGpuResult value{};
    if (pattern < in.patterns) {
        value = extended ? evaluate_extended<states, derivatives>(in, extended_partials, pattern)
                         : evaluate_pattern<states, derivatives>(in, pattern);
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
    iqgpu::scaling::Dot partial;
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
        {value.root.likelihood, value.log_scale};
}

__global__ void integrate_categories(DeviceInput in, const CategoryScore *category_scores) {
    const int pattern = blockIdx.x * blockDim.x + threadIdx.x;
    double answer = 0.0;
    if (pattern < in.patterns) {
        iqgpu::scaling::CategorySum sum;
        for (int category = 0; category < in.categories; ++category) {
            const auto &value = category_scores[std::size_t(category) * in.patterns + pattern];
            sum.add(value.partial, value.log_scale, in.category_weights[category]);
        }
        const double logl = sum.mantissa > 0 ? sum.log_abs() : iqgpu::scaling::nan;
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
void launch(const DeviceInput &in, int blocks, bool derivatives, bool extended,
            Product *extended_partials, cudaStream_t stream) {
    if (extended && derivatives)
        score_kernel<states, true, true><<<blocks, block_size, 0, stream>>>(in, extended_partials);
    else if (extended)
        score_kernel<states, false, true><<<blocks, block_size, 0, stream>>>(in, extended_partials);
    else if (derivatives)
        score_kernel<states, true><<<blocks, block_size, 0, stream>>>(in, nullptr);
    else
        score_kernel<states, false><<<blocks, block_size, 0, stream>>>(in, nullptr);
    check(cudaGetLastError(), "launch likelihood kernel");
}

bool contains_subnormal(const double *values, std::size_t count) {
    return std::any_of(values, values + count, [](double value) {
        return std::fabs(value) < std::numeric_limits<double>::min() && value != 0.0;
    });
}

void validate_weights(const double *values, int count, bool positive_total, const char *name) {
    long double sum = 0;
    for (int i = 0; i < count; ++i) {
        if (!std::isfinite(values[i]) || values[i] < 0)
            throw std::invalid_argument(std::string("Invalid ") + name + ": expected finite nonnegative entries");
        sum += values[i];
    }
    if (positive_total && (!(sum > 0) || sum > std::numeric_limits<double>::max()))
        throw std::invalid_argument(std::string("Invalid ") + name + ": expected a finite positive total");
}

bool validate_plan(int tips, int slots, int matrices, const IqGpuOperation *ops, int count) {
    std::vector<bool> initialized(slots);
    const int focal = ops[count - 1].right_matrix;
    bool focal_exclusive = true;
    const auto valid_child = [&](int child) {
        return child < 0 ? -1 - child < tips : child < slots && initialized[child];
    };
    for (int i = 0; i < count; ++i) {
        const auto &op = ops[i];
        const bool root = i == count - 1;
        if ((root ? op.destination != -1
                  : op.destination < 0 || op.destination >= slots
                    || op.destination == op.left || op.destination == op.right)
            || !valid_child(op.left) || !valid_child(op.right)
            || op.left_matrix < 0 || op.left_matrix >= matrices
            || op.right_matrix < 0 || op.right_matrix >= matrices) {
            throw std::invalid_argument("Invalid likelihood operation");
        }
        if (op.left_matrix == focal || (!root && op.right_matrix == focal)) {
            focal_exclusive = false;
        }
        if (!root) initialized[op.destination] = true;
    }
    return focal_exclusive;
}

template<class Mask>
void copy_tip_masks(const std::uint64_t *source, std::size_t count, int states, Mask *output) {
    const auto valid = (std::uint64_t{1} << states) - 1;
    for (std::size_t i = 0; i < count; ++i) {
        const auto mask = source[i];
        if (!mask || (mask & ~valid)) {
            throw std::invalid_argument("Invalid tip state mask");
        }
        if (output) output[i] = static_cast<Mask>(mask);
    }
}

struct Context {
    int states;
    int patterns;
    int block_count;
    int focal_matrix;
    int allocated_slots;
    const int tip_count;
    const int matrix_count;
    bool focal_exclusive;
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
    DeviceBuffer<Product> extended_partials;
    std::vector<unsigned char> subnormal_matrices;
    int subnormal_count = 0;
    int extended_slots = 0;
    std::vector<IqGpuResult> totals;
    int parallel_slots = 0;
    bool has_matrices = false;
    bool has_derivatives = false;
    bool sides_cached = false;
    bool dna_tip_pairs_current = false;

    Context(int state_count, int categories, int patterns_, int tip_count, int slot_count,
            int matrices_, const IqGpuOperation *ops, int op_count, const std::uint64_t *tip_masks,
            const double *pattern_weights, const double *pi, const double *mix, bool exclusive)
        : states(state_count), patterns(patterns_), block_count((patterns - 1) / block_size + 1),
          allocated_slots(slot_count), tip_count(tip_count), matrix_count(matrices_), focal_exclusive(exclusive),
          subnormal_matrices(matrix_count) {
        focal_matrix = ops[op_count - 1].right_matrix;
        operations.allocate(op_count);
        const auto tip_size = std::size_t(tip_count) * patterns;
        weights.allocate(patterns);
        frequencies.allocate(states);
        cat_weights.allocate(categories);
        matrices.allocate(checked_elements({std::size_t(matrix_count), std::size_t(categories),
                                            std::size_t(states), std::size_t(states)}));
        partials.allocate(checked_elements({std::size_t(slot_count), std::size_t(states), std::size_t(patterns)}));
        blocks.allocate(block_count);
        totals.resize(block_count);
        std::vector<std::uint8_t> compact_dna;
        std::vector<std::uint32_t> compact_protein;
        PendingCopies copies(stream.value);
        operations.upload(ops, stream.value);
        const void *device_tips;
        if (states == 4) {
            compact_dna.resize(tip_size);
            copy_tip_masks(tip_masks, tip_size, states, compact_dna.data());
            dna_tips.allocate(tip_size);
            dna_tips.upload(compact_dna.data(), stream.value);
            device_tips = dna_tips.get();
        } else if (states == 20) {
            compact_protein.resize(tip_size);
            copy_tip_masks(tip_masks, tip_size, states, compact_protein.data());
            protein_tips.allocate(tip_size);
            protein_tips.upload(compact_protein.data(), stream.value);
            device_tips = protein_tips.get();
        } else {
            copy_tip_masks<std::uint64_t>(tip_masks, tip_size, states, nullptr);
            codon_tips.allocate(tip_size);
            codon_tips.upload(tip_masks, stream.value);
            device_tips = codon_tips.get();
        }
        weights.upload(pattern_weights, stream.value);
        frequencies.upload(pi, stream.value);
        cat_weights.upload(mix, stream.value);
        copies.finish("finish likelihood setup");
        in = {categories, patterns, op_count, operations.get(), device_tips, weights.get(),
              frequencies.get(), cat_weights.get(), matrices.get(), nullptr, nullptr,
              partials.get(), nullptr, nullptr, nullptr, false, nullptr, blocks.get(), nullptr, nullptr};
    }

    void set_plan(int slots, const IqGpuOperation *ops, int operation_count) {
        if (slots < 0 || operation_count != in.operation_count || !ops) {
            throw std::invalid_argument("Incompatible replacement tree plan");
        }
        const bool exclusive = validate_plan(tip_count, slots, matrix_count, ops, operation_count);
        has_matrices = false;
        sides_cached = false;
        dna_tip_pairs_current = false;
        if (slots > allocated_slots) {
            partials.allocate(checked_elements({std::size_t(slots), std::size_t(states), std::size_t(patterns)}));
            in.partials = partials.get();
            allocated_slots = slots;
        }
        PendingCopies copies(stream.value);
        operations.upload(ops, stream.value);
        copies.finish("finish tree plan upload");
        focal_matrix = ops[operation_count - 1].right_matrix;
        focal_exclusive = exclusive;
    }

    void record_matrix_range(int index, const double *matrix, std::size_t count) {
        const bool subnormal = contains_subnormal(matrix, count);
        subnormal_count += int(subnormal) - subnormal_matrices[index];
        subnormal_matrices[index] = subnormal;
    }

    void score(const double *d1, const double *d2, IqGpuResult &out, double *site) {
        if (!has_matrices || (d1 == nullptr) != (d2 == nullptr)) {
            throw std::invalid_argument("Likelihood matrices or derivative pair missing");
        }
        const bool derivatives = d1 != nullptr;
        const auto count = std::size_t(in.categories) * states * states;
        // A subnormal coefficient can lose significant bits in a raw FP64 dot
        // product, before pruning or the root has a chance to rescale it.
        const bool extended = subnormal_count || (derivatives &&
            (contains_subnormal(d1, count) || contains_subnormal(d2, count)));
        PendingCopies copies(stream.value);
        if (!extended && states == 4 && in.operation_count > 1 && !dna_tip_pairs_current) {
            const auto combinations = checked_elements({std::size_t(in.operation_count - 1),
                                                        std::size_t(in.categories), 16});
            const auto pair_blocks = (combinations - 1) / 128 + 1;
            if (pair_blocks > std::numeric_limits<int>::max()) {
                throw std::length_error("DNA tip table exceeds CUDA grid size");
            }
            if (!dna_tip_pairs.get()) {
                dna_tip_pair_scales.allocate(combinations);
                dna_tip_pairs.allocate(checked_elements({combinations, 4}));
                in.dna_tip_pair_scales = dna_tip_pair_scales.get();
                in.dna_tip_pairs = dna_tip_pairs.get();
            }
            prepare_dna_tip_pairs<<<pair_blocks, 128, 0, stream.value>>>(
                in, dna_tip_pairs.get(), dna_tip_pair_scales.get());
            check(cudaGetLastError(), "prepare DNA tip-pair likelihoods");
            dna_tip_pairs_current = true;
        }
        if (derivatives && !has_derivatives) {
            first.allocate(count);
            second.allocate(count);
            const auto cache_count = checked_elements({std::size_t(in.categories), std::size_t(states),
                                                       std::size_t(patterns)});
            cached_left.allocate(cache_count);
            cached_right.allocate(cache_count);
            cached_scale.allocate(checked_elements({std::size_t(in.categories), std::size_t(patterns)}));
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
        if (extended && extended_slots < allocated_slots) {
            extended_partials.allocate(checked_elements({std::size_t(allocated_slots), std::size_t(states),
                                                        std::size_t(patterns)}));
            extended_slots = allocated_slots;
        }
        if (!extended && !derivatives && states != 61 && in.categories > 1 && in.categories <= 65535 && allocated_slots > 0
            && env_enabled("IQGPU_PARALLEL_CATEGORIES")) {
            if (!category_scores.get()) {
                category_scores.allocate(checked_elements({std::size_t(in.categories), std::size_t(patterns)}));
            }
            const auto slice = checked_elements({std::size_t(allocated_slots), std::size_t(states), std::size_t(patterns)});
            if (parallel_slots < allocated_slots) {
                category_scratch.allocate(checked_elements({slice, std::size_t(in.categories)}));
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
            case 4: launch<4>(in, block_count, derivatives, extended, extended_partials.get(), stream.value); break;
            case 20: launch<20>(in, block_count, derivatives, extended, extended_partials.get(), stream.value); break;
            case 61: launch<61>(in, block_count, derivatives, extended, extended_partials.get(), stream.value); break;
            }
        }
        blocks.download_async(totals.data(), stream.value);
        if (site) {
            site_lh.download_async(site, stream.value);
        }
        copies.finish("finish likelihood kernel");
        long double likelihood = 0.0L, derivative1 = 0.0L, derivative2 = 0.0L;
        for (const auto &value : totals) {
            likelihood += value.log_likelihood;
            derivative1 += value.first;
            derivative2 += value.second;
        }
        const IqGpuResult result{double(likelihood), double(derivative1), double(derivative2)};
        if (!std::isfinite(result.log_likelihood) || !std::isfinite(result.first) || !std::isfinite(result.second)) {
            throw std::runtime_error(extended ? "The likelihood or derivative is nonfinite with subnormal matrix entries"
                                              : "The likelihood or derivative is nonfinite");
        }
        out = result;
        if (derivatives) {
            sides_cached = !extended;
        }
    }
};

}  // namespace

int iqgpu_available() {
    if (!cuda_runtime_ready())
        return 0;
    int devices = 0;
    try {
        check(cudaGetDeviceCount(&devices), "enumerate CUDA devices");
    } catch (const std::exception &error) {
        recover_cuda_error(error);
        return 0;
    }
    if (devices == 0) {
        last_error = "no visible CUDA device";
    }
    return devices > 0;
}

int iqgpu_runtime_failed() { return runtime_failed.load(std::memory_order_relaxed); }

int iqgpu_take_cuda_failure() {
    const bool failed = last_cuda_status != cudaSuccess;
    if (failed && !runtime_unloading.load(std::memory_order_relaxed))
        note_cuda_error(cudaGetLastError());
    last_cuda_status = cudaSuccess;
    return failed;
}

void *iqgpu_create(int states, int categories, int patterns, int tips, int slots, int matrices,
                   const IqGpuOperation *operations, int operation_count,
                   const std::uint64_t *tip_masks, const double *pattern_weights,
                   const double *frequencies, const double *category_weights) {
    if (!cuda_runtime_ready())
        return nullptr;
    try {
        if ((states != 4 && states != 20 && states != 61) || categories < 1 || patterns < 1
            || tips < 2 || slots < 0 || matrices < 2 || operation_count < 1
            || !operations || !tip_masks || !pattern_weights || !frequencies || !category_weights) {
            throw std::invalid_argument("Invalid likelihood dimensions or inputs");
        }
        checked_elements({std::size_t(slots), std::size_t(states), std::size_t(patterns), sizeof(double)});
        checked_elements({std::size_t(matrices), std::size_t(categories), std::size_t(states),
                          std::size_t(states), sizeof(double)});
        checked_elements({std::size_t(tips), std::size_t(patterns), sizeof(std::uint64_t)});
        validate_weights(pattern_weights, patterns, false, "pattern weights");
        validate_weights(frequencies, states, true, "state frequencies");
        validate_weights(category_weights, categories, true, "category weights");
        const bool exclusive = validate_plan(tips, slots, matrices, operations, operation_count);
        return new Context(states, categories, patterns, tips, slots, matrices, operations,
                           operation_count, tip_masks, pattern_weights, frequencies, category_weights, exclusive);
    } catch (const std::exception &error) {
        last_error = error.what();
        return nullptr;
    }
}

int iqgpu_set_plan(void *handle, int slots, const IqGpuOperation *operations, int operation_count) {
    if (!cuda_runtime_ready())
        return -1;
    if (!handle) {
        last_error = "Likelihood context missing";
        return -1;
    }
    try {
        static_cast<Context *>(handle)->set_plan(slots, operations, operation_count);
        return 0;
    } catch (const std::exception &error) {
        last_error = error.what();
        return -1;
    }
}

int iqgpu_set_matrices(void *handle, const double *matrices) {
    if (!cuda_runtime_ready())
        return -1;
    if (!handle || !matrices) {
        last_error = "Likelihood context or matrices missing";
        return -1;
    }
    try {
        auto &context = *static_cast<Context *>(handle);
        context.has_matrices = false;
        context.sides_cached = false;
        context.dna_tip_pairs_current = false;
        PendingCopies copies(context.stream.value);
        context.matrices.upload(matrices, context.stream.value);
        copies.finish("finish matrix upload");
        const auto count = std::size_t(context.in.categories) * context.states * context.states;
        for (int index = 0; index < context.matrix_count; ++index)
            context.record_matrix_range(index, matrices + index * count, count);
        context.has_matrices = true;
        return 0;
    } catch (const std::exception &error) {
        last_error = error.what();
        return -1;
    }
}


int iqgpu_set_matrix(void *handle, int index, const double *matrix) {
    if (!cuda_runtime_ready())
        return -1;
    if (!handle || !matrix) {
        last_error = "Likelihood context or matrix missing";
        return -1;
    }
    auto &context = *static_cast<Context *>(handle);
    if (!context.has_matrices || index < 0 || index >= context.matrix_count) {
        last_error = "No matrix storage for edge update";
        return -1;
    }
    try {
        const auto count = std::size_t(context.in.categories) * context.states * context.states;
        if (index != context.focal_matrix || !context.focal_exclusive) {
            context.sides_cached = false;
            context.dna_tip_pairs_current = false;
        }
        PendingCopies copies(context.stream.value);
        context.matrices.upload_slice(index * count, count, matrix, context.stream.value);
        copies.finish("finish focal matrix upload");
        context.record_matrix_range(index, matrix, count);
        return 0;
    } catch (const std::exception &error) {
        context.has_matrices = false;
        context.sides_cached = false;
        context.dna_tip_pairs_current = false;
        last_error = error.what();
        return -1;
    }
}

int iqgpu_score(void *handle, const double *first, const double *second,
                IqGpuResult *result, double *site_log_likelihoods) {
    if (!cuda_runtime_ready())
        return -1;
    if (!handle || !result) {
        last_error = "Likelihood context or score output missing";
        return -1;
    }
    auto &context = *static_cast<Context *>(handle);
    try {
        context.score(first, second, *result, site_log_likelihoods);
        return 0;
    } catch (const std::exception &error) {
        context.sides_cached = false;
        context.dna_tip_pairs_current = false;
        last_error = error.what();
        return -1;
    }
}

const char *iqgpu_error() { return last_error.c_str(); }
void iqgpu_destroy(void *handle) { delete static_cast<Context *>(handle); }
